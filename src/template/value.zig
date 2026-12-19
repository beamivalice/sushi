//! Template values with Python's meaning (Jinja2 renders Python objects): equality, ordering, truth, `str` and
//! `repr`, and the conversion of JSON input as `json.loads` reads it.
const std = @import("std");
const builtin = @import("builtin");
const utf8_seq = @import("../text/utf8_seq.zig");
const ast = @import("ast.zig");
const pyfloat = @import("tojson.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Allocator = std.mem.Allocator;

/// What a failed operation reports; `render.zig` turns it into the template error with its position.
pub const Failure = error{ TemplateRuntime, TemplateRaised, OutOfMemory };

/// The work a render may do, shared by everything that walks values: a statement, an iteration, a call, an item
/// visited, a pair compared or 64 bytes scanned is one step. Past `max` a step fails with `TemplateRuntime`.
/// It is also where a walk says why it stopped: a walk returns a bare `TemplateRuntime` after `fail`, and the renderer
/// names it from `why` (`Renderer.named`).
pub const Meter = struct {
    used: u64 = 0,
    max: u64 = std.math.maxInt(u64),
    why: ?Why = null,

    pub const Why = union(enum) {
        steps,
        depth,
        /// Python's TypeError for `<` between values of these two types.
        order: [2][]const u8,
        /// A NaN met by a sort, whose order Python leaves to its algorithm.
        nan,
        /// A value of this type Python prints with its address.
        print: []const u8,
        /// A value of this type JSON cannot hold.
        json: []const u8,
        /// Text past the render's string limit.
        text,
        /// A range whose bounds pass what i128 holds.
        range,
    };

    pub fn tick(self: *Meter, n: u64) Failure!void {
        @setRuntimeSafety(true);
        self.used +|= n;
        if (self.used > self.max) return self.fail(.steps);
    }

    /// Records why the walk stops, unless an earlier stop is not yet named.
    pub fn fail(self: *Meter, why: Why) Failure {
        @setRuntimeSafety(true);
        if (self.why == null) self.why = why;
        return error.TemplateRuntime;
    }

    /// Why the last walk stopped, cleared.
    pub fn take(self: *Meter) ?Why {
        @setRuntimeSafety(true);
        defer self.why = null;
        return self.why;
    }

    pub fn spent(self: *const Meter) bool {
        @setRuntimeSafety(true);
        return self.used > self.max;
    }
};

/// Test builds only: the work the walks did, in the meter's units (a value, an origin run or a code point visited, 64
/// bytes read), counted where it is done, so a test can hold it to the steps the meter charged.
pub threadlocal var work: u64 = 0;
/// Test builds only: bytes read a code point at a time, 64 of them one unit of `work`.
pub threadlocal var work_bytes: u64 = 0;

pub inline fn spend(n: u64) void {
    @setRuntimeSafety(true);
    if (builtin.is_test) work +|= n;
}

/// Test builds only: the work done since both counters were zeroed.
pub fn workDone() u64 {
    @setRuntimeSafety(true);
    return work +| work_bytes / 64;
}

/// Who wrote a string's bytes, from least to most guarded: the template's own text, an assistant message (the model's
/// earlier output), any other text a request brings. The tokenizer reads a special token's text as that token only
/// where its bytes' origin allows (`Tokenizer.encodeSpans`).
pub const Origin = enum(u8) {
    template,
    assistant,
    input,

    pub fn strictest(a: Origin, b: Origin) Origin {
        @setRuntimeSafety(true);
        return @fromBackingInt(@intCast(@max(@backingInt(a), @backingInt(b))));
    }
};

/// The bytes from the previous run's end up to `end` are `origin`'s.
pub const Run = struct { end: usize, origin: Origin };

/// A string's bytes and who wrote them: every byte `origin`'s when `runs` is empty, else the runs in order, the last
/// ending at `bytes.len`, and `origin` the strictest of them.
pub const Str = struct {
    bytes: []const u8,
    origin: Origin = .template,
    runs: []const Run = &.{},

    /// Bytes `a..b`, each keeping its origin.
    pub fn slice(self: Str, arena: Allocator, a: usize, b: usize) error{OutOfMemory}!Str {
        @setRuntimeSafety(true);
        if (self.runs.len == 0) return .{ .bytes = self.bytes[a..b], .origin = self.origin };
        var out: Builder = .{};
        try out.appendPart(arena, self, a, b);
        return out.str();
    }

    /// `bytes`, a map of these bytes one for one (ASCII case), keeping each byte's origin.
    pub fn remap(self: Str, bytes: []const u8) Str {
        @setRuntimeSafety(true);
        std.debug.assert(bytes.len == self.bytes.len);
        return .{ .bytes = bytes, .origin = self.origin, .runs = self.runs };
    }

    /// The one origin of bytes `a..b`, or null when more than one wrote them.
    pub fn originOf(self: Str, a: usize, b: usize) ?Origin {
        @setRuntimeSafety(true);
        if (self.runs.len == 0 or a >= b) return self.origin;
        var lo: usize = 0;
        var hi: usize = self.runs.len;
        while (lo < hi) {
            spend(1);
            const mid = lo + (hi - lo) / 2;
            if (self.runs[mid].end > a) hi = mid else lo = mid + 1;
        }
        return self.originOfAt(lo, a, b);
    }

    /// Monotonic-cursor variant of `originOf` for scans whose `a` never moves backwards: strictly O(1) amortized.
    pub fn originOfFrom(self: Str, cursor: *usize, a: usize, b: usize) ?Origin {
        @setRuntimeSafety(true);
        if (self.runs.len == 0 or a >= b) return self.origin;
        while (cursor.* < self.runs.len and self.runs[cursor.*].end <= a) {
            spend(1);
            cursor.* += 1;
        }
        return self.originOfAt(cursor.*, a, b);
    }

    fn originOfAt(self: Str, first: usize, a: usize, b: usize) ?Origin {
        @setRuntimeSafety(true);
        var found: ?Origin = null;
        var start: usize = if (first == 0) 0 else self.runs[first - 1].end;
        for (self.runs[first..]) |r| {
            spend(1);
            if (start >= b) break;
            defer start = r.end;
            if (r.end <= a) continue;
            if (found) |f| if (f != r.origin) return null;
            found = r.origin;
        }
        return found orelse self.origin;
    }

    /// The end of the last byte `origin` wrote, or null when it wrote none.
    pub fn lastEnd(self: Str, origin: Origin) ?usize {
        @setRuntimeSafety(true);
        if (self.runs.len == 0) return if (self.origin == origin and self.bytes.len > 0) self.bytes.len else null;
        var i = self.runs.len;
        while (i > 0) {
            i -= 1;
            const start = if (i == 0) 0 else self.runs[i - 1].end;
            if (self.runs[i].origin == origin and self.runs[i].end > start) return self.runs[i].end;
        }
        return null;
    }

    /// `bytes` made from these by a change with no byte-for-byte map: every byte takes their strictest origin.
    pub fn derive(self: Str, bytes: []const u8) Str {
        @setRuntimeSafety(true);
        return .{ .bytes = bytes, .origin = self.origin };
    }
};

/// Builds a string piece by piece, each piece keeping its origins.
pub const Builder = struct {
    bytes: std.ArrayListUnmanaged(u8) = .empty,
    runs: std.ArrayListUnmanaged(Run) = .empty,
    /// The leading runs a string already handed out references (`Renderer.textAfter`): they are never extended,
    /// so a byte appended with the last one's origin starts a run of its own.
    sealed: usize = 0,
    /// Strictest origin across all runs appended so far, kept incrementally so `str()` is O(1).
    origin: Origin = .template,
    /// When true (`Renderer.textAfter`), buffers grow into fresh arena allocations without calling `gpa.free`,
    /// so previously handed-out `Str` slices (and self-concat operands `a + a` / `a ~ a`) are never poisoned.
    keep_old: bool = false,

    pub fn append(self: *Builder, gpa: Allocator, piece: Str) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        return self.appendPart(gpa, piece, 0, piece.bytes.len);
    }

    /// Bytes `a..b` of `piece`.
    pub fn appendPart(self: *Builder, gpa: Allocator, piece: Str, a: usize, b: usize) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (a >= b) return;
        spend((b - a) / 64 + 1);
        try self.appendBytesRaw(gpa, piece.bytes[a..b]);
        if (piece.runs.len == 0) return self.mark(gpa, piece.origin);
        // The first run ending past `a`, by binary search: a string cut a character at a time must not rescan its runs.
        var lo: usize = 0;
        var hi: usize = piece.runs.len;
        while (lo < hi) {
            spend(1);
            const mid = lo + (hi - lo) / 2;
            if (piece.runs[mid].end > a) hi = mid else lo = mid + 1;
        }
        try self.appendRunsFrom(gpa, piece, lo, a, b);
    }

    /// Monotonic-cursor variant of `appendPart` for scans whose `a` never moves backwards: strictly O(N + M).
    pub fn appendPartFrom(self: *Builder, gpa: Allocator, piece: Str, cursor: *usize, a: usize, b: usize) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (a >= b) return;
        spend((b - a) / 64 + 1);
        try self.appendBytesRaw(gpa, piece.bytes[a..b]);
        if (piece.runs.len == 0) return self.mark(gpa, piece.origin);
        while (cursor.* < piece.runs.len and piece.runs[cursor.*].end <= a) {
            spend(1);
            cursor.* += 1;
        }
        try self.appendRunsFrom(gpa, piece, cursor.*, a, b);
    }

    fn appendRunsFrom(self: *Builder, gpa: Allocator, piece: Str, first: usize, a: usize, b: usize) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        const base = self.bytes.items.len - (b - a);
        for (piece.runs[first..]) |run| {
            spend(1);
            try self.markTo(gpa, base + @min(run.end, b) - a, run.origin);
            if (run.end >= b) break;
        }
    }

    pub fn appendBytes(self: *Builder, gpa: Allocator, bytes: []const u8, origin: Origin) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (bytes.len == 0) return;
        try self.appendBytesRaw(gpa, bytes);
        try self.mark(gpa, origin);
    }

    fn appendBytesRaw(self: *Builder, gpa: Allocator, slice: []const u8) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (slice.len == 0) return;
        if (!self.keep_old) return self.bytes.appendSlice(gpa, slice);
        const old_len = self.bytes.items.len;
        const need = old_len + slice.len;
        if (self.bytes.capacity - old_len >= slice.len) {
            @memcpy(self.bytes.items.ptr[old_len..need], slice);
            self.bytes.items.len = need;
            return;
        }
        const cap = @max(64, need +| need / 2);
        const buf = try gpa.alloc(u8, cap);
        @memcpy(buf[0..old_len], self.bytes.items);
        @memcpy(buf[old_len..need], slice);
        self.bytes.items = buf[0..need];
        self.bytes.capacity = cap;
    }

    fn appendRunRaw(self: *Builder, gpa: Allocator, run: Run) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (!self.keep_old) return self.runs.append(gpa, run);
        const old_len = self.runs.items.len;
        if (old_len < self.runs.capacity) {
            self.runs.appendAssumeCapacity(run);
            return;
        }
        const need = old_len + 1;
        const cap = @max(8, need +| need / 2);
        const buf = try gpa.alloc(Run, cap);
        @memcpy(buf[0..old_len], self.runs.items);
        self.runs.items = buf[0..old_len];
        self.runs.capacity = cap;
        self.runs.appendAssumeCapacity(run);
    }

    /// The bytes not yet in a run are `origin`'s.
    fn mark(self: *Builder, gpa: Allocator, origin: Origin) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        return self.markTo(gpa, self.bytes.items.len, origin);
    }

    fn markTo(self: *Builder, gpa: Allocator, end: usize, origin: Origin) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        self.origin = self.origin.strictest(origin);
        const runs = self.runs.items;
        if (runs.len > self.sealed and runs[runs.len - 1].origin == origin) {
            runs[runs.len - 1].end = end;
            return;
        }
        try self.appendRunRaw(gpa, .{ .end = end, .origin = origin });
    }

    pub fn deinit(self: *Builder, gpa: Allocator) void {
        @setRuntimeSafety(true);
        self.bytes.deinit(gpa);
        self.runs.deinit(gpa);
    }

    /// What was built; it references the builder's memory.
    pub fn str(self: *const Builder) Str {
        @setRuntimeSafety(true);
        const runs = self.runs.items;
        if (runs.len <= 1) return .{ .bytes = self.bytes.items, .origin = if (runs.len == 1) runs[0].origin else .template };
        return .{ .bytes = self.bytes.items, .origin = self.origin, .runs = runs };
    }
};

/// The code points of `bytes`, each as its byte slice. Text the engine holds is valid UTF-8 (the template is checked
/// when it compiles, its input at the door); the walk still never reads past the end, a bad byte being a slice of one.
pub const Codepoints = struct {
    bytes: []const u8,
    i: usize = 0,

    pub fn nextCodepointSlice(self: *Codepoints) ?[]const u8 {
        @setRuntimeSafety(true);
        if (self.i >= self.bytes.len) return null;
        const want = std.unicode.utf8ByteSequenceLength(self.bytes[self.i]) catch 1;
        const n = @min(want, self.bytes.len - self.i);
        if (builtin.is_test) work_bytes +|= n;
        defer self.i += n;
        return self.bytes[self.i..][0..n];
    }
};

pub fn codepoints(bytes: []const u8) Codepoints {
    @setRuntimeSafety(true);
    return .{ .bytes = bytes };
}

pub const Value = union(enum) {
    /// Jinja2's `Undefined`; the name looked up, for the message when it is used.
    undefined: []const u8,
    none,
    boolean: bool,
    int: i64,
    /// An integer outside i64, as decimal text: printed exactly, never computed with.
    bigint: []const u8,
    float: f64,
    string: Str,
    /// Jinja2's `Markup` (the `safe` filter's result): a string that escapes what is added to it.
    markup: Str,
    list: *List,
    dict: *Dict,
    namespace: *Dict,
    macro: *const Macro,
    function: *const Function,
    loop: *Loop,

    /// The template's own text as a string.
    pub fn plain(bytes: []const u8) Value {
        @setRuntimeSafety(true);
        return .{ .string = .{ .bytes = bytes } };
    }

    pub fn str(self: Value) ?[]const u8 {
        @setRuntimeSafety(true);
        return switch (self) {
            .string, .markup => |s| s.bytes,
            else => null,
        };
    }

    /// A string's bytes with their origins.
    pub fn strOf(self: Value) ?Str {
        @setRuntimeSafety(true);
        return switch (self) {
            .string, .markup => |s| s,
            else => null,
        };
    }

    pub fn isNumber(self: Value) bool {
        @setRuntimeSafety(true);
        return switch (self) {
            .boolean, .int, .bigint, .float => true,
            else => false,
        };
    }
};

pub const List = struct {
    items: std.ArrayListUnmanaged(Value) = .empty,
    kind: Kind = .list,
    /// A range's start, stop and step, as Python prints it; null past what i128 holds (it then cannot print).
    bounds: ?*const [3]i128 = null,
    /// An iterator whose items are made as they are read (`*builtins.Lazy`: a filter applied to another iterator),
    /// after the ones in `items`; null once it is spent. Read it through `builtins.nextItem`.
    lazy: ?*anyopaque = null,

    /// The Python type behind the items: an iterator has no length, no index and is consumed by a walk; a dict
    /// view has a length and no index; a range prints its bounds.
    pub const Kind = enum { list, tuple, range, generator, list_reverseiterator, dict_keys, dict_values, dict_items };

    pub fn isIterator(self: *const List) bool {
        @setRuntimeSafety(true);
        return self.kind == .generator or self.kind == .list_reverseiterator;
    }

    pub fn isSequence(self: *const List) bool {
        @setRuntimeSafety(true);
        return self.kind == .list or self.kind == .tuple or self.kind == .range;
    }
};

pub const Entry = struct { key: Value, value: Value };

fn mix64(x: u64) u64 {
    @setRuntimeSafety(true);
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn hashInt(i: i64) u64 {
    @setRuntimeSafety(true);
    return mix64(@as(u64, @bitCast(i)) ^ 0x243f6a8885a308d3);
}

fn hashStrBytes(bytes: []const u8) u64 {
    @setRuntimeSafety(true);
    return std.hash.Wyhash.hash(0x517cc1b727220a95, bytes);
}

const big_num_hash: u64 = 0x6a09e667f3bcc908;
const none_hash: u64 = 0xbb67ae8584caa73b;
const undef_hash: u64 = 0x3c6ef372fe94f82b;
const float_tag: u64 = 0xa54ff53a5f1d36f1;
const fn_tag: u64 = 0x510e527fade682d1;

/// Python-compatible value hash: `eql(a, b) == true` implies `valueHash(a) == valueHash(b)`.
/// Canonicalizes `bool`, `int`, integral `float` (including `-0.0`), `bigint`/out-of-range integral `float`,
/// `string`/`markup`, tuples, and dict views.
pub fn valueHash(v: Value) u64 {
    @setRuntimeSafety(true);
    return valueHashDepth(v, 0);
}

fn valueHashDepth(v: Value, depth: usize) u64 {
    @setRuntimeSafety(true);
    return switch (v) {
        .boolean => |b| hashInt(@intFromBool(b)),
        .int => |i| hashInt(i),
        .float => |f| blk: {
            if (f == f and f != std.math.inf(f64) and f != -std.math.inf(f64) and @trunc(f) == f) {
                if (f >= -9223372036854775808.0 and f < 9223372036854775808.0) {
                    break :blk hashInt(@intFromFloat(f));
                }
                break :blk big_num_hash;
            }
            break :blk mix64(@as(u64, @bitCast(f)) ^ float_tag);
        },
        .bigint => big_num_hash,
        .string, .markup => |s| hashStrBytes(s.bytes),
        .none => none_hash,
        .undefined => undef_hash,
        .list => |l| blk: {
            var h = mix64(@as(u64, @intFromEnum(l.kind)) ^ (@as(u64, l.items.items.len) *% 0x9e3779b97f4a7c15));
            if (depth >= 16) break :blk h;
            if (l.kind == .dict_keys or l.kind == .dict_items) {
                var acc: u64 = 0;
                for (l.items.items) |item| acc +%= mix64(valueHashDepth(item, depth + 1));
                break :blk h ^ acc;
            }
            for (l.items.items) |item| h = mix64(h ^ valueHashDepth(item, depth + 1));
            break :blk h;
        },
        .dict => |d| blk: {
            var acc: u64 = 0;
            if (depth < 16) {
                for (d.entries.items) |e| {
                    acc +%= mix64(valueHashDepth(e.key, depth + 1) ^ mix64(valueHashDepth(e.value, depth + 1)));
                }
            }
            break :blk mix64(@as(u64, d.entries.items.len) ^ 0x1f83d9abfb41bd6b) ^ acc;
        },
        .namespace => |n| mix64(@intFromPtr(n) ^ 0x9b05688c2b3e6c1f),
        .macro => |mac| mix64(@intFromPtr(mac) ^ 0x5be0cd19137e2179),
        .function => fn_tag,
        .loop => |l| mix64(@intFromPtr(l) ^ 0x13198a2e03707344),
    };
}

/// A Python dict: insertion order kept, keys compared as Python compares them.
/// Allocates a lazy open-addressed hash index once `entries.items.len > index_threshold` so small message dicts
/// carry zero extra allocation while large dicts get O(1) lookup, insert, and equality.
pub const Dict = struct {
    const index_threshold: usize = 8;

    pub const HashIndex = struct {
        pub const Slot = struct {
            hash: u64,
            index_plus_1: u32,
        };
        slots: []Slot = &.{},
        indexed_len: usize = 0,
    };

    entries: std.ArrayListUnmanaged(Entry) = .empty,
    index: ?HashIndex = null,

    pub fn deinit(self: *Dict, gpa: Allocator) void {
        @setRuntimeSafety(true);
        if (self.index) |idx| if (idx.slots.len > 0) gpa.free(idx.slots);
        self.index = null;
        self.entries.deinit(gpa);
    }

    fn insertSlot(slots: []HashIndex.Slot, h: u64, entry_index: usize) void {
        @setRuntimeSafety(true);
        const mask = slots.len - 1;
        var pos: usize = @as(usize, @truncate(h)) & mask;
        while (slots[pos].index_plus_1 != 0) : (pos = (pos + 1) & mask) {}
        slots[pos] = .{ .hash = h, .index_plus_1 = @intCast(entry_index + 1) };
    }

    fn ensureIndex(self: *Dict, gpa: Allocator, need_entries: usize) error{OutOfMemory}!void {
        @setRuntimeSafety(true);
        if (need_entries <= index_threshold) return;
        const doubled = std.math.mul(usize, need_entries, 2) catch return error.OutOfMemory;
        const min_slots = std.math.ceilPowerOfTwo(usize, @max(16, doubled)) catch return error.OutOfMemory;
        if (self.index) |*idx| {
            if (idx.slots.len >= min_slots) {
                while (idx.indexed_len < self.entries.items.len) : (idx.indexed_len += 1) {
                    const i = idx.indexed_len;
                    insertSlot(idx.slots, valueHash(self.entries.items[i].key), i);
                }
                return;
            }
        }
        const slots = try gpa.alloc(HashIndex.Slot, min_slots);
        @memset(slots, .{ .hash = 0, .index_plus_1 = 0 });
        for (self.entries.items, 0..) |e, i| {
            insertSlot(slots, valueHash(e.key), i);
        }
        if (self.index) |old| if (old.slots.len > 0) gpa.free(old.slots);
        self.index = .{ .slots = slots, .indexed_len = self.entries.items.len };
    }

    pub fn get(self: *const Dict, m: *Meter, key: Value) Failure!?Value {
        @setRuntimeSafety(true);
        const i = try self.indexOf(m, key) orelse return null;
        return self.entries.items[i].value;
    }

    pub fn getStr(self: *const Dict, m: *Meter, key: []const u8) Failure!?Value {
        @setRuntimeSafety(true);
        if (self.index) |idx| {
            try m.tick(1);
            const h = hashStrBytes(key);
            const mask = idx.slots.len - 1;
            var pos: usize = @as(usize, @truncate(h)) & mask;
            while (idx.slots[pos].index_plus_1 != 0) : (pos = (pos + 1) & mask) {
                if (idx.slots[pos].hash != h) continue;
                const e = self.entries.items[idx.slots[pos].index_plus_1 - 1];
                if (e.key.str()) |k| if (try strEql(m, k, key)) return e.value;
            }
            if (idx.indexed_len < self.entries.items.len) {
                for (self.entries.items[idx.indexed_len..]) |e| {
                    try m.tick(1);
                    if (e.key.str()) |k| if (try strEql(m, k, key)) return e.value;
                }
            }
            return null;
        }
        for (self.entries.items) |e| {
            try m.tick(1);
            if (e.key.str()) |k| if (try strEql(m, k, key)) return e.value;
        }
        return null;
    }

    pub fn indexOf(self: *const Dict, m: *Meter, key: Value) Failure!?usize {
        @setRuntimeSafety(true);
        if (self.index) |idx| {
            try m.tick(1);
            const h = valueHash(key);
            const mask = idx.slots.len - 1;
            var pos: usize = @as(usize, @truncate(h)) & mask;
            while (idx.slots[pos].index_plus_1 != 0) : (pos = (pos + 1) & mask) {
                if (idx.slots[pos].hash != h) continue;
                const i: usize = idx.slots[pos].index_plus_1 - 1;
                if (try eql(m, self.entries.items[i].key, key, 0)) return i;
            }
            if (idx.indexed_len < self.entries.items.len) {
                for (self.entries.items[idx.indexed_len..], idx.indexed_len..) |e, i| {
                    if (try eql(m, e.key, key, 0)) return i;
                }
            }
            return null;
        }
        for (self.entries.items, 0..) |e, i| if (try eql(m, e.key, key, 0)) return i;
        return null;
    }

    /// Python's `d[key] = value`: a key already present keeps its place.
    pub fn put(self: *Dict, m: *Meter, gpa: Allocator, key: Value, value: Value) Failure!void {
        @setRuntimeSafety(true);
        if (self.index) |*idx| {
            try m.tick(1);
            const h = valueHash(key);
            const mask = idx.slots.len - 1;
            var pos: usize = @as(usize, @truncate(h)) & mask;
            while (idx.slots[pos].index_plus_1 != 0) : (pos = (pos + 1) & mask) {
                if (idx.slots[pos].hash != h) continue;
                const i: usize = idx.slots[pos].index_plus_1 - 1;
                if (try eql(m, self.entries.items[i].key, key, 0)) {
                    self.entries.items[i].value = value;
                    return;
                }
            }
            if (idx.indexed_len < self.entries.items.len) {
                for (self.entries.items[idx.indexed_len..], idx.indexed_len..) |e, i| {
                    if (try eql(m, e.key, key, 0)) {
                        self.entries.items[i].value = value;
                        return;
                    }
                }
            }
            const new_index = self.entries.items.len;
            try self.entries.append(gpa, .{ .key = key, .value = value });
            if (idx.indexed_len == new_index and (new_index + 1) * 2 <= idx.slots.len) {
                idx.slots[pos] = .{ .hash = h, .index_plus_1 = @intCast(new_index + 1) };
                idx.indexed_len = new_index + 1;
            } else {
                try self.ensureIndex(gpa, self.entries.items.len);
            }
            return;
        }
        if (try self.indexOf(m, key)) |i| {
            self.entries.items[i].value = value;
            return;
        }
        try self.entries.append(gpa, .{ .key = key, .value = value });
        if (self.entries.items.len > index_threshold) {
            try self.ensureIndex(gpa, self.entries.items.len);
        }
    }

    /// Inserts `key` with `.none` if not already present; returns `true` when inserted, `false` when already present.
    pub fn insertUnique(self: *Dict, m: *Meter, gpa: Allocator, key: Value) Failure!bool {
        @setRuntimeSafety(true);
        if (self.index) |*idx| {
            try m.tick(1);
            const h = valueHash(key);
            const mask = idx.slots.len - 1;
            var pos: usize = @as(usize, @truncate(h)) & mask;
            while (idx.slots[pos].index_plus_1 != 0) : (pos = (pos + 1) & mask) {
                if (idx.slots[pos].hash != h) continue;
                const i: usize = idx.slots[pos].index_plus_1 - 1;
                if (try eql(m, self.entries.items[i].key, key, 0)) return false;
            }
            if (idx.indexed_len < self.entries.items.len) {
                for (self.entries.items[idx.indexed_len..]) |e| {
                    if (try eql(m, e.key, key, 0)) return false;
                }
            }
            const new_index = self.entries.items.len;
            try self.entries.append(gpa, .{ .key = key, .value = .none });
            if (idx.indexed_len == new_index and (new_index + 1) * 2 <= idx.slots.len) {
                idx.slots[pos] = .{ .hash = h, .index_plus_1 = @intCast(new_index + 1) };
                idx.indexed_len = new_index + 1;
            } else {
                try self.ensureIndex(gpa, self.entries.items.len);
            }
            return true;
        }
        for (self.entries.items) |e| if (try eql(m, e.key, key, 0)) return false;
        try self.entries.append(gpa, .{ .key = key, .value = .none });
        if (self.entries.items.len > index_threshold) {
            try self.ensureIndex(gpa, self.entries.items.len);
        }
        return true;
    }
};

pub const Macro = struct {
    node: *const ast.Macro,
    /// The scope the macro was defined in (`*render.Frame`).
    closure: *anyopaque,
    /// A call block's `caller`: the macro that renders the block body.
    is_caller: bool = false,
};

pub const Global = enum { range, namespace, raise_exception, strftime_now, dict };

pub const Method = enum {
    // str
    upper,
    lower,
    title,
    capitalize,
    strip,
    lstrip,
    rstrip,
    startswith,
    endswith,
    split,
    rsplit,
    replace,
    /// Python's, for automatic and numbered fields only.
    format,
    /// jinja.cpp's, not Python's.
    indent,
    // dict
    get,
    keys,
    values,
    items,
    // list: jinja.cpp's, not the sandbox's (which refuses a mutator).
    append,
};

pub const Function = union(enum) {
    global: Global,
    method: struct { receiver: Value, method: Method },
};

pub const Loop = struct {
    index0: usize,
    /// The items walked, or with `range` set, none: a loop over `range(...)` makes each item as it goes, as
    /// Python's lazy range does, so a loop that breaks early costs only what it walked.
    items: []const Value,
    range: ?Range = null,
    /// Set while a loop over an iterator has items left to take: it takes them one at a time into `items`, as
    /// Jinja2's `LoopContext` does, so what the loop does not take stays in the iterator.
    rest: ?Rest = null,

    pub const Range = struct { start: i64, step: i64, len: usize };

    /// Takes the iterator's next item into `items` (`render.LoopSource`); false at its end.
    pub const Rest = struct { ctx: *anyopaque, next: *const fn (ctx: *anyopaque, loop: *Loop) Failure!bool };

    /// The items taken so far: all of them once `rest` is null.
    pub fn len(self: *const Loop) usize {
        @setRuntimeSafety(true);
        return if (self.range) |r| r.len else self.items.len;
    }

    /// Whether the loop has an item `i`, taking items up to it from the iterator.
    pub fn has(self: *Loop, i: usize) Failure!bool {
        @setRuntimeSafety(true);
        while (i >= self.len()) {
            const rest = self.rest orelse return false;
            if (!try rest.next(rest.ctx, self)) return false;
        }
        return true;
    }

    /// Takes every item left, as Jinja2 does for the loop's length.
    pub fn takeAll(self: *Loop) Failure!void {
        @setRuntimeSafety(true);
        while (self.rest) |rest| _ = try rest.next(rest.ctx, self);
    }

    pub fn at(self: *const Loop, i: usize) Value {
        @setRuntimeSafety(true);
        const r = self.range orelse return self.items[i];
        // Every item lies between start and stop, so it fits i64; the product on the way may not.
        return .{ .int = @intCast(@as(i128, r.start) + @as(i128, @intCast(i)) * r.step) };
    }
};

pub const max_depth = 512;

fn depthCheck(m: *Meter, depth: usize) Failure!void {
    @setRuntimeSafety(true);
    noteStack();
    if (depth > max_depth) return m.fail(.depth);
}

/// Test builds only: the lowest frame address a render reached on this thread, for the stack-depth test.
pub threadlocal var stack_low: usize = std.math.maxInt(usize);

pub inline fn noteStack() void {
    @setRuntimeSafety(true);
    if (builtin.is_test) stack_low = @min(stack_low, @frameAddress());
}

fn numberOf(v: Value) ?union(enum) { int: i64, float: f64, big: []const u8 } {
    @setRuntimeSafety(true);
    return switch (v) {
        .boolean => |b| .{ .int = @intFromBool(b) },
        .int => |i| .{ .int = i },
        .float => |f| .{ .float = f },
        .bigint => |b| .{ .big = b },
        else => null,
    };
}

/// Python `==`.
pub fn eql(m: *Meter, a: Value, b: Value, depth: usize) Failure!bool {
    @setRuntimeSafety(true);
    try depthCheck(m, depth);
    spend(1);
    try m.tick(1);
    if (numberOf(a)) |x| {
        const y = numberOf(b) orelse return false;
        return switch (x) {
            .int => |i| switch (y) {
                .int => |j| i == j,
                .float => |g| @as(f64, @floatFromInt(i)) == g and floatIsInt(g, i),
                .big => false,
            },
            .float => |f| switch (y) {
                .int => |j| f == @as(f64, @floatFromInt(j)) and floatIsInt(f, j),
                .float => |g| f == g,
                .big => |t| orderBig(t, x) == .eq,
            },
            .big => |t| switch (y) {
                .big => |u| std.mem.eql(u8, t, u),
                .float => orderBig(t, y) == .eq,
                .int => false,
            },
        };
    }
    switch (a) {
        .string, .markup => |s| return if (b.str()) |t| strEql(m, s.bytes, t) else false,
        .none => return b == .none,
        .undefined => return b == .undefined,
        .list => |l| {
            if (b != .list) return false;
            if (l == b.list) return true;
            const other = b.list;
            if (l.kind != other.kind or l.isIterator() or l.kind == .dict_values) return false;
            if (l.items.items.len != other.items.items.len) return false;
            if (l.kind == .dict_keys or l.kind == .dict_items) {
                for (l.items.items) |x| {
                    const found = for (other.items.items) |y| {
                        if (try eql(m, x, y, depth + 1)) break true;
                    } else false;
                    if (!found) return false;
                }
                return true;
            }
            for (l.items.items, other.items.items) |x, y| if (!try eql(m, x, y, depth + 1)) return false;
            return true;
        },
        .dict => |d| {
            if (b != .dict) return false;
            if (d == b.dict) return true;
            if (d.entries.items.len != b.dict.entries.items.len) return false;
            // Probe whichever side carries a hash index (or `b.dict` when both/neither do).
            const iter_d = if (d.index != null and b.dict.index == null) b.dict else d;
            const probe_d = if (d.index != null and b.dict.index == null) d else b.dict;
            for (iter_d.entries.items) |e| {
                const other = try probe_d.get(m, e.key) orelse return false;
                if (!try eql(m, e.value, other, depth + 1)) return false;
            }
            return true;
        },
        .namespace => |n| return b == .namespace and b.namespace == n,
        .macro => |mac| return b == .macro and b.macro == mac,
        .function => |f| return b == .function and b.function == f,
        .loop => |l| return b == .loop and b.loop == l,
        else => unreachable,
    }
}

fn floatIsInt(f: f64, i: i64) bool {
    @setRuntimeSafety(true);
    if (f != f or f == std.math.inf(f64) or f == -std.math.inf(f64)) return false;
    if (f < -9223372036854775808.0 or f >= 9223372036854775808.0) return false;
    return @trunc(f) == f and @as(i64, @intFromFloat(f)) == i;
}

pub fn bigToFloat(text: []const u8) f64 {
    @setRuntimeSafety(true);
    return std.fmt.parseFloat(f64, text) catch std.math.nan(f64);
}

/// Knuth-Morris-Pratt search for `needle`, from the start or (`last`) from the end: time linear in the text,
/// whatever it holds, and the same index `std.mem.indexOf` / `lastIndexOf` give.
pub const Finder = struct {
    needle: []const u8,
    /// `border[i]`: the longest proper border of the needle's first i + 1 bytes, read in search order.
    border: []usize,
    last: bool,

    pub fn init(gpa: Allocator, needle: []const u8, last: bool) error{OutOfMemory}!Finder {
        @setRuntimeSafety(true);
        spend(needle.len / 64 + 1);
        const f = Finder{ .needle = needle, .border = try gpa.alloc(usize, needle.len), .last = last };
        if (needle.len == 0) return f;
        f.border[0] = 0;
        var k: usize = 0;
        for (1..needle.len) |i| {
            while (k > 0 and f.at(i) != f.at(k)) k = f.border[k - 1];
            if (f.at(i) == f.at(k)) k += 1;
            f.border[i] = k;
        }
        return f;
    }

    pub fn deinit(self: Finder, gpa: Allocator) void {
        @setRuntimeSafety(true);
        gpa.free(self.border);
    }

    fn at(self: Finder, i: usize) u8 {
        @setRuntimeSafety(true);
        return if (self.last) self.needle[self.needle.len - 1 - i] else self.needle[i];
    }

    /// The first (with `last`, the last) index of the needle in `hay`; `scanned` gets the bytes read.
    pub fn find(self: Finder, hay: []const u8, scanned: *usize) ?usize {
        @setRuntimeSafety(true);
        const m = self.needle.len;
        defer spend(scanned.* / 64 + 1);
        if (m == 0) {
            scanned.* = 0;
            return if (self.last) hay.len else 0;
        }
        const V16 = @Vector(16, u8);
        if (!self.last) {
            const first = self.needle[0];
            const v_first: V16 = @splat(first);
            var k: usize = 0;
            var n: usize = 0;
            while (n < hay.len) {
                if (k == 0) {
                    while (n + 16 <= hay.len) : (n += 16) {
                        const v: V16 = hay[n..][0..16].*;
                        const mask = maskOf16(v == v_first);
                        if (mask != 0) {
                            n += @ctz(mask);
                            break;
                        }
                    } else {
                        while (n < hay.len and hay[n] != first) : (n += 1) {}
                    }
                    if (n >= hay.len) break;
                    k = 1;
                    if (k == m) {
                        scanned.* = n + 1;
                        return n + 1 - m;
                    }
                    n += 1;
                    continue;
                }
                const c = hay[n];
                while (k > 0 and c != self.needle[k]) k = self.border[k - 1];
                if (c == self.needle[k]) k += 1;
                if (k == m) {
                    scanned.* = n + 1;
                    return n + 1 - m;
                }
                n += 1;
            }
            scanned.* = hay.len;
            return null;
        }
        const first = self.needle[m - 1];
        const v_first: V16 = @splat(first);
        var k: usize = 0;
        var n: usize = 0;
        while (n < hay.len) {
            if (k == 0) {
                while (n + 16 <= hay.len) : (n += 16) {
                    const v: V16 = hay[hay.len - n - 16 ..][0..16].*;
                    const mask = maskOf16(v == v_first);
                    if (mask != 0) {
                        n += @clz(mask);
                        break;
                    }
                } else {
                    while (n < hay.len and hay[hay.len - 1 - n] != first) : (n += 1) {}
                }
                if (n >= hay.len) break;
                k = 1;
                if (k == m) {
                    scanned.* = n + 1;
                    return hay.len - 1 - n;
                }
                n += 1;
                continue;
            }
            const c = hay[hay.len - 1 - n];
            while (k > 0 and c != self.needle[m - 1 - k]) k = self.border[k - 1];
            if (c == self.needle[m - 1 - k]) k += 1;
            if (k == m) {
                scanned.* = n + 1;
                return hay.len - 1 - n;
            }
            n += 1;
        }
        scanned.* = hay.len;
        return null;
    }
};

inline fn maskOf16(v: @Vector(16, bool)) u16 {
    @setRuntimeSafety(true);
    const raw: u16 = @bitCast(v);
    return if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
}

/// Python's `s == t` on text, metered by the bytes it compares.
pub fn strEql(m: *Meter, s: []const u8, t: []const u8) Failure!bool {
    @setRuntimeSafety(true);
    if (s.len != t.len) return false;
    const diff = std.mem.indexOfDiff(u8, s, t);
    spend((diff orelse s.len) / 64);
    try m.tick((diff orelse s.len) / 64);
    return diff == null;
}

/// Python's ordering of `a` and `b`: null when they are unordered (a NaN, where Python's `<`, `>`, `<=` and `>=`
/// all answer false); a pair Python refuses to order is a runtime error.
pub fn order(m: *Meter, a: Value, b: Value, depth: usize) Failure!?std.math.Order {
    @setRuntimeSafety(true);
    try depthCheck(m, depth);
    spend(1);
    try m.tick(1);
    if (numberOf(a)) |x| {
        const y = numberOf(b) orelse return m.fail(.{ .order = .{ typeName(a), typeName(b) } });
        return orderNumbers(x, y);
    }
    if (a.str()) |s| {
        const t = b.str() orelse return m.fail(.{ .order = .{ typeName(a), typeName(b) } });
        try m.tick((std.mem.indexOfDiff(u8, s, t) orelse @min(s.len, t.len)) / 64);
        return std.mem.order(u8, s, t);
    }
    if (a == .list and b == .list and a.list.kind == b.list.kind and (a.list.kind == .list or a.list.kind == .tuple)) {
        const xs = a.list.items.items;
        const ys = b.list.items.items;
        for (0..@min(xs.len, ys.len)) |i| {
            if (!try eql(m, xs[i], ys[i], depth + 1)) return order(m, xs[i], ys[i], depth + 1);
        }
        return std.math.order(xs.len, ys.len);
    }
    return m.fail(.{ .order = .{ typeName(a), typeName(b) } });
}

const Number = @typeInfo(@typeInfo(@TypeOf(numberOf)).@"fn".return_type.?).optional.child;

/// Exact, as Python compares an int with a float: never through a rounded conversion.
fn orderNumbers(x: Number, y: Number) ?std.math.Order {
    @setRuntimeSafety(true);
    return switch (x) {
        .int => |i| switch (y) {
            .int => |j| std.math.order(i, j),
            .float => |g| orderIntFloat(i, g),
            .big => |t| if (orderBig(t, x)) |o| o.invert() else null,
        },
        .float => |f| switch (y) {
            .int => |j| if (orderIntFloat(j, f)) |o| o.invert() else null,
            .float => |g| orderFloats(f, g),
            .big => |t| if (orderBig(t, x)) |o| o.invert() else null,
        },
        .big => |t| orderBig(t, y),
    };
}

/// Python's exact ordering of an integer past 64 bits (decimal `t`, never 0) against any number.
fn orderBig(t: []const u8, y: Number) ?std.math.Order {
    @setRuntimeSafety(true);
    const neg = t[0] == '-';
    const digits = if (neg) t[1..] else t;
    const magnitude: std.math.Order = switch (y) {
        .int => |j| if (neg == (j < 0)) .gt else return if (neg) .lt else .gt,
        .big => |u| blk: {
            const u_neg = u[0] == '-';
            if (neg != u_neg) return if (neg) .lt else .gt;
            const v = if (u_neg) u[1..] else u;
            if (digits.len != v.len) break :blk std.math.order(digits.len, v.len);
            break :blk std.mem.order(u8, digits, v);
        },
        .float => |f| blk: {
            if (std.math.isNan(f)) return null;
            if (neg != (f < 0)) return if (neg) .lt else .gt;
            if (std.math.isInf(f)) break :blk .lt;
            // The integer is at least 2^63; a float below that is smaller, and one above is an integer.
            if (@abs(f) < 9223372036854775808.0) break :blk .gt;
            var buf: [320]u8 = undefined;
            const g = floatDigits(@abs(f), &buf);
            if (digits.len != g.len) break :blk std.math.order(digits.len, g.len);
            break :blk std.mem.order(u8, digits, g);
        },
    };
    return if (neg) magnitude.invert() else magnitude;
}

/// The exact decimal digits of `f`, an integral float of at least 2^63 (so below 2^1024: 309 digits at most).
fn floatDigits(f: f64, buf: *[320]u8) []const u8 {
    @setRuntimeSafety(true);
    const bits: u64 = @bitCast(f);
    var mant: u64 = (bits & ((@as(u64, 1) << 52) - 1)) | (@as(u64, 1) << 52);
    const exp: u64 = ((bits >> 52) & 0x7FF) - 1075;
    // Little-endian decimal digits of the mantissa, then doubled `exp` times.
    var n: usize = 0;
    while (mant > 0) : (mant /= 10) {
        buf[n] = @intCast(mant % 10);
        n += 1;
    }
    for (0..exp) |_| {
        var carry: u8 = 0;
        for (buf[0..n]) |*d| {
            const v = d.* * 2 + carry;
            if (v >= 10) {
                d.* = v - 10;
                carry = 1;
            } else {
                d.* = v;
                carry = 0;
            }
        }
        if (carry > 0) {
            buf[n] = carry;
            n += 1;
        }
    }
    std.mem.reverse(u8, buf[0..n]);
    for (buf[0..n]) |*d| d.* += '0';
    return buf[0..n];
}

fn orderFloats(f: f64, g: f64) ?std.math.Order {
    @setRuntimeSafety(true);
    if (std.math.isNan(f) or std.math.isNan(g)) return null;
    return std.math.order(f, g);
}

fn orderIntFloat(i: i64, f: f64) ?std.math.Order {
    @setRuntimeSafety(true);
    if (std.math.isNan(f)) return null;
    if (f >= 9223372036854775808.0) return .lt;
    if (f < -9223372036854775808.0) return .gt;
    const t = @trunc(f);
    const ti: i64 = @intFromFloat(t);
    if (i != ti) return std.math.order(i, ti);
    return if (f > t) .lt else if (f < t) .gt else .eq;
}

/// Python's `<` for `stableSort`: an unordered pair (a NaN) is a failure (`Meter.Why.nan`), since the order
/// Python gives such keys depends on its sort algorithm.
pub const SortContext = struct {
    meter: *Meter,

    pub fn less(self: *SortContext, a: Value, b: Value) Failure!bool {
        @setRuntimeSafety(true);
        const o = try order(self.meter, a, b, 0) orelse return self.meter.fail(.nan);
        return o == .lt;
    }
};

/// A stable bottom-up merge sort over `items` (`scratch` at least as long) whose comparison may fail. A failure
/// ends it and is returned, `items` still holding every item; a comparison that answers inconsistently orders
/// them some way and never reads or writes outside the two slices.
pub fn stableSort(comptime T: type, items: []T, scratch: []T, ctx: anytype, comptime lessFn: anytype) Failure!void {
    @setRuntimeSafety(true);
    const n = items.len;
    const buf = scratch[0..n];
    var width: usize = 1;
    while (width < n) : (width *= 2) {
        var lo: usize = 0;
        while (lo < n) : (lo += 2 * width) {
            const mid = @min(lo + width, n);
            const hi = @min(lo + 2 * width, n);
            var i = lo;
            var j = mid;
            var k = lo;
            while (i < mid and j < hi) : (k += 1) {
                if (try lessFn(ctx, items[j], items[i])) {
                    buf[k] = items[j];
                    j += 1;
                } else {
                    buf[k] = items[i];
                    i += 1;
                }
            }
            @memcpy(buf[k..][0 .. mid - i], items[i..mid]);
            k += mid - i;
            @memcpy(buf[k..][0 .. hi - j], items[j..hi]);
            @memcpy(items[lo..hi], buf[lo..hi]);
        }
    }
}

/// Python truth.
pub fn truthy(v: Value) bool {
    @setRuntimeSafety(true);
    return switch (v) {
        .undefined, .none => false,
        .boolean => |b| b,
        .int => |i| i != 0,
        .bigint => true,
        .float => |f| f != 0,
        .string, .markup => |s| s.bytes.len > 0,
        .list => |l| l.isIterator() or l.items.items.len > 0,
        .dict => |d| d.entries.items.len > 0,
        .namespace, .macro, .function, .loop => true,
    };
}

pub fn typeName(v: Value) []const u8 {
    @setRuntimeSafety(true);
    return switch (v) {
        .undefined => "Undefined",
        .none => "NoneType",
        .boolean => "bool",
        .int, .bigint => "int",
        .float => "float",
        .string => "str",
        .markup => "Markup",
        .list => |l| @tagName(l.kind),
        .dict => "dict",
        .namespace => "Namespace",
        .macro => "Macro",
        .function => "builtin_function_or_method",
        .loop => "LoopContext",
    };
}

/// The type Python refuses to hash in `v` (a list, a dict, a set-like view, or one inside a tuple); null when
/// Python hashes it. A dict key, an `in` against a dict and `unique` need it.
pub fn unhashable(m: *Meter, v: Value, depth: usize) Failure!?[]const u8 {
    @setRuntimeSafety(true);
    try depthCheck(m, depth);
    spend(1);
    try m.tick(1);
    return switch (v) {
        .dict => "dict",
        .list => |l| switch (l.kind) {
            .list, .dict_keys, .dict_items => @tagName(l.kind),
            .tuple => for (l.items.items) |x| {
                if (try unhashable(m, x, depth + 1)) |t| break t;
            } else null,
            else => null,
        },
        else => null,
    };
}

/// The strictest origin of a string in `v`, keys included: what text printed from it takes.
pub fn originIn(m: *Meter, v: Value, depth: usize) Failure!Origin {
    @setRuntimeSafety(true);
    if (depth > max_depth) return .input;
    spend(1);
    try m.tick(1);
    var o: Origin = .template;
    switch (v) {
        .string, .markup => |s| return s.origin,
        .list => |l| for (l.items.items) |x| {
            o = o.strictest(try originIn(m, x, depth + 1));
        },
        .dict, .namespace => |d| for (d.entries.items) |e| {
            o = o.strictest(try originIn(m, e.key, depth + 1)).strictest(try originIn(m, e.value, depth + 1));
        },
        else => {},
    }
    return o;
}

/// Python `str(v)`, as `{{ v }}` prints it (an undefined value prints nothing).
pub fn writeStr(m: *Meter, w: *std.ArrayList(u8), gpa: Allocator, v: Value, depth: usize) Failure!void {
    @setRuntimeSafety(true);
    switch (v) {
        .undefined => {},
        .string, .markup => |s| try w.appendSlice(gpa, s.bytes),
        else => try writeRepr(m, w, gpa, v, depth),
    }
}

/// Python `repr(v)`.
pub fn writeRepr(m: *Meter, w: *std.ArrayList(u8), gpa: Allocator, v: Value, depth: usize) Failure!void {
    @setRuntimeSafety(true);
    try depthCheck(m, depth);
    spend(1);
    try m.tick(1);
    switch (v) {
        .undefined => try w.appendSlice(gpa, "Undefined"),
        .none => try w.appendSlice(gpa, "None"),
        .boolean => |b| try w.appendSlice(gpa, if (b) "True" else "False"),
        .int => |i| try w.print(gpa, "{d}", .{i}),
        .bigint => |t| try w.appendSlice(gpa, t),
        .float => |f| try pyfloat.writeFloatRepr(w, gpa, f),
        .string => |s| {
            try m.tick(s.bytes.len / 64);
            try writeStrRepr(w, gpa, s.bytes);
        },
        .markup => |s| {
            try m.tick(s.bytes.len / 64);
            try w.appendSlice(gpa, "Markup(");
            try writeStrRepr(w, gpa, s.bytes);
            try w.append(gpa, ')');
        },
        .list => |l| {
            const tuple = l.kind == .tuple;
            switch (l.kind) {
                .list, .tuple => {},
                .dict_keys, .dict_values, .dict_items => try w.print(gpa, "{s}([", .{@tagName(l.kind)}),
                .range => {
                    const b = (l.bounds orelse return m.fail(.range)).*;
                    try w.print(gpa, "range({d}, {d}", .{ b[0], b[1] });
                    if (b[2] != 1) try w.print(gpa, ", {d}", .{b[2]});
                    return w.append(gpa, ')');
                },
                // Python prints these with their address.
                .generator, .list_reverseiterator => return m.fail(.{ .print = @tagName(l.kind) }),
            }
            if (l.kind != .list and !tuple) {
                try writeItems(m, w, gpa, l.items.items, depth);
                return w.appendSlice(gpa, "])");
            }
            try w.append(gpa, if (tuple) '(' else '[');
            try writeItems(m, w, gpa, l.items.items, depth);
            if (tuple and l.items.items.len == 1) try w.append(gpa, ',');
            try w.append(gpa, if (tuple) ')' else ']');
        },
        .dict => |d| try writeDictRepr(m, w, gpa, d, depth),
        .namespace => |d| {
            try w.appendSlice(gpa, "<Namespace ");
            try writeDictRepr(m, w, gpa, d, depth);
            try w.append(gpa, '>');
        },
        .macro => |mac| if (mac.is_caller) try w.appendSlice(gpa, "<Macro anonymous>") else try w.print(gpa, "<Macro '{s}'>", .{mac.node.name}),
        .function => return m.fail(.{ .print = "function" }),
        .loop => |l| {
            try l.takeAll();
            try w.print(gpa, "<LoopContext {d}/{d}>", .{ l.index0 + 1, l.len() });
        },
    }
}

fn writeItems(m: *Meter, w: *std.ArrayList(u8), gpa: Allocator, items: []const Value, depth: usize) Failure!void {
    @setRuntimeSafety(true);
    for (items, 0..) |item, i| {
        if (i > 0) try w.appendSlice(gpa, ", ");
        try writeRepr(m, w, gpa, item, depth + 1);
    }
}

fn writeDictRepr(m: *Meter, w: *std.ArrayList(u8), gpa: Allocator, d: *const Dict, depth: usize) Failure!void {
    @setRuntimeSafety(true);
    try w.append(gpa, '{');
    for (d.entries.items, 0..) |e, i| {
        if (i > 0) try w.appendSlice(gpa, ", ");
        try writeRepr(m, w, gpa, e.key, depth + 1);
        try w.appendSlice(gpa, ": ");
        try writeRepr(m, w, gpa, e.value, depth + 1);
    }
    try w.append(gpa, '}');
}

/// Python's `str.__repr__`: single quotes unless the text holds one and no double quote.
fn writeStrRepr(w: *std.ArrayList(u8), gpa: Allocator, s: []const u8) Failure!void {
    @setRuntimeSafety(true);
    const quote: u8 = if (std.mem.indexOfScalar(u8, s, '\'') != null and std.mem.indexOfScalar(u8, s, '"') == null) '"' else '\'';
    try w.ensureUnusedCapacity(gpa, std.math.add(usize, s.len, 2) catch return error.OutOfMemory);
    try w.append(gpa, quote);
    if (builtin.is_test) work_bytes +|= s.len;

    const V16 = @Vector(16, u8);
    const v_space: V16 = @splat(0x20);
    const v_span: V16 = @splat(0x5F); // 0x7F - 0x20: (v -% 0x20) >= 0x5F iff v < 0x20 or v >= 0x7F
    const v_bslash: V16 = @splat('\\');
    const v_quote: V16 = @splat(quote);

    var i: usize = 0;
    while (i < s.len) {
        const run_start = i;
        while (i + 16 <= s.len) {
            const v: V16 = s[i..][0..16].*;
            const bad = maskOf16((v -% v_space) >= v_span) | maskOf16(v == v_bslash) | maskOf16(v == v_quote);
            if (bad != 0) {
                i += @ctz(bad);
                break;
            }
            i += 16;
        } else {
            while (i < s.len) : (i += 1) {
                const c = s[i];
                if (c < 0x20 or c >= 0x7F or c == '\\' or c == quote) break;
            }
        }
        if (i > run_start) try w.appendSlice(gpa, s[run_start..i]);
        if (i == s.len) break;

        const want = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const n = @min(want, s.len - i);
        const cs = s[i..][0..n];
        i += n;
        const cp = utf8_seq.decode(cs) orelse 0xFFFD;
        switch (cp) {
            '\\' => try w.appendSlice(gpa, "\\\\"),
            '\n' => try w.appendSlice(gpa, "\\n"),
            '\r' => try w.appendSlice(gpa, "\\r"),
            '\t' => try w.appendSlice(gpa, "\\t"),
            else => {
                if (cp == quote) {
                    try w.append(gpa, '\\');
                    try w.append(gpa, quote);
                } else if (printable(cp)) {
                    try w.appendSlice(gpa, cs);
                } else if (cp < 0x100) {
                    try w.print(gpa, "\\x{x:0>2}", .{cp});
                } else if (cp < 0x10000) {
                    try w.print(gpa, "\\u{x:0>4}", .{cp});
                } else {
                    try w.print(gpa, "\\U{x:0>8}", .{cp});
                }
            },
        }
    }
    try w.append(gpa, quote);
}

/// Python's `str.isprintable` for the code points a prompt carries: controls, separators other than the space,
/// format characters and noncharacters are not.
fn printable(cp: u21) bool {
    @setRuntimeSafety(true);
    return switch (cp) {
        0...0x1F, 0x7F...0xA0, 0xAD => false,
        0x1680, 0x2000...0x200F, 0x2028...0x202F, 0x205F...0x2064, 0x3000, 0xFEFF => false,
        0xD800...0xDFFF, 0xFDD0...0xFDEF, 0xFFFE, 0xFFFF => false,
        else => true,
    };
}

/// Python's `str.isspace`.
pub fn isSpace(cp: u21) bool {
    @setRuntimeSafety(true);
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// The value `json.loads` reads from `text`: key order kept, a repeated key's last value at its first place, a
/// number with a fraction or exponent a float, any other an exact integer.
pub fn fromJson(arena: Allocator, text: []const u8, origin: Origin) JsonError!Value {
    @setRuntimeSafety(true);
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{
        .duplicate_field_behavior = .use_last,
        .parse_numbers = false,
    }) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidJson;
    return convert(arena, parsed, origin, 0);
}

/// Why JSON input was refused: not JSON, or nested past `max_depth`.
pub const JsonError = error{ OutOfMemory, InvalidJson, TooDeep };

fn convert(arena: Allocator, j: std.json.Value, origin: Origin, depth: usize) JsonError!Value {
    @setRuntimeSafety(true);
    noteStack();
    if (depth > max_depth) return error.TooDeep;
    return switch (j) {
        .null => .none,
        .bool => |b| .{ .boolean = b },
        .integer => |i| .{ .int = i },
        .float => |f| .{ .float = f },
        .number_string => |n| try number(n),
        .string => |s| .{ .string = .{ .bytes = s, .origin = origin } },
        .array => |a| blk: {
            const l = try arena.create(List);
            l.* = .{};
            try l.items.ensureTotalCapacity(arena, a.items.len);
            for (a.items) |item| l.items.appendAssumeCapacity(try convert(arena, item, origin, depth + 1));
            break :blk .{ .list = l };
        },
        .object => |o| blk: {
            const d = try arena.create(Dict);
            d.* = .{};
            try d.entries.ensureTotalCapacity(arena, o.count());
            var it = o.iterator();
            while (it.next()) |e| d.entries.appendAssumeCapacity(.{ .key = .{ .string = .{ .bytes = e.key_ptr.*, .origin = origin } }, .value = try convert(arena, e.value_ptr.*, origin, depth + 1) });
            if (d.entries.items.len > Dict.index_threshold) try d.ensureIndex(arena, d.entries.items.len);
            break :blk .{ .dict = d };
        },
    };
}

/// `v` as the template reads it, built in `arena` without copying its strings: a struct is a dict of its fields in
/// order with a null optional left out, as an absent JSON key; a slice is a list, a `[]const u8` a string, a tagged
/// union its payload's value (a void payload `none`), an enum its tag's name, a `Value` itself, and a type with a
/// `templateValue()` what that returns (a value parsed from text the caller keeps). Its strings are `origin`'s, a
/// `Str` keeping its own, its field names the template's. A string that is not UTF-8 is `InvalidUtf8`: every walk of
/// text past this door reads code points.
pub fn fromStruct(arena: Allocator, v: anytype, origin: Origin) StructError!Value {
    @setRuntimeSafety(true);
    return fromStructImpl(arena, v, origin, true);
}

/// Like `fromStruct`, for callers that already validated/mended every string in `v` as valid UTF-8 (e.g. `chat.utf8Text`).
pub fn fromStructAssumeUtf8(arena: Allocator, v: anytype, origin: Origin) error{OutOfMemory}!Value {
    @setRuntimeSafety(true);
    return fromStructImpl(arena, v, origin, false);
}

fn fromStructImpl(arena: Allocator, v: anytype, origin: Origin, comptime validate_utf8: bool) (if (validate_utf8) StructError else error{OutOfMemory})!Value {
    @setRuntimeSafety(true);
    const T = @TypeOf(v);
    if (T == Value) return v;
    if (T == Str) return .{ .string = if (validate_utf8) try utf8(v) else v };
    if (T == []const u8) {
        const s: Str = .{ .bytes = v, .origin = origin };
        return .{ .string = if (validate_utf8) try utf8(s) else s };
    }
    if (comptime (@typeInfo(T) == .@"struct" or @typeInfo(T) == .@"union") and @hasDecl(T, "templateValue")) return v.templateValue();
    switch (@typeInfo(T)) {
        .bool => return .{ .boolean = v },
        .int, .comptime_int => return .{ .int = @intCast(v) },
        .float, .comptime_float => return .{ .float = @floatCast(v) },
        .optional => return if (v) |x| fromStructImpl(arena, x, origin, validate_utf8) else .none,
        .@"enum" => return .{ .string = .{ .bytes = @tagName(v), .origin = origin } },
        .void => return .none,
        .pointer => |p| switch (p.size) {
            .one => return fromStructImpl(arena, v.*, origin, validate_utf8),
            .slice => {
                const l = try arena.create(List);
                l.* = .{};
                try l.items.ensureTotalCapacity(arena, v.len);
                for (v) |item| l.items.appendAssumeCapacity(try fromStructImpl(arena, item, origin, validate_utf8));
                return .{ .list = l };
            },
            else => @compileError("fromStruct: no template value for " ++ @typeName(T)),
        },
        .@"union" => switch (v) {
            inline else => |payload| return fromStructImpl(arena, payload, origin, validate_utf8),
        },
        .@"struct" => |st| {
            const d = try arena.create(Dict);
            d.* = .{};
            try d.entries.ensureTotalCapacity(arena, st.field_names.len);
            inline for (st.field_names, st.field_types) |name, F| {
                const field = @field(v, name);
                const absent = @typeInfo(F) == .optional and field == null;
                if (!absent) d.entries.appendAssumeCapacity(.{ .key = .plain(name), .value = try fromStructImpl(arena, field, origin, validate_utf8) });
            }
            if (d.entries.items.len > Dict.index_threshold) try d.ensureIndex(arena, d.entries.items.len);
            return .{ .dict = d };
        },
        else => @compileError("fromStruct: no template value for " ++ @typeName(T)),
    }
}

pub const StructError = error{ OutOfMemory, InvalidUtf8 };

fn utf8(s: Str) error{InvalidUtf8}!Str {
    @setRuntimeSafety(true);
    const bytes = s.bytes;
    var i: usize = 0;
    const I32 = @Vector(32, i8);
    const v_zero: I32 = @splat(0);
    while (i + 32 <= bytes.len) : (i += 32) {
        const v: I32 = @bitCast(bytes[i..][0..32].*);
        if (@reduce(.Or, v < v_zero)) {
            return if (std.unicode.utf8ValidateSlice(bytes[i..])) s else error.InvalidUtf8;
        }
    }
    return if (std.unicode.utf8ValidateSlice(bytes[i..])) s else error.InvalidUtf8;
}

/// The integer of decimal `text` (an optional '-', digits, no leading zero): an int when it fits 64 bits, else
/// a bigint. Every bigint is made here, so a bigint is always outside i64 and orders by its sign against an int.
pub fn integer(text: []const u8) Value {
    @setRuntimeSafety(true);
    if (std.fmt.parseInt(i64, text, 10)) |i| return .{ .int = i } else |_| return .{ .bigint = text };
}

/// A JSON number as Python reads it.
fn number(text: []const u8) JsonError!Value {
    @setRuntimeSafety(true);
    if (std.mem.indexOfAny(u8, text, ".eE") != null) return .{ .float = std.fmt.parseFloat(f64, text) catch return error.InvalidJson };
    const digits = if (text[0] == '-') text[1..] else text;
    if (digits.len == 0) return error.InvalidJson;
    for (digits) |c| if (!std.ascii.isDigit(c)) return error.InvalidJson;
    return integer(text);
}

const testing = std.testing;

test "template value: a JSON number reads as Python reads it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = try fromJson(arena.allocator(), "[1, 1.0, 1e5, 18446744073709551616, -0, {\"a\":1,\"b\":2,\"a\":3}]", .template);
    const items = v.list.items.items;
    try testing.expectEqual(@as(i64, 1), items[0].int);
    try testing.expectEqual(@as(f64, 1.0), items[1].float);
    try testing.expectEqual(@as(f64, 100000.0), items[2].float);
    try testing.expectEqualStrings("18446744073709551616", items[3].bigint);
    try testing.expectEqual(@as(i64, 0), items[4].int);
    const d = items[5].dict;
    try testing.expectEqual(@as(usize, 2), d.entries.items.len);
    try testing.expectEqualStrings("a", d.entries.items[0].key.string.bytes);
    try testing.expectEqual(@as(i64, 3), d.entries.items[0].value.int);
}

test "template value: a Zig value reads as the JSON of it reads, a null optional as an absent key" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Call = struct { name: []const u8, arguments: Value };
    const Content = union(enum) { text: []const u8, parts: []const Value, none };
    const Msg = struct { role: []const u8, content: Content, calls: ?[]const Call = null, id: ?[]const u8 = null, n: i64 = 0, f: f64 = 0.5, ok: bool = true };
    const args = try fromJson(a, "{\"x\": 1.0}", .template);
    const msgs = [_]Msg{
        .{ .role = "user", .content = .{ .text = "hi" } },
        .{ .role = "assistant", .content = .none, .calls = &.{.{ .name = "f", .arguments = args }}, .id = "c1", .n = -3 },
    };
    const v = try fromStruct(a, @as([]const Msg, &msgs), .template);
    const want = try fromJson(a,
        \\[{"role": "user", "content": "hi", "n": 0, "f": 0.5, "ok": true},
        \\ {"role": "assistant", "content": null, "calls": [{"name": "f", "arguments": {"x": 1.0}}], "id": "c1", "n": -3, "f": 0.5, "ok": true}]
    , .template);
    var m: Meter = .{};
    try testing.expect(try eql(&m, want, v, 0));
    const d0 = v.list.items.items[0].dict;
    try testing.expectEqual(@as(usize, 5), d0.entries.items.len);
    for ([_][]const u8{ "role", "content", "n", "f", "ok" }, d0.entries.items) |k, e| try testing.expectEqualStrings(k, e.key.string.bytes);
    try testing.expect(d0.entries.items[0].value.string.bytes.ptr == msgs[0].role.ptr);
    // A type that keeps its text beside the value it parsed gives the template the value.
    const Raw = struct {
        text: []const u8,
        parsed: Value,
        pub fn templateValue(self: @This()) Value {
            @setRuntimeSafety(true);
            return self.parsed;
        }
    };
    const raw = try fromStruct(a, .{ .arguments = Raw{ .text = "{\"x\": 1.0}", .parsed = args } }, .template);
    try testing.expect(try eql(&m, try fromJson(a, "{\"arguments\": {\"x\": 1.0}}", .template), raw, 0));
}

test "template value: the stable sort survives a comparator that lies or fails, and loses no item" {
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    var items: [5000]u32 = undefined;
    var scratch: [5000]u32 = undefined;
    for (&items, 0..) |*x, i| x.* = @intCast(i);
    const Liar = struct {
        rand: std.Random,
        left: usize,
        fn less(self: *@This(), _: u32, _: u32) Failure!bool {
            @setRuntimeSafety(true);
            if (self.left == 0) return error.TemplateRuntime;
            self.left -= 1;
            return self.rand.boolean();
        }
    };
    for ([_]usize{ 0, 1, 51218, std.math.maxInt(usize) }) |budget| {
        var liar = Liar{ .rand = rand, .left = budget };
        stableSort(u32, &items, &scratch, &liar, Liar.less) catch {};
        var seen: [5000]bool = @splat(false);
        for (items) |x| seen[x] = true;
        for (seen) |s| try testing.expect(s);
    }
}

test "M-45: Str.originOf binary searches runs and originOfFrom scans monotonically in linear work" {
    @setRuntimeSafety(true);
    const a = testing.allocator;
    const n_runs: usize = 2000;
    const runs = try a.alloc(Run, n_runs);
    defer a.free(runs);
    const bytes = try a.alloc(u8, n_runs * 4);
    defer a.free(bytes);
    @memset(bytes, 'x');
    for (runs, 0..) |*r, idx| {
        r.* = .{ .end = (idx + 1) * 4, .origin = if (idx % 2 == 0) .template else .assistant };
    }
    const s: Str = .{ .bytes = bytes, .origin = .assistant, .runs = runs };

    work = 0;
    work_bytes = 0;
    var cursor: usize = 0;
    for (0..n_runs) |idx| {
        const start = idx * 4;
        const expected: Origin = if (idx % 2 == 0) .template else .assistant;
        try testing.expectEqual(@as(?Origin, expected), s.originOfFrom(&cursor, start, start + 4));
    }
    const mono_work = workDone();
    // Strictly O(M): each run visited at most a tiny constant number of times, far below M^2.
    try testing.expect(mono_work <= n_runs * 6);

    // Boundary spanning two different origins returns null via both binary search and monotonic cursor.
    try testing.expectEqual(@as(?Origin, null), s.originOf(2, 6));
    try testing.expectEqual(@as(?Origin, .template), s.originOf(0, 4));
    try testing.expectEqual(@as(?Origin, .assistant), s.originOf((n_runs - 1) * 4, n_runs * 4));
}

fn finderScalarRef(f: Finder, hay: []const u8, scanned: *usize) ?usize {
    @setRuntimeSafety(true);
    const m = f.needle.len;
    if (m == 0) {
        scanned.* = 0;
        return if (f.last) hay.len else 0;
    }
    var k: usize = 0;
    for (0..hay.len) |n| {
        const c = hay[if (f.last) hay.len - 1 - n else n];
        while (k > 0 and c != f.at(k)) k = f.border[k - 1];
        if (c == f.at(k)) k += 1;
        if (k == m) {
            scanned.* = n + 1;
            return if (f.last) hay.len - 1 - n else n + 1 - m;
        }
    }
    scanned.* = hay.len;
    return null;
}

fn writeStrReprScalarRef(w: *std.ArrayList(u8), gpa: Allocator, s: []const u8) Failure!void {
    @setRuntimeSafety(true);
    const quote: u8 = if (std.mem.indexOfScalar(u8, s, '\'') != null and std.mem.indexOfScalar(u8, s, '"') == null) '"' else '\'';
    try w.append(gpa, quote);
    var it = codepoints(s);
    while (it.nextCodepointSlice()) |cs| {
        const cp = utf8_seq.decode(cs) orelse 0xFFFD;
        switch (cp) {
            '\\' => try w.appendSlice(gpa, "\\\\"),
            '\n' => try w.appendSlice(gpa, "\\n"),
            '\r' => try w.appendSlice(gpa, "\\r"),
            '\t' => try w.appendSlice(gpa, "\\t"),
            else => {
                if (cp == quote) {
                    try w.append(gpa, '\\');
                    try w.append(gpa, quote);
                } else if (printable(cp)) {
                    try w.appendSlice(gpa, cs);
                } else if (cp < 0x100) {
                    try w.print(gpa, "\\x{x:0>2}", .{cp});
                } else if (cp < 0x10000) {
                    try w.print(gpa, "\\u{x:0>4}", .{cp});
                } else {
                    try w.print(gpa, "\\U{x:0>8}", .{cp});
                }
            },
        }
    }
    try w.append(gpa, quote);
}

test "template value: SIMD Finder.find matches scalar KMP (index and scanned count) forward and backward" {
    @setRuntimeSafety(true);
    const a = testing.allocator;
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    const needles = [_][]const u8{ "", "X", "ab", "aab", "ababac", "</think>", "0123456789abcdef", "0123456789abcdef!" };

    var hay: [280]u8 = undefined;
    for ([_]bool{ false, true }) |last| {
        for (needles) |needle| {
            const f = try Finder.init(a, needle, last);
            defer f.deinit(a);

            // No-match sweeps across all boundary lengths.
            @memset(&hay, 'z');
            for (lengths) |len| {
                var want_scan: usize = 0;
                var got_scan: usize = 0;
                const want = finderScalarRef(f, hay[0..len], &want_scan);
                const got = f.find(hay[0..len], &got_scan);
                try testing.expectEqual(want, got);
                try testing.expectEqual(want_scan, got_scan);
            }

            // Place needle at every offset 0..48 inside a 65-byte haystack (hits every lane forward & backward).
            if (needle.len > 0) {
                for (0..65 - needle.len + 1) |pos| {
                    @memset(hay[0..65], 'a');
                    @memcpy(hay[pos..][0..needle.len], needle);
                    var want_scan: usize = 0;
                    var got_scan: usize = 0;
                    const want = finderScalarRef(f, hay[0..65], &want_scan);
                    const got = f.find(hay[0..65], &got_scan);
                    try testing.expectEqual(want, got);
                    try testing.expectEqual(want_scan, got_scan);
                }
                // Partial-prefix false positives before the real match (exercises KMP fallback from SIMD skip).
                if (needle.len >= 2) {
                    @memset(hay[0..70], 'z');
                    hay[15] = needle[0];
                    @memcpy(hay[16..][0 .. needle.len - 1], needle[0 .. needle.len - 1]);
                    @memcpy(hay[48..][0..needle.len], needle);
                    var want_scan: usize = 0;
                    var got_scan: usize = 0;
                    const want = finderScalarRef(f, hay[0..70], &want_scan);
                    const got = f.find(hay[0..70], &got_scan);
                    try testing.expectEqual(want, got);
                    try testing.expectEqual(want_scan, got_scan);
                }
            }
        }
    }
}

test "template value: SIMD writeStrRepr matches scalar reference across lengths, all 256 bytes, lanes, and UTF-8" {
    @setRuntimeSafety(true);
    const a = testing.allocator;
    const expectRepr = struct {
        fn run(alloc: Allocator, s: []const u8) !void {
            @setRuntimeSafety(true);
            var want: std.ArrayList(u8) = .empty;
            defer want.deinit(alloc);
            try writeStrReprScalarRef(&want, alloc, s);
            var got: std.ArrayList(u8) = .empty;
            defer got.deinit(alloc);
            try writeStrRepr(&got, alloc, s);
            try testing.expectEqualStrings(want.items, got.items);
        }
    }.run;

    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;
    for (&buf, 0..) |*b, idx| {
        const ch: u8 = @intCast(0x20 + (idx % 0x5E));
        b.* = if (ch == '\\' or ch == '\'' or ch == '"') 'a' else ch;
    }
    for (lengths) |len| try expectRepr(a, buf[0..len]);

    // All 256 byte values individually and combined.
    var all_bytes: [256]u8 = undefined;
    for (&all_bytes, 0..) |*b, idx| {
        b.* = @intCast(idx);
        try expectRepr(a, all_bytes[idx .. idx + 1]);
    }
    try expectRepr(a, &all_bytes);

    // Every special / non-ASCII / non-printable / quote sequence at every lane 0..15, chunk 1, and tail.
    const probes = [_][]const u8{
        "'", "\"", "\\", "\n", "\r", "\t", "\x00", "\x1f", "\x7f",
        "\xc2\x80", "\xc2\xad", "\xc3\xa9", "\xe2\x80\xa8", "\xe4\xb8\xad", "\xf0\x9f\x98\x80",
        "\x80", "\xff", "\xe4\xb8",
    };
    for (probes) |p| {
        for (0..16) |lane| {
            @memset(buf[0..36], 'q');
            @memcpy(buf[lane..][0..p.len], p);
            try expectRepr(a, buf[0 .. lane + p.len]);
            try expectRepr(a, buf[0..36]);

            @memset(buf[0..36], 'q');
            @memcpy(buf[16 + lane ..][0..p.len], p);
            try expectRepr(a, buf[0..36]);
        }
    }
    // Single-quote present (switches outer quote to '"') and both quotes present.
    try expectRepr(a, "0123456789abcdef'0123456789abcdef");
    try expectRepr(a, "0123456789abcdef'\"0123456789abcdef");
}

test "C2 parity: Dict lazy hash index and valueHash preserve insertion order and Python equality semantics" {
    @setRuntimeSafety(true);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m = Meter{};

    // Verify Python hash invariant: eql(x, y) => valueHash(x) == valueHash(y) across tricky cross-type values.
    const t1 = try a.create(List);
    t1.* = .{ .kind = .tuple };
    try t1.items.appendSlice(a, &.{ .{ .int = 1 }, Value.plain("k") });
    const t2 = try a.create(List);
    t2.* = .{ .kind = .tuple };
    try t2.items.appendSlice(a, &.{ .{ .boolean = true }, .{ .markup = .{ .bytes = "k" } } });

    const equiv_pairs = [_][2]Value{
        .{ .{ .boolean = false }, .{ .int = 0 } },
        .{ .{ .int = 0 }, .{ .float = 0.0 } },
        .{ .{ .float = -0.0 }, .{ .float = 0.0 } },
        .{ .{ .boolean = true }, .{ .int = 1 } },
        .{ .{ .int = 1 }, .{ .float = 1.0 } },
        .{ .{ .int = -42 }, .{ .float = -42.0 } },
        .{ .{ .int = std.math.minInt(i64) }, .{ .float = -9223372036854775808.0 } },
        .{ .{ .bigint = "100000000000000000000" }, .{ .float = 1e20 } },
        .{ Value.plain("你好"), .{ .markup = .{ .bytes = "你好" } } },
        .{ .{ .list = t1 }, .{ .list = t2 } },
    };
    for (equiv_pairs) |pair| {
        try testing.expect(try eql(&m, pair[0], pair[1], 0));
        try testing.expectEqual(valueHash(pair[0]), valueHash(pair[1]));
    }

    // Populate a Dict across the index_threshold (8 -> 128 keys), overwrite existing keys via equivalent
    // Python keys (bool/int/float/markup), and verify exact parity against linear reference + insertion order.
    var d: Dict = .{};
    var ref_entries: std.ArrayListUnmanaged(Entry) = .empty;
    const putRef = struct {
        fn call(meter: *Meter, alloc: Allocator, list: *std.ArrayListUnmanaged(Entry), k: Value, v: Value) Failure!void {
            @setRuntimeSafety(true);
            for (list.items) |*e| {
                if (try eql(meter, e.key, k, 0)) {
                    e.value = v;
                    return;
                }
            }
            try list.append(alloc, .{ .key = k, .value = v });
        }
    }.call;

    // Cross-type updates + >index_threshold keys + direct entry append after indexing.
    for (0..64) |idx| {
        const k = Value.plain(try std.fmt.allocPrint(a, "key_{d}_中文", .{idx}));
        const v: Value = .{ .int = @intCast(idx) };
        try d.put(&m, a, k, v);
        try putRef(&m, a, &ref_entries, k, v);
    }
    try testing.expect(d.index != null);

    // Overwrite via equivalent markup/numeric keys: insertion order must remain unchanged.
    const extra_ops = [_]Entry{
        .{ .key = .{ .markup = .{ .bytes = "key_0_中文" } }, .value = .{ .int = 999 } },
        .{ .key = .{ .int = 0 }, .value = Value.plain("zero") },
        .{ .key = .{ .boolean = false }, .value = Value.plain("false_updates_zero") },
        .{ .key = .{ .float = -0.0 }, .value = Value.plain("neg_zero_updates_zero") },
        .{ .key = .{ .int = 1 }, .value = Value.plain("one") },
        .{ .key = .{ .float = 1.0 }, .value = Value.plain("one_f") },
        .{ .key = .{ .boolean = true }, .value = Value.plain("true_updates_one") },
        .{ .key = .{ .bigint = "100000000000000000000" }, .value = .{ .int = 7 } },
        .{ .key = .{ .float = 1e20 }, .value = .{ .int = 8 } },
        .{ .key = .{ .list = t1 }, .value = .{ .int = 11 } },
        .{ .key = .{ .list = t2 }, .value = .{ .int = 12 } },
    };
    for (extra_ops) |op| {
        try d.put(&m, a, op.key, op.value);
        try putRef(&m, a, &ref_entries, op.key, op.value);
    }

    // Direct append bypassing put (like chat.fillToolDefKeys): index must still find it!
    try d.entries.append(a, .{ .key = Value.plain("direct_tail"), .value = .{ .int = 777 } });
    try putRef(&m, a, &ref_entries, Value.plain("direct_tail"), .{ .int = 777 });

    try testing.expectEqual(ref_entries.items.len, d.entries.items.len);
    for (ref_entries.items, d.entries.items) |re, de| {
        try testing.expect(try eql(&m, re.key, de.key, 0));
        try testing.expect(try eql(&m, re.value, de.value, 0));
        const got = try d.get(&m, re.key) orelse return error.MissingKey;
        try testing.expect(try eql(&m, re.value, got, 0));
        if (re.key.str()) |ks| {
            const got_s = try d.getStr(&m, ks) orelse return error.MissingStrKey;
            try testing.expect(try eql(&m, re.value, got_s, 0));
        }
    }
    try testing.expect((try d.getStr(&m, "missing_key")) == null);
    try testing.expect((try d.get(&m, .{ .int = 123456 })) == null);

    // Dict equality: indexed vs unindexed (built directly in entries) in both orders.
    const d_unindexed = try a.create(Dict);
    d_unindexed.* = .{};
    try d_unindexed.entries.appendSlice(a, ref_entries.items);
    try testing.expect(d_unindexed.index == null);
    try testing.expect(try eql(&m, .{ .dict = &d }, .{ .dict = d_unindexed }, 0));
    try testing.expect(try eql(&m, .{ .dict = d_unindexed }, .{ .dict = &d }, 0));
}

test "C6 parity: fromStruct SIMD utf8 and fromStructAssumeUtf8 match reference" {
    @setRuntimeSafety(true);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m = Meter{};

    const Payload = struct {
        role: []const u8,
        content: []const u8,
        opt: ?[]const u8 = null,
    };

    // Valid UTF-8 across 0..65 byte lengths & CJK/emoji: fromStruct == fromStructAssumeUtf8.
    const texts = [_][]const u8{
        "",
        "short",
        "0123456789abcdef0123456789abcdef",
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef!",
        "0123456789abcdef0123456789abcdef你好世界🚀",
        "你好世界🚀0123456789abcdef0123456789abcdef",
    };
    for (texts) |txt| {
        const p: Payload = .{ .role = "user", .content = txt, .opt = txt };
        const v1 = try fromStruct(a, p, .input);
        const v2 = try fromStructAssumeUtf8(a, p, .input);
        try testing.expect(try eql(&m, v1, v2, 0));
    }

    // Invalid UTF-8 at every lane 0..64 must still be rejected by fromStruct.
    var bad_buf: [70]u8 = undefined;
    for (0..65) |pos| {
        @memset(&bad_buf, 'a');
        bad_buf[pos] = 0xff;
        try expectError(error.InvalidUtf8, fromStruct(a, @as([]const u8, bad_buf[0 .. pos + 1]), .input));
        try expectError(error.InvalidUtf8, fromStruct(a, @as([]const u8, &bad_buf), .input));
    }
}
