//! D97 address-ordered first-fit region sizing and placement for narrow and wide executions (a wide one may split
//! its small asks into a top band, `Split`).
//! Each scratch ask takes the lowest gap that holds it (adjacent dead asks coalesce); each host-filled ask bumps a
//! linear host-ring replica cursor, which drops back at each eval wait to the highest live host ask. Pure: host tier.
const std = @import("std");
const builtin = @import("builtin");
const trace_mod = @import("plan_trace.zig");
const Trace = trace_mod.Trace;

pub const Error = error{OutOfMemory};

pub const default_alignment: u64 = 256;
pub const test_guard: u64 = if (builtin.is_test) default_alignment else 0;

/// Shape of the shared Metal arena `[host ring x replicas | scratch]`.
pub const Layout = struct {
    /// Scratch pool bytes.
    g: u64 = 0,
    /// Host-ring bytes per replica.
    h: u64 = 0,
    replicas: u32 = 2,
    alignment: u64 = default_alignment,
    /// Non-null when `core.arenaFor` mmaps `[host | scratch]` with tail `[keep..]` leased from a borrower.
    keep: ?u64 = null,
    /// Extra canary tail bytes appended to each scratch arena allocation when enabled (`test_guard`).
    guard: u64 = 0,

    pub fn arenaBytes(l: Layout) u64 {
        return l.h * l.replicas + l.g;
    }
};

/// Peak scratch and host-ring bytes an execution trace requires.
/// For split-band wide traces (`needSplit` with `band_limit > 0`), `low` and `band` record each half's
/// peak separately so folding across `plan.choose` branches can cover a live chunk that mixes branches
/// across layers (`withBranchHalves`).
pub const Need = struct {
    scratch: u64 = 0,
    host: u64 = 0,
    low: u64 = 0,
    band: u64 = 0,

    pub fn max(a: Need, b: Need) Need {
        return .{
            .scratch = @max(a.scratch, b.scratch),
            .host = @max(a.host, b.host),
            .low = @max(a.low, b.low),
            .band = @max(a.band, b.band),
        };
    }

    /// Raises `scratch` to cover `low + band` across merged split-band branches and clears `low`/`band`: a live
    /// wide execution keeps one `Split.low.high` and one `Split.band.high` for the whole chunk, so mixing two
    /// branches across layers reaches `max(low) + max(band)` even when no single uniform branch hits both peaks.
    /// Call once after folding branches of a split-band wide sweep — never inside `max`, because `max` also
    /// combines unrelated executions (e.g. wide + media encode) that never run inside the same `Split`.
    pub fn withBranchHalves(n: Need) Need {
        return .{
            .scratch = @max(n.scratch, n.low +| n.band),
            .host = n.host,
        };
    }
};

fn addHeadroom(bytes: u64, pct: u64, min_div: u64, floor_cap: u64, alignment: u64) u64 {
    if (bytes == 0) return 0;
    const by_pct = bytes + (bytes * pct + 99) / 100;
    const min_floor = bytes + @min(bytes / min_div, floor_cap);
    return std.mem.alignForward(u64, @max(by_pct, min_floor), alignment);
}

/// Explicit fragmentation headroom for narrow execution (`Layout.keep`).
pub fn withNarrowHeadroom(n: Need, alignment: u64) Need {
    return .{
        .scratch = addHeadroom(n.scratch, 15, 2, 32 << 20, alignment),
        .host = addHeadroom(n.host, 15, 2, 4 << 20, alignment),
    };
}

/// Explicit fragmentation headroom for wide execution (`Layout.g` / `Layout.h`).
pub fn withWideHeadroom(n: Need, alignment: u64) Need {
    return .{
        .scratch = addHeadroom(n.scratch, 5, 4, 16 << 20, alignment),
        .host = addHeadroom(n.host, 10, 4, 4 << 20, alignment),
    };
}

/// Free bytes below the top, each with the dispatch mark of the tenant that last held them.
pub const Gap = struct { lo: u64, hi: u64, mark: u64 = 0 };

/// Scratch placement: gaps sorted by offset, none touching another or the top.
pub const Fit = struct {
    gaps: std.ArrayList(Gap) = .empty,
    top: u64 = 0,
    /// Highest mark of bytes the top came down over: any allocation overlapping `[top_mark_lo, top_mark_hi)`
    /// carries `top_mark`, while untouched cold tail headroom in `[top, top_mark_lo)` remains cold (`0`).
    top_mark: u64 = 0,
    top_mark_lo: u64 = 0,
    top_mark_hi: u64 = 0,
    cold_lo: u64 = std.math.maxInt(u64),
    recycle_lo: u64 = 0,
    untouch_lo: u64 = std.math.maxInt(u64),
    high: u64 = 0,

    pub const Taken = struct { at: u64, mark: u64 };

    pub fn deinit(f: *Fit, gpa: std.mem.Allocator) void {
        f.gaps.deinit(gpa);
    }

    /// Empties the placement, keeping the gap list's capacity.
    pub fn reset(f: *Fit) void {
        var gaps = f.gaps;
        gaps.clearRetainingCapacity();
        f.* = .{ .gaps = gaps };
    }

    /// Undoes a `take` of `[at, at + len)` made from state `prev`: gives the bytes back and restores the rest.
    pub fn untake(f: *Fit, gpa: std.mem.Allocator, at: u64, len: u64, mark: u64, prev: Fit) void {
        f.give(gpa, at, at + len, mark) catch {};
        const gaps = f.gaps;
        f.* = prev;
        f.gaps = gaps;
    }

    /// Lowest gap that holds `len` (already aligned), or the top; returns placement offset and carried mark.
    pub fn take(f: *Fit, len: u64) Taken {
        for (f.gaps.items, 0..) |*g, i| if (g.hi - g.lo >= len) {
            const at = g.lo;
            const mark = g.mark;
            if (g.hi - g.lo == len) _ = f.gaps.orderedRemove(i) else g.lo += len;
            return .{ .at = at, .mark = mark };
        };
        const at = f.top;
        const hi = at + len;
        const mark = if (f.top_mark > 0 and hi > f.top_mark_lo and at < f.top_mark_hi) f.top_mark else 0;
        f.top = hi;
        if (f.top >= f.top_mark_hi) {
            f.top_mark = 0;
            f.top_mark_lo = 0;
            f.top_mark_hi = 0;
        }
        f.high = @max(f.high, f.top);
        return .{ .at = at, .mark = mark };
    }

    /// Narrow placement preferring cold bytes (`mark < hot_mark`) for small tensors (`len <= small_limit`) inside
    /// a dedicated top cold band `[cap - band_limit, cap)` to avoid spurious intra-pass GPU barriers when headroom
    /// allows. Large tensors (`len > small_limit`) and tight fallbacks when cold headroom is exhausted use pure
    /// address-ordered first-fit (`take`), while small tensors that skip hot gaps park in the cold band above
    /// `f.top` (preserving untouched `[f.top, f.top_mark_lo)` when frees at `f.top` only touched the top band)
    /// so they never split `[0, raw)` gaps needed by later large allocations.
    pub fn takePreferColdBand(
        f: *Fit,
        gpa: std.mem.Allocator,
        len: u64,
        hot_mark: u64,
        cap: u64,
        small_limit: u64,
        band_limit: u64,
    ) Error!Taken {
        if (len > small_limit) {
            const got = f.take(len);
            if (f.cold_lo != std.math.maxInt(u64) and got.at + len > f.cold_lo) {
                f.recycle_lo = @max(f.recycle_lo, got.at + len);
            }
            if (f.untouch_lo != std.math.maxInt(u64) and got.at + len > f.untouch_lo) {
                f.untouch_lo = std.math.maxInt(u64);
            }
            return got;
        }
        const cold_base = cap -| band_limit;
        const recycle_base = @max(cold_base, @max(f.cold_lo, f.recycle_lo));
        var seen_hot_gap = false;
        var best_band_i: ?usize = null;
        var untouch_tail_i: ?usize = null;
        for (f.gaps.items, 0..) |*g, i| {
            if (g.hi - g.lo < len) continue;
            if (g.mark < hot_mark and (!seen_hot_gap or g.lo >= cold_base)) {
                const at = g.lo;
                const mark = g.mark;
                if (g.hi - g.lo == len) _ = f.gaps.orderedRemove(i) else g.lo += len;
                return .{ .at = at, .mark = mark };
            }
            if (g.mark == 0 and g.hi == f.untouch_lo) {
                untouch_tail_i = i;
            }
            if (g.hi > recycle_base and g.hi - @max(g.lo, recycle_base) >= len and
                (best_band_i == null or g.mark < f.gaps.items[best_band_i.?].mark))
            {
                best_band_i = i;
            }
            if (g.mark >= hot_mark) seen_hot_gap = true;
        }
        if (band_limit > 0 and band_limit <= cap) {
            const top_hot = f.top < f.top_mark_hi and f.top_mark >= hot_mark;
            if (!top_hot and !seen_hot_gap and best_band_i == null and untouch_tail_i == null) return f.take(len);
            const min_cold = if (top_hot) f.top_mark_hi else f.top;
            const cold_at = @max(min_cold, cold_base);
            if (cold_at + len <= cap) {
                if (cold_at > f.top) {
                    const hi_gap = cold_at;
                    const gap_mark = if (f.top_mark > 0 and hi_gap > f.top_mark_lo and f.top < f.top_mark_hi) f.top_mark else 0;
                    try f.gaps.append(gpa, .{ .lo = f.top, .hi = hi_gap, .mark = gap_mark });
                    f.top = cold_at;
                    if (cold_at >= f.top_mark_hi) {
                        f.top_mark = 0;
                        f.top_mark_lo = 0;
                        f.top_mark_hi = 0;
                    }
                }
                const at = f.top;
                const hi = at + len;
                const mark = if (f.top_mark > 0 and hi > f.top_mark_lo and at < f.top_mark_hi) f.top_mark else 0;
                f.top = hi;
                if (f.top >= f.top_mark_hi) {
                    f.top_mark = 0;
                    f.top_mark_lo = 0;
                    f.top_mark_hi = 0;
                }
                if (at >= cold_base) f.cold_lo = @min(f.cold_lo, at);
                f.high = @max(f.high, f.top);
                return .{ .at = at, .mark = mark };
            }
            // If `top_mark_hi` reached `cap` only because a small tensor in `cold_band` freed hot, the untouched
            // band `[max(f.top, safe_floor), f.top_mark_lo)` right below it is still cold (`mark == 0`): pack down
            // from `f.top_mark_lo` (or `untouch_lo`) without encroaching below `safe_floor` (`[0, raw)`).
            const min_narrow_headroom = @max((cap * 14) / 115, @min(cap / 3, @as(u64, 32 << 20)));
            const safe_floor = cap -| @max(band_limit, min_narrow_headroom);
            const untouch_base = @max(f.top, safe_floor);
            if (top_hot and untouch_base < f.top_mark_lo and f.top_mark_lo - untouch_base >= len) {
                const untouch_at = f.top_mark_lo - len;
                if (untouch_at > f.top) {
                    try f.gaps.append(gpa, .{ .lo = f.top, .hi = untouch_at, .mark = 0 });
                }
                f.top = f.top_mark_lo;
                f.untouch_lo = untouch_at;
                f.high = @max(f.high, f.top);
                return .{ .at = untouch_at, .mark = 0 };
            }
            if (top_hot) {
                if (untouch_tail_i) |ui| {
                    const g = &f.gaps.items[ui];
                    if (g.hi - len >= safe_floor) {
                        const at = g.hi - len;
                        if (at == g.lo) _ = f.gaps.orderedRemove(ui) else g.hi = at;
                        f.untouch_lo = at;
                        return .{ .at = at, .mark = 0 };
                    }
                }
            }
        }
        // Once `[cold_base, cap)` has hosted cold-band allocations, recycle the oldest-mark gap inside that
        // dedicated tail band (taking the tail if `g.lo` coalesced below `recycle_base`) before touching `[0, raw)`.
        if (best_band_i) |bi| {
            const g = &f.gaps.items[bi];
            const mark = g.mark;
            if (g.lo < recycle_base) {
                const at = g.hi - len;
                if (at == g.lo) _ = f.gaps.orderedRemove(bi) else g.hi = at;
                return .{ .at = at, .mark = mark };
            }
            const at = g.lo;
            if (g.hi - g.lo == len) _ = f.gaps.orderedRemove(bi) else g.lo += len;
            return .{ .at = at, .mark = mark };
        }
        // When cold headroom is full, fall back to address-ordered first-fit rather than picking arbitrary
        // gaps below `cold_base`, which could split a large gap needed by subsequent allocations (`WideFull`).
        return f.take(len);
    }

    /// Convenience wrapper using a unified `cold_limit` for both eligibility (`len <= cold_limit`) and band width.
    pub fn takePreferCold(f: *Fit, gpa: std.mem.Allocator, len: u64, hot_mark: u64, cap: u64, cold_limit: u64) Error!Taken {
        return f.takePreferColdBand(gpa, len, hot_mark, cap, cold_limit, cold_limit);
    }

    /// Releases `[lo, hi)` back to `Fit`, recording `mark` as the highest dispatch mark over these bytes.
    pub fn give(f: *Fit, gpa: std.mem.Allocator, lo_in: u64, hi_in: u64, mark_in: u64) Error!void {
        var lo = lo_in;
        var hi = hi_in;
        var mark = mark_in;
        var hot_start = lo_in;
        var left_pure_cold = false;
        var i: usize = 0;
        while (i < f.gaps.items.len and f.gaps.items[i].hi <= lo) i += 1;
        if (i > 0 and f.gaps.items[i - 1].hi == lo) {
            i -= 1;
            const left = f.gaps.items[i];
            lo = left.lo;
            if (left.mark == 0 and mark > 0) {
                left_pure_cold = true;
            } else {
                mark = @max(mark, left.mark);
                hot_start = lo;
            }
            _ = f.gaps.orderedRemove(i);
        }
        if (i < f.gaps.items.len and f.gaps.items[i].lo == hi) {
            const right = f.gaps.items[i];
            hi = right.hi;
            if (left_pure_cold and right.mark == 0) {
                // Keep mark > 0 on [hot_start, right.lo) only; conservatively include right if it carried a mark.
            } else if (right.mark > 0) {
                mark = @max(mark, right.mark);
            }
            _ = f.gaps.orderedRemove(i);
        }
        if (hi == f.top) {
            f.top = lo;
            if (mark > 0) {
                const hot_lo = if (left_pure_cold) hot_start else lo;
                f.top_mark_lo = if (f.top_mark > 0) @min(f.top_mark_lo, hot_lo) else hot_lo;
                f.top_mark = @max(f.top_mark, mark);
                f.top_mark_hi = @max(f.top_mark_hi, hi);
            }
            if (f.top <= f.untouch_lo) f.untouch_lo = std.math.maxInt(u64);
            if (f.top <= f.cold_lo and f.top_mark_hi <= f.cold_lo) {
                f.cold_lo = std.math.maxInt(u64);
                f.recycle_lo = 0;
            }
            return;
        }
        try f.gaps.insert(gpa, i, .{ .lo = lo, .hi = hi, .mark = mark });
    }
};

/// Wide band split: span temporaries that grow with the chunk's position peak at 32 MiB (256-row span x 32768-key
/// score tile x f32) and long-lived prefill blocks start at 96 MiB, so 64 MiB parts the two with margin on each side.
pub const wide_band_limit: u64 = 64 << 20;

/// Scratch placement in two first-fit halves: asks of at most `limit` bytes go to `band`, which the arena lays down
/// from its top, and larger ones to `low` from offset 0, so small asks never move a large block. `limit = 0` is
/// plain first fit. The halves never share a byte within an execution (each `Fit` carries only its own tenants'
/// barrier marks), so the region needs the sum of their peaks.
pub const Split = struct {
    low: Fit = .{},
    band: Fit = .{},
    limit: u64 = 0,

    pub fn deinit(s: *Split, gpa: std.mem.Allocator) void {
        s.low.deinit(gpa);
        s.band.deinit(gpa);
    }

    pub fn reset(s: *Split, limit: u64) void {
        s.low.reset();
        s.band.reset();
        s.limit = limit;
    }

    pub fn high(s: *const Split) u64 {
        return s.low.high + s.band.high;
    }

    pub fn inBand(s: *const Split, len: u64) bool {
        return s.limit > 0 and len <= s.limit;
    }

    /// Places `len` bytes in its half; a band `at` counts down from the top to the block's far end.
    pub fn take(s: *Split, len: u64) Fit.Taken {
        return if (s.inBand(len)) s.band.take(len) else s.low.take(len);
    }

    pub fn give(s: *Split, gpa: std.mem.Allocator, lo: u64, hi: u64, mark: u64) Error!void {
        const f = if (s.inBand(hi - lo)) &s.band else &s.low;
        try f.give(gpa, lo, hi, mark);
    }
};

/// Region demand for `t` without canary guards.
pub fn need(gpa: std.mem.Allocator, t: *const Trace, alignment: u64) Error!Need {
    return needWithGuard(gpa, t, alignment, 0);
}

/// Region demand for `t`, adding `guard` bytes to each scratch allocation to match `core` test canary sizing.
pub fn needWithGuard(gpa: std.mem.Allocator, t: *const Trace, alignment: u64, guard: u64) Error!Need {
    return needSplit(gpa, t, alignment, guard, 0);
}

/// Region demand for `t` placed by `Split` with `band_limit`, as a wide execution begun with that limit places it.
pub fn needSplit(gpa: std.mem.Allocator, t: *const Trace, alignment: u64, guard: u64, band_limit: u64) Error!Need {
    var w: Walk = .{ .gpa = gpa, .t = t, .alignment = alignment, .guard = guard, .split = .{ .limit = band_limit } };
    defer w.deinit();
    try w.run();
    return .{
        .scratch = w.split.high(),
        .host = w.host_high,
        .low = if (band_limit > 0) w.split.low.high else 0,
        .band = if (band_limit > 0) w.split.band.high else 0,
    };
}

const HostEntry = struct { end: u64, death: u32 };

const Walk = struct {
    gpa: std.mem.Allocator,
    t: *const Trace,
    alignment: u64,
    guard: u64,
    places: std.AutoHashMapUnmanaged(trace_mod.Ref, [2]u64) = .empty,
    split: Split,
    host_live: std.AutoHashMapUnmanaged(trace_mod.Ref, HostEntry) = .empty,
    host_top: u64 = 0,
    host_high: u64 = 0,

    fn deinit(w: *Walk) void {
        w.places.deinit(w.gpa);
        w.split.deinit(w.gpa);
        w.host_live.deinit(w.gpa);
    }

    fn run(w: *Walk) Error!void {
        for (w.t.events) |ev| switch (ev) {
            .ask => |ref| try w.ask(ref),
            .free => |ref| try w.free(ref),
            .wait => |deaths| w.wait(deaths),
        };
    }

    fn wait(w: *Walk, deaths: u32) void {
        var top: u64 = 0;
        var it = w.host_live.valueIterator();
        while (it.next()) |e| {
            // `death == none` (maxInt(u32)) is naturally `>= deaths`, as are asks dying at or after this wait.
            if (e.death >= deaths) top = @max(top, e.end);
        }
        w.host_top = top;
    }

    fn ask(w: *Walk, ref: trace_mod.Ref) Error!void {
        const a = w.t.asks[ref];
        if (a.external) return;
        const aligned = std.mem.alignForward(u64, @max(a.bytes, 1), w.alignment);
        if (a.host) {
            w.host_top += aligned;
            w.host_high = @max(w.host_high, w.host_top);
            try w.host_live.put(w.gpa, ref, .{ .end = w.host_top, .death = a.death });
            return;
        }
        const len = aligned + w.guard;
        const got = w.split.take(len);
        try w.places.put(w.gpa, ref, .{ got.at, got.at + len });
    }

    fn free(w: *Walk, ref: trace_mod.Ref) Error!void {
        if (w.host_live.remove(ref)) return;
        const p = w.places.fetchRemove(ref) orelse return;
        try w.split.give(w.gpa, p.value[0], p.value[1], 0);
    }
};

const testing = std.testing;

/// Builds a trace from `script`: 'a'..'z' asks `n` pages, 'A'..'Z' frees it, '!' marks next ask host-filled, '|' waits.
fn record(script: []const u8) !Trace {
    var r = trace_mod.Recorder.begin(testing.allocator);
    defer r.deinit();
    var refs: [26]?trace_mod.Ref = @splat(null);
    var host = false;
    for (script) |ch| switch (ch) {
        'a'...'z' => {
            refs[ch - 'a'] = try r.ask(@as(u64, ch - 'a' + 1) * 4096, host, false);
            host = false;
        },
        'A'...'Z' => r.free(refs[ch - 'A'].?),
        '!' => host = true,
        '|' => try r.wait(),
        else => unreachable,
    };
    return r.end();
}

test "region: first-fit takes lowest gap, coalesces neighbours, and reclaims host ring across waits" {
    const page: u64 = 4096;
    const cases = [_]struct { script: []const u8, scratch: u64, host: u64 = 0 }{
        // a (1 page), b (2) above it; b dies, then c (3) takes the top: 1 + 3 pages.
        .{ .script = "abBcAC", .scratch = 4 },
        // b (2) dies under a live d (4): c (3) does not fit b's gap and goes on top; then a (1) takes b's gap.
        .{ .script = "bdBcaDCA", .scratch = 2 + 4 + 3 },
        // Two dead neighbours join: c (3) fits where a (1) and b (2) were.
        .{ .script = "abdABcCD", .scratch = 1 + 2 + 4 },
        // Host asks never take scratch: they add up.
        .{ .script = "a!b!cABC", .scratch = 1, .host = 5 },
        // A wait gives back the host bytes of every host ask dead before it: c (3) lands where a and b were.
        .{ .script = "!a!bAB|!cC", .scratch = 0, .host = 3 },
        // A host ask alive at the wait keeps its bytes: c lands past a.
        .{ .script = "!a!bB|!cAC", .scratch = 0, .host = 1 + 3 },
        // An ask that dies after the wait was still alive at it.
        .{ .script = "!a|A!bB", .scratch = 0, .host = 1 + 2 },
    };
    for (cases) |c| {
        var t = try record(c.script);
        defer t.deinit();
        const got = try need(testing.allocator, &t, page);
        errdefer std.debug.print("[region] {s}: scratch {d} pages, host {d}\n", .{ c.script, got.scratch / page, got.host / page });
        try testing.expectEqual(c.scratch * page, got.scratch);
        try testing.expectEqual(c.host * page, got.host);
    }
}

const ScriptedChunk = struct { big_at: u64, high: u64 };

/// A wide chunk at start `p0`, placed live by `Split` and sized dry by `needSplit`: a 96 MiB block pins a 166 MiB
/// gap, then a span temporary that grows with `p0` until the scan streams is alive when a 160 MiB block arrives.
fn scriptedWideChunk(p0: u64) !ScriptedChunk {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const rows: u64 = 8192;
    const dense_end: u64 = 32768;
    const temp: u64 = if (p0 + rows <= dense_end) @max(p0 * 512, default_alignment) else mib;
    const sizes = [_]u64{ 166 * mib, 96 * mib, temp, 160 * mib };
    const order = "abAcdCDB";

    var s: Split = .{ .limit = wide_band_limit };
    defer s.deinit(a);
    var r = trace_mod.Recorder.begin(a);
    defer r.deinit();
    var placed: [4]Fit.Taken = undefined;
    var refs: [4]trace_mod.Ref = undefined;
    for (order) |ch| switch (ch) {
        'a'...'d' => {
            placed[ch - 'a'] = s.take(sizes[ch - 'a']);
            refs[ch - 'a'] = try r.ask(sizes[ch - 'a'], false, false);
        },
        else => {
            const i = ch - 'A';
            try s.give(a, placed[i].at, placed[i].at + sizes[i], 0);
            r.free(refs[i]);
        },
    };
    var tr = try r.end();
    defer tr.deinit();
    const dry = try needSplit(a, &tr, default_alignment, 0, wide_band_limit);
    try testing.expectEqual(s.high(), dry.scratch);
    return .{ .big_at = placed[3].at, .high = s.high() };
}

test "region: a wide split keeps a long-lived block's offset at every chunk start and its peak under the recorded starts" {
    const p0_hi: u64 = 319488;
    const last_dense: u64 = 32768 - 8192;
    var bound: u64 = 0;
    for ([_]u64{ 0, last_dense, p0_hi }) |p0| bound = @max(bound, (try scriptedWideChunk(p0)).high);
    const at0 = (try scriptedWideChunk(0)).big_at;
    const named = [_]u64{ 8192, 16384, 8192 + 1000 };
    var i: u64 = 0;
    while (i <= p0_hi / 1000 + named.len) : (i += 1) {
        const p0 = if (i < named.len) named[i] else (i - named.len) * 1000;
        const got = try scriptedWideChunk(p0);
        errdefer std.debug.print("[region] p0 {d}: big block at {d} (at 0: {d}), peak {d} (bound {d})\n", .{ p0, got.big_at, at0, got.high, bound });
        try testing.expectEqual(at0, got.big_at);
        try testing.expect(got.high <= bound);
    }
}

test "region: Split.inBand routes zero-length asks to low when limit is 0" {
    const a = testing.allocator;
    var s: Split = .{ .limit = 0 };
    defer s.deinit(a);
    try testing.expect(!s.inBand(0));
    try testing.expect(!s.inBand(1));
    try testing.expect(!s.inBand(wide_band_limit));

    const first = s.take(4096);
    try testing.expectEqual(@as(u64, 0), first.at);
    const zero = s.take(0);
    try testing.expectEqual(@as(u64, 4096), zero.at);
    try testing.expectEqual(@as(u64, 0), s.band.top);
    try testing.expectEqual(@as(u64, 0), s.band.high);

    s.reset(4096);
    try testing.expect(s.inBand(0));
    try testing.expect(s.inBand(4096));
    try testing.expect(!s.inBand(4097));
}

test "region: gap marks and headroom helpers respect tiny fixtures and caps" {
    var f: Fit = .{};
    defer f.deinit(testing.allocator);
    const a = f.take(4096);
    const b = f.take(4096);
    _ = f.take(4096);
    try f.give(testing.allocator, a.at, a.at + 4096, 7);
    try f.give(testing.allocator, b.at, b.at + 4096, 3);
    try testing.expectEqual(@as(usize, 1), f.gaps.items.len);
    try testing.expectEqual(@as(u64, 7), f.gaps.items[0].mark);
    try testing.expectEqual(@as(u64, 7), f.take(8192).mark);
    try f.give(testing.allocator, 0, 8192, 9);
    try f.give(testing.allocator, 8192, 12288, 2);
    try testing.expectEqual(@as(u64, 0), f.top);
    try testing.expectEqual(@as(u64, 9), f.take(4096).mark);

    const tiny = withNarrowHeadroom(.{ .scratch = 4096, .host = 4096 }, 256);
    try testing.expectEqual(@as(u64, 6144), tiny.scratch);
    try testing.expectEqual(@as(u64, 6144), tiny.host);

    const real_narrow = withNarrowHeadroom(.{ .scratch = 200 << 20, .host = 10 << 20 }, 256);
    // 200 MiB: max(+15% = 230 MiB, +32 MiB = 232 MiB) = 232 MiB.
    try testing.expectEqual(@as(u64, 232 << 20), real_narrow.scratch);
    // 10 MiB host: max(+15% = 11.5 MiB, +min(5,4)=14 MiB) = 14 MiB.
    try testing.expectEqual(@as(u64, 14 << 20), real_narrow.host);

    const real_wide = withWideHeadroom(.{ .scratch = 2000 << 20, .host = 20 << 20 }, 256);
    try testing.expectEqual(@as(u64, 2100 << 20), real_wide.scratch);
    try testing.expectEqual(@as(u64, 24 << 20), real_wide.host);
}

test "region: takePreferCold avoids hot gap when headroom allows, falls back on tight cap, and coalesces" {
    var f: Fit = .{};
    defer f.deinit(testing.allocator);
    const page: u64 = 4096;
    const hot: u64 = 10;
    const p0 = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    const p1 = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try f.give(testing.allocator, p0.at, p0.at + page, hot);
    // Avoids hot gap [0, 4096) at offset 2*page with mark 0.
    const cold = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try testing.expectEqual(2 * page, cold.at);
    try testing.expectEqual(@as(u64, 0), cold.mark);

    // Free cold and p1 so top drops down over hot bytes; bumping top past top_mark_hi still picks cold when cap allows.
    try f.give(testing.allocator, cold.at, cold.at + page, 0);
    try f.give(testing.allocator, p1.at, p1.at + page, hot);
    try testing.expectEqual(@as(u64, 0), f.top);
    try testing.expectEqual(@as(u64, 0), f.gaps.items.len);
    const cold_bump = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try testing.expectEqual(2 * page, cold_bump.at);
    try testing.expectEqual(@as(u64, 0), cold_bump.mark);

    // When cap leaves no room to bump past top_mark_hi, fall back to lowest-address first-fit.
    try f.give(testing.allocator, cold_bump.at, cold_bump.at + page, hot + 1);
    try testing.expectEqual(@as(u64, 0), f.top);
    const tight = try f.takePreferCold(testing.allocator, page, hot, 3 * page, 2 * page);
    try testing.expectEqual(@as(u64, 0), tight.at);
    try testing.expectEqual(hot + 1, tight.mark);

    // Distinct hot gaps behind live allocations: tight fallback uses lowest-address first-fit instead of
    // scattering small tensors into higher-address gaps by dispatch mark.
    var f2: Fit = .{};
    defer f2.deinit(testing.allocator);
    const g0 = f2.take(page);
    const d0 = f2.take(page);
    const g1 = f2.take(page);
    const d1 = f2.take(page);
    _ = .{ d0, d1 };
    try f2.give(testing.allocator, g0.at, g0.at + page, hot + 5);
    try f2.give(testing.allocator, g1.at, g1.at + page, hot + 1);
    const first_fit = try f2.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try testing.expectEqual(g0.at, first_fit.at);
    try testing.expectEqual(hot + 5, first_fit.mark);
}

test "region: takePreferCold never fragments a narrow-headroom arena into WideFull on a measured trace" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const hot: u64 = 10;

    // Case 1: Large intermediate A (64 MiB) freed from top with hot mark, followed by small long-lived B (4 KiB),
    // then large C (65 MiB). `needWithGuard` measures 65 MiB + 4 KiB; `withNarrowHeadroom` adds +32 MiB = 97 MiB + 4 KiB.
    // Unbounded cold-bumping past `top_mark_hi = 64 MiB` pins B at 64 MiB and forces C to 129 MiB > cap!
    {
        var r = trace_mod.Recorder.begin(a);
        defer r.deinit();
        const ref_a = try r.ask(64 * mib, false, false);
        r.free(ref_a);
        const ref_b = try r.ask(4096, false, false);
        const ref_c = try r.ask(65 * mib, false, false);
        r.free(ref_c);
        r.free(ref_b);
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(a, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const cold_limit = @min(@as(u64, 4 << 20), cap / 8);

        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferCold(a, 64 * mib, hot, cap, cold_limit);
        try testing.expect(pa.at + 64 * mib <= cap);
        try f.give(a, pa.at, pa.at + 64 * mib, hot);

        const pb = try f.takePreferCold(a, 4096, hot, cap, cold_limit);
        try testing.expect(pb.at + 4096 <= cap);
        const pc = try f.takePreferCold(a, 65 * mib, hot, cap, cold_limit);
        try testing.expect(pc.at + 65 * mib <= cap);
    }

    // Case 2: Large hot gap [0, 64 MiB) sits below a tiny live tensor T at 64 MiB. Small long-lived B arrives;
    // then T frees, then C (65 MiB) arrives. Skipping the huge hot gap pins B at 64 MiB + 4 KiB -> C overflows cap.
    {
        var r = trace_mod.Recorder.begin(a);
        defer r.deinit();
        const ref_a = try r.ask(64 * mib, false, false);
        const ref_t = try r.ask(4096, false, false);
        r.free(ref_a);
        const ref_b = try r.ask(4096, false, false);
        r.free(ref_t);
        const ref_c = try r.ask(65 * mib, false, false);
        r.free(ref_c);
        r.free(ref_b);
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(a, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const cold_limit = @min(@as(u64, 4 << 20), cap / 8);

        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferCold(a, 64 * mib, hot, cap, cold_limit);
        const pt = try f.takePreferCold(a, 4096, hot, cap, cold_limit);
        try f.give(a, pa.at, pa.at + 64 * mib, hot);
        const pb = try f.takePreferCold(a, 4096, hot, cap, cold_limit);
        try f.give(a, pt.at, pt.at + 4096, hot);
        const pc = try f.takePreferCold(a, 65 * mib, hot, cap, cold_limit);
        try testing.expect(pc.at + 65 * mib <= cap);
        _ = pb;
    }

    // Case 3: Multi-layer transformer narrow pass (16 layers alternating 64 MiB temp + 4 KiB long-lived residual/mask).
    {
        var r = trace_mod.Recorder.begin(a);
        defer r.deinit();
        var kept_refs: [16]trace_mod.Ref = undefined;
        for (0..16) |layer| {
            const tmp = try r.ask(64 * mib, false, false);
            r.free(tmp);
            kept_refs[layer] = try r.ask(4096, false, false);
        }
        const final_big = try r.ask(65 * mib, false, false);
        r.free(final_big);
        for (kept_refs) |kr| r.free(kr);
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(a, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const cold_limit = std.mem.alignBackward(u64, @min(@as(u64, 4 << 20), cap / 8), default_alignment);
        var f: Fit = .{};
        defer f.deinit(a);
        for (0..16) |layer| {
            const tmp = try f.takePreferCold(a, 64 * mib, hot, cap, cold_limit);
            try testing.expect(tmp.at + 64 * mib <= cap);
            try f.give(a, tmp.at, tmp.at + 64 * mib, hot + layer);
            const k = try f.takePreferCold(a, 4096, hot, cap, cold_limit);
            try testing.expect(k.at + 4096 <= cap);
        }
        const fin = try f.takePreferCold(a, 65 * mib, hot, cap, cold_limit);
        try testing.expect(fin.at + 65 * mib <= cap);
    }

    // Case 4: Randomized stress test (2,000 traces) verifying `takePreferCold` stays within `withNarrowHeadroom`
    // and satisfies all `Fit` structural and hazard invariants.
    try runRandomizedColdStress(a, 0x51a7_1cb1_1101, &.{ 4096, 64 << 10, 512 << 10, 2 << 20, 8 << 20, 16 << 20 }, hot, 4, false);

    // Case 5: >cold_limit live small tensors (>4 MiB) interleaved with large hot intermediates and a final 22 MiB
    // ask (modeling Hy4-Flash `draftBatch` at n=8, n_use=5): overflowing the 4 MiB cold band must still keep the
    // final large ask strictly within `withNarrowHeadroom`.
    {
        var r = trace_mod.Recorder.begin(a);
        defer r.deinit();
        var pinned_small: [24]trace_mod.Ref = undefined;
        for (0..6) |i| {
            const big = try r.ask(18 * mib, false, false);
            pinned_small[i] = try r.ask(576 << 10, false, false);
            r.free(big);
        }
        for (6..24) |i| pinned_small[i] = try r.ask(192 << 10, false, false);
        const final_big = try r.ask(22_656 << 10, false, false);
        r.free(final_big);
        for (pinned_small) |sr| r.free(sr);
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(a, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const cold_limit = std.mem.alignBackward(u64, @min(@as(u64, 4 << 20), cap / 8), default_alignment);

        var f: Fit = .{};
        defer f.deinit(a);
        for (0..6) |i| {
            const g_big = try f.takePreferCold(a, 18 * mib, hot, cap, cold_limit);
            try testing.expect(g_big.at + 18 * mib <= cap);
            const g_sm = try f.takePreferCold(a, 576 << 10, hot, cap, cold_limit);
            try testing.expect(g_sm.at + (576 << 10) <= cap);
            try f.give(a, g_big.at, g_big.at + 18 * mib, hot + (10 - @as(u64, i)));
        }
        for (6..24) |_| {
            const g_sm = try f.takePreferCold(a, 192 << 10, hot, cap, cold_limit);
            try testing.expect(g_sm.at + (192 << 10) <= cap);
        }
        const g_fin = try f.takePreferCold(a, 22_656 << 10, hot, cap, cold_limit);
        try testing.expect(g_fin.at + (22_656 << 10) <= cap);
    }
}

test "region: Fit.takePreferCold preserves top_mark when cold_at stops below top_mark_hi" {
    const a = testing.allocator;
    var f: Fit = .{};
    defer f.deinit(a);
    const blk: u64 = 32 * 1024;
    const cap: u64 = 256 * 1024;
    const cold_limit: u64 = 128 * 1024; // cold_base = 128K
    const warm: u64 = 50;
    const hot: u64 = 100;

    // b0=[0,32K) freed hot (creates seen_hot_gap), b1=[32K,64K) stays live, [64K,192K) freed warm (< hot).
    const b0 = f.take(blk);
    _ = f.take(blk); // b1 live at [32K, 64K)
    const b2 = f.take(4 * blk); // [64K, 192K)
    try f.give(a, b0.at, b0.at + blk, hot);
    try f.give(a, b2.at, b2.at + 4 * blk, warm);
    try testing.expectEqual(2 * blk, f.top);
    try testing.expectEqual(warm, f.top_mark);
    try testing.expectEqual(6 * blk, f.top_mark_hi);

    // takePreferCold skips hot b0 and jumps to cold_base = 128K (< top_mark_hi = 192K).
    // top_mark (warm=50) must be preserved so [128K, 160K) reports mark=50 instead of 0.
    const got = try f.takePreferCold(a, blk, hot, cap, cold_limit);
    try testing.expectEqual(@as(u64, 128 * 1024), got.at);
    try testing.expectEqual(warm, got.mark);
    try testing.expectEqual(warm, f.top_mark);
    try testing.expectEqual(6 * blk, f.top_mark_hi);
}

test "region: Fit.give preserves cold headroom below freed cold_band (Trigger A) and saturates safely (Trigger B)" {
    const a = testing.allocator;
    const mib: u64 = 1024 * 1024;
    const kib: u64 = 1024;
    const hot: u64 = 10;

    // Trace with raw = 100 MiB, cap = 132 MiB, cold_limit = 4 MiB, cold_base = 128 MiB and gap mark inversion.
    var r = trace_mod.Recorder.begin(a);
    defer r.deinit();
    const ta = try r.ask(33 * mib, false, false);
    const tpin = try r.ask(4 * kib, false, false);
    const tb = try r.ask(34 * mib, false, false);
    const thi = try r.ask(33 * mib - 4 * kib, false, false);
    r.free(tb);
    r.free(ta);
    const ts0 = try r.ask(3 * mib, false, false);
    r.free(ts0);
    const ts1 = try r.ask(2 * mib, false, false);
    const tfin = try r.ask(34 * mib, false, false);
    r.free(tfin);
    r.free(ts1);
    r.free(thi);
    r.free(tpin);
    var tr = try r.end();
    defer tr.deinit();

    const raw = try need(a, &tr, default_alignment);
    const cap = withNarrowHeadroom(raw, default_alignment).scratch;
    const cold_limit = std.mem.alignBackward(u64, @min(@as(u64, 4 * mib), cap / 8), default_alignment);

    // Trigger A: freeing s0 at [128 MiB, 131 MiB) must not taint untouched [100 MiB, 128 MiB); s1 gets mark == 0
    // below top_mark_lo and leaves the 34 MiB gap intact for m_final.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferCold(a, 33 * mib, hot, cap, cold_limit);
        _ = try f.takePreferCold(a, 4 * kib, hot, cap, cold_limit);
        const pb = try f.takePreferCold(a, 34 * mib, hot, cap, cold_limit);
        _ = try f.takePreferCold(a, 33 * mib - 4 * kib, hot, cap, cold_limit);
        try f.give(a, pb.at, pb.at + 34 * mib, hot);
        try f.give(a, pa.at, pa.at + 33 * mib, hot + 10);

        const s0 = try f.takePreferCold(a, 3 * mib, hot, cap, cold_limit);
        try testing.expect(s0.at >= cap - cold_limit);
        try f.give(a, s0.at, s0.at + 3 * mib, hot + 11);

        const s1 = try f.takePreferCold(a, 2 * mib, hot, cap, cold_limit);
        try testing.expectEqual(@as(u64, 0), s1.mark);
        try testing.expect(s1.at + 2 * mib <= cap);

        const m_fin = try f.takePreferCold(a, 34 * mib, hot, cap, cold_limit);
        try testing.expectEqual(pb.at, m_fin.at);
        try testing.expect(m_fin.at + 34 * mib <= cap);
    }

    // Trigger B: exhausting all >cold_limit + headroom small tensors with gap-mark inversion still keeps m_final <= cap.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferCold(a, 33 * mib, hot, cap, cold_limit);
        _ = try f.takePreferCold(a, 4 * kib, hot, cap, cold_limit);
        const pb = try f.takePreferCold(a, 34 * mib, hot, cap, cold_limit);
        _ = try f.takePreferCold(a, 33 * mib - 4 * kib, hot, cap, cold_limit);
        try f.give(a, pb.at, pb.at + 34 * mib, hot);
        try f.give(a, pa.at, pa.at + 33 * mib, hot + 10);

        for (0..32) |_| {
            const sm = try f.takePreferCold(a, 1 * mib, hot, cap, cold_limit);
            try testing.expect(sm.at + 1 * mib <= cap);
        }
        const m_fin = try f.takePreferCold(a, 34 * mib, hot, cap, cold_limit);
        try testing.expect(m_fin.at + 34 * mib <= cap);
    }
}

test "region: takePreferColdBand expands cold band to cap/8 and recycles oldest gap within active cold band" {
    const a = testing.allocator;
    const mib: u64 = 1024 * 1024;
    const hot: u64 = 100;

    // 1. Inside an active cold band [cap - band_limit, cap), recycling prefers the oldest mark strictly within
    //    [recycle_base, cap) rather than hitting the most recently freed gap, without disturbing [0, cold_base).
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit = cap / 8; // 16 MiB at [112 MiB, 128 MiB)
        const small_limit: u64 = 4 * mib;

        const base_live = try f.takePreferColdBand(a, 64 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 8 * mib, hot, cap, small_limit, band_limit);
        _ = base_live;
        try f.give(a, low_hot.at, low_hot.at + 8 * mib, hot + 1); // creates seen_hot_gap below cold_base

        // Fill the 16 MiB cold band with four 4 MiB blocks, then free [3] newer and [0] older inside the band.
        var band_blocks: [4]Fit.Taken = undefined;
        for (0..4) |i| {
            band_blocks[i] = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
            try testing.expect(band_blocks[i].at >= cap - band_limit);
        }
        try f.give(a, band_blocks[2].at, band_blocks[2].at + 4 * mib, hot + 50);
        try f.give(a, band_blocks[0].at, band_blocks[0].at + 4 * mib, hot + 10);

        const recycled = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(recycled.at >= band_blocks[0].at);
        try testing.expect(recycled.at + 2 * mib <= band_blocks[0].at + 4 * mib);
        try testing.expectEqual(hot + 10, recycled.mark);
    }

    // 2. Large (> small_limit) allocation bumping & freeing while cold-band allocs/gaps stay live must not reset `cold_lo`,
    //    allowing subsequent recycling above `recycle_lo` instead of falling back to low hot `[0, cold_base)` gaps.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit = cap / 8; // [112 MiB, 128 MiB)
        const small_limit: u64 = 4 * mib;

        _ = try f.takePreferColdBand(a, 108 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        try f.give(a, low_hot.at, low_hot.at + 4 * mib, hot + 1); // 4 MiB hot gap below cold_base (< big)

        const s0 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit); // [112M, 114M)
        const s1 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit); // [114M, 116M)
        const s2 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit); // [116M, 118M)
        try f.give(a, s1.at, s1.at + 2 * mib, hot + 5); // hot gap [114M, 116M) inside cold_band

        // Large alloc (> 4 MiB) doesn't fit in 4 MiB `low_hot`, bumps f.top in cold_band [118M, 122M+256), then frees.
        const big = try f.takePreferColdBand(a, 4 * mib + 256, hot, cap, small_limit, band_limit);
        try testing.expectEqual(118 * mib, big.at);
        try f.give(a, big.at, big.at + 4 * mib + 256, hot + 6);
        try testing.expectEqual(s0.at, f.cold_lo);

        // Fill remaining [122M+256, 128M) cleanly to cap, free `s3` (older) and `s4` (newer), and verify the next
        // ask recycles `s3` inside [recycle_lo, cap) instead of falling back to `low_hot`.
        const s3 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit); // [122M+256, 124M+256)
        const s4 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit); // [124M+256, 126M+256)
        const s5 = try f.takePreferColdBand(a, 1792 * 1024 - 256, hot, cap, small_limit, band_limit); // [126M+256, 128M)
        try f.give(a, s4.at, s4.at + 2 * mib, hot + 9);
        try f.give(a, s3.at, s3.at + 2 * mib, hot + 7);
        const s6 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(s6.at >= 122 * mib + 256 and s6.at + 2 * mib <= cap);
        _ = .{ s2, s5 };
    }

    // 3. Consecutive small allocations via `untouch_at` pack downward cleanly inside safe headroom with `mark == 0`,
    //    and freeing with `mark == 0` preserves `f.top_mark_lo` without tainting `[old_top, untouch_at)`.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit: u64 = 8 * mib; // cold_base = 120 MiB, safe_floor = cap - cap/8 = 112 MiB
        const small_limit: u64 = 4 * mib;

        _ = try f.takePreferColdBand(a, 80 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        const low_pin = try f.takePreferColdBand(a, 4096, hot, cap, small_limit, band_limit);
        _ = low_pin;
        try f.give(a, low_hot.at, low_hot.at + 4 * mib, hot + 1); // seen_hot_gap below live pin -> top_mark == 0

        // Fill top_mark_hi to `cap` via 2 x 4M in [120M, 128M), then free both hot -> top=80M, top_mark_lo=120M, top_mark_hi=128M.
        const b0 = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        const b1 = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        try f.give(a, b1.at, b1.at + 4 * mib, hot + 2);
        try f.give(a, b0.at, b0.at + 4 * mib, hot + 2);
        try testing.expectEqual(@as(u64, 120 * mib), f.top_mark_lo);

        const ua = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        const ub = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(@as(u64, 0), ua.mark);
        try testing.expectEqual(@as(u64, 0), ub.mark);
        try testing.expectEqual(118 * mib, ua.at);
        try testing.expectEqual(116 * mib, ub.at);

        // Freeing ub then ua with `mark == 0` must keep `f.top_mark_lo == 120 MiB` untouched.
        try f.give(a, ub.at, ub.at + 2 * mib, 0);
        try f.give(a, ua.at, ua.at + 2 * mib, 0);
        try testing.expectEqual(@as(u64, 120 * mib), f.top_mark_lo);
        const uc = try f.takePreferColdBand(a, 1 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(@as(u64, 0), uc.mark);
    }

    // 4. Randomized stress test (2,000 traces) matching `core.zig` narrow headroom sizing (`band_limit = cap / 8`).
    try runRandomizedColdStress(a, 0xbaad_f00d_2026, &.{ 4096, 256 << 10, 1 << 20, 4 << 20, 8 << 20, 16 << 20 }, hot, 16, true);
}

const StressLiveAlloc = struct { lo: u64, hi: u64, mark: u64, ref: trace_mod.Ref };
const OracleSpan = struct { lo: u64, hi: u64, mark: u64 };

fn oracleMaxAndConsume(spans: *std.ArrayList(OracleSpan), gpa: std.mem.Allocator, at: u64, hi: u64) !u64 {
    var max_mark: u64 = 0;
    var i: usize = 0;
    while (i < spans.items.len) {
        const s = spans.items[i];
        if (s.hi <= at or s.lo >= hi) {
            i += 1;
            continue;
        }
        max_mark = @max(max_mark, s.mark);
        if (s.lo < at and s.hi > hi) {
            spans.items[i].hi = at;
            try spans.insert(gpa, i + 1, .{ .lo = hi, .hi = s.hi, .mark = s.mark });
            i += 2;
        } else if (s.lo < at) {
            spans.items[i].hi = at;
            i += 1;
        } else if (s.hi > hi) {
            spans.items[i].lo = hi;
            i += 1;
        } else {
            _ = spans.swapRemove(i);
        }
    }
    return max_mark;
}

fn assertFitInvariants(f: *const Fit, live: []const StressLiveAlloc) !void {
    if (f.top_mark > 0) {
        try testing.expect(f.top_mark_lo < f.top_mark_hi);
        try testing.expect(f.top <= f.top_mark_hi);
    }
    for (f.gaps.items, 0..) |g, i| {
        try testing.expect(g.lo < g.hi);
        try testing.expect(g.hi < f.top);
        if (i + 1 < f.gaps.items.len) try testing.expect(g.hi < f.gaps.items[i + 1].lo);
    }
    for (live, 0..) |lv, i| {
        try testing.expect(lv.lo < lv.hi);
        try testing.expect(lv.hi <= f.top);
        for (f.gaps.items) |g| try testing.expect(lv.hi <= g.lo or lv.lo >= g.hi);
        for (live[i + 1 ..]) |other| try testing.expect(lv.hi <= other.lo or lv.lo >= other.hi);
    }
}

fn runRandomizedColdStress(
    a: std.mem.Allocator,
    seed: u64,
    sizes: *const [6]u64,
    hot: u64,
    mark_mod: u64,
    use_cap_eighth: bool,
) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var live = std.ArrayList(StressLiveAlloc).empty;
    defer live.deinit(a);
    var oracle = std.ArrayList(OracleSpan).empty;
    defer oracle.deinit(a);
    for (0..2000) |_| {
        var r = trace_mod.Recorder.begin(a);
        defer r.deinit();
        live.clearRetainingCapacity();
        var ops: [48]struct { is_free: bool, idx: usize, bytes: u64, mark: u64 } = undefined;
        var n_ops: usize = 0;
        var step: u64 = 1;
        while (n_ops < ops.len) : (step += 1) {
            const do_free = live.items.len > 0 and (live.items.len >= 12 or rng.intRangeLessThan(u8, 0, 10) < 4);
            if (do_free) {
                const idx = rng.intRangeLessThan(usize, 0, live.items.len);
                const item = live.swapRemove(idx);
                r.free(item.ref);
                ops[n_ops] = .{ .is_free = true, .idx = idx, .bytes = 0, .mark = item.mark };
            } else {
                const sz = sizes[rng.intRangeLessThan(u8, 0, @intCast(sizes.len))];
                const ref = try r.ask(sz, false, false);
                const m = hot + (step % mark_mod);
                try live.append(a, .{ .lo = 0, .hi = sz, .mark = m, .ref = ref });
                ops[n_ops] = .{ .is_free = false, .idx = 0, .bytes = sz, .mark = m };
            }
            n_ops += 1;
        }
        for (live.items) |item| r.free(item.ref);
        var tr = try r.end();
        defer tr.deinit();
        const raw = try need(a, &tr, default_alignment);
        if (raw.scratch == 0) continue;
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const band_limit = if (use_cap_eighth)
            std.mem.alignBackward(u64, cap / 8, default_alignment)
        else
            std.mem.alignBackward(u64, @min(@as(u64, 4 << 20), cap / 8), default_alignment);
        const small_limit = @min(@as(u64, 4 << 20), band_limit);

        var f: Fit = .{};
        defer f.deinit(a);
        live.clearRetainingCapacity();
        oracle.clearRetainingCapacity();
        for (ops[0..n_ops]) |op| {
            if (op.is_free) {
                const item = live.swapRemove(op.idx);
                try f.give(a, item.lo, item.hi, item.mark);
                try oracle.append(a, .{ .lo = item.lo, .hi = item.hi, .mark = item.mark });
            } else {
                const got = try f.takePreferColdBand(a, op.bytes, hot, cap, small_limit, band_limit);
                try testing.expect(got.at + op.bytes <= cap);
                const min_expected_mark = try oracleMaxAndConsume(&oracle, a, got.at, got.at + op.bytes);
                try testing.expect(got.mark >= min_expected_mark);
                try live.append(a, .{ .lo = got.at, .hi = got.at + op.bytes, .mark = op.mark, .ref = 0 });
            }
            try assertFitInvariants(&f, live.items);
        }
    }
}

test "region: withBranchHalves covers mixed-branch Split peaks while leaving narrow walks and unrelated Need.max unchanged" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;

    // Branch A (cache-like): high `low` (2 x 100 MiB = 200 MiB), modest `band` (2 x 40 MiB = 80 MiB) -> total 280 MiB.
    var rec_a = trace_mod.Recorder.begin(a);
    defer rec_a.deinit();
    {
        const l0 = try rec_a.ask(100 * mib, false, false);
        const l1 = try rec_a.ask(100 * mib, false, false);
        const b0 = try rec_a.ask(40 * mib, false, false);
        const b1 = try rec_a.ask(40 * mib, false, false);
        rec_a.free(b1);
        rec_a.free(b0);
        rec_a.free(l1);
        rec_a.free(l0);
    }
    var tr_a = try rec_a.end();
    defer tr_a.deinit();

    // Branch B (split-like): lower `low` (120 MiB), high `band` (5 x 40 MiB = 200 MiB) -> total 320 MiB.
    var rec_b = trace_mod.Recorder.begin(a);
    defer rec_b.deinit();
    {
        const l0 = try rec_b.ask(120 * mib, false, false);
        var bs: [5]trace_mod.Ref = undefined;
        for (&bs) |*ref| ref.* = try rec_b.ask(40 * mib, false, false);
        for (bs) |ref| rec_b.free(ref);
        rec_b.free(l0);
    }
    var tr_b = try rec_b.end();
    defer tr_b.deinit();

    // Live mixed chunk: layer 0 takes Branch B (raising `band.high` to 200 MiB), frees all, then layer 1 takes
    // Branch A (raising `low.high` to 200 MiB) inside the same `Split` -> `low.high + band.high = 400 MiB`.
    var rec_mix = trace_mod.Recorder.begin(a);
    defer rec_mix.deinit();
    {
        const bl0 = try rec_mix.ask(120 * mib, false, false);
        var bs: [5]trace_mod.Ref = undefined;
        for (&bs) |*ref| ref.* = try rec_mix.ask(40 * mib, false, false);
        for (bs) |ref| rec_mix.free(ref);
        rec_mix.free(bl0);

        const al0 = try rec_mix.ask(100 * mib, false, false);
        const al1 = try rec_mix.ask(100 * mib, false, false);
        const ab0 = try rec_mix.ask(40 * mib, false, false);
        const ab1 = try rec_mix.ask(40 * mib, false, false);
        rec_mix.free(ab1);
        rec_mix.free(ab0);
        rec_mix.free(al1);
        rec_mix.free(al0);
    }
    var tr_mix = try rec_mix.end();
    defer tr_mix.deinit();

    const na = try needSplit(a, &tr_a, default_alignment, 0, wide_band_limit);
    const nb = try needSplit(a, &tr_b, default_alignment, 0, wide_band_limit);
    const nmix = try needSplit(a, &tr_mix, default_alignment, 0, wide_band_limit);

    try testing.expectEqual(@as(u64, 200 * mib), na.low);
    try testing.expectEqual(@as(u64, 80 * mib), na.band);
    try testing.expectEqual(@as(u64, 280 * mib), na.scratch);

    try testing.expectEqual(@as(u64, 120 * mib), nb.low);
    try testing.expectEqual(@as(u64, 200 * mib), nb.band);
    try testing.expectEqual(@as(u64, 320 * mib), nb.scratch);

    // Plain `Need.max` preserves per-trace scratch max (320 MiB) while tracking cross-arm `low` and `band` peaks.
    const folded = na.max(nb);
    try testing.expectEqual(@as(u64, 320 * mib), folded.scratch);
    try testing.expectEqual(@as(u64, 200 * mib), folded.low);
    try testing.expectEqual(@as(u64, 200 * mib), folded.band);

    // `withBranchHalves` covers the mixed-branch chunk exactly (400 MiB == nmix.scratch) and clears `low`/`band`
    // so cached `.plan.bin` envelopes match cold-recorded `Need` bit-for-bit.
    const covered = folded.withBranchHalves();
    try testing.expectEqual(nmix.scratch, covered.scratch);
    try testing.expectEqual(@as(u64, 400 * mib), covered.scratch);
    try testing.expectEqual(@as(u64, 0), covered.low);
    try testing.expectEqual(@as(u64, 0), covered.band);
    try testing.expectEqual(covered, covered.withBranchHalves());

    // Narrow / non-split walks (`band_limit == 0`) leave `low` and `band` zero, so `withBranchHalves` is a no-op
    // and folding a large non-split trace (e.g. media encode) with a wide `Need` never adds encode's scratch to `band`.
    const narrow_a = try need(a, &tr_a, default_alignment);
    try testing.expectEqual(@as(u64, 0), narrow_a.low);
    try testing.expectEqual(@as(u64, 0), narrow_a.band);
    try testing.expectEqual(narrow_a.scratch, narrow_a.withBranchHalves().scratch);

    const media_encode: Need = .{ .scratch = 500 * mib, .host = 4 * mib };
    const wide_plus_encode = covered.max(media_encode);
    try testing.expectEqual(@as(u64, 500 * mib), wide_plus_encode.scratch);
    try testing.expectEqual(@as(u64, 0), wide_plus_encode.low);
    try testing.expectEqual(@as(u64, 0), wide_plus_encode.band);
    try testing.expectEqual(wide_plus_encode, wide_plus_encode.withBranchHalves());

    // Saturating addition guards against u64 overflow.
    const sat = (Need{ .scratch = 10, .low = std.math.maxInt(u64), .band = 64 }).withBranchHalves();
    try testing.expectEqual(std.math.maxInt(u64), sat.scratch);
}
