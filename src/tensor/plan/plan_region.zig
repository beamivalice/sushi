//! D97 address-ordered first-fit region sizing and placement (used uniformly for both narrow and wide executions).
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
pub const Need = struct {
    scratch: u64 = 0,
    host: u64 = 0,

    pub fn max(a: Need, b: Need) Need {
        return .{ .scratch = @max(a.scratch, b.scratch), .host = @max(a.host, b.host) };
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
    /// Highest mark of bytes the top came down over: any allocation from the top below `top_mark_hi` lies on them.
    top_mark: u64 = 0,
    top_mark_hi: u64 = 0,
    high: u64 = 0,

    pub const Taken = struct { at: u64, mark: u64 };

    pub fn deinit(f: *Fit, gpa: std.mem.Allocator) void {
        f.gaps.deinit(gpa);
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
        const mark = if (at < f.top_mark_hi) f.top_mark else 0;
        f.top += len;
        f.high = @max(f.high, f.top);
        return .{ .at = at, .mark = mark };
    }

    /// Narrow placement preferring cold bytes (`mark < hot_mark`) for small tensors (`len <= cold_limit`) to avoid
    /// spurious intra-pass GPU barriers when headroom allows. Large tensors (`len > cold_limit`) and tight fallbacks
    /// when `[cap - cold_limit, cap)` is full use pure address-ordered first-fit (`take`), and small tensors that skip
    /// hot bytes are parked exclusively in the top headroom band `[cap - cold_limit, cap)` so they never pin
    /// mid-arena inside `[0, cap - cold_limit)`.
    pub fn takePreferCold(f: *Fit, gpa: std.mem.Allocator, len: u64, hot_mark: u64, cap: u64, cold_limit: u64) Error!Taken {
        if (len > cold_limit) return f.take(len);
        const cold_base = cap -| cold_limit;
        var seen_hot_gap = false;
        for (f.gaps.items, 0..) |*g, i| {
            if (g.hi - g.lo < len) continue;
            if (g.mark < hot_mark and (!seen_hot_gap or g.lo >= cold_base)) {
                const at = g.lo;
                const mark = g.mark;
                if (g.hi - g.lo == len) _ = f.gaps.orderedRemove(i) else g.lo += len;
                return .{ .at = at, .mark = mark };
            }
            if (g.mark >= hot_mark) seen_hot_gap = true;
        }
        if (cold_limit > 0 and cold_limit <= cap) {
            const top_hot = f.top < f.top_mark_hi and f.top_mark >= hot_mark;
            if (!top_hot and !seen_hot_gap) return f.take(len);
            const min_cold = if (top_hot) f.top_mark_hi else f.top;
            const cold_at = @max(min_cold, cold_base);
            if (cold_at + len <= cap) {
                if (cold_at > f.top) {
                    const gap_mark = if (f.top < f.top_mark_hi) f.top_mark else 0;
                    try f.gaps.append(gpa, .{ .lo = f.top, .hi = cold_at, .mark = gap_mark });
                    f.top = cold_at;
                    if (cold_at >= f.top_mark_hi) {
                        f.top_mark = 0;
                        f.top_mark_hi = 0;
                    }
                }
                const at = f.top;
                const mark = if (at < f.top_mark_hi) f.top_mark else 0;
                f.top += len;
                f.high = @max(f.high, f.top);
                return .{ .at = at, .mark = mark };
            }
        }
        // When the cold band is full, fall back to address-ordered first-fit rather than picking arbitrary
        // high-address gaps by mark, which would pin small live tensors across mid-arena and shatter large gaps.
        return f.take(len);
    }

    /// Releases `[lo, hi)` back to `Fit`, recording `mark` as the highest dispatch mark over these bytes.
    pub fn give(f: *Fit, gpa: std.mem.Allocator, lo_in: u64, hi_in: u64, mark_in: u64) Error!void {
        var lo = lo_in;
        var hi = hi_in;
        var mark = mark_in;
        var i: usize = 0;
        while (i < f.gaps.items.len and f.gaps.items[i].hi <= lo) i += 1;
        if (i > 0 and f.gaps.items[i - 1].hi == lo) {
            i -= 1;
            lo = f.gaps.items[i].lo;
            mark = @max(mark, f.gaps.items[i].mark);
            _ = f.gaps.orderedRemove(i);
        }
        if (i < f.gaps.items.len and f.gaps.items[i].lo == hi) {
            hi = f.gaps.items[i].hi;
            mark = @max(mark, f.gaps.items[i].mark);
            _ = f.gaps.orderedRemove(i);
        }
        if (hi == f.top) {
            f.top = lo;
            if (mark > 0 or f.top_mark > 0) {
                f.top_mark = @max(f.top_mark, mark);
                f.top_mark_hi = @max(f.top_mark_hi, hi);
            }
            return;
        }
        try f.gaps.insert(gpa, i, .{ .lo = lo, .hi = hi, .mark = mark });
    }
};

/// Region demand for `t` without canary guards.
pub fn need(gpa: std.mem.Allocator, t: *const Trace, alignment: u64) Error!Need {
    return needWithGuard(gpa, t, alignment, 0);
}

/// Region demand for `t`, adding `guard` bytes to each scratch allocation to match `core` test canary sizing.
pub fn needWithGuard(gpa: std.mem.Allocator, t: *const Trace, alignment: u64, guard: u64) Error!Need {
    var w: Walk = .{ .gpa = gpa, .t = t, .alignment = alignment, .guard = guard };
    defer w.deinit();
    try w.run();
    return .{ .scratch = w.fit.high, .host = w.host_high };
}

const HostEntry = struct { end: u64, death: u32 };

const Walk = struct {
    gpa: std.mem.Allocator,
    t: *const Trace,
    alignment: u64,
    guard: u64,
    places: std.AutoHashMapUnmanaged(trace_mod.Ref, [2]u64) = .empty,
    fit: Fit = .{},
    host_live: std.AutoHashMapUnmanaged(trace_mod.Ref, HostEntry) = .empty,
    host_top: u64 = 0,
    host_high: u64 = 0,

    fn deinit(w: *Walk) void {
        w.places.deinit(w.gpa);
        w.fit.deinit(w.gpa);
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
        const got = w.fit.take(len);
        try w.places.put(w.gpa, ref, .{ got.at, got.at + len });
    }

    fn free(w: *Walk, ref: trace_mod.Ref) Error!void {
        if (w.host_live.remove(ref)) return;
        const p = w.places.fetchRemove(ref) orelse return;
        try w.fit.give(w.gpa, p.value[0], p.value[1], 0);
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

    // Case 4: Randomized stress test (2,000 traces) verifying `takePreferCold` stays within `withNarrowHeadroom`.
    var prng = std.Random.DefaultPrng.init(0x51a7_1cb1_1101);
    const rng = prng.random();
    const LiveAlloc = struct { ref: trace_mod.Ref, lo: u64, hi: u64, mark: u64 };
    var live = std.ArrayList(LiveAlloc).empty;
    defer live.deinit(a);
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
                const sz: u64 = switch (rng.intRangeLessThan(u8, 0, 6)) {
                    0 => 4096,
                    1 => 64 << 10,
                    2 => 512 << 10,
                    3 => 2 << 20,
                    4 => 8 << 20,
                    else => 16 << 20,
                };
                const ref = try r.ask(sz, false, false);
                try live.append(a, .{ .ref = ref, .lo = 0, .hi = sz, .mark = hot + (step % 4) });
                ops[n_ops] = .{ .is_free = false, .idx = 0, .bytes = sz, .mark = hot + (step % 4) };
            }
            n_ops += 1;
        }
        for (live.items) |item| r.free(item.ref);
        var tr = try r.end();
        defer tr.deinit();
        const raw = try need(a, &tr, default_alignment);
        if (raw.scratch == 0) continue;
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const cold_limit = std.mem.alignBackward(u64, @min(@as(u64, 4 << 20), cap / 8), default_alignment);

        var f: Fit = .{};
        defer f.deinit(a);
        live.clearRetainingCapacity();
        for (ops[0..n_ops]) |op| {
            if (op.is_free) {
                const item = live.swapRemove(op.idx);
                try f.give(a, item.lo, item.hi, item.mark);
            } else {
                const got = try f.takePreferCold(a, op.bytes, hot, cap, cold_limit);
                try testing.expect(got.at + op.bytes <= cap);
                try live.append(a, .{ .ref = 0, .lo = got.at, .hi = got.at + op.bytes, .mark = op.mark });
            }
        }
    }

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
