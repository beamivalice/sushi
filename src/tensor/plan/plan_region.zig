//! D97 address-ordered first-fit region sizing and placement for narrow and wide executions (a wide one may split
//! its small asks into a top band, `Split`).
//! Each scratch ask takes the lowest gap that holds it (adjacent dead asks coalesce); each host-filled ask bumps a
//! linear host-ring replica cursor, which drops back at each eval wait to the highest live host ask. Pure: host tier.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const trace_mod = @import("plan_trace.zig");
const unit_split = @import("../../unit_split.zig");
const cooler_call = @import("../../cooler_call.zig");
const Trace = trace_mod.Trace;

pub const Error = error{OutOfMemory};

pub const default_alignment: u64 = 256;
pub const test_guard: u64 = if (build_options.test_seams) default_alignment else 0;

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
/// In narrow mode (`takePreferColdBand`), small hot asks may divert into a mirrored top cold band
/// `[cap - cold.high, cap)` while holding their exact first-fit shadow slot in `[0, high)`:
/// primary placement stays bit-for-bit identical to dry `need()`, while `cold.high <= band_limit <= cap / 8`,
/// guaranteeing `high + cold.high <= raw + cap / 8 <= (183 / 184) * cap < cap` on every trace sized by
/// `need()` + `withNarrowHeadroom()`.
pub const Fit = struct {
    /// Live small allocation diverted from primary `[pri_at, pri_at + len)` to cold band `[band_at, band_at + len)`.
    pub const Shadow = struct {
        band_at: u64,
        len: u64,
        pri_at: u64,
        pri_mark: u64,
    };

    /// Mirrored top cold band `[cap - high, cap)` indexed downward from `cap` (`d = cap - hi`).
    pub const ColdBand = struct {
        gaps: std.ArrayList(Gap) = .empty,
        /// Live shadows, oldest first: `untake` pops the one its `take` appended.
        shadows: std.ArrayList(Shadow) = .empty,
        /// O(1) shadow lookup by `band_at` -> index into `shadows`: `give` of a diverted ask is the common case
        /// of a narrow pass, and a linear scan over every live small allocation made it O(S) per free.
        shadow_at: std.AutoHashMapUnmanaged(u64, usize) = .empty,
        /// Upper bound on `hi - lo` over `gaps`, as `Fit.max_gap_len` holds for the primary gaps.
        max_gap_len: u64 = 0,
        cap: u64 = 0,
        top: u64 = 0,
        top_mark: u64 = 0,
        top_mark_lo: u64 = 0,
        top_mark_hi: u64 = 0,
        high: u64 = 0,
    };

    gaps: std.ArrayList(Gap) = .empty,
    /// Upper bound on `hi - lo` over `gaps` (never below the true maximum, so `len > max_gap_len` proves no gap
    /// holds `len`). Tightened to the exact maximum whenever a full scan finds no fit, so the dominant miss case
    /// (`len` larger than every gap) returns in O(1) instead of scanning `gaps`.
    max_gap_len: u64 = 0,
    top: u64 = 0,
    /// Highest mark of bytes the top came down over: any allocation overlapping `[top_mark_lo, top_mark_hi)`
    /// carries `top_mark`, while untouched headroom in `[top, top_mark_lo)` remains cold (`0`).
    top_mark: u64 = 0,
    top_mark_lo: u64 = 0,
    top_mark_hi: u64 = 0,
    high: u64 = 0,
    cold: ColdBand = .{},

    pub const Taken = struct { at: u64, mark: u64 };

    pub fn deinit(f: *Fit, gpa: std.mem.Allocator) void {
        f.gaps.deinit(gpa);
        f.cold.gaps.deinit(gpa);
        f.cold.shadows.deinit(gpa);
        f.cold.shadow_at.deinit(gpa);
    }

    /// Empties the placement, keeping the gap and shadow lists' capacities.
    pub fn reset(f: *Fit) void {
        var gaps = f.gaps;
        var cold_gaps = f.cold.gaps;
        var shadows = f.cold.shadows;
        var shadow_at = f.cold.shadow_at;
        gaps.clearRetainingCapacity();
        cold_gaps.clearRetainingCapacity();
        shadows.clearRetainingCapacity();
        shadow_at.clearRetainingCapacity();
        f.* = .{ .gaps = gaps, .cold = .{ .gaps = cold_gaps, .shadows = shadows, .shadow_at = shadow_at } };
    }

    /// Combined peak reach of primary `[0, high)` and mirrored cold band `[cap - cold.high, cap)`.
    pub fn narrowHigh(f: *const Fit) u64 {
        return f.high +| f.cold.high;
    }

    /// Undoes a `take` or `takePreferColdBand` of `[at, at + len)` made from state `prev`: gives the bytes back
    /// to the exact region (`cold` + primary shadow if diverted, or primary-only otherwise — never matching an
    /// unrelated live cold-band shadow at the same offset) and restores scalar state keeping list capacities intact.
    pub fn untake(f: *Fit, gpa: std.mem.Allocator, at: u64, len: u64, mark: u64, prev: Fit) void {
        _ = gpa;
        // Reversing the last take needs no growth: an exact fit freed a slot, a split merges
        // right, and a top bump retracts the top (popping any skipped hot range).
        if (len > 0) {
            if (f.cold.shadows.items.len > prev.cold.shadows.items.len) {
                const sh = f.cold.shadows.pop().?;
                _ = f.cold.shadow_at.remove(sh.band_at);
                const d_lo = f.cold.cap - (sh.band_at + sh.len);
                const d_hi = f.cold.cap - sh.band_at;
                _ = giveCore(&f.cold.gaps, &f.cold.top, &f.cold.top_mark, &f.cold.top_mark_lo, &f.cold.top_mark_hi, d_lo, d_hi, mark);
                _ = giveCore(&f.gaps, &f.top, &f.top_mark, &f.top_mark_lo, &f.top_mark_hi, sh.pri_at, sh.pri_at + sh.len, sh.pri_mark);
            } else {
                _ = giveCore(&f.gaps, &f.top, &f.top_mark, &f.top_mark_lo, &f.top_mark_hi, at, at + len, mark);
            }
        }
        const gaps = f.gaps;
        const cold_gaps = f.cold.gaps;
        const shadows = f.cold.shadows;
        const shadow_at = f.cold.shadow_at;
        f.* = prev;
        f.gaps = gaps;
        f.cold.gaps = cold_gaps;
        f.cold.shadows = shadows;
        f.cold.shadow_at = shadow_at;
    }

    /// Lowest gap that holds `len` (already aligned), or the top; returns placement offset and carried mark.
    pub fn take(f: *Fit, len: u64) Taken {
        // `max_gap_len` bounds every gap's size from above, so a `len` past it cannot fit any of them: the dominant
        // miss case returns here without touching `gaps`.
        if (len <= f.max_gap_len) {
            for (f.gaps.items, 0..) |*g, i| if (g.hi - g.lo >= len) {
                const at = g.lo;
                const mark = g.mark;
                if (g.hi - g.lo == len) _ = f.gaps.orderedRemove(i) else g.lo += len;
                return .{ .at = at, .mark = mark };
            };
            // No gap held it: every gap is shorter than `len`, which bounds the rest until a `give` grows one.
            if (len > 0) f.max_gap_len = len - 1;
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
        f.high = @max(f.high, f.top);
        return .{ .at = at, .mark = mark };
    }

    fn takeFromCold(
        c: *ColdBand,
        len: u64,
        hot_mark: u64,
        pri_mark: u64,
        max_band: u64,
    ) ?Taken {
        if (len > max_band) return null;

        // 1. Lowest cold gap (`mark < hot_mark`) inside the cold band: zero intra-pass barrier. A `len` past
        // `max_gap_len` cannot fit any of them, so this scan is skipped (and its bound tightened) on that miss.
        var best_hot_i: ?usize = null;
        if (len <= c.max_gap_len) {
            var gap_max: u64 = 0;
            for (c.gaps.items, 0..) |*g, i| {
                const size = g.hi - g.lo;
                if (size > gap_max) gap_max = size;
                if (size < len or g.lo + len > max_band) continue;
                if (g.mark < hot_mark) {
                    const at = g.lo;
                    const mark = g.mark;
                    if (size == len) _ = c.gaps.orderedRemove(i) else g.lo += len;
                    return .{ .at = at, .mark = mark };
                }
                if (g.mark < pri_mark and (best_hot_i == null or g.mark < c.gaps.items[best_hot_i.?].mark)) {
                    best_hot_i = i;
                }
            }
            // The whole list was scanned and none held `len`: every cold gap is shorter than it.
            c.max_gap_len = gap_max;
        }

        // 2. Untouched or cold bytes at the band's top (skipping past any hot `top_mark_hi` if room allows).
        const top_hot = c.top < c.top_mark_hi and c.top_mark >= hot_mark;
        if (!top_hot) {
            if (c.top + len <= max_band) {
                const at = c.top;
                const hi = at + len;
                const mark = if (c.top_mark > 0 and hi > c.top_mark_lo and at < c.top_mark_hi) c.top_mark else 0;
                if (mark < pri_mark) {
                    c.top = hi;
                    if (c.top >= c.top_mark_hi) {
                        c.top_mark = 0;
                        c.top_mark_lo = 0;
                        c.top_mark_hi = 0;
                    }
                    c.high = @max(c.high, c.top);
                    return .{ .at = at, .mark = mark };
                }
            }
        } else {
            // 2a. Untouched cold pocket strictly below `top_mark_lo`.
            if (c.top < c.top_mark_lo and c.top_mark_lo - c.top >= len and c.top + len <= max_band) {
                const at = c.top;
                c.top = at + len;
                c.high = @max(c.high, c.top);
                return .{ .at = at, .mark = 0 };
            }
            // 2b. Untouched cold tail strictly above `top_mark_hi`.
            if (c.top_mark_hi + len <= max_band) {
                if (c.top_mark_hi > c.top) {
                    c.gaps.appendAssumeCapacity(.{ .lo = c.top, .hi = c.top_mark_hi, .mark = c.top_mark });
                    if (c.top_mark_hi - c.top > c.max_gap_len) c.max_gap_len = c.top_mark_hi - c.top;
                    c.top = c.top_mark_hi;
                }
                c.top_mark = 0;
                c.top_mark_lo = 0;
                c.top_mark_hi = 0;
                const at = c.top;
                c.top = at + len;
                c.high = @max(c.high, c.top);
                return .{ .at = at, .mark = 0 };
            }
        }

        // 3. Oldest-mark recycling inside the cold band, strictly better than primary's `pri_mark`.
        const top_fits = c.top + len <= max_band;
        const top_mark_val: u64 = if (top_fits)
            (if (c.top_mark > 0 and c.top + len > c.top_mark_lo and c.top < c.top_mark_hi) c.top_mark else 0)
        else
            std.math.maxInt(u64);
        const gap_mark_val: u64 = if (best_hot_i) |bi| c.gaps.items[bi].mark else std.math.maxInt(u64);
        if (gap_mark_val < pri_mark and gap_mark_val <= top_mark_val) {
            const bi = best_hot_i.?;
            const g = &c.gaps.items[bi];
            const at = g.lo;
            const mark = g.mark;
            if (g.hi - g.lo == len) _ = c.gaps.orderedRemove(bi) else g.lo += len;
            return .{ .at = at, .mark = mark };
        }
        if (top_fits and top_mark_val < pri_mark) {
            const at = c.top;
            const hi = at + len;
            c.top = hi;
            if (c.top >= c.top_mark_hi) {
                c.top_mark = 0;
                c.top_mark_lo = 0;
                c.top_mark_hi = 0;
            }
            c.high = @max(c.high, c.top);
            return .{ .at = at, .mark = top_mark_val };
        }
        return null;
    }

    /// Narrow placement preferring cold bytes (`mark < hot_mark`) for small tensors (`len <= small_limit`) inside
    /// a dedicated mirrored top cold band `[cap - band_limit, cap)` to avoid spurious intra-pass GPU barriers when
    /// headroom allows. Every allocation reserves its exact dry first-fit slot in primary `[0, high)`, so live
    /// placement never diverges from dry `need()` coalescing and never creates ceiling barricades; diverted small
    /// asks release both their cold-band bytes (with the real GPU mark) and their primary shadow slot (with its
    /// pre-diversion mark) on `give`.
    pub fn takePreferColdBand(
        f: *Fit,
        gpa: std.mem.Allocator,
        len: u64,
        hot_mark: u64,
        cap: u64,
        small_limit: u64,
        band_limit: u64,
    ) Error!Taken {
        if (len > 0 and len <= small_limit and band_limit > 0 and band_limit <= cap) {
            try f.cold.shadows.ensureUnusedCapacity(gpa, 1);
            try f.cold.shadow_at.ensureUnusedCapacity(gpa, 1);
            try f.cold.gaps.ensureUnusedCapacity(gpa, 1);
        }
        const pri = f.take(len);
        if (len == 0 or len > small_limit or pri.mark < hot_mark or band_limit == 0 or band_limit > cap) {
            return pri;
        }
        if (f.cold.cap != 0 and f.cold.cap != cap) return pri;
        const max_band = @min(band_limit, cap -| f.high);
        const cold_got = takeFromCold(&f.cold, len, hot_mark, pri.mark, max_band) orelse return pri;
        f.cold.cap = cap;
        const band_at = cap - cold_got.at - len;
        f.cold.shadows.appendAssumeCapacity(.{
            .band_at = band_at,
            .len = len,
            .pri_at = pri.at,
            .pri_mark = pri.mark,
        });
        // The shadow the append just made is the one `give` finds by `band_at` (each live shadow's offset is unique).
        f.cold.shadow_at.putAssumeCapacity(band_at, f.cold.shadows.items.len - 1);
        return .{ .at = band_at, .mark = cold_got.mark };
    }

    /// Convenience wrapper using a unified `cold_limit` for both eligibility (`len <= cold_limit`) and band width.
    pub fn takePreferCold(f: *Fit, gpa: std.mem.Allocator, len: u64, hot_mark: u64, cap: u64, cold_limit: u64) Error!Taken {
        return f.takePreferColdBand(gpa, len, hot_mark, cap, cold_limit, cold_limit);
    }

    fn giveCore(
        gaps: *std.ArrayList(Gap),
        top: *u64,
        top_mark: *u64,
        top_mark_lo: *u64,
        top_mark_hi: *u64,
        lo_in: u64,
        hi_in: u64,
        mark_in: u64,
    ) u64 {
        var lo = lo_in;
        var hi = hi_in;
        var mark = mark_in;
        var hot_start = lo_in;
        var left_pure_cold = false;
        const items = gaps.items;
        var i: usize = 0;
        if (items.len > 16) {
            var left: usize = 0;
            var right: usize = items.len;
            while (left < right) {
                const mid = left + (right - left) / 2;
                if (items[mid].hi <= lo) left = mid + 1 else right = mid;
            }
            i = left;
        } else {
            while (i < items.len and items[i].hi <= lo) i += 1;
        }
        const merge_left = i > 0 and items[i - 1].hi == lo;
        const merge_right = i < items.len and items[i].lo == hi;
        if (merge_left) {
            const left_gap = items[i - 1];
            lo = left_gap.lo;
            if (left_gap.mark == 0 and mark > 0) {
                left_pure_cold = true;
            } else {
                mark = @max(mark, left_gap.mark);
                hot_start = lo;
            }
        }
        if (merge_right) {
            const right_gap = items[i];
            hi = right_gap.hi;
            if (left_pure_cold and right_gap.mark == 0) {
                // Keep mark > 0 on [hot_start, right.lo) only; conservatively include right if it carried a mark.
            } else if (right_gap.mark > 0) {
                mark = @max(mark, right_gap.mark);
            }
        }
        if (hi == top.*) {
            if (merge_left and merge_right) {
                // Both were at the tail (since right_gap.hi == top.*), pop both in O(1).
                gaps.items.len -= 2;
            } else if (merge_left or merge_right) {
                gaps.items.len -= 1;
            }
            top.* = lo;
            if (mark > 0) {
                const hot_lo = if (left_pure_cold) hot_start else lo;
                top_mark_lo.* = if (top_mark.* > 0) @min(top_mark_lo.*, hot_lo) else hot_lo;
                top_mark.* = @max(top_mark.*, mark);
                top_mark_hi.* = @max(top_mark_hi.*, hi);
            }
            return hi - lo;
        }
        if (merge_left and merge_right) {
            items[i - 1] = .{ .lo = lo, .hi = hi, .mark = mark };
            _ = gaps.orderedRemove(i);
        } else if (merge_left) {
            items[i - 1] = .{ .lo = lo, .hi = hi, .mark = mark };
        } else if (merge_right) {
            items[i] = .{ .lo = lo, .hi = hi, .mark = mark };
        } else {
            gaps.insertAssumeCapacity(i, .{ .lo = lo, .hi = hi, .mark = mark });
        }
        return hi - lo;
    }

    /// Releases `[lo, hi)` back to `Fit`, recording `mark` as the highest dispatch mark over these bytes.
    pub fn give(f: *Fit, gpa: std.mem.Allocator, lo_in: u64, hi_in: u64, mark_in: u64) Error!void {
        if (f.cold.shadows.items.len > 0) {
            if (f.cold.shadow_at.get(lo_in)) |idx| {
                const sh = f.cold.shadows.items[idx];
                if (sh.band_at == lo_in and sh.len == hi_in - lo_in) {
                    try f.cold.gaps.ensureUnusedCapacity(gpa, 1);
                    try f.gaps.ensureUnusedCapacity(gpa, 1);
                    _ = f.cold.shadow_at.remove(lo_in);
                    const moved = f.cold.shadows.pop().?;
                    if (idx < f.cold.shadows.items.len) {
                        f.cold.shadows.items[idx] = moved;
                        f.cold.shadow_at.putAssumeCapacity(moved.band_at, idx);
                    }
                    const d_lo = f.cold.cap - hi_in;
                    const d_hi = f.cold.cap - lo_in;
                    const cold_len = giveCore(&f.cold.gaps, &f.cold.top, &f.cold.top_mark, &f.cold.top_mark_lo, &f.cold.top_mark_hi, d_lo, d_hi, mark_in);
                    if (cold_len > f.cold.max_gap_len) f.cold.max_gap_len = cold_len;
                    const pri_len = giveCore(&f.gaps, &f.top, &f.top_mark, &f.top_mark_lo, &f.top_mark_hi, sh.pri_at, sh.pri_at + sh.len, sh.pri_mark);
                    if (pri_len > f.max_gap_len) f.max_gap_len = pri_len;
                    return;
                }
            }
        }
        try f.gaps.ensureUnusedCapacity(gpa, 1);
        const len = giveCore(&f.gaps, &f.top, &f.top_mark, &f.top_mark_lo, &f.top_mark_hi, lo_in, hi_in, mark_in);
        if (len > f.max_gap_len) f.max_gap_len = len;
    }
};

/// Wide band split: span temporaries that grow with the chunk's position peak at 64 MiB (256-row span x 65536-key
/// score tile x f32) and long-lived prefill blocks start at 96 MiB, so 64 MiB parts the two cleanly (`inBand` checks
/// the unguarded aligned size so test canary guards never alter band routing).
pub const wide_band_limit: u64 = 64 << 20;

/// Scratch placement in two first-fit halves: asks of at most `limit` unguarded bytes go to `band`, which the arena
/// lays down from its top, and larger ones to `low` from offset 0, so small asks never move a large block. `limit = 0`
/// is plain first fit. The halves never share a byte within an execution (each `Fit` carries only its own tenants'
/// barrier marks), so the region needs the sum of their peaks.
pub const Split = struct {
    low: Fit = .{},
    band: Fit = .{},
    limit: u64 = 0,
    guard: u64 = 0,

    pub fn deinit(s: *Split, gpa: std.mem.Allocator) void {
        s.low.deinit(gpa);
        s.band.deinit(gpa);
    }

    pub fn reset(s: *Split, limit: u64) void {
        s.resetWithGuard(limit, 0);
    }

    pub fn resetWithGuard(s: *Split, limit: u64, guard: u64) void {
        s.low.reset();
        s.band.reset();
        s.limit = limit;
        s.guard = guard;
    }

    pub fn high(s: *const Split) u64 {
        return s.low.high + s.band.high;
    }

    pub fn inBand(s: *const Split, len: u64) bool {
        return s.limit > 0 and (len -| s.guard) <= s.limit;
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
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("plan_region_needSplit", @TypeOf(needSplit), .{ gpa, t, alignment, guard, band_limit });
    var w: Walk = .{ .gpa = gpa, .t = t, .alignment = alignment, .guard = guard, .split = .{ .limit = band_limit, .guard = guard } };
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
const Place = struct { lo: u64 = 0, hi: u64 = 0 };

const Walk = struct {
    gpa: std.mem.Allocator,
    t: *const Trace,
    alignment: u64,
    guard: u64,
    places: []Place = &.{},
    split: Split,
    host_live: std.AutoHashMapUnmanaged(trace_mod.Ref, HostEntry) = .empty,
    host_top: u64 = 0,
    host_high: u64 = 0,

    fn deinit(w: *Walk) void {
        if (w.places.len > 0) w.gpa.free(w.places);
        w.split.deinit(w.gpa);
        w.host_live.deinit(w.gpa);
    }

    const check_places = builtin.mode == .debug or builtin.mode == .safe;

    fn run(w: *Walk) Error!void {
        if (w.t.asks.len > 0) {
            w.places = try w.gpa.alloc(Place, w.t.asks.len);
            if (comptime check_places) @memset(w.places, .{ .lo = 0, .hi = 0 });
        }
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
        w.places[ref] = .{ .lo = got.at, .hi = got.at + len };
    }

    fn free(w: *Walk, ref: trace_mod.Ref) Error!void {
        const a = w.t.asks[ref];
        if (a.external) return;
        if (a.host) {
            _ = w.host_live.remove(ref);
            return;
        }
        const p = w.places[ref];
        if (comptime check_places) {
            std.debug.assert(p.hi > p.lo);
            w.places[ref] = .{ .lo = 0, .hi = 0 };
        }
        try w.split.give(w.gpa, p.lo, p.hi, 0);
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
    const dense_end: u64 = 65536;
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
    const last_dense: u64 = 65536 - 8192;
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

    // Guard parity at exact `wide_band_limit` (64 MiB): canary `test_guard` never spills a 64 MiB ask into `low`.
    s.resetWithGuard(wide_band_limit, 0);
    try testing.expect(s.inBand(wide_band_limit));
    try testing.expect(!s.inBand(wide_band_limit + default_alignment));
    s.resetWithGuard(wide_band_limit, test_guard);
    try testing.expect(s.inBand(wide_band_limit + test_guard));
    try testing.expect(!s.inBand(wide_band_limit + default_alignment + test_guard));

    var r = trace_mod.Recorder.begin(a);
    defer r.deinit();
    const big_ref = try r.ask(96 << 20, false, false);
    const tile_ref = try r.ask(wide_band_limit, false, false);
    r.free(tile_ref);
    r.free(big_ref);
    var tr = try r.end();
    defer tr.deinit();
    const prod = try needSplit(a, &tr, default_alignment, 0, wide_band_limit);
    const guarded = try needSplit(a, &tr, default_alignment, test_guard, wide_band_limit);
    try testing.expectEqual(@as(u64, 96 << 20), prod.low);
    try testing.expectEqual(wide_band_limit, prod.band);
    try testing.expectEqual(@as(u64, (96 << 20) + test_guard), guarded.low);
    try testing.expectEqual(wide_band_limit + test_guard, guarded.band);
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
    // Avoids hot gap [0, 4096) in the mirrored top cold band [2*page, 4*page) with mark 0.
    const cold = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try testing.expectEqual(3 * page, cold.at);
    try testing.expectEqual(@as(u64, 0), cold.mark);

    // Free cold and p1 so primary top drops down over hot bytes; bumping past primary still picks cold when cap allows.
    try f.give(testing.allocator, cold.at, cold.at + page, 0);
    try f.give(testing.allocator, p1.at, p1.at + page, hot);
    try testing.expectEqual(@as(u64, 0), f.top);
    try testing.expectEqual(@as(u64, 0), f.gaps.items.len);
    const cold_bump = try f.takePreferCold(testing.allocator, page, hot, 4 * page, 2 * page);
    try testing.expectEqual(3 * page, cold_bump.at);
    try testing.expectEqual(@as(u64, 0), cold_bump.mark);

    // When cap shrinks (no room / mismatched band cap), fall back to lowest-address primary first-fit.
    try f.give(testing.allocator, cold_bump.at, cold_bump.at + page, hot + 1);
    try testing.expectEqual(@as(u64, 0), f.top);
    const tight = try f.takePreferCold(testing.allocator, page, hot, 3 * page, 2 * page);
    try testing.expectEqual(@as(u64, 0), tight.at);
    try testing.expectEqual(hot, tight.mark);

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
    // ask (modeling `draftBatch` at n=8, n_use=5): overflowing the 4 MiB cold band must still keep the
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

test "region: Fit.takePreferCold preserves primary top_mark while diverting into untouched mirrored cold band" {
    const a = testing.allocator;
    var f: Fit = .{};
    defer f.deinit(a);
    const blk: u64 = 32 * 1024;
    const cap: u64 = 256 * 1024;
    const cold_limit: u64 = 128 * 1024;
    const warm: u64 = 50;
    const hot: u64 = 100;

    // b0=[0,32K) freed hot, b1=[32K,64K) stays live, [64K,192K) freed warm (< hot).
    const b0 = f.take(blk);
    _ = f.take(blk); // b1 live at [32K, 64K)
    const b2 = f.take(4 * blk); // [64K, 192K)
    try f.give(a, b0.at, b0.at + blk, hot);
    try f.give(a, b2.at, b2.at + 4 * blk, warm);
    try testing.expectEqual(2 * blk, f.top);
    try testing.expectEqual(warm, f.top_mark);
    try testing.expectEqual(6 * blk, f.top_mark_hi);

    // takePreferCold diverts hot b0 into untouched [224K, 256K) (above f.high = 192K) with mark=0,
    // leaving primary's top_mark (warm=50) and top_mark_hi (192K) completely intact.
    const got = try f.takePreferCold(a, blk, hot, cap, cold_limit);
    try testing.expectEqual(@as(u64, 224 * 1024), got.at);
    try testing.expectEqual(@as(u64, 0), got.mark);
    try testing.expectEqual(warm, f.top_mark);
    try testing.expectEqual(6 * blk, f.top_mark_hi);
    // Next primary ask at [64K, 96K) still sees warm=50 from preserved top_mark.
    const next_pri = f.take(blk);
    try testing.expectEqual(2 * blk, next_pri.at);
    try testing.expectEqual(warm, next_pri.mark);
}

test "region: Fit.give preserves cold headroom in mirrored cold_band (Trigger A) and saturates safely (Trigger B)" {
    const a = testing.allocator;
    const mib: u64 = 1024 * 1024;
    const kib: u64 = 1024;
    const hot: u64 = 10;

    // Trace with raw = 100 MiB, cap = 132 MiB, band_limit = cap / 8 = 16.5 MiB, small_limit = 4 MiB.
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
    const band_limit = std.mem.alignBackward(u64, cap / 8, default_alignment);
    const small_limit = @min(@as(u64, 4 * mib), band_limit);

    // Trigger A: freeing s0 in cold band must not taint untouched cold-band headroom; s1 gets mark == 0
    // and leaves the 34 MiB gap intact for m_final.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferColdBand(a, 33 * mib, hot, cap, small_limit, band_limit);
        _ = try f.takePreferColdBand(a, 4 * kib, hot, cap, small_limit, band_limit);
        const pb = try f.takePreferColdBand(a, 34 * mib, hot, cap, small_limit, band_limit);
        _ = try f.takePreferColdBand(a, 33 * mib - 4 * kib, hot, cap, small_limit, band_limit);
        try f.give(a, pb.at, pb.at + 34 * mib, hot);
        try f.give(a, pa.at, pa.at + 33 * mib, hot + 10);

        const s0 = try f.takePreferColdBand(a, 3 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(s0.at >= cap - band_limit);
        try f.give(a, s0.at, s0.at + 3 * mib, hot + 11);

        const s1 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(@as(u64, 0), s1.mark);
        try testing.expect(f.narrowHigh() <= cap);

        const m_fin = try f.takePreferColdBand(a, 34 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(pb.at, m_fin.at);
        try testing.expect(f.narrowHigh() <= cap);
    }

    // Trigger B: exhausting all >band_limit small tensors with gap-mark inversion still keeps m_final <= cap.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const pa = try f.takePreferColdBand(a, 33 * mib, hot, cap, small_limit, band_limit);
        _ = try f.takePreferColdBand(a, 4 * kib, hot, cap, small_limit, band_limit);
        const pb = try f.takePreferColdBand(a, 34 * mib, hot, cap, small_limit, band_limit);
        _ = try f.takePreferColdBand(a, 33 * mib - 4 * kib, hot, cap, small_limit, band_limit);
        try f.give(a, pb.at, pb.at + 34 * mib, hot);
        try f.give(a, pa.at, pa.at + 33 * mib, hot + 10);

        for (0..32) |_| {
            const sm = try f.takePreferColdBand(a, 1 * mib, hot, cap, small_limit, band_limit);
            try testing.expect(sm.at + 1 * mib <= cap);
            try testing.expect(f.narrowHigh() <= cap);
        }
        const m_fin = try f.takePreferColdBand(a, 34 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(m_fin.at + 34 * mib <= cap);
        try testing.expect(f.narrowHigh() <= cap);
    }
}

test "region: takePreferColdBand expands cold band to cap/8 and recycles oldest gap within active cold band" {
    const a = testing.allocator;
    const mib: u64 = 1024 * 1024;
    const hot: u64 = 100;

    // 1. Inside an active cold band [cap - band_limit, cap), recycling prefers the oldest mark strictly better
    //    than primary's mark without disturbing primary first-fit layout.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit = cap / 8; // 16 MiB at [112 MiB, 128 MiB)
        const small_limit: u64 = 4 * mib;

        const base_live = try f.takePreferColdBand(a, 64 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 20 * mib, hot, cap, small_limit, band_limit);
        _ = base_live;
        try f.give(a, low_hot.at, low_hot.at + 20 * mib, hot + 60);

        // Fill the 16 MiB cold band with four 4 MiB blocks, then free [2] newer and [0] older inside the band.
        var band_blocks: [4]Fit.Taken = undefined;
        for (0..4) |i| {
            band_blocks[i] = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
            try testing.expect(band_blocks[i].at >= cap - band_limit);
            try testing.expectEqual(@as(u64, 0), band_blocks[i].mark);
        }
        try f.give(a, band_blocks[2].at, band_blocks[2].at + 4 * mib, hot + 50);
        try f.give(a, band_blocks[0].at, band_blocks[0].at + 4 * mib, hot + 10);

        const recycled = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(recycled.at >= band_blocks[0].at);
        try testing.expect(recycled.at + 2 * mib <= band_blocks[0].at + 4 * mib);
        try testing.expectEqual(hot + 10, recycled.mark);
        try testing.expect(f.narrowHigh() <= cap);
    }

    // 2. Large (> small_limit) allocation bumping & freeing while cold-band allocs/gaps stay live never collides
    //    with the mirrored cold band and preserves cold-band recycling.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit = cap / 8; // 16 MiB at [112 MiB, 128 MiB)
        const small_limit: u64 = 4 * mib;

        _ = try f.takePreferColdBand(a, 96 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 8 * mib, hot, cap, small_limit, band_limit);
        try f.give(a, low_hot.at, low_hot.at + 8 * mib, hot + 20);

        const s0 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        const s1 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        const s2 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expect(s0.at >= cap - band_limit and s1.at >= cap - band_limit and s2.at >= cap - band_limit);
        try f.give(a, s1.at, s1.at + 2 * mib, hot + 5);

        // Large alloc (> 4 MiB) stays in primary without touching the mirrored cold band.
        const big = try f.takePreferColdBand(a, 4 * mib + 256, hot, cap, small_limit, band_limit);
        try testing.expect(big.at + 4 * mib + 256 <= cap - f.cold.high);
        try f.give(a, big.at, big.at + 4 * mib + 256, hot + 25);

        // Fill remaining cold band cleanly to band_limit, free s3 (older) and s4 (newer), and recycle s1 (hot+5).
        const s3 = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        const s4 = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        const s5 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try f.give(a, s4.at, s4.at + 4 * mib, hot + 15);
        try f.give(a, s3.at, s3.at + 4 * mib, hot + 10);
        const s6 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(hot + 5, s6.mark);
        try testing.expect(s6.at >= cap - band_limit and s6.at + 2 * mib <= cap);
        try testing.expect(f.narrowHigh() <= cap);
        _ = .{ s0, s2, s5 };
    }

    // 3. Freeing cold-band allocations with mark == 0 preserves untouched cold bytes (mark == 0) in the band.
    {
        var f: Fit = .{};
        defer f.deinit(a);
        const cap: u64 = 128 * mib;
        const band_limit: u64 = 8 * mib;
        const small_limit: u64 = 4 * mib;

        _ = try f.takePreferColdBand(a, 80 * mib, hot, cap, small_limit, band_limit);
        const low_hot = try f.takePreferColdBand(a, 8 * mib, hot, cap, small_limit, band_limit);
        try f.give(a, low_hot.at, low_hot.at + 8 * mib, hot + 5);

        const b0 = try f.takePreferColdBand(a, 4 * mib, hot, cap, small_limit, band_limit);
        const b1 = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(@as(u64, 0), b0.mark);
        try testing.expectEqual(@as(u64, 0), b1.mark);
        try f.give(a, b1.at, b1.at + 2 * mib, 0);
        try f.give(a, b0.at, b0.at + 4 * mib, 0);
        try testing.expectEqual(@as(u64, 0), f.cold.top);
        try testing.expectEqual(@as(u64, 0), f.cold.top_mark);

        const uc = try f.takePreferColdBand(a, 2 * mib, hot, cap, small_limit, band_limit);
        try testing.expectEqual(@as(u64, 0), uc.mark);
        try testing.expect(f.narrowHigh() <= cap);
    }

    // 4. Randomized stress test (2,000 traces) matching `arena.zig` narrow headroom sizing (`band_limit = cap / 8`).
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

fn assertFitInvariants(f: *const Fit, live: []const StressLiveAlloc, cap: u64) !void {
    if (f.top_mark > 0) {
        try testing.expect(f.top_mark_lo < f.top_mark_hi);
        try testing.expect(f.top <= f.top_mark_hi);
    }
    for (f.gaps.items, 0..) |g, i| {
        try testing.expect(g.lo < g.hi);
        try testing.expect(g.hi < f.top);
        // `max_gap_len` is an upper bound on every gap's size, which `take` relies on to skip the scan.
        try testing.expect(g.hi - g.lo <= f.max_gap_len);
        if (i + 1 < f.gaps.items.len) try testing.expect(g.hi < f.gaps.items[i + 1].lo);
    }
    if (f.cold.top_mark > 0) {
        try testing.expect(f.cold.top_mark_lo < f.cold.top_mark_hi);
        try testing.expect(f.cold.top <= f.cold.top_mark_hi);
    }
    for (f.cold.gaps.items, 0..) |g, i| {
        try testing.expect(g.lo < g.hi);
        try testing.expect(g.hi < f.cold.top);
        try testing.expect(g.hi - g.lo <= f.cold.max_gap_len);
        if (i + 1 < f.cold.gaps.items.len) try testing.expect(g.hi < f.cold.gaps.items[i + 1].lo);
    }
    // The shadow index holds exactly the live shadows, each at its own offset.
    try testing.expectEqual(f.cold.shadows.items.len, f.cold.shadow_at.count());
    for (f.cold.shadows.items, 0..) |sh, i| try testing.expectEqual(i, f.cold.shadow_at.get(sh.band_at).?);
    try testing.expect(f.narrowHigh() <= cap);
    for (live, 0..) |lv, i| {
        try testing.expect(lv.lo < lv.hi);
        try testing.expect(lv.hi <= cap);
        const in_cold = f.cold.cap > 0 and lv.lo >= f.cold.cap - f.cold.high;
        if (in_cold) {
            const d_lo = f.cold.cap - lv.hi;
            const d_hi = f.cold.cap - lv.lo;
            try testing.expect(d_hi <= f.cold.top);
            for (f.cold.gaps.items) |g| try testing.expect(d_hi <= g.lo or d_lo >= g.hi);
        } else {
            try testing.expect(lv.hi <= f.top);
            for (f.gaps.items) |g| try testing.expect(lv.hi <= g.lo or lv.lo >= g.hi);
        }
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
                try testing.expect(f.narrowHigh() <= cap);
                const min_expected_mark = try oracleMaxAndConsume(&oracle, a, got.at, got.at + op.bytes);
                try testing.expect(got.mark >= min_expected_mark);
                try live.append(a, .{ .lo = got.at, .hi = got.at + op.bytes, .mark = op.mark, .ref = 0 });
            }
            try assertFitInvariants(&f, live.items, cap);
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

test "region: N392-01 repro A (multi-pass coalescing) and repro B (single-pass ceiling barricade) stay within withNarrowHeadroom" {
    const gpa = testing.allocator;
    const mib: u64 = 1 << 20;
    const kib: u64 = 1 << 10;

    // Repro A: 14-step multi-pass trace where diverting small asks to the cold band without reserving their
    // primary first-fit slots shifted large allocations down, broke coalescing, and overflowed cap by +8 MiB.
    {
        const Step = union(enum) {
            ask: struct { id: usize, len: u64, pass: u64 },
            free: struct { id: usize, pass: u64, hot: bool },
        };
        const steps = [_]Step{
            .{ .ask = .{ .id = 0, .len = 2 * mib, .pass = 1 } },
            .{ .ask = .{ .id = 1, .len = 512 * kib, .pass = 1 } },
            .{ .free = .{ .id = 1, .pass = 1, .hot = true } },
            .{ .ask = .{ .id = 2, .len = 2 * mib, .pass = 1 } },
            .{ .ask = .{ .id = 3, .len = 4 * mib, .pass = 1 } },
            .{ .free = .{ .id = 0, .pass = 1, .hot = true } },
            .{ .ask = .{ .id = 4, .len = 64 * kib, .pass = 2 } },
            .{ .free = .{ .id = 4, .pass = 2, .hot = true } },
            .{ .ask = .{ .id = 5, .len = 48 * mib, .pass = 2 } },
            .{ .ask = .{ .id = 6, .len = 48 * mib, .pass = 3 } },
            .{ .free = .{ .id = 2, .pass = 3, .hot = true } },
            .{ .free = .{ .id = 3, .pass = 3, .hot = false } },
            .{ .free = .{ .id = 5, .pass = 3, .hot = false } },
            .{ .ask = .{ .id = 7, .len = 4 * mib, .pass = 3 } },
            .{ .ask = .{ .id = 8, .len = 48 * mib, .pass = 3 } },
            .{ .free = .{ .id = 6, .pass = 3, .hot = true } },
            .{ .free = .{ .id = 7, .pass = 3, .hot = true } },
            .{ .free = .{ .id = 8, .pass = 3, .hot = true } },
        };

        var r = trace_mod.Recorder.begin(gpa);
        defer r.deinit();
        var refs: [9]trace_mod.Ref = undefined;
        for (steps) |st| switch (st) {
            .ask => |a| refs[a.id] = try r.ask(a.len, false, false),
            .free => |fr| r.free(refs[fr.id]),
        };
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(gpa, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const band_limit = std.mem.alignBackward(u64, cap / 8, default_alignment);
        const small_limit = @min(@as(u64, 4 << 20), band_limit);
        try testing.expectEqual(@as(u64, 104 * mib), raw.scratch);
        try testing.expectEqual(@as(u64, 136 * mib), cap);

        var f: Fit = .{};
        defer f.deinit(gpa);
        var placed: [9][2]u64 = undefined;
        var level: u32 = 1;
        for (steps) |st| switch (st) {
            .ask => |a| {
                const hot_mark = (a.pass << 32) | 1;
                const got = try f.takePreferColdBand(gpa, a.len, hot_mark, cap, small_limit, band_limit);
                placed[a.id] = .{ got.at, got.at + a.len };
                try testing.expect(got.at + a.len <= cap);
                try testing.expect(f.narrowHigh() <= cap);
            },
            .free => |fr| {
                level += 1;
                const mark: u64 = if (fr.hot) ((fr.pass << 32) | level) else (((fr.pass -| 1) << 32) | 1);
                try f.give(gpa, placed[fr.id][0], placed[fr.id][1], mark);
            },
        };
        try testing.expectEqual(raw.scratch, f.high);
        try testing.expectEqual(@as(u64, 0), f.top);
        try testing.expectEqual(@as(u64, 0), f.cold.top);
    }

    // Repro B: single-pass ceiling-barricade trace where a small pinned tensor parked at `cold_base` previously
    // barricaded a later 48 MiB ask and forced it past `cap`.
    {
        const Step = union(enum) {
            ask: struct { id: usize, len: u64 },
            free: usize,
        };
        const steps = [_]Step{
            .{ .ask = .{ .id = 0, .len = 4 * kib } },
            .{ .ask = .{ .id = 1, .len = 4 * kib } },
            .{ .free = 1 },
            .{ .ask = .{ .id = 2, .len = 4 * mib } },
            .{ .ask = .{ .id = 3, .len = 16 * mib } },
            .{ .ask = .{ .id = 4, .len = 4 * kib } },
            .{ .free = 2 },
            .{ .free = 3 },
            .{ .ask = .{ .id = 5, .len = 48 * mib } },
            .{ .ask = .{ .id = 6, .len = 48 * mib } },
            .{ .ask = .{ .id = 7, .len = 48 * mib } },
            .{ .free = 5 },
            .{ .ask = .{ .id = 8, .len = 16 * mib } },
            .{ .ask = .{ .id = 9, .len = 48 * mib } },
            .{ .free = 0 },
            .{ .free = 4 },
            .{ .free = 6 },
            .{ .free = 7 },
            .{ .free = 8 },
            .{ .free = 9 },
        };

        var r = trace_mod.Recorder.begin(gpa);
        defer r.deinit();
        var refs: [10]trace_mod.Ref = undefined;
        for (steps) |st| switch (st) {
            .ask => |a| refs[a.id] = try r.ask(a.len, false, false),
            .free => |id| r.free(refs[id]),
        };
        var tr = try r.end();
        defer tr.deinit();

        const raw = try need(gpa, &tr, default_alignment);
        const cap = withNarrowHeadroom(raw, default_alignment).scratch;
        const band_limit = std.mem.alignBackward(u64, cap / 8, default_alignment);
        const small_limit = @min(@as(u64, 4 << 20), band_limit);

        var f: Fit = .{};
        defer f.deinit(gpa);
        var placed: [10][2]u64 = undefined;
        const hot_mark: u64 = (1 << 32) | 1;
        var level: u32 = 1;
        for (steps) |st| switch (st) {
            .ask => |a| {
                const got = try f.takePreferColdBand(gpa, a.len, hot_mark, cap, small_limit, band_limit);
                placed[a.id] = .{ got.at, got.at + a.len };
                try testing.expect(got.at + a.len <= cap);
                try testing.expect(f.narrowHigh() <= cap);
            },
            .free => |id| {
                level += 1;
                try f.give(gpa, placed[id][0], placed[id][1], (@as(u64, 1) << 32) | level);
            },
        };
        try testing.expectEqual(raw.scratch, f.high);
        try testing.expectEqual(@as(u64, 0), f.top);
        try testing.expectEqual(@as(u64, 0), f.cold.top);
    }
}

test "region: N392-01 randomized narrow placement parity across adversarial size profiles" {
    const gpa = testing.allocator;
    const mib: u64 = 1 << 20;
    const kib: u64 = 1 << 10;

    const SizeProfile = struct {
        sizes: []const u64,
        steps: usize,
        trials: usize,
    };
    const profiles = [_]SizeProfile{
        .{ .sizes = &.{ 4 * kib, 64 * kib, 512 * kib, 2 * mib, 4 * mib, 6 * mib, 16 * mib, 48 * mib }, .steps = 120, .trials = 500 },
        .{ .sizes = &.{ 4 * kib, 1 * mib, 3 * mib, 4 * mib, 4 * mib + 256, 5 * mib, 8 * mib, 20 * mib }, .steps = 100, .trials = 500 },
        .{ .sizes = &.{ 256, 4 * kib, 64 * kib, 256 * kib, 1 * mib, 2 * mib, 4 * mib, 8 * mib }, .steps = 80, .trials = 500 },
        .{ .sizes = &.{ 4 * kib, 256 * kib, 2 * mib, 4 * mib, 16 * mib, 64 * mib, 128 * mib, 256 * mib }, .steps = 100, .trials = 500 },
        .{ .sizes = &.{ 4 * kib, 512 * kib, 4 * mib, 32 * mib, 128 * mib, 384 * mib, 512 * mib }, .steps = 80, .trials = 400 },
    };

    var prng = std.Random.DefaultPrng.init(0xdead_beef_3920_0001);
    const rng = prng.random();

    const Ev = union(enum) { ask: struct { idx: usize, len: u64, pass_advance: bool }, free: struct { idx: usize, hot: bool } };
    var script: std.ArrayList(Ev) = .empty;
    defer script.deinit(gpa);
    var live_idx: std.ArrayList(usize) = .empty;
    defer live_idx.deinit(gpa);
    var live_allocs: std.ArrayList(StressLiveAlloc) = .empty;
    defer live_allocs.deinit(gpa);
    var ref_by_idx: std.ArrayList(trace_mod.Ref) = .empty;
    defer ref_by_idx.deinit(gpa);
    var placed_by_idx: std.ArrayList([2]u64) = .empty;
    defer placed_by_idx.deinit(gpa);
    var oracle: std.ArrayList(OracleSpan) = .empty;
    defer oracle.deinit(gpa);

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    for (profiles) |prof| {
        for (0..prof.trials) |trial_i| {
            // First trial of each profile uses the GPA directly (full leak check);
            // subsequent trials use the arena reset with retain_capacity.
            const inner_gpa: std.mem.Allocator = if (trial_i == 0) gpa else arena.allocator();
            if (trial_i != 0) _ = arena.reset(.retain_capacity);

            script.clearRetainingCapacity();
            live_idx.clearRetainingCapacity();
            ref_by_idx.clearRetainingCapacity();

            var r = trace_mod.Recorder.begin(inner_gpa);
            defer r.deinit();

            var next_idx: usize = 0;
            for (0..prof.steps) |_| {
                const do_free = live_idx.items.len > 0 and (live_idx.items.len >= 28 or rng.intRangeAtMost(u8, 0, 99) < 48);
                if (do_free) {
                    const pick = rng.uintLessThan(usize, live_idx.items.len);
                    const id = live_idx.swapRemove(pick);
                    r.free(ref_by_idx.items[id]);
                    try script.append(gpa, .{ .free = .{ .idx = id, .hot = rng.intRangeAtMost(u8, 0, 99) < 75 } });
                } else {
                    const len = prof.sizes[rng.uintLessThan(usize, prof.sizes.len)];
                    const ref = try r.ask(len, false, false);
                    try ref_by_idx.append(gpa, ref);
                    try live_idx.append(gpa, next_idx);
                    try script.append(gpa, .{ .ask = .{ .idx = next_idx, .len = len, .pass_advance = rng.intRangeAtMost(u8, 0, 99) < 8 } });
                    next_idx += 1;
                }
            }
            while (live_idx.items.len > 0) {
                const id = live_idx.pop().?;
                r.free(ref_by_idx.items[id]);
                try script.append(gpa, .{ .free = .{ .idx = id, .hot = true } });
            }

            var tr = try r.end();
            defer tr.deinit();

            const raw = try need(inner_gpa, &tr, default_alignment);
            const cap = withNarrowHeadroom(raw, default_alignment).scratch;
            if (cap == 0) continue;
            const band_limit = std.mem.alignBackward(u64, cap / 8, default_alignment);
            const small_limit = @min(@as(u64, 4 << 20), band_limit);

            var f: Fit = .{};
            defer f.deinit(inner_gpa);
            placed_by_idx.clearRetainingCapacity();
            try placed_by_idx.resize(gpa, next_idx);
            live_allocs.clearRetainingCapacity();
            oracle.clearRetainingCapacity();

            var pass_seq: u64 = 1;
            var level: u32 = 1;
            for (script.items, 0..) |ev, step_i| switch (ev) {
                .ask => |a| {
                    if (a.pass_advance) {
                        pass_seq += 1;
                        level = 1;
                    }
                    const hot_mark = (pass_seq << 32) | 1;
                    const aligned = std.mem.alignForward(u64, @max(a.len, 1), default_alignment);
                    const got = try f.takePreferColdBand(inner_gpa, aligned, hot_mark, cap, small_limit, band_limit);
                    const reach = got.at + aligned;
                    try testing.expect(reach <= cap);
                    try testing.expect(f.narrowHigh() <= cap);
                    const min_expected_mark = try oracleMaxAndConsume(&oracle, gpa, got.at, reach);
                    try testing.expect(got.mark >= min_expected_mark);
                    placed_by_idx.items[a.idx] = .{ got.at, reach };
                    try live_allocs.append(gpa, .{ .lo = got.at, .hi = reach, .mark = 0, .ref = 0 });
                    if (step_i % 32 == 0) try assertFitInvariants(&f, live_allocs.items, cap);
                },
                .free => |fr| {
                    const rng_pair = placed_by_idx.items[fr.idx];
                    for (live_allocs.items, 0..) |lr, li| {
                        if (lr.lo == rng_pair[0] and lr.hi == rng_pair[1]) {
                            _ = live_allocs.swapRemove(li);
                            break;
                        }
                    }
                    level += 1;
                    const mark: u64 = if (fr.hot) ((pass_seq << 32) | level) else (((pass_seq -| 1) << 32) | 1);
                    try f.give(inner_gpa, rng_pair[0], rng_pair[1], mark);
                    try oracle.append(gpa, .{ .lo = rng_pair[0], .hi = rng_pair[1], .mark = mark });
                },
            };
            try testing.expectEqual(raw.scratch, f.high);
            try assertFitInvariants(&f, live_allocs.items, cap);
            try testing.expectEqual(@as(u64, 0), f.top);
            try testing.expectEqual(@as(u64, 0), f.cold.top);
        }
    }
}

test "region: Fit.take skips the gap scan once len is past the longest gap, and give raises the bound again" {
    const gpa = testing.allocator;
    var f: Fit = .{};
    defer f.deinit(gpa);
    // Two pages live, the middle one given back: one 4096-byte gap, so the bound is 4096.
    const a = f.take(4096);
    const b = f.take(4096);
    const c = f.take(4096);
    _ = .{ a, c };
    try f.give(gpa, b.at, b.at + 4096, 3);
    try testing.expectEqual(@as(u64, 4096), f.max_gap_len);
    try testing.expectEqual(@as(usize, 1), f.gaps.items.len);

    // A longer ask cannot fit the gap: it lands on the top without the scan, which leaves the (still exact) bound alone.
    const big = f.take(8192);
    try testing.expectEqual(@as(u64, 3 * 4096), big.at);
    try testing.expectEqual(@as(u64, 4096), f.max_gap_len);
    try testing.expectEqual(@as(usize, 1), f.gaps.items.len);

    // An ask the gap holds scans it and takes it, carrying its mark: the fast path never skips a gap that holds `len`.
    const small = f.take(4096);
    try testing.expectEqual(b.at, small.at);
    try testing.expectEqual(@as(u64, 3), small.mark);
    try testing.expectEqual(@as(usize, 0), f.gaps.items.len);

    // Giving a bigger region back raises the bound, so the next ask of that size scans again and takes it.
    try f.give(gpa, big.at, big.at + 8192, 5);
    try testing.expectEqual(@as(u64, 8192), f.max_gap_len);
    const again = f.take(8192);
    try testing.expectEqual(big.at, again.at);
    try testing.expectEqual(@as(u64, 5), again.mark);
}

test "region: Fit.give finds a diverted shadow by band_at, and reset drops the index with the shadows" {
    const gpa = testing.allocator;
    const cap: u64 = 4096;
    const page: u64 = 512;
    const band: u64 = 3 * page;
    const hot: u64 = 10;
    // Freed below `hot`, so the cold band's bytes read cold again and a later small ask can divert into them.
    const cool: u64 = 1;
    var f: Fit = .{};
    defer f.deinit(gpa);

    // A diversion needs a hot primary slot: take three pages and give them back hot, so the next three small asks
    // find hot primary gaps and divert into the cold band; each holds its primary shadow at its own offset.
    const prim = [_]Fit.Taken{ f.take(page), f.take(page), f.take(page) };
    for (prim) |pr| try f.give(gpa, pr.at, pr.at + page, hot);
    var cold: [3]Fit.Taken = undefined;
    for (&cold) |*p| p.* = try f.takePreferColdBand(gpa, page, hot, cap, page, band);
    try testing.expectEqual(@as(usize, 3), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 3), f.cold.shadow_at.count());
    for (f.cold.shadows.items, 0..) |sh, i| try testing.expectEqual(i, f.cold.shadow_at.get(sh.band_at).?);

    // Freeing the middle one finds its shadow in one probe, releasing both its cold bytes and its primary slot.
    try f.give(gpa, cold[1].at, cold[1].at + page, cool);
    try testing.expectEqual(@as(usize, 2), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 2), f.cold.shadow_at.count());
    try testing.expect(f.cold.shadow_at.get(cold[1].at) == null);
    // The shadow that moved into the freed slot is still found at its own offset.
    for (f.cold.shadows.items, 0..) |sh, i| try testing.expectEqual(i, f.cold.shadow_at.get(sh.band_at).?);

    // Freeing the rest empties both the list and the index.
    try f.give(gpa, cold[0].at, cold[0].at + page, cool);
    try f.give(gpa, cold[2].at, cold[2].at + page, cool);
    try testing.expectEqual(@as(usize, 0), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 0), f.cold.shadow_at.count());

    // `reset` empties the index with the lists and keeps their capacity.
    _ = try f.takePreferColdBand(gpa, page, hot, cap, page, band);
    try testing.expectEqual(@as(usize, 1), f.cold.shadow_at.count());
    f.reset();
    try testing.expectEqual(@as(usize, 0), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 0), f.cold.shadow_at.count());
    try testing.expectEqual(@as(u64, 0), f.max_gap_len);
    try testing.expect(f.cold.shadows.capacity > 0);
}

test "region: Fit.untake on overflowing primary never destroys a live cold-band shadow at the same offset" {
    const gpa = testing.allocator;
    const cap: u64 = 4096;
    const band_limit: u64 = 512;
    const small_limit: u64 = 512;
    const hot: u64 = 10;

    var f: Fit = .{};
    defer f.deinit(gpa);

    // 1. Live primary A = [0, 3072), then B = [3072, 3584) freed hot.
    const a_blk = try f.takePreferColdBand(gpa, 3072, hot, cap, small_limit, band_limit);
    const b_blk = try f.takePreferColdBand(gpa, 512, hot, cap, small_limit, band_limit);
    try testing.expectEqual(@as(u64, 0), a_blk.at);
    try testing.expectEqual(@as(u64, 3072), b_blk.at);
    try f.give(gpa, b_blk.at, b_blk.at + 512, hot + 5);

    // 2. Small hot ask S reserves primary shadow [3072, 3584) and diverts to cold band [3584, 4096).
    const s_blk = try f.takePreferColdBand(gpa, 512, hot, cap, small_limit, band_limit);
    try testing.expectEqual(@as(u64, 3584), s_blk.at);
    try testing.expectEqual(@as(u64, 0), s_blk.mark);
    try testing.expectEqual(@as(usize, 1), f.cold.shadows.items.len);
    try testing.expectEqual(@as(u64, 4096), f.narrowHigh());

    // 3. Unplanned overflowing primary ask X lands at [3584, 4096) (same offset as live S!) with narrowHigh() = 4608 > cap.
    const prev = f;
    const x_blk = try f.takePreferColdBand(gpa, 512, hot, cap, small_limit, band_limit);
    try testing.expectEqual(@as(u64, 3584), x_blk.at);
    try testing.expect(f.narrowHigh() > cap);

    // 4. untake(X) must undo ONLY primary X without touching live S's shadow or inserting a bogus primary gap.
    f.untake(gpa, x_blk.at, 512, x_blk.mark, prev);
    try testing.expectEqual(@as(usize, 1), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 0), f.gaps.items.len);
    try testing.expectEqual(@as(u64, 3584), f.top);
    try testing.expectEqual(@as(u64, 512), f.cold.top);
    try testing.expectEqual(@as(u64, 4096), f.narrowHigh());

    // 5. Freeing live S afterwards cleanly releases both cold band and primary shadow.
    try f.give(gpa, s_blk.at, s_blk.at + 512, hot + 1);
    try testing.expectEqual(@as(usize, 0), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 0), f.gaps.items.len);
    try testing.expectEqual(@as(u64, 3072), f.top);
    try testing.expectEqual(@as(u64, 0), f.cold.top);

    // 6. untake on a diverted cold-band allocation also rolls back both cold and primary cleanly.
    const prev2 = f;
    const s2 = try f.takePreferColdBand(gpa, 512, hot, cap, small_limit, band_limit);
    try testing.expectEqual(@as(u64, 3584), s2.at);
    try testing.expectEqual(@as(usize, 1), f.cold.shadows.items.len);
    f.untake(gpa, s2.at, 512, s2.mark, prev2);
    try testing.expectEqual(@as(usize, 0), f.cold.shadows.items.len);
    try testing.expectEqual(@as(usize, 0), f.gaps.items.len);
    try testing.expectEqual(@as(u64, 3072), f.top);
    try testing.expectEqual(@as(u64, 0), f.cold.top);

    try f.give(gpa, a_blk.at, a_blk.at + 3072, hot + 2);
    try testing.expectEqual(@as(u64, 0), f.top);
    try testing.expectEqual(@as(usize, 0), f.gaps.items.len);
}

test "region: Walk flat places tracks mixed scratch, host, and external asks across reuse and waits" {
    const gpa = testing.allocator;
    const page: u64 = 4096;
    var r = trace_mod.Recorder.begin(gpa);
    defer r.deinit();

    // External ask never touches scratch or host, and its free is ignored cleanly.
    const ext = try r.ask(8 * page, false, true);
    // Two scratch asks (a = 2p, b = 3p) plus a host ask (h = 1p).
    const a = try r.ask(2 * page, false, false);
    const h0 = try r.ask(page, true, false);
    const b = try r.ask(3 * page, false, false);
    // Free a, allocate c = 2p (reuses a's gap without growing high water), then free external + b + h0.
    r.free(a);
    const c = try r.ask(2 * page, false, false);
    r.free(ext);
    r.free(h0);
    try r.wait();
    // After wait with h0 dead, h1 reuses host offset 0.
    const h1 = try r.ask(page, true, false);
    r.free(b);
    r.free(c);
    r.free(h1);

    var tr = try r.end();
    defer tr.deinit();

    const got = try need(gpa, &tr, page);
    try testing.expectEqual(5 * page, got.scratch);
    try testing.expectEqual(page, got.host);

    // Split band places small scratch asks (<= 2p) in band and large asks (> 2p) in low.
    const split = try needSplit(gpa, &tr, page, 0, 2 * page);
    try testing.expectEqual(3 * page, split.low);
    try testing.expectEqual(2 * page, split.band);
    try testing.expectEqual(5 * page, split.scratch);
    try testing.expectEqual(page, split.host);
}

test "plan_region: Fit.untake under allocator OOM unwinds cold.gaps branch 2b without aliasing" {
    const gpa = testing.allocator;
    const cap = 8192;
    const len = 256;
    var f: Fit = .{
        .top_mark = 3,
        .top_mark_hi = 2 * len,
        .high = 2 * len,
        .cold = .{
            .cap = cap,
            .top = 2 * len,
            .top_mark = 1,
            .top_mark_lo = 2 * len,
            .top_mark_hi = 3 * len,
            .high = 3 * len,
            .max_gap_len = len,
        },
    };
    defer f.deinit(gpa);
    f.cold.gaps = try .initCapacity(gpa, 2);
    f.cold.gaps.appendAssumeCapacity(.{ .lo = 0, .hi = len, .mark = 3 });

    const prev = f;
    const taken = try f.takePreferColdBand(gpa, len, 1, cap, len, cap / 8);
    try testing.expectEqual(cap - 4 * len, taken.at);
    try testing.expectEqual(f.cold.gaps.capacity, f.cold.gaps.items.len);

    var oom = testing.FailingAllocator.init(gpa, .{ .fail_index = 0, .resize_fail_index = 0 });
    f.untake(oom.allocator(), taken.at, len, taken.mark, prev);
    try testing.expectEqual(prev.cold.top, f.cold.top);
    for (f.cold.gaps.items) |gap| try testing.expect(gap.hi < f.cold.top);

    // At mark 2 the skipped range is cold. A stale gap would hand out the same bytes as the next top bump.
    const a = try f.takePreferColdBand(gpa, len, 2, cap, len, cap / 8);
    const b = try f.takePreferColdBand(gpa, len, 2, cap, len, cap / 8);
    try testing.expect(a.at + len <= b.at or b.at + len <= a.at);
}
