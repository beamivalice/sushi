//! Site-based fault recording and sweep point generation shared by Cooler's pool/core fault
//! injectors and the `1.x` MLX facade.
//!
//! Tier 0 pure module: imports ONLY `std` (zero `mlx.zig`, zero `metal.zig`, zero `build_options`).
const std = @import("std");

/// TEST-ONLY: a fault's recording, for a sweep by site. While `list` is set, every call the fault counts appends its
/// site in call order and fails none; between a `disarm` and the next `arm` it notes nothing, as an armed fault counts
/// nothing. A site is the stack of the call, hashed over `frames` frames: from the call itself (`.leaf`), so each op
/// under each caller is a site, or from the sweep's root down (`.root`), so a site is where in the swept code the call
/// sits, `frames` calls deep, and the frames below are the units' own tests' to sweep.
pub const FaultSites = struct {
    list: ?*std.ArrayList(u64) = null,
    gpa: std.mem.Allocator = undefined,
    frames: usize = 4,
    from: enum { leaf, root } = .leaf,
    /// Each site's last call is armed too, not only its first: worth it where the run is short.
    lasts: bool = true,
    /// The return address of the sweep's root frame: a call's stack holds it just outside the swept code.
    root_ret: usize = 0,
    failed: bool = false,
    paused: bool = false,
    /// Armed by site (`armAt`): the call that fails is the target site's n-th, whatever order the run's calls come in.
    target: ?SitePoint = null,
    target_seen: u64 = 0,

    /// A site and which of its calls (from 1): a sweep's point where a run's call order is not the same every time.
    pub const SitePoint = struct {
        site: u64,
        n: u64,
        /// Every run reaches it: a point that does not fire is a run that made other calls than recorded.
        strict: bool = true,
    };

    pub fn armAt(self: *FaultSites, p: SitePoint) void {
        self.target = p;
        self.target_seen = 0;
    }

    /// What a fault does with a call: recording notes it; armed by site, the target's n-th call fails and any other
    /// passes; otherwise the fault's own count decides. One entry for both, so a call's site is the same stack either
    /// way.
    pub const Take = enum { count, noted, fail, pass };

    pub noinline fn take(self: *FaultSites) Take {
        if (self.list == null and self.target == null) return .count;
        if (self.list != null and self.paused) return .noted;
        // One walk, from one place in this frame, so recording and matching hash the same stack.
        const site = self.siteHere();
        if (self.list) |list| {
            list.append(self.gpa, site) catch {
                self.failed = true;
            };
            return .noted;
        }
        const t = self.target.?;
        if (site != t.site) return .pass;
        self.target_seen += 1;
        if (self.target_seen != t.n) return .pass;
        self.target = null;
        return .fail;
    }

    noinline fn siteHere(self: *const FaultSites) u64 {
        var addrs: [256]usize = undefined;
        const all = std.debug.captureCurrentStackTrace(.{}, &addrs).return_addresses;
        const st = switch (self.from) {
            .leaf => all[0..@min(self.frames, all.len)],
            .root => blk: {
                // The trampoline's own frame sits just inside the root's return address; the swept code inside that.
                const at = std.mem.indexOfScalar(usize, all, self.root_ret) orelse all.len;
                const below = at -| 1;
                break :blk all[below -| self.frames..below];
            },
        };
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(st));
    }

    /// A fault's `arm` while recording: calls count from here, as the armed fault's do.
    pub fn armed(self: *FaultSites) void {
        if (self.list) |l| l.clearRetainingCapacity();
        self.paused = false;
    }

    pub fn disarmed(self: *FaultSites) void {
        self.paused = true;
        self.target = null;
    }
};

/// A fault sweep's points: the call number (from 1) of the first and the last call of each distinct site in `sites`,
/// ascending. The first proves the site's unwinding; the last proves it again with all the run built before it held,
/// as a later prefill chunk or layer holds more than the first.
pub fn sweepPointsOf(gpa: std.mem.Allocator, sites: []const u64, lasts: bool) ![]u64 {
    var span: std.AutoArrayHashMapUnmanaged(u64, [2]u64) = .empty;
    defer span.deinit(gpa);
    for (sites, 1..) |site, k| {
        const g = try span.getOrPut(gpa, site);
        if (!g.found_existing) g.value_ptr.* = .{ k, k } else g.value_ptr[1] = k;
    }
    var points: std.ArrayList(u64) = .empty;
    errdefer points.deinit(gpa);
    for (span.values()) |ends| {
        try points.append(gpa, ends[0]);
        if (lasts and ends[1] != ends[0]) try points.append(gpa, ends[1]);
    }
    std.mem.sort(u64, points.items, {}, std.sort.asc(u64));
    return points.toOwnedSlice(gpa);
}

/// Records the calls `run(ctx)` makes through `rec` (from the leaf), none failed, twice, and returns each site's first
/// call and, with `rec.lasts`, its last, as site points for `armAt`. A site whose count the two runs agree on is
/// `strict`: its points must fire. One they do not (a speculative request's rounds follow its load's acceptance so far)
/// has its last at the fewer, and that point, or the first of a site one run never reached, may not fire.
pub fn sweepSites(gpa: std.mem.Allocator, rec: *FaultSites, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) ![]FaultSites.SitePoint {
    std.debug.assert(rec.from == .leaf);
    var counts: [2]std.AutoArrayHashMapUnmanaged(u64, u64) = .{ .empty, .empty };
    defer for (&counts) |*c| c.deinit(gpa);
    for (&counts) |*count| {
        var list: std.ArrayList(u64) = .empty;
        defer list.deinit(gpa);
        rec.* = .{ .list = &list, .gpa = gpa, .frames = rec.frames, .lasts = rec.lasts };
        const r = run(ctx);
        const failed = rec.failed;
        rec.* = .{ .frames = rec.frames, .lasts = rec.lasts };
        try r;
        if (failed) return error.OutOfMemory;
        for (list.items) |site| {
            const g = try count.getOrPut(gpa, site);
            g.value_ptr.* = if (g.found_existing) g.value_ptr.* + 1 else 1;
        }
    }
    var points: std.ArrayList(FaultSites.SitePoint) = .empty;
    errdefer points.deinit(gpa);
    for (counts, 0..) |count, i| {
        const other = counts[1 - i];
        var it = count.iterator();
        while (it.next()) |e| {
            const site = e.key_ptr.*;
            const theirs = other.get(site);
            if (i == 1 and theirs != null) continue; // Both runs reached it: the first pass took it.
            const n = @min(e.value_ptr.*, theirs orelse e.value_ptr.*);
            const strict = theirs == e.value_ptr.*;
            try points.append(gpa, .{ .site = site, .n = 1, .strict = theirs != null });
            if (rec.lasts and n > 1) try points.append(gpa, .{ .site = site, .n = n, .strict = strict });
        }
    }
    return points.toOwnedSlice(gpa);
}

/// Records the sites of the calls `run(ctx)` makes through `rec` (`mlx.fault.sites`, or the engine pool's
/// `fault.sites`), none failed, and returns their `sweepPointsOf`. `run` must make the same calls in the same order
/// each time; the sweep proves it, as every armed point must fire.
pub fn sweepPoints(gpa: std.mem.Allocator, rec: *FaultSites, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) ![]u64 {
    var list: std.ArrayList(u64) = .empty;
    defer list.deinit(gpa);
    const Root = struct {
        // A frame of its own whose return address marks, in every call's stack, where the swept code begins.
        noinline fn go(r: *FaultSites, list_: *std.ArrayList(u64), gpa_: std.mem.Allocator, c: @TypeOf(ctx)) anyerror!void {
            r.* = .{ .list = list_, .gpa = gpa_, .frames = r.frames, .from = r.from, .lasts = r.lasts, .root_ret = @returnAddress() };
            // Work after the call keeps it from being a tail call, which would take this frame off the stack.
            defer std.mem.doNotOptimizeAway(r.root_ret);
            return @call(.never_inline, run, .{c});
        }
    };
    const r = Root.go(rec, &list, gpa, ctx);
    const failed = rec.failed;
    rec.* = .{ .frames = rec.frames, .from = rec.from, .lasts = rec.lasts };
    try r;
    if (failed) return error.OutOfMemory;
    return sweepPointsOf(gpa, list.items, rec.lasts);
}
