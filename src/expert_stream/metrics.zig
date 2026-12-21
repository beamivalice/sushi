//! Pure MLX-free host-tier timing and telemetry types for expert streaming.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only `std`.
const std = @import("std");

pub const BREAKDOWN_EVERY: u64 = 64;

pub const RouteDetail = struct {
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    pub fn totalNs(self: RouteDetail) u64 {
        return self.build_ns +| self.x_wait_ns +| self.ids_wait_ns +| self.read_ns;
    }
};

pub const RouteClass = struct {
    layers: u32 = 0,
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    pub fn add(self: *RouteClass, detail: RouteDetail) void {
        self.layers += 1;
        self.build_ns +|= detail.build_ns;
        self.x_wait_ns +|= detail.x_wait_ns;
        self.ids_wait_ns +|= detail.ids_wait_ns;
        self.read_ns +|= detail.read_ns;
    }
};

pub const Breakdown = struct {
    forward: u64 = 0,
    rows: usize = 0,
    wall_ns: u64 = 0,
    route_ns: u64 = 0,
    fill_ns: u64 = 0,
    compute_ns: u64 = 0,
    fill_bytes: u64 = 0,
    hits: u64 = 0,
    union_members: u64 = 0,
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hosted_ns: u64 = 0,
    pf_hit: u64 = 0,
    pf_wasted: u64 = 0,
    pf_late: u64 = 0,
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    probe: bool = false,

    pub fn otherNs(self: Breakdown) u64 {
        const accounted = self.route_ns +| self.fill_ns +| self.compute_ns +| self.copy_ns;
        return if (self.wall_ns > accounted) self.wall_ns - accounted else 0;
    }
};

pub const LayerStats = struct {
    groups: u64 = 0,
    union_members: u64 = 0,
    /// Host copies between a grouped layer's cache and the union workspace, and the routes that took that path.
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    fill_bytes: u64 = 0,
    host_sync_ns: u64 = 0,
    /// Routes whose picks the host read before the experts ran.
    host_routes: u64 = 0,
    fill_ns: u64 = 0,
    /// Inference-thread wall time spent waiting on fills (including any overlapped or overshooting hosted ticks).
    fill_wait_ns: u64 = 0,
    compute_ns: u64 = 0,
    hosted_ns: u64 = 0,
    /// Prefetch claim outcomes this forward: routed experts already in cache thanks to a prefetch, prefetched
    /// experts no route wanted, and prefetches that landed after their layer routed.
    pf_hit: u64 = 0,
    pf_wasted: u64 = 0,
    pf_late: u64 = 0,
};

pub const Clock = struct {
    io: std.Io,
    start: std.Io.Timestamp,
    mark_ns: u64 = 0,

    pub fn init() Clock {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .start = std.Io.Timestamp.now(io, .boot) };
    }

    pub fn lap(self: *Clock) u64 {
        const cumulative: u64 = @intCast(self.start.untilNow(self.io, .boot).nanoseconds);
        const delta = cumulative - self.mark_ns;
        self.mark_ns = cumulative;
        return delta;
    }
};

test "expert metrics: RouteDetail, RouteClass, and Breakdown accumulate with saturation and floor otherNs at zero" {
    const t = std.testing;
    const d1 = RouteDetail{ .build_ns = 10, .x_wait_ns = 20, .ids_wait_ns = 30, .read_ns = 40 };
    try t.expectEqual(@as(u64, 100), d1.totalNs());

    const max = std.math.maxInt(u64);
    try t.expectEqual(max, (RouteDetail{ .build_ns = max, .read_ns = 5 }).totalNs());

    var cls: RouteClass = .{};
    cls.add(d1);
    cls.add(.{ .build_ns = 1, .x_wait_ns = 2, .ids_wait_ns = 3, .read_ns = 4 });
    try t.expectEqual(@as(u32, 2), cls.layers);
    try t.expectEqual(@as(u64, 11), cls.build_ns);
    try t.expectEqual(@as(u64, 22), cls.x_wait_ns);
    try t.expectEqual(@as(u64, 33), cls.ids_wait_ns);
    try t.expectEqual(@as(u64, 44), cls.read_ns);

    const normal = Breakdown{ .wall_ns = 500, .route_ns = 100, .fill_ns = 150, .compute_ns = 200, .copy_ns = 25 };
    try t.expectEqual(@as(u64, 25), normal.otherNs());

    const oversubscribed = Breakdown{ .wall_ns = 100, .route_ns = 80, .fill_ns = 50 };
    try t.expectEqual(@as(u64, 0), oversubscribed.otherNs());
}

test "expert metrics: Clock.lap returns monotonic non-negative deltas" {
    var clock = Clock.init();
    const a = clock.lap();
    const b = clock.lap();
    try std.testing.expect(clock.mark_ns >= a);
    try std.testing.expectEqual(clock.mark_ns, a + b);
}
