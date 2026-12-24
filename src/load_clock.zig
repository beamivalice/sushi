//! Where a model load spends its wall time, phase by phase, printed once as the `[load]` line. A phase is timed
//! where it runs; one that cannot be separated stays in its parent (the build includes its view evals, the warm
//! forwards include MLX's own kernel compiles). A phase that holds others (`outer`) is charged what they were not,
//! so a millisecond is in one phase. Loads run on the inference thread, one at a time.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");

pub const Phases = struct {
    started: u64 = 0,
    running: bool = false,
    cpu_preload_ns: u64 = 0,
    catalog_ns: u64 = 0,
    headers_ns: u64 = 0,
    read_ns: u64 = 0,
    read_bytes: u64 = 0,
    build_ns: u64 = 0,
    plan_ns: u64 = 0,
    pipelines_ns: u64 = 0,
    compiled: u64 = 0,
    warm_ns: u64 = 0,
    wired_ns: u64 = 0,
    cache_ns: u64 = 0,
    total_ns: u64 = 0,
    /// Active nesting depth for `beginCatalog` so nested catalog helpers never double-count.
    catalog_depth: u32 = 0,

    fn countedNs(p: *const Phases) u64 {
        return p.cpu_preload_ns + p.catalog_ns + p.headers_ns + p.read_ns + p.build_ns + p.plan_ns + p.pipelines_ns + p.warm_ns + p.wired_ns + p.cache_ns;
    }

    /// What the phases leave uncounted: the load's own bookkeeping outside them.
    pub fn otherNs(p: *const Phases) u64 {
        return p.total_ns -| p.countedNs();
    }
};

pub const SharedState = struct {
    load: Phases = .{},
};
pub const state_cell = shared_cell.SharedOwned(.shared_cells, SharedState, "load_clock_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

const test_seam_cells = @import("test_seam_cells.zig");

pub fn now() u64 {
    if (comptime @import("build_options").test_seams) if (test_seam_cells.state().load_clock_now) |t| return t;
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

pub fn begin() void {
    shared().load = .{ .started = now(), .running = true };
}

pub fn end() void {
    const l = &shared().load;
    if (!l.running) return;
    l.total_ns = now() -| l.started;
    l.running = false;
    l.catalog_depth = 0;
}

pub const CatalogSpan = struct {
    t0: u64,
    active: bool,

    pub fn end(self: CatalogSpan) void {
        const l = &shared().load;
        if (!l.running or l.catalog_depth == 0) return;
        l.catalog_depth -= 1;
        if (self.active) l.catalog_ns += now() -| self.t0;
    }
};

/// Re-entrant pre-weight catalog / pack-scan timing span: only the outermost active span charges `catalog_ns`.
pub fn beginCatalog() CatalogSpan {
    const l = &shared().load;
    if (!l.running) return .{ .t0 = 0, .active = false };
    l.catalog_depth += 1;
    if (l.catalog_depth > 1) return .{ .t0 = 0, .active = false };
    return .{ .t0 = now(), .active = true };
}

pub fn cpuPreloadDone(t0: u64) void {
    const l = &shared().load;
    if (l.running) l.cpu_preload_ns += now() -| t0;
}

pub fn catalogDone(t0: u64) void {
    const l = &shared().load;
    if (l.running and l.catalog_depth == 0) l.catalog_ns += now() -| t0;
}

pub fn planDone(t0: u64) void {
    const l = &shared().load;
    if (l.running) l.plan_ns += now() -| t0;
}

pub fn headersDone(t0: u64) void {
    const l = &shared().load;
    if (l.running) l.headers_ns += now() -| t0;
}

pub fn readDone(t0: u64, bytes: u64) void {
    const l = &shared().load;
    if (!l.running) return;
    l.read_ns += now() -| t0;
    l.read_bytes += bytes;
}

pub fn wiredDone(t0: u64) void {
    const l = &shared().load;
    if (l.running) l.wired_ns += now() -| t0;
}

pub fn cacheDone(t0: u64) void {
    const l = &shared().load;
    if (l.running) l.cache_ns += now() -| t0;
}

/// Pipelines compiled outside a warm phase (such as trunk init), so an enclosing `Outer` (`buildDone`) excludes their
/// time and a later `outerWarmDone` starts from a clean post-init baseline.
pub fn pipelinesDone(pipelines_ns: u64, compiled: u64) void {
    const l = &shared().load;
    if (!l.running) return;
    l.pipelines_ns += pipelines_ns;
    l.compiled += compiled;
}

/// The start of a phase that holds others: what every phase had been charged when it began.
pub const Outer = struct {
    t0: u64,
    counted_ns: u64,
    pipelines_ns: u64,
    compiled: u64,

    /// The span since the start that no phase inside it took.
    fn ownNs(o: Outer) u64 {
        return (now() -| o.t0) -| (shared().load.countedNs() -| o.counted_ns);
    }
};

pub fn outer() Outer {
    const l = &shared().load;
    return .{ .t0 = now(), .counted_ns = l.countedNs(), .pipelines_ns = l.pipelines_ns, .compiled = l.compiled };
}

/// The trunk's construction, less the phases that ran inside it (an arch's kernel warm, a resident pack's expert read).
pub fn buildDone(o: Outer) void {
    const l = &shared().load;
    if (l.running) l.build_ns += o.ownNs();
}

/// The warm since `t0`; `pipelines_ns` of it went to making engine pipelines, `compiled` of them by a compiler.
pub fn warmDone(t0: u64, pipelines_ns: u64, compiled: u64) void {
    const l = &shared().load;
    if (!l.running) return;
    const span = now() -| t0;
    l.pipelines_ns += pipelines_ns;
    l.warm_ns += span -| pipelines_ns;
    l.compiled += compiled;
}

/// The load's whole warm, which holds an arch's own (`warmDone`): `pipelines_ns` and `compiled` are the span's totals,
/// and each is charged less what the warms inside it charged.
pub fn outerWarmDone(o: Outer, pipelines_ns: u64, compiled: u64) void {
    const l = &shared().load;
    if (!l.running) return;
    const own_pipelines = pipelines_ns -| (l.pipelines_ns -| o.pipelines_ns);
    const own_compiled = compiled -| (l.compiled -| o.compiled);
    l.warm_ns += o.ownNs() -| own_pipelines;
    l.pipelines_ns += own_pipelines;
    l.compiled += own_compiled;
}

fn ms(ns: u64) u64 {
    return ns / std.time.ns_per_ms;
}

pub fn line(buf: []u8, p: *const Phases) []const u8 {
    const gb = @as(f64, @floatFromInt(p.read_bytes)) / 1e9;
    const secs = @as(f64, @floatFromInt(p.read_ns)) / 1e9;
    return std.fmt.bufPrint(buf, "[load] cpu_preload {d} ms, catalog {d} ms, headers {d} ms, read {d} ms ({d:.1} GB, {d:.1} GB/s), build {d} ms, plan {d} ms, pipelines {d} ms (compiled {d}), warm forwards {d} ms, wired {d} ms, expert cache {d} ms, other {d} ms, total {d} ms", .{
        ms(p.cpu_preload_ns), ms(p.catalog_ns), ms(p.headers_ns), ms(p.read_ns), gb, if (secs > 0) gb / secs else 0,
        ms(p.build_ns),       ms(p.plan_ns),    ms(p.pipelines_ns), p.compiled,
        ms(p.warm_ns),        ms(p.wired_ns),   ms(p.cache_ns),   ms(p.otherNs()),
        ms(p.total_ns),
    }) catch buf[0..0];
}

const testing = std.testing;

test "a phase that holds others is charged what they were not: the build less the kernel warm and the expert read inside it, the load's warm less an arch's own" {
    const saved = shared().load;
    defer shared().load = saved;
    defer test_seam_cells.state().load_clock_now = null;
    const ms_ns = std.time.ns_per_ms;
    test_seam_cells.state().load_clock_now = 0;
    begin();
    // The build: 100 ms, of which an arch's kernel warm took 20 (5 of them making pipelines) and a resident
    // pack's expert read 30.
    const build = outer();
    test_seam_cells.state().load_clock_now = 10 * ms_ns;
    const kernel_warm = now();
    test_seam_cells.state().load_clock_now = 30 * ms_ns;
    warmDone(kernel_warm, 5 * ms_ns, 3);
    const read = now();
    test_seam_cells.state().load_clock_now = 60 * ms_ns;
    cacheDone(read);
    test_seam_cells.state().load_clock_now = 100 * ms_ns;
    buildDone(build);
    try testing.expectEqual(@as(u64, 50 * ms_ns), shared().load.build_ns);
    // The load's warm: 400 ms and 40 ms of pipelines in all, of which the arch's own warm inside it took 150 and 25.
    const warm = outer();
    test_seam_cells.state().load_clock_now = 150 * ms_ns;
    const arch_warm = now();
    test_seam_cells.state().load_clock_now = 300 * ms_ns;
    warmDone(arch_warm, 25 * ms_ns, 7);
    test_seam_cells.state().load_clock_now = 500 * ms_ns;
    outerWarmDone(warm, 40 * ms_ns, 9);
    test_seam_cells.state().load_clock_now = 520 * ms_ns;
    end();
    try testing.expectEqual(@as(u64, (5 + 40) * ms_ns), shared().load.pipelines_ns);
    try testing.expectEqual(@as(u64, (15 + 400 - 40) * ms_ns), shared().load.warm_ns);
    try testing.expectEqual(@as(u64, 3 + 9), shared().load.compiled);
    try testing.expectEqual(@as(u64, 30 * ms_ns), shared().load.cache_ns);
    // Every millisecond is in one phase: only the 20 ms after the warm is the load's own.
    try testing.expectEqual(@as(u64, 20 * ms_ns), shared().load.otherNs());
    try testing.expectEqual(@as(u64, 520 * ms_ns), shared().load.total_ns);
}

test "outer phase accounting saturates cleanly on non-monotonic test clocks" {
    const saved = shared().load;
    defer shared().load = saved;
    defer test_seam_cells.state().load_clock_now = null;
    const ms_ns = std.time.ns_per_ms;
    test_seam_cells.state().load_clock_now = 100 * ms_ns;
    begin();
    const o = outer();
    // Simulate a backward clock jump and an inner warm that reports more than outer totals.
    test_seam_cells.state().load_clock_now = 50 * ms_ns;
    headersDone(100 * ms_ns);
    readDone(100 * ms_ns, 0);
    wiredDone(100 * ms_ns);
    cacheDone(100 * ms_ns);
    warmDone(100 * ms_ns, 10 * ms_ns, 5);
    buildDone(o);
    outerWarmDone(o, 2 * ms_ns, 1);
    end();
    try testing.expectEqual(@as(u64, 10 * ms_ns), shared().load.pipelines_ns);
    try testing.expectEqual(@as(u64, 5), shared().load.compiled);
}

test "pipelinesDone in build keeps outerWarmDone from dropping warmServed pipelines" {
    const saved = shared().load;
    defer shared().load = saved;
    defer test_seam_cells.state().load_clock_now = null;
    const ms_ns = std.time.ns_per_ms;

    // Case 1: initTrunk compiles 4 pipelines, arch warmup compiles 6, warmServed/planLoad compile 3.
    test_seam_cells.state().load_clock_now = 0;
    begin();
    const build = outer();
    test_seam_cells.state().load_clock_now = 50 * ms_ns;
    pipelinesDone(10 * ms_ns, 4);
    buildDone(build);

    const warm = outer();
    test_seam_cells.state().load_clock_now = 150 * ms_ns;
    warmDone(50 * ms_ns, 20 * ms_ns, 6);
    test_seam_cells.state().load_clock_now = 200 * ms_ns;
    // Total pipelines compiled inside warmLoadWith is 6 (arch warmup) + 3 (warmServed/planLoad) = 9.
    outerWarmDone(warm, 35 * ms_ns, 9);
    end();
    try testing.expectEqual(@as(u64, 40 * ms_ns), shared().load.build_ns);
    try testing.expectEqual(@as(u64, 45 * ms_ns), shared().load.pipelines_ns);
    try testing.expectEqual(@as(u64, 115 * ms_ns), shared().load.warm_ns);
    try testing.expectEqual(@as(u64, 13), shared().load.compiled);
    try testing.expectEqual(@as(u64, 0), shared().load.otherNs());

    // Case 2: manifest skips arch warmup (0 pipelines), warmServed/planLoad still compile 3.
    test_seam_cells.state().load_clock_now = 0;
    begin();
    const build2 = outer();
    test_seam_cells.state().load_clock_now = 30 * ms_ns;
    pipelinesDone(8 * ms_ns, 4);
    buildDone(build2);

    const warm2 = outer();
    test_seam_cells.state().load_clock_now = 80 * ms_ns;
    outerWarmDone(warm2, 12 * ms_ns, 3);
    end();
    try testing.expectEqual(@as(u64, 22 * ms_ns), shared().load.build_ns);
    try testing.expectEqual(@as(u64, 20 * ms_ns), shared().load.pipelines_ns);
    try testing.expectEqual(@as(u64, 38 * ms_ns), shared().load.warm_ns);
    try testing.expectEqual(@as(u64, 7), shared().load.compiled);
    try testing.expectEqual(@as(u64, 0), shared().load.otherNs());
}

test "L6 telemetry: cpuPreloadDone accounts cpu_preload_ns separately from otherNs and formats in load line" {
    const saved = shared().load;
    defer shared().load = saved;
    defer test_seam_cells.state().load_clock_now = null;
    const ms_ns = std.time.ns_per_ms;

    test_seam_cells.state().load_clock_now = 0;
    begin();
    const t0 = now();
    test_seam_cells.state().load_clock_now = 45 * ms_ns;
    cpuPreloadDone(t0);
    test_seam_cells.state().load_clock_now = 100 * ms_ns;
    end();

    try testing.expectEqual(@as(u64, 45 * ms_ns), shared().load.cpu_preload_ns);
    try testing.expectEqual(@as(u64, 55 * ms_ns), shared().load.otherNs());
    var buf: [512]u8 = undefined;
    const text = line(&buf, &shared().load);
    try testing.expect(std.mem.indexOf(u8, text, "cpu_preload 45 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "other 55 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "total 100 ms") != null);
}
