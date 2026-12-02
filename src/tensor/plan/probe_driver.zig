//! Shared Cooler dry-probe driver, two-fill parity verifier, token-id probe fillers, and region-need folding.
//!
//! Pure host tier: zero MLX imports.
const std = @import("std");
const log = @import("../../log.zig");
const plan = @import("plan_api.zig");
const plan_trace = @import("plan_trace.zig");
const region = @import("plan_region.zig");

/// Input token pattern used across two-fill dry-probe parity sweeps.
pub const Ids = enum { zeros, spread };

/// Fills `ids` with either all zeroes (`.zeros`) or deterministic non-image spread tokens
/// `(i * stride + 3) % vocab` (`.spread`), skipping `image_id` when non-zero.
pub fn fillSpreadIds(ids: []u32, kind: Ids, vocab: u32, image_id: u32, stride: usize) void {
    const v_mod: u32 = @max(vocab, 2);
    switch (kind) {
        .zeros => @memset(ids, 0),
        .spread => for (ids, 0..) |*id, i| {
            var tok: u32 = @intCast((i * stride + 3) % v_mod);
            if (image_id != 0 and tok == image_id) tok = (tok + 1) % v_mod;
            id.* = tok;
        },
    }
}

/// Logs a two-fill dry-probe mismatch (`ProbeDataSteers`) under `log_tag`.
pub fn logDataSteers(log_tag: []const u8, rows: usize, n: usize, mm: Mismatch) void {
    switch (mm) {
        .pass_count => |pc| log.err("{s} a forward of {d} rows at {d} records {d} passes over one input and {d} over another: its data steers a choice no `plan.choose` declares\n", .{ log_tag, rows, n, pc.first, pc.second }),
        .trace => |tr| log.err("{s} a forward of {d} rows at {d} records two shapes over two inputs (pass {d}, {t} at {d}: {d} B against {d} B): its data steers a size no `plan.bound` declares\n", .{ log_tag, rows, n, tr.pass, tr.diff.what, tr.diff.at, tr.first_bytes, tr.second_bytes }),
    }
}

/// Owned traces produced by driving one dry probe across every reachable `plan.choose` branch.
pub const Passes = struct {
    gpa: std.mem.Allocator,
    traces: []plan_trace.Trace,

    pub fn deinit(p: *Passes) void {
        for (p.traces) |*t| t.deinit();
        p.gpa.free(p.traces);
        p.* = undefined;
    }
};

/// First structural mismatch observed between two dry-probe runs under different data fills/seeds.
pub const Mismatch = union(enum) {
    pass_count: struct { first: usize, second: usize },
    trace: struct {
        pass: usize,
        diff: plan_trace.Difference,
        first_bytes: u64,
        second_bytes: u64,
    },
};

/// Cached worst-case wide-region demand keyed by chunk width (rows).
pub const WideCache = std.AutoHashMapUnmanaged(usize, region.Need);

/// Runs `record_one(ctx, gpa, driver)` repeatedly until `driver.next()` returns false,
/// collecting every reachable branch's trace and freeing partial traces on any error.
pub fn recordPasses(
    gpa: std.mem.Allocator,
    ctx: anytype,
    comptime record_one: anytype,
) !Passes {
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    var list: std.ArrayList(plan_trace.Trace) = .empty;
    errdefer {
        for (list.items) |*t| t.deinit();
        list.deinit(gpa);
    }
    while (true) {
        var tr = try record_one(ctx, gpa, &driver);
        list.append(gpa, tr) catch |e| {
            tr.deinit();
            return e;
        };
        if (!try driver.next()) break;
    }
    return .{ .gpa = gpa, .traces = try list.toOwnedSlice(gpa) };
}

/// Compares two `Passes` recorded under different dry fills/seeds. Returns null when every pass
/// has identical trace shape, ask sizes, lifetimes, dispatch levels, and wait points.
pub fn firstPassesDifference(first: *const Passes, second: *const Passes) ?Mismatch {
    if (first.traces.len != second.traces.len) {
        return .{ .pass_count = .{ .first = first.traces.len, .second = second.traces.len } };
    }
    for (first.traces, second.traces, 0..) |a, b, pass| {
        if (plan_trace.firstDifference(a.view(), b.view())) |d| {
            const first_bytes: u64 = if (d.what == .asks and d.at < a.asks.len) a.asks[d.at].bytes else 0;
            const second_bytes: u64 = if (d.what == .asks and d.at < b.asks.len) b.asks[d.at].bytes else 0;
            return .{ .trace = .{
                .pass = pass,
                .diff = d,
                .first_bytes = first_bytes,
                .second_bytes = second_bytes,
            } };
        }
    }
    return null;
}

fn SeedRunner(comptime Inner: type, comptime Seed: type, comptime record_one: anytype) type {
    return struct {
        inner: Inner,
        seed: Seed,

        fn run(self: @This(), gpa: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            return record_one(self.inner, gpa, self.seed, driver);
        }
    };
}

/// Records `record_one(ctx, gpa, seed, driver)` twice (`first_seed` vs `second_seed`) across all
/// `plan.Driver` branches and verifies exact two-fill trace parity. On mismatch, writes details
/// into `mismatch_out` (if non-null) and returns `error.ProbeDataSteers`.
pub fn recordChecked(
    gpa: std.mem.Allocator,
    first_seed: anytype,
    second_seed: anytype,
    mismatch_out: ?*Mismatch,
    ctx: anytype,
    comptime record_one: anytype,
) !Passes {
    const First = SeedRunner(@TypeOf(ctx), @TypeOf(first_seed), record_one);
    const Second = SeedRunner(@TypeOf(ctx), @TypeOf(second_seed), record_one);
    var first = try recordPasses(gpa, First{ .inner = ctx, .seed = first_seed }, First.run);
    errdefer first.deinit();
    var second = try recordPasses(gpa, Second{ .inner = ctx, .seed = second_seed }, Second.run);
    defer second.deinit();
    if (firstPassesDifference(&first, &second)) |mm| {
        if (mismatch_out) |out| out.* = mm;
        return error.ProbeDataSteers;
    }
    return first;
}

/// Folds every trace's guarded `(scratch, host)` region need in `passes` into `target.*`.
pub fn foldNeed(
    gpa: std.mem.Allocator,
    target: *region.Need,
    passes: *const Passes,
    alignment: u64,
    guard: u64,
) !void {
    return foldNeedSplit(gpa, target, passes, alignment, guard, 0);
}

/// `foldNeed` for wide executions begun with `band_limit` (`region.Split`).
pub fn foldNeedSplit(
    gpa: std.mem.Allocator,
    target: *region.Need,
    passes: *const Passes,
    alignment: u64,
    guard: u64,
    band_limit: u64,
) !void {
    for (passes.traces) |*tr| {
        target.* = target.*.max(try region.needSplit(gpa, tr, alignment, guard, band_limit));
    }
}

test "probe_driver: recordPasses explores all driver branches and cleans up on error" {
    const t = std.testing;
    const Ctx = struct {
        fail_on: ?usize = null,
        calls: *usize,
    };
    const recordOne = struct {
        fn f(ctx: Ctx, gpa: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            const call_idx = ctx.calls.*;
            ctx.calls.* += 1;
            if (ctx.fail_on) |fo| if (call_idx == fo) return error.OutOfMemory;
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            const prev = plan.session;
            plan.session = .{ .mode = .dry, .recorder = &rec, .driver = driver };
            defer plan.session = prev;
            const take_big = plan.choose(@src(), bool, false);
            const r = try rec.ask(if (take_big) 4096 else 1024, false, false);
            rec.free(r);
            return rec.end();
        }
    }.f;

    var calls: usize = 0;
    var passes = try recordPasses(t.allocator, Ctx{ .calls = &calls }, recordOne);
    defer passes.deinit();
    try t.expectEqual(@as(usize, 2), passes.traces.len);
    try t.expectEqual(@as(usize, 2), calls);

    var need: region.Need = .{};
    try foldNeed(t.allocator, &need, &passes, region.default_alignment, 0);
    try t.expectEqual(@as(u64, 4096), need.scratch);
    try t.expectEqual(@as(u64, 0), need.host);

    // Mid-sweep failure frees earlier traces without leaking.
    var fail_calls: usize = 0;
    try t.expectError(error.OutOfMemory, recordPasses(t.allocator, Ctx{ .fail_on = 1, .calls = &fail_calls }, recordOne));
    try t.expectEqual(@as(usize, 2), fail_calls);
}

test "probe_driver: recordChecked passes identical fills and reports pass_count and ask-size mismatches" {
    const t = std.testing;
    const Mode = enum { same, size_steers, branch_steers };
    const Seed = enum { zero, ramp };

    const recordSeeded = struct {
        fn f(mode: Mode, gpa: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            const prev = plan.session;
            plan.session = .{ .mode = .dry, .recorder = &rec, .driver = driver };
            defer plan.session = prev;

            const arm = plan.choose(@src(), bool, false);
            if (mode == .branch_steers and seed == .ramp and arm) {
                _ = plan.choose(@src(), bool, false);
            }
            const bytes: u64 = if (mode == .size_steers and seed == .ramp and arm)
                8192
            else if (arm)
                2048
            else
                512;
            const r = try rec.ask(bytes, false, false);
            rec.free(r);
            return rec.end();
        }
    }.f;

    // 1. Identical traces across two fills succeed.
    var mm: Mismatch = undefined;
    var ok = try recordChecked(t.allocator, Seed.zero, Seed.ramp, &mm, Mode.same, recordSeeded);
    defer ok.deinit();
    try t.expectEqual(@as(usize, 2), ok.traces.len);

    // 2. Data-dependent ask size fails with exact `Mismatch.trace` byte pair.
    try t.expectError(error.ProbeDataSteers, recordChecked(t.allocator, Seed.zero, Seed.ramp, &mm, Mode.size_steers, recordSeeded));
    switch (mm) {
        .trace => |tr| {
            try t.expectEqual(@as(usize, 1), tr.pass);
            try t.expectEqual(.asks, tr.diff.what);
            try t.expectEqual(@as(usize, 0), tr.diff.at);
            try t.expectEqual(@as(u64, 2048), tr.first_bytes);
            try t.expectEqual(@as(u64, 8192), tr.second_bytes);
        },
        else => return error.TestUnexpectedResult,
    }

    // 3. Data-dependent branching fails with exact `Mismatch.pass_count`.
    try t.expectError(error.ProbeDataSteers, recordChecked(t.allocator, Seed.zero, Seed.ramp, &mm, Mode.branch_steers, recordSeeded));
    switch (mm) {
        .pass_count => |pc| {
            try t.expectEqual(@as(usize, 2), pc.first);
            try t.expectEqual(@as(usize, 3), pc.second);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "probe_driver: fillSpreadIds handles zeros, spread stride, and skips image_id" {
    const t = std.testing;
    var ids: [5]u32 = @splat(99);
    fillSpreadIds(&ids, .zeros, 100, 3, 7919);
    try t.expectEqualSlices(u32, &.{ 0, 0, 0, 0, 0 }, &ids);

    fillSpreadIds(&ids, .spread, 10, 3, 7);
    // raw: (0*7+3)%10=3 -> skipped to 4; (1*7+3)%10=0; (2*7+3)%10=7; (3*7+3)%10=4; (4*7+3)%10=1.
    try t.expectEqualSlices(u32, &.{ 4, 0, 7, 4, 1 }, &ids);
}
