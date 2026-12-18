//! Shared Cooler dry-probe driver, dry-warm stage runner, two-fill parity verifier, token-id probe fillers, and region-need folding.
//!
//! Pure host tier for unit tests via parameterized `DryMakesGuardFor` / `DryStageFor`; production
//! `DryMakesGuard`, `DryStage`, and `runDryPasses` bind lazily to `../core.zig`.
const std = @import("std");
const log = @import("../../log.zig");
const core = @import("../core.zig");
const plan = @import("plan_api.zig");
const plan_trace = @import("plan_trace.zig");
const region = @import("plan_region.zig");
const expectError = @import("../../test_expect.zig").expectError;

/// Resets `rec` for reuse across dry passes without freeing retained backing capacity.
pub fn resetRecorder(rec: *plan.Recorder) void {
    rec.reset();
}

/// Single source of truth for whether a Cooler load may run dry PSO discovery under `core.dry_makes = true`
/// instead of executing real GPU warmup forwards.
pub fn dryWarmEligible(is_stream: bool, has_plan: bool, sealed: bool, tp_on: bool, session_off: bool) bool {
    return is_stream and has_plan and !sealed and !tp_on and session_off;
}

/// Convenience wrapper over `dryWarmEligible` reading `core.sealed` and `plan.current().mode == .off`.
pub fn dryWarmEligibleNow(is_stream: bool, has_plan: bool, tp_on: bool) bool {
    return dryWarmEligible(is_stream, has_plan, core.isSealed(), tp_on, plan.current().mode == .off);
}

/// Parameterized RAII guard enabling `Core.dry_makes = true` and restoring the prior value on `end()`.
/// Host-tier unit tests parameterize over a mock `Core`; production code uses `DryMakesGuard`.
pub fn DryMakesGuardFor(comptime Core: type) type {
    return struct {
        prev: bool,

        pub fn begin() @This() {
            const prev = if (@hasDecl(Core, "setDryMakes")) Core.setDryMakes(true) else blk: {
                const p = Core.dry_makes;
                Core.dry_makes = true;
                break :blk p;
            };
            return .{ .prev = prev };
        }

        pub fn end(self: @This()) void {
            if (@hasDecl(Core, "setDryMakes")) {
                _ = Core.setDryMakes(self.prev);
            } else {
                Core.dry_makes = self.prev;
            }
        }
    };
}

/// Production RAII guard enabling `core.dry_makes = true` for dry PSO discovery and restoring the prior value on exit.
pub const DryMakesGuard = DryMakesGuardFor(core);

/// Parameterized reusable dry-warm stage runner: owns one `plan.Recorder` across passes/stages and drives
/// a fresh per-stage `plan.Driver` across every reachable `plan.choose` branch under `Core.dry_makes = true`,
/// resetting `rec` cleanly between passes without `rec.end()` `PlanEscape` validation or trace copies.
/// Host-tier unit tests parameterize over a mock `Core`; production code uses `DryStage`.
pub fn DryStageFor(comptime Core: type) type {
    return struct {
        const Self = @This();

        gpa: std.mem.Allocator,
        rec: plan.Recorder,

        pub fn init(gpa: std.mem.Allocator) Self {
            return .{
                .gpa = gpa,
                .rec = plan.Recorder.begin(gpa),
            };
        }

        pub fn deinit(self: *Self) void {
            self.rec.deinit();
            self.* = undefined;
        }

        /// Executes one dry recording pass under `driver` and `fill`, reusing `self.rec` without
        /// `rec.end()` `PlanEscape` overhead. Leaves `Core.dry_makes` untouched.
        pub fn recordOne(
            self: *Self,
            driver: *plan.Driver,
            fill: Core.Fill,
            ctx: anytype,
            comptime body: anytype,
        ) !void {
            self.rec.reset();
            try Core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &self.rec);
            defer Core.endRecording() catch {};
            try body(ctx);
            if (self.rec.oom) return error.OutOfMemory;
        }

        /// Runs `body(ctx)` across every reachable `plan.choose` branch under `Core.dry_makes = true`
        /// with `.zeros` dry fill. Returns the number of passes executed.
        pub fn run(self: *Self, ctx: anytype, comptime body: anytype) !usize {
            return self.runFill(.zeros, ctx, body);
        }

        /// Same as `run`, with an explicit dry-readback `fill` (`.zeros` or `.ramp`).
        pub fn runFill(self: *Self, fill: Core.Fill, ctx: anytype, comptime body: anytype) !usize {
            const dry = DryMakesGuardFor(Core).begin();
            defer dry.end();
            var driver: plan.Driver = .{ .gpa = self.gpa };
            defer driver.deinit();
            var passes: usize = 0;
            while (true) {
                try self.recordOne(&driver, fill, ctx, body);
                passes += 1;
                if (!try driver.next()) break;
            }
            return passes;
        }

        /// Runs `pass_fn(ctx, self, &driver)` across every reachable `plan.choose` branch under
        /// `Core.dry_makes = true` when each pass requires pre-recording setup (e.g. seeding dry
        /// state via a separate `prep_stage.recordOne`) before calling `stage.recordOne(driver, ...)`.
        /// Returns the number of passes executed.
        pub fn runDriven(self: *Self, ctx: anytype, comptime pass_fn: anytype) !usize {
            const dry = DryMakesGuardFor(Core).begin();
            defer dry.end();
            var driver: plan.Driver = .{ .gpa = self.gpa };
            defer driver.deinit();
            var passes: usize = 0;
            while (true) {
                try pass_fn(ctx, self, &driver);
                passes += 1;
                if (!try driver.next()) break;
            }
            return passes;
        }
    };
}

/// Production reusable dry-warm stage runner bound to `tensor/core.zig`.
pub const DryStage = DryStageFor(core);

/// Parameterized one-shot dry-warm pass runner for host-tier unit tests.
pub fn runDryPassesWith(
    comptime Core: type,
    gpa: std.mem.Allocator,
    ctx: anytype,
    comptime body: anytype,
) !usize {
    var stage = DryStageFor(Core).init(gpa);
    defer stage.deinit();
    return stage.run(ctx, body);
}

/// One-shot convenience wrapper around `DryStage`: runs `body(ctx)` across every reachable
/// `plan.choose` branch under `core.dry_makes = true` without `rec.end()` `PlanEscape` overhead.
/// Returns the number of passes executed.
pub fn runDryPasses(
    gpa: std.mem.Allocator,
    ctx: anytype,
    comptime body: anytype,
) !usize {
    return runDryPassesWith(core, gpa, ctx, body);
}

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
            const prev = plan.current().*;
            plan.current().* = .{ .mode = .dry, .recorder = &rec, .driver = driver };
            defer plan.current().* = prev;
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
    try expectError(error.OutOfMemory, recordPasses(t.allocator, Ctx{ .fail_on = 1, .calls = &fail_calls }, recordOne));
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
            const prev = plan.current().*;
            plan.current().* = .{ .mode = .dry, .recorder = &rec, .driver = driver };
            defer plan.current().* = prev;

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
    try expectError(error.ProbeDataSteers, recordChecked(t.allocator, Seed.zero, Seed.ramp, &mm, Mode.size_steers, recordSeeded));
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
    try expectError(error.ProbeDataSteers, recordChecked(t.allocator, Seed.zero, Seed.ramp, &mm, Mode.branch_steers, recordSeeded));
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

test "probe_driver: DryMakesGuard restores dry_makes on normal, nested, and error returns" {
    const t = std.testing;
    const MockCore = struct {
        pub var dry_makes: bool = false;
    };
    const Guard = DryMakesGuardFor(MockCore);

    MockCore.dry_makes = false;
    {
        const g = Guard.begin();
        defer g.end();
        try t.expect(MockCore.dry_makes);
        // Nested guard restores true while outer guard is still active.
        {
            const inner = Guard.begin();
            defer inner.end();
            try t.expect(MockCore.dry_makes);
        }
        try t.expect(MockCore.dry_makes);
    }
    try t.expect(!MockCore.dry_makes);

    // Error unwind path restores prior value cleanly (from false and from true).
    const failUnderGuard = struct {
        fn f() !void {
            const g = Guard.begin();
            defer g.end();
            if (!MockCore.dry_makes) return error.TestUnexpectedResult;
            return error.OutOfMemory;
        }
    }.f;

    MockCore.dry_makes = false;
    try expectError(error.OutOfMemory, failUnderGuard());
    try t.expect(!MockCore.dry_makes);

    MockCore.dry_makes = true;
    defer MockCore.dry_makes = false;
    try expectError(error.OutOfMemory, failUnderGuard());
    try t.expect(MockCore.dry_makes);
}

test "probe_driver: DryStage and runDryPasses explore every choose arm, skip PlanEscape, and restore dry_makes on error" {
    const t = std.testing;
    const MockCore = struct {
        pub const Fill = enum { zeros, ramp };
        pub const How = union(enum) {
            real,
            dry: struct { driver: *plan.Driver, fill: Fill = .zeros },
        };

        pub var dry_makes: bool = false;
        pub var begin_calls: usize = 0;
        pub var end_calls: usize = 0;
        pub var last_fill: Fill = .zeros;

        pub fn beginRecording(how: How, rec: *plan.Recorder) !void {
            begin_calls += 1;
            switch (how) {
                .real => plan.current().* = .{ .mode = .real, .recorder = rec },
                .dry => |d| {
                    last_fill = d.fill;
                    plan.current().* = .{ .mode = .dry, .recorder = rec, .driver = d.driver };
                },
            }
        }

        pub fn endRecording() !void {
            end_calls += 1;
            plan.current().* = .{};
        }
    };

    const Route = enum { hit, spill, union_pool };
    const Ctx = struct {
        seen: *std.AutoHashMapUnmanaged([2]u8, void),
        fail_on: ?usize = null,
        oom_on: ?usize = null,
        calls: *usize,
    };

    // 1. Explores nested choices, skips rec.end() PlanEscape (deliberately leaves an unfreed ask),
    //    and restores dry_makes + session cleanly.
    var seen: std.AutoHashMapUnmanaged([2]u8, void) = .empty;
    defer seen.deinit(t.allocator);
    var calls: usize = 0;
    MockCore.dry_makes = false;
    MockCore.begin_calls = 0;
    MockCore.end_calls = 0;

    const passes = try runDryPassesWith(MockCore, t.allocator, Ctx{ .seen = &seen, .calls = &calls }, struct {
        fn run(c: Ctx) !void {
            if (!MockCore.dry_makes) return error.TestUnexpectedResult;
            c.calls.* += 1;
            // Intentionally allocate without freeing to prove no PlanEscape validation overhead runs.
            _ = try plan.current().recorder.?.ask(1024, false, false);
            const arm = plan.choose(@src(), bool, false);
            const r: u8 = if (arm) @backingInt(plan.choose(@src(), Route, .hit)) else 9;
            try c.seen.put(t.allocator, .{ @intFromBool(arm), r }, {});
        }
    }.run);

    try t.expectEqual(@as(usize, 4), passes);
    try t.expectEqual(@as(usize, 4), calls);
    try t.expectEqual(@as(usize, 4), MockCore.begin_calls);
    try t.expectEqual(@as(usize, 4), MockCore.end_calls);
    try t.expect(!MockCore.dry_makes);
    try t.expectEqual(plan.Mode.off, plan.current().mode);
    for ([_][2]u8{ .{ 0, 9 }, .{ 1, 0 }, .{ 1, 1 }, .{ 1, 2 } }) |want| {
        try t.expect(seen.contains(want));
    }

    // 2. Body error mid-sweep calls endRecording and restores dry_makes.
    var err_calls: usize = 0;
    try expectError(error.TestExpectedError, runDryPassesWith(MockCore, t.allocator, Ctx{
        .seen = &seen,
        .fail_on = 1,
        .calls = &err_calls,
    }, struct {
        fn run(c: Ctx) !void {
            const idx = c.calls.*;
            c.calls.* += 1;
            _ = plan.choose(@src(), bool, false);
            if (c.fail_on) |fo| if (idx == fo) return error.TestExpectedError;
        }
    }.run));
    try t.expectEqual(@as(usize, 2), err_calls);
    try t.expectEqual(MockCore.begin_calls, MockCore.end_calls);
    try t.expect(!MockCore.dry_makes);
    try t.expectEqual(plan.Mode.off, plan.current().mode);

    // 3. Recorder OOM flag propagates as error.OutOfMemory and restores dry_makes.
    var oom_calls: usize = 0;
    try expectError(error.OutOfMemory, runDryPassesWith(MockCore, t.allocator, Ctx{
        .seen = &seen,
        .oom_on = 0,
        .calls = &oom_calls,
    }, struct {
        fn run(c: Ctx) !void {
            c.calls.* += 1;
            plan.current().recorder.?.oom = true;
        }
    }.run));
    try t.expectEqual(@as(usize, 1), oom_calls);
    try t.expectEqual(MockCore.begin_calls, MockCore.end_calls);
    try t.expect(!MockCore.dry_makes);

    // 4. DryStage.runDriven drives pre-recording setup + recordOne across branches and preserves fill.
    var stage = DryStageFor(MockCore).init(t.allocator);
    defer stage.deinit();
    var prep_count: usize = 0;
    const driven_passes = try stage.runDriven(&prep_count, struct {
        fn pass(pc: *usize, st: *DryStageFor(MockCore), driver: *plan.Driver) !void {
            pc.* += 1;
            try st.recordOne(driver, .ramp, pc, struct {
                fn body(_: *usize) !void {
                    _ = plan.choose(@src(), bool, false);
                }
            }.body);
        }
    }.pass);
    try t.expectEqual(@as(usize, 2), driven_passes);
    try t.expectEqual(@as(usize, 2), prep_count);
    try t.expectEqual(MockCore.Fill.ramp, MockCore.last_fill);
    try t.expect(!MockCore.dry_makes);
    try t.expectEqual(plan.Mode.off, plan.current().mode);
}

test "probe_driver: dryWarmEligible requires stream, plan, unsealed, non-TP, and off session" {
    const t = std.testing;
    try t.expect(dryWarmEligible(true, true, false, false, true));
    try t.expect(!dryWarmEligible(false, true, false, false, true));
    try t.expect(!dryWarmEligible(true, false, false, false, true));
    try t.expect(!dryWarmEligible(true, true, true, false, true));
    try t.expect(!dryWarmEligible(true, true, false, true, true));
    try t.expect(!dryWarmEligible(true, true, false, false, false));

    const was_sealed = core.sealed;
    const prev_session = plan.current().*;
    defer {
        core.sealed = was_sealed;
        plan.current().* = prev_session;
    }
    core.sealed = false;
    plan.current().* = .{ .mode = .off };
    try t.expect(dryWarmEligibleNow(true, true, false));
    try t.expect(!dryWarmEligibleNow(false, true, false));
    try t.expect(!dryWarmEligibleNow(true, false, false));
    try t.expect(!dryWarmEligibleNow(true, true, true));

    core.sealed = true;
    try t.expect(!dryWarmEligibleNow(true, true, false));
    core.sealed = false;

    plan.current().* = .{ .mode = .dry };
    try t.expect(!dryWarmEligibleNow(true, true, false));
    plan.current().* = .{ .mode = .narrow };
    try t.expect(!dryWarmEligibleNow(true, true, false));
}
