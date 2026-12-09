//! The Sushi Cooler contract's request fault sweeps: a request, a tick or joined rows failed or refused at each of their
//! sites leave the next request its tokens and the pool as it was. A step of its own beside
//! `cooler_requests_test.zig`'s; the runner and the shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const arch_handle = @import("arch/handle.zig");
const arch_sched = @import("arch/sched.zig");
const contract = @import("cooler_contract_test.zig");
const archSite = contract.archSite;
const Load = contract.Load;
const MixedTick = contract.MixedTick;
const Served = contract.Served;
const Sheet = contract.Sheet;
const eachArch = contract.eachArch;
const eachDraftingArch = contract.eachDraftingArch;
const eachResidency = contract.eachResidency;
const firstAsks = contract.firstAsks;
const greedy = contract.greedy;
const qwenTinyServed = contract.qwenTinyServed;

/// One served request through the scheduler without SSD prefix-cache disk flushing, for request fault sweeps that
/// test forward/tick unwinding rather than SSD persistence.
fn servedDraftsNoDisk(sv: *Served, prompt: []const u32, n: u32, sampling: @import("sampler.zig").SamplingParams, head: ?@import("generate.zig").MtpHeadRef, drafted: *u64) !std.ArrayList(u32) {
    const a = testing.allocator;
    const sch = &sv.sch;
    const scheduler = Served.scheduler;
    const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = sampling, .eos_token_ids = &.{}, .max_tokens = n, .enable_mtp = head != null, .mtp = head });
    defer {
        sch.complete(slot);
        sch.drainCleanupQueue();
    }
    _ = sch.pending.orderedRemove(0);
    scheduler.runPrefill(sch, slot) catch |e| {
        scheduler.failPrefill(slot, e);
        return e;
    };
    if (!scheduler.postPrefillTerminal(sch, slot)) {
        try sch.decoding.append(a, slot);
        var one = [_]*scheduler.Slot{slot};
        while (slot.joinsTick()) try scheduler.runDecodeTick(sch, &one);
        scheduler.cullDecoding(sch);
    }
    if (slot.error_code) |e| {
        if (!sv.quiet_failures) std.debug.print("cooler contract: the served request failed ({s})\n", .{e});
        return error.RequestFailed;
    }
    const g = slot.legacy_gen.?;
    drafted.* = g.mtp_drafted_tokens + g.drafter_stats.drafted;
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    try got.appendSlice(a, g.generated_ids.items);
    return got;
}

/// Two served requests decoded as rows of one tick through the scheduler without SSD prefix-cache disk flushing.
fn servedRowsNoDisk(sv: *Served, prompts: [2][]const u32, n: u32, mtp: bool, out: *[2]std.ArrayList(u32)) !void {
    const scheduler = @import("scheduler.zig");
    const a = testing.allocator;
    const sch = &sv.sch;
    var slots: [2]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer {
        for (slots[0..made]) |s| sch.complete(s);
        sch.drainCleanupQueue();
    }
    for (0..2) |i| {
        const head = if (mtp) @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
        slots[i] = try sch.submit(.{ .model = sv.entry, .prompt_ids = prompts[i], .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = n, .enable_mtp = mtp, .mtp = head });
        made += 1;
    }
    sch.pending.clearRetainingCapacity();
    var failed: ?anyerror = null;
    for (slots) |s| {
        scheduler.runPrefill(sch, s) catch |e| {
            failed = e;
            s.markError(@errorName(e));
        };
        if (!scheduler.postPrefillTerminal(sch, s)) try sch.decoding.append(a, s);
    }
    while (true) {
        var act: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (sch.decoding.items) |s| if (s.joinsTick()) {
            act[k] = s;
            k += 1;
        };
        if (k == 0) break;
        scheduler.runDecodeTick(sch, act[0..k]) catch |e| {
            failed = e;
            for (act[0..k]) |s| s.markError(@errorName(e));
        };
        scheduler.cullDecoding(sch);
    }
    scheduler.cullDecoding(sch);
    if (failed) |e| return e;
    for (slots) |s| if (s.error_code) |_| return error.RequestFailed;
    var filled: usize = 0;
    errdefer for (out[0..filled]) |*o| o.deinit(a);
    for (slots, 0..) |s, i| {
        out[i] = .empty;
        try out[i].appendSlice(a, s.legacy_gen.?.generated_ids.items);
        filled += 1;
    }
}

/// Records every checked MLX call site `run(ctx)` reaches in one clean pass.
fn recordMlxSites(a: std.mem.Allocator, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) ![]u64 {
    var list: std.ArrayList(u64) = .empty;
    errdefer list.deinit(a);
    mlx.fault.sites = .{ .list = &list, .gpa = a };
    const recorded = run(ctx);
    const unrecorded = mlx.fault.sites.failed;
    mlx.fault.sites = .{};
    try recorded;
    if (unrecorded) return error.OutOfMemory;
    return list.toOwnedSlice(a);
}

const CallPoint = struct { site: u64, k: u64 };

test "cooler contract: two served requests as rows say their solo tokens, and a rows tick refused at any pool buffer site the solo requests lack leaves the next rows theirs and the pool as it was" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var ld: Load = undefined;
            try ld.openLight(Q, dir, true);
            defer _ = ld.close();
            var sv: Served = undefined;
            try sv.initRamOnly(&ld, dir, 0);
            defer sv.deinit();
            var p1: [37]u32 = undefined;
            for (&p1, 0..) |*t, i| t.* = ids[(i * 3) % ids.len];
            const prompts = [2][]const u32{ ids, &p1 };
            var solo: [2]std.ArrayList(u32) = .{ .empty, .empty };
            defer for (&solo) |*s| s.deinit(a);
            for (0..2) |i| {
                var d: u64 = 0;
                solo[i] = try servedDraftsNoDisk(&sv, prompts[i], 6, .{ .temperature = 0 }, null, &d);
            }
            const Req = struct {
                sv: *Served,
                p: [2][]const u32,
                fn go(q: @This()) anyerror!void {
                    var o: [2]std.ArrayList(u32) = undefined;
                    try servedRowsNoDisk(q.sv, q.p, 6, false, &o);
                    for (&o) |*x| x.deinit(testing.allocator);
                }
            };
            var rows: [2]std.ArrayList(u32) = undefined;
            try servedRowsNoDisk(&sv, prompts, 6, false, &rows);
            for (&rows, 0..) |*x, i| {
                defer x.deinit(a);
                try testing.expectEqualSlices(u32, solo[i].items, x.items);
            }
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            const Solo = struct {
                sv: *Served,
                p: [2][]const u32,
                fn go(q: @This()) anyerror!void {
                    for (q.p) |p| {
                        var d: u64 = 0;
                        var got = try servedDraftsNoDisk(q.sv, p, 6, .{ .temperature = 0 }, null, &d);
                        got.deinit(testing.allocator);
                    }
                }
            };
            a.free(try firstAsks(a, &seen, Q, Solo{ .sv = &sv, .p = prompts }, Solo.go));
            const points = try firstAsks(a, &seen, Q, Req{ .sv = &sv, .p = prompts }, Req.go);
            defer a.free(points);
            const base = Sheet.now();
            for (points, 0..) |pt, at| {
                errdefer std.debug.print("cooler contract: rows point {d} of {d}\n", .{ at, points.len });
                mlx.engine.fault.armAt(pt);
                var o: [2]std.ArrayList(u32) = undefined;
                const r = servedRowsNoDisk(&sv, prompts, 6, false, &o);
                mlx.engine.fault.disarm();
                if (r) |_| {
                    for (&o, 0..) |*x, i| {
                        defer x.deinit(a);
                        try testing.expectEqualSlices(u32, solo[i].items, x.items);
                    }
                } else |_| {}
                try testing.expect(!mlx.errorPending());
                var o2: [2]std.ArrayList(u32) = undefined;
                try servedRowsNoDisk(&sv, prompts, 6, false, &o2);
                for (&o2, 0..) |*x, i| {
                    defer x.deinit(a);
                    try testing.expectEqualSlices(u32, solo[i].items, x.items);
                }
                const now = Sheet.now();
                try testing.expectEqual(base.in_use, now.in_use);
                try testing.expectEqual(@as(u32, 0), now.open);
            }
        }
    }.run);
}

test "cooler contract: speculative rows failed at any checked MLX call site their solo plain requests lack, at its first call or its last, leave the next rows their solo tokens and the pool as it was" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var ld: Load = undefined;
            try ld.openLight(Q, dir, true);
            defer _ = ld.close();
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                try @import("arch/handle.zig").warmVerify(&ld.config, ld.xfm, 3, ld.xfm.cache.config);
            }
            var sv: Served = undefined;
            try sv.initRamOnly(&ld, dir, 0);
            defer sv.deinit();
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            depth_bounds.active = .{ .min = 3, .max = 3 };
            var p1: [37]u32 = undefined;
            for (&p1, 0..) |*t, i| t.* = ids[(i * 3) % ids.len];
            const prompts = [2][]const u32{ ids[0..@min(ids.len, 23)], &p1 };
            var solo: [2]std.ArrayList(u32) = .{ .empty, .empty };
            defer for (&solo) |*s| s.deinit(a);
            for (0..2) |i| {
                var d: u64 = 0;
                solo[i] = try servedDraftsNoDisk(&sv, prompts[i], 6, .{ .temperature = 0 }, null, &d);
            }
            // Three tokens at depth 3 reach every distinct speculative MLX call site that six tokens do.
            const sweep_n: u32 = 3;
            const Rows = struct {
                sv: *Served,
                p: [2][]const u32,
                mtp: bool,
                fn go(q: @This()) anyerror!void {
                    var o: [2]std.ArrayList(u32) = undefined;
                    try servedRowsNoDisk(q.sv, q.p, sweep_n, q.mtp, &o);
                    for (&o) |*x| x.deinit(testing.allocator);
                }
            };
            // A site the plain rows reach is the plain request's sweep's; the speculative ones are swept here.
            defer mlx.fault.disarm();
            defer mlx.fault.sites = .{};
            const plain = try recordMlxSites(a, Rows{ .sv = &sv, .p = prompts, .mtp = false }, Rows.go);
            defer a.free(plain);
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            for (plain) |site| try seen.put(a, site, {});
            const all = try recordMlxSites(a, Rows{ .sv = &sv, .p = prompts, .mtp = true }, Rows.go);
            defer a.free(all);
            var points: std.ArrayList(CallPoint) = .empty;
            defer points.deinit(a);
            for (all, 1..) |site, k| {
                if (!(try seen.getOrPut(a, site)).found_existing) try points.append(a, .{ .site = site, .k = k });
            }
            sv.quiet_failures = true;
            const base = Sheet.now();
            for (points.items, 0..) |pt, at| {
                errdefer std.debug.print("cooler contract: speculative rows failed at MLX point {d} of {d} (call {d})\n", .{ at, points.items.len, pt.k });
                // Fast O(1) call-index arm avoids per-call stack unwinding; falls back to site-matching if call order shifts.
                mlx.fault.arm(pt.k);
                var o: [2]std.ArrayList(u32) = undefined;
                var r = servedRowsNoDisk(&sv, prompts, sweep_n, true, &o);
                var fired = mlx.fault.didFire();
                mlx.fault.disarm();
                if (!fired) {
                    if (r) |_| {
                        for (&o) |*x| x.deinit(a);
                    } else |_| {}
                    var msg: [256]u8 = undefined;
                    _ = mlx.takeError(&msg);
                    mlx.fault.arm(0);
                    mlx.fault.sites.armAt(.{ .site = pt.site, .n = 1, .strict = false });
                    r = servedRowsNoDisk(&sv, prompts, sweep_n, true, &o);
                    fired = mlx.fault.didFire();
                    mlx.fault.disarm();
                }
                if (r) |_| {
                    for (&o, 0..) |*x, i| {
                        defer x.deinit(a);
                        try testing.expectEqualSlices(u32, solo[i].items[0..sweep_n], x.items);
                    }
                } else |_| {}
                try testing.expect(fired);
                try testing.expect(!mlx.errorPending());
                // Check both rows' prefill and speculative decode recovery after every site; full 6-token check follows the sweep.
                var o2: [2]std.ArrayList(u32) = undefined;
                try servedRowsNoDisk(&sv, prompts, 2, true, &o2);
                for (&o2, 0..) |*x, i| {
                    defer x.deinit(a);
                    try testing.expectEqualSlices(u32, solo[i].items[0..2], x.items);
                }
                const now = Sheet.now();
                try testing.expectEqual(base.in_use, now.in_use);
                try testing.expectEqual(@as(u32, 0), now.open);
            }
            var final: [2]std.ArrayList(u32) = undefined;
            try servedRowsNoDisk(&sv, prompts, 6, true, &final);
            for (&final, 0..) |*x, i| {
                defer x.deinit(a);
                try testing.expectEqualSlices(u32, solo[i].items, x.items);
            }
            const now = Sheet.now();
            try testing.expectEqual(base.in_use, now.in_use);
            try testing.expectEqual(@as(u32, 0), now.open);
        }
    }.run);
}

/// Which units a tick fault cell builds: one drafting request in a unit of its own beside two joined plain rows, or a
/// joined unit that holds a drafting request beside a drafting request of its own.
const UnitShape = enum { alone, company };

/// A tick whose allocator refused once fails the requests of the unit that allocation reached, and no request of another.
fn unitFaultCell(comptime shape: UnitShape) fn (comptime type, []const u8, []const u32) anyerror!void {
    return struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            // A drafting request rides the joined rows in company on an arch that says so; it carries a penalty, which
            // ticks alone: no joined round takes it.
            const rides_rows = comptime @hasDecl(C, "drafting_rides_rows") and C.drafting_rides_rows;
            if (shape == .company and !rides_rows) return error.SkipZigTest;
            const a = testing.allocator;
            const scheduler = Served.scheduler;
            var ld: Load = undefined;
            try ld.prepare(C, dir, true);
            // The joined unit's rows: two for the alone shape, three for the company shape.
            if ((arch_sched.rowCap(&ld.config) orelse 1) < (if (shape == .company) 3 else 2)) {
                ld.config.deinit(a);
                return error.SkipZigTest;
            }
            try ld.loadLight(dir);
            defer _ = ld.close();
            // The bucket path: a planner's round is one unit over every row it plans.
            const planner = @import("mtp_group_planner.zig");
            const planner_was = planner.enabled_override;
            planner.enabled_override = false;
            defer planner.enabled_override = planner_was;
            var sv: Served = undefined;
            try sv.initRamOnly(&ld, dir, 0);
            defer sv.deinit();
            const sch = &sv.sch;
            const Req = struct { drafting: bool, own_unit: bool };
            const reqs = switch (shape) {
                .alone => [_]Req{ .{ .drafting = true, .own_unit = true }, .{ .drafting = false, .own_unit = false }, .{ .drafting = false, .own_unit = false } },
                .company => [_]Req{ .{ .drafting = true, .own_unit = true }, .{ .drafting = true, .own_unit = false }, .{ .drafting = false, .own_unit = false }, .{ .drafting = false, .own_unit = false } },
            };
            sch.queue_cap = reqs.len;
            var prompts: [reqs.len][40]u32 = undefined;
            for (&prompts, 0..) |*p, r| for (p, 0..) |*t, i| {
                t.* = ids[(i * (5 + 2 * r) + r + 1) % ids.len];
            };
            // The requests' own allocator, from their submit on (their generators keep it): refused once in a tick. It
            // lives past every tick, so a structure that kept it still reaches its child.
            var refuse: RefuseOnce = .{ .child = a };
            sch.allocator = refuse.allocator();
            defer sch.allocator = a;
            var asks: usize = 0;
            var k: usize = 0;
            var fired_n: usize = 0;
            var collateral: usize = 0;
            while (true) : (k += 1) {
                var slots: [reqs.len]*scheduler.Slot = undefined;
                for (&slots, reqs, 0..) |*slot, req, r| {
                    const head = if (req.drafting) @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
                    slot.* = try sch.submit(.{ .model = sv.entry, .prompt_ids = &prompts[r], .sampling = .{ .temperature = 0.0, .presence_penalty = if (req.own_unit and rides_rows) 0.5 else 0 }, .eos_token_ids = &.{}, .max_tokens = 24, .enable_mtp = req.drafting, .mtp = head });
                    for (sch.pending.items, 0..) |p, i| if (p == slot.*) {
                        _ = sch.pending.orderedRemove(i);
                        break;
                    };
                    scheduler.runPrefill(sch, slot.*) catch |e| scheduler.failPrefill(slot.*, e);
                    if (!scheduler.postPrefillTerminal(sch, slot.*)) try sch.decoding.append(a, slot.*);
                    // The cell builds the units it names: a drafting request rides the joined rows exactly when it is not
                    // the one asked to tick alone.
                    if (req.drafting) try testing.expectEqual(!req.own_unit and rides_rows, arch_sched.tickClass(slot.*) == .rows_company);
                }
                MixedTick.tick(sch);
                refuse.n = 0;
                refuse.fired = false;
                refuse.at = if (k == 0) std.math.maxInt(usize) else k - 1;
                MixedTick.tick(sch);
                refuse.at = std.math.maxInt(usize);
                if (k == 0) asks = refuse.n;
                var own_failed: usize = 0;
                var joined_failed: usize = 0;
                for (slots, reqs) |s, req| {
                    if (s.error_code == null) continue;
                    if (req.own_unit) own_failed += 1 else joined_failed += 1;
                }
                if (k == 0) try testing.expect(own_failed + joined_failed == 0);
                if (refuse.fired) fired_n += 1;
                if (refuse.fired and own_failed > 0 and joined_failed > 0) {
                    collateral += 1;
                    if (collateral <= 3) std.debug.print("allocation {d} of {d} refused in a tick: the own unit's requests failed {d}, the joined unit's {d}\n", .{ k - 1, asks, own_failed, joined_failed });
                }
                for (slots) |s| sch.complete(s);
                MixedTick.drain(sch);
                if (k > asks) break;
            }
            try testing.expect(fired_n > 0);
            try testing.expectEqual(@as(usize, 0), collateral);
        }
    }.run;
}

test "cooler contract: a tick unit failed by an error no latch explains fails its own requests only, not a drafting request or the joined rows beside it" {
    try eachArch(unitFaultCell(.alone));
}

test "cooler contract: a joined unit holding a drafting request, failed by an error no latch explains, fails its own requests only, not the drafting request of its own unit beside it" {
    try eachArch(unitFaultCell(.company));
}

test "cooler contract: a Cooler request failed at any of its checked MLX call sites leaves the engine as a whole request does, and the next says the same tokens" {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(testing.allocator);
    const S = struct {
        var sites: *std.AutoHashMapUnmanaged(u64, void) = undefined;
        var ran_hy4_stq: bool = false;
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            defer mlx.fault.disarm();
            if (std.c.getenv("HY4_STQ_TINY")) |p| if (std.mem.eql(u8, dir, std.mem.span(p))) {
                ran_hy4_stq = true;
            };
            const prompt = ids[0..@min(ids.len, 9)];
            var cooler: Load = undefined;
            try cooler.openLight(C, dir, true);
            defer _ = cooler.close();
            var want = try greedy(&cooler, prompt, 3);
            defer want.deinit(testing.allocator);
            {
                var again = try greedy(&cooler, prompt, 3);
                again.deinit(testing.allocator);
            }
            const base3 = Sheet.now();
            const Req = struct {
                ld: *Load,
                prompt: []const u32,
                fn go(r: @This()) anyerror!void {
                    var got = try greedy(r.ld, r.prompt, 3);
                    got.deinit(testing.allocator);
                }
            };
            // Each op under its callers fails once, at its first call, on the first fixture of the arch that reaches it.
            const list = try recordMlxSites(testing.allocator, Req{ .ld = &cooler, .prompt = prompt }, Req.go);
            defer testing.allocator.free(list);
            var points: std.ArrayList(u64) = .empty;
            defer points.deinit(testing.allocator);
            for (list, 1..) |site, k| {
                if (!(try sites.getOrPut(testing.allocator, archSite(C, site))).found_existing) try points.append(testing.allocator, k);
            }
            {
                var ref2 = try greedy(&cooler, prompt, 2);
                defer ref2.deinit(testing.allocator);
                try testing.expectEqualSlices(u32, want.items[0..2], ref2.items);
            }
            const base2 = Sheet.now();
            for (points.items) |k| {
                mlx.fault.arm(k);
                var faulted = greedy(&cooler, prompt, 3);
                mlx.fault.disarm();
                if (faulted) |*g| g.deinit(testing.allocator) else |_| {}
                if (!mlx.fault.didFire()) {
                    std.debug.print("cooler contract: the request's checked call {d} was never reached: a request makes other calls than the one recorded\n", .{k});
                    return error.TestUnexpectedResult;
                }
                var msg: [300]u8 = undefined;
                _ = mlx.takeError(&msg);
                // Check both prefill (past window) and first cached decode step at every site.
                var got = try greedy(&cooler, prompt, 2);
                defer got.deinit(testing.allocator);
                errdefer std.debug.print("cooler contract: a request failed at checked MLX call {d}\n", .{k});
                try testing.expectEqualSlices(u32, want.items[0..2], got.items);
                try testing.expectEqual(base2, Sheet.now());
            }
            var final = try greedy(&cooler, prompt, 3);
            defer final.deinit(testing.allocator);
            try testing.expectEqualSlices(u32, want.items, final.items);
            try testing.expectEqual(base3, Sheet.now());
        }
    };
    S.sites = &seen;
    S.ran_hy4_stq = false;
    try eachResidency(S.run);
    if (!S.ran_hy4_stq and contract.fixtureChosen(contract.selection(), "HY4_STQ_TINY")) {
        if (std.c.getenv("HY4_STQ_TINY") != null) {
            contract.servedOn("hy4flash", &.{"HY4_STQ_TINY"}, S.run) catch |e| if (e != error.SkipZigTest) return e;
        }
    }
}

/// An allocator that refuses its `at`-th allocation alone; every other call is its child's.
const RefuseOnce = struct {
    child: std.mem.Allocator,
    at: usize = std.math.maxInt(usize),
    n: usize = 0,
    fired: bool = false,

    fn allocator(self: *RefuseOnce) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *RefuseOnce = @ptrCast(@alignCast(ctx));
        defer self.n += 1;
        if (self.n == self.at) {
            self.fired = true;
            return null;
        }
        return self.child.rawAlloc(len, alignment, ra);
    }
    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *RefuseOnce = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(memory, alignment, new_len, ra);
    }
    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *RefuseOnce = @ptrCast(@alignCast(ctx));
        return self.child.rawRemap(memory, alignment, new_len, ra);
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *RefuseOnce = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ra);
    }
};

test "cooler contract: a served drafted request failed at any checked MLX call site its plain request lacks leaves the next drafted request its tokens and the pool as it was" {
    var shared_seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer shared_seen.deinit(testing.allocator);
    const S = struct {
        var seen: *std.AutoHashMapUnmanaged(u64, void) = undefined;
        var ran_dsv41_tiny: bool = false;
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            if (std.c.getenv("DSV41_TINY")) |p| if (std.mem.eql(u8, dir, std.mem.span(p))) {
                ran_dsv41_tiny = true;
            };
            var ld: contract.Load = undefined;
            try ld.openLight(C, dir, true);
            defer _ = ld.close();
            // A load with no drafter serves no drafted request.
            const head = @import("generate.zig").MtpHeadRef.fromModel(ld.xfm, true, null) orelse return error.SkipZigTest;
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            depth_bounds.active = .{ .min = 3, .max = 3 };
            var sv: contract.Served = undefined;
            try sv.initRamOnly(&ld, dir, 0);
            defer sv.deinit();
            const n = @min(ids.len, 12);
            const Req = struct {
                sv: *contract.Served,
                p: []const u32,
                head: ?@import("generate.zig").MtpHeadRef,
                fn go(q: @This()) anyerror!void {
                    var d: u64 = 0;
                    var got = try servedDraftsNoDisk(q.sv, q.p, 6, .{ .temperature = 0 }, q.head, &d);
                    got.deinit(testing.allocator);
                }
            };
            var d: u64 = 0;
            var want = try servedDraftsNoDisk(&sv, ids[0..n], 6, .{ .temperature = 0 }, head, &d);
            defer want.deinit(a);
            defer mlx.fault.disarm();
            defer mlx.fault.sites = .{};
            const plain = try recordMlxSites(a, Req{ .sv = &sv, .p = ids[0..n], .head = null }, Req.go);
            defer a.free(plain);
            for (plain) |site| try seen.put(a, archSite(C, site), {});
            const all = try recordMlxSites(a, Req{ .sv = &sv, .p = ids[0..n], .head = head }, Req.go);
            defer a.free(all);
            var points: std.ArrayList(CallPoint) = .empty;
            defer points.deinit(a);
            for (all, 1..) |site, k| {
                if (!(try seen.getOrPut(a, archSite(C, site))).found_existing) try points.append(a, .{ .site = site, .k = k });
            }
            // A cold 1-token prompt between: the next turn shares nothing with the failed one.
            const other = [_]u32{if (ids[0] == 1) 2 else 1};
            const base = Sheet.now();
            for (points.items, 0..) |pt, at| {
                sv.quiet_failures = true;
                mlx.fault.arm(pt.k);
                var fault_r = servedDraftsNoDisk(&sv, ids[0..n], 6, .{ .temperature = 0 }, head, &d);
                var fired = mlx.fault.didFire();
                mlx.fault.disarm();
                if (!fired) {
                    if (fault_r) |*g| g.deinit(a) else |_| {}
                    var tmp_said: [256]u8 = undefined;
                    _ = mlx.takeError(&tmp_said);
                    mlx.fault.arm(0);
                    mlx.fault.sites.armAt(.{ .site = pt.site, .n = 1, .strict = false });
                    fault_r = servedDraftsNoDisk(&sv, ids[0..n], 6, .{ .temperature = 0 }, head, &d);
                    fired = mlx.fault.didFire();
                    mlx.fault.disarm();
                }
                if (fault_r) |*g| g.deinit(a) else |_| {}
                var said: [256]u8 = undefined;
                _ = mlx.takeError(&said);
                sv.quiet_failures = false;
                errdefer std.debug.print("cooler contract: after the drafted request failed at MLX point {d} of {d} (call {d})\n", .{ at, points.items.len, pt.k });
                try testing.expect(fired);
                var cold = try servedDraftsNoDisk(&sv, &other, 1, .{ .temperature = 0 }, null, &d);
                cold.deinit(a);
                var again = try servedDraftsNoDisk(&sv, ids[0..n], 6, .{ .temperature = 0 }, head, &d);
                defer again.deinit(a);
                try testing.expectEqualSlices(u32, want.items, again.items);
                const now = Sheet.now();
                try testing.expectEqual(base.in_use, now.in_use);
                try testing.expectEqual(@as(u32, 0), now.open);
            }
        }
    };
    S.seen = &shared_seen;
    S.ran_dsv41_tiny = false;
    try eachDraftingArch(S.run);
    if (!S.ran_dsv41_tiny and contract.fixtureChosen(contract.selection(), "DSV41_TINY")) {
        if (std.c.getenv("DSV41_TINY") != null) {
            contract.servedOn("dsv41", &.{"DSV41_TINY"}, S.run) catch |e| if (e != error.SkipZigTest) return e;
        }
    }
}
