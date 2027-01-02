// Unit tests for src/billing/ledger.zig.
const std = @import("std");
const ledger_mod = @import("ledger.zig");
const expectError = @import("../test_expect.zig").expectError;
const Ledger = ledger_mod.Ledger;
const Line = ledger_mod.Line;
const ModelBill = ledger_mod.ModelBill;
const Refusal = ledger_mod.Refusal;
const RequestLease = ledger_mod.RequestLease;
const RequestTerms = ledger_mod.RequestTerms;
const Snapshot = ledger_mod.Snapshot;
const Verdict = ledger_mod.Verdict;
const contextFor = ledger_mod.contextFor;
const decide = ledger_mod.decide;
const freeRamBelowNeed = ledger_mod.freeRamBelowNeed;
const unseenBeside = ledger_mod.unseenBeside;
const writeJson = ledger_mod.writeJson;

test "the bill is the sum of its lines, and a reserve past the budget is refused with its numbers and changes nothing" {
    const t = std.testing;
    var l: Ledger = .{};
    try l.reserve(.weights, 1 << 40, null);
    l.release(.weights, 1 << 40);
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.arena, 150, null);
    try l.reserve(.state, 200, null);
    try t.expectEqual(@as(u64, 950), l.committed());
    try t.expectEqual(@as(u64, 50), l.room());
    var why: Refusal = undefined;
    try expectError(error.OverBudget, l.reserve(.state, 51, &why));
    try t.expectEqual(Refusal{ .line = .state, .asked = 51, .committed = 950, .budget = 1000 }, why);
    try t.expectEqual(@as(u64, 950), l.committed());
    try t.expectEqual(@as(u64, 200), l.of(.state));
    try l.reserve(.state, 50, null);
    const s = l.snapshot();
    var sum: u64 = 0;
    for (s.by_line) |b| sum += b;
    try t.expectEqual(s.committed, sum);
    try t.expectEqual(@as(u64, 250), s.of(.state));
}

test "reserves racing from several threads never pass the budget, and each one that was granted is counted" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000 * 7);
    var granted = std.atomic.Value(u64).init(0);
    const Worker = struct {
        fn run(ledger: *Ledger, count: *std.atomic.Value(u64)) void {
            for (0..500) |_| {
                ledger.reserve(.state, 7, null) catch continue;
                _ = count.fetchAdd(1, .acq_rel);
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, Worker.run, .{ &l, &granted });
    for (threads) |th| th.join();
    try t.expectEqual(@as(u64, 1000), granted.load(.acquire));
    try t.expectEqual(@as(u64, 7000), l.committed());
    try t.expectEqual(@as(u64, 7000), l.of(.state));
}

test "the ledger keeps the most it ever committed: a release lowers the sum, never the peak" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.state, 300, null);
    l.release(.state, 300);
    try t.expectEqual(@as(u64, 600), l.committed());
    try t.expectEqual(@as(u64, 900), l.peak());
    // Every way the sum rises moves it: a replace, a line set, a line replaced.
    l.replace(&.{}, .parked, 350);
    try t.expectEqual(@as(u64, 950), l.peak());
    try t.expect(l.setLine(.parked, 100));
    try t.expectEqual(@as(u64, 950), l.peak());
    try t.expect(l.setLine(.media, 280));
    try t.expectEqual(@as(u64, 980), l.peak());
    l.replaceLine(&.{.{ .media, 280 }}, .parked, 400);
    try t.expectEqual(@as(u64, 1000), l.committed());
    try t.expectEqual(@as(u64, 1000), l.peak());
    // A refused reserve commits nothing.
    try expectError(error.OverBudget, l.reserve(.state, 1, null));
    try t.expectEqual(@as(u64, 1000), l.peak());
}

fn lineSum(s: Snapshot) u64 {
    var tot: u64 = 0;
    for (s.by_line) |b| tot += b;
    return tot;
}

test "an over-release is clamped to what its line holds, never wrapping the sum, and is counted" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserveMany(&.{ .{ .weights, 600 }, .{ .state, 300 } }, null);
    try t.expectEqual(@as(u64, 900), l.committed());
    try t.expectEqual(@as(u64, 0), l.releaseUnderflows());

    // These three deliberate underflows warn in production.
    const previous_level = t.log_level;
    defer t.log_level = previous_level;
    t.log_level = .err;
    // Releasing past a line's own bytes gives back only those bytes: the sum never wraps toward 2^64.
    l.release(.state, 301);
    try t.expectEqual(@as(u64, 1), l.releaseUnderflows());
    try t.expectEqual(@as(u64, 0), l.of(.state));
    try t.expectEqual(@as(u64, 600), l.committed());
    try t.expectEqual(@as(u64, 600), lineSum(l.snapshot()));

    // Releasing a line that holds nothing changes nothing and is still counted.
    l.release(.media, 4096);
    try t.expectEqual(@as(u64, 2), l.releaseUnderflows());
    try t.expectEqual(@as(u64, 0), l.of(.media));
    try t.expectEqual(@as(u64, 600), l.committed());
    try t.expectEqual(@as(u64, 600), lineSum(l.snapshot()));

    // A release larger than the whole bill clamps to the line, and every line stays at or below its own bytes.
    l.release(.weights, std.math.maxInt(u64));
    try t.expectEqual(@as(u64, 3), l.releaseUnderflows());
    try t.expectEqual(@as(u64, 0), l.of(.weights));
    try t.expectEqual(@as(u64, 0), l.committed());
    try t.expectEqual(@as(u64, 0), lineSum(l.snapshot()));

    // An exact release is not an underflow.
    try l.reserve(.slots, 50, null);
    l.release(.slots, 50);
    try t.expectEqual(@as(u64, 3), l.releaseUnderflows());
    try t.expectEqual(@as(u64, 0), l.committed());
}

test "the model bill is the sum of its lines, committed whole or not at all" {
    const t = std.testing;
    const bill: ModelBill = .{ .weights = 600, .slots = 50, .static = 30, .pipelines = 5, .arena = 70, .host = 15, .margin = 10 };
    try t.expectEqual(@as(u64, 780), bill.sum());
    var l: Ledger = .{};
    l.setBudget(779);
    var why: Refusal = undefined;
    try expectError(error.OverBudget, bill.reserveOn(&l, &why));
    try t.expectEqual(@as(u64, 0), l.committed());
    for (std.enums.values(Line)) |line| try t.expectEqual(@as(u64, 0), l.of(line));
    l.setBudget(1000);
    try bill.reserveOn(&l, null);
    try t.expectEqual(@as(u64, 780), l.committed());
    try t.expectEqual(@as(u64, 600), l.of(.weights));
    try t.expectEqual(@as(u64, 70), l.of(.arena));
    try t.expectEqual(@as(u64, 15), l.of(.host));
    try t.expectEqual(@as(u64, 10), l.of(.margin));
}

test "the model bill carries the KV-offload slab on its own kv_slab line, symmetric with slots and never as pipelines" {
    const t = std.testing;
    const bill: ModelBill = .{ .weights = 600, .slots = 50, .kv_slab = 200, .static = 30, .pipelines = 5, .arena = 70, .host = 15, .margin = 10 };
    try t.expectEqual(@as(u64, 980), bill.sum());
    var l: Ledger = .{};
    l.setBudget(979);
    try expectError(error.OverBudget, bill.reserveOn(&l, null));
    try t.expectEqual(@as(u64, 0), l.of(.kv_slab));
    l.setBudget(1000);
    try bill.reserveOn(&l, null);
    try t.expectEqual(@as(u64, 200), l.of(.kv_slab));
    try t.expectEqual(@as(u64, 50), l.of(.slots));
    try t.expectEqual(@as(u64, 5), l.of(.pipelines));
    // A load's model bill (what its requests cannot take back) includes the slab pool.
    try t.expectEqual(@as(u64, 980), l.snapshot().modelBill());
}

test "the context is the room less the request's fixed terms over its rate a token, capped by the window, and a request at it fits" {
    const t = std.testing;
    const terms: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500 };
    try t.expectEqual(@as(u64, 100 * 7 + 4000), terms.at(7));
    // (10,000 - 4,000) / 100.
    try t.expectEqual(@as(u32, 60), contextFor(10_000, terms, 1 << 20));
    try t.expect(terms.at(contextFor(10_000, terms, 1 << 20)) <= 10_000);
    try t.expect(terms.at(contextFor(10_000, terms, 1 << 20) + 1) > 10_000);
    try t.expectEqual(@as(u32, 60), contextFor(10_099, terms, 1 << 20));
    try t.expectEqual(@as(u32, 32), contextFor(10_000, terms, 32));
    // Not one token beside the fixed terms.
    try t.expectEqual(@as(u32, 0), contextFor(4_099, terms, 1 << 20));
    try t.expectEqual(@as(u32, 0), contextFor(100, terms, 1 << 20));
    try t.expectEqual(@as(u32, std.math.maxInt(u32)), contextFor(std.math.maxInt(u64), .{ .per_token = 1 }, std.math.maxInt(u32)));
}

fn lineSnapshot(budget: u64, held: []const struct { Line, u64 }) Snapshot {
    var s: Snapshot = .{ .budget = budget, .committed = 0, .by_line = @splat(0) };
    for (held) |h| {
        s.by_line[@backingInt(h[0])] += h[1];
        s.committed += h[1];
    }
    return s;
}

test "admission decides on the ledger's lines: admit, release the parked state, wait behind the running requests, or refuse" {
    const t = std.testing;
    const idle = lineSnapshot(1000, &.{.{ .weights, 600 }});
    try t.expectEqual(Verdict.admit, decide(idle, 400));
    try t.expectEqual(Verdict.refuse, decide(idle, 401));
    const parked = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .parked, 300 } });
    try t.expectEqual(Verdict.admit, decide(parked, 100));
    try t.expectEqual(Verdict.release_parked, decide(parked, 101));
    try t.expectEqual(Verdict.release_parked, decide(parked, 400));
    try t.expectEqual(Verdict.refuse, decide(parked, 401));
    const running = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .state, 200 }, .{ .parked, 100 } });
    try t.expectEqual(Verdict.admit, decide(running, 100));
    try t.expectEqual(Verdict.release_parked, decide(running, 200));
    try t.expectEqual(Verdict.wait, decide(running, 201));
    try t.expectEqual(Verdict.wait, decide(running, 400));
    try t.expectEqual(Verdict.refuse, decide(running, 401));
    // A running image request's pixels are given back at its end beside its state: a wait counts both.
    const image = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .state, 200 }, .{ .media, 100 } });
    try t.expectEqual(Verdict.wait, decide(image, 350));
    try t.expectEqual(Verdict.refuse, decide(image, 401));
    try t.expectEqual(@as(u64, 400), image.roomAfter(.running));
    try t.expectEqual(@as(u64, 100), image.roomAfter(.parked));
    // A budget the model bill already passes refuses every request.
    try t.expectEqual(Verdict.refuse, decide(lineSnapshot(500, &.{.{ .weights, 600 }}), 0));
}

test "a load on the ledger holds its budget whole: a reading outside it counts what the engine does not show, less its parked state, and its own reading counts none of it" {
    const t = std.testing;
    var a: Ledger = .{};
    var b: Ledger = .{};
    defer a.letGo();
    defer b.letGo();
    const base = unseenBeside(null);
    a.setBudget(1000);
    try a.reserve(.weights, 600, null);
    a.holdWhole(550);
    try t.expectEqual(base + 450, unseenBeside(null));
    try t.expectEqual(base, unseenBeside(&a));
    b.setBudget(300);
    b.holdWhole(100);
    try t.expectEqual(base + 650, unseenBeside(null));
    try t.expectEqual(base + 200, unseenBeside(&a));
    try t.expectEqual(base + 450, unseenBeside(&b));
    // A request's end parks what its state holds, in the pool the active count reads.
    try a.reserve(.state, 300, null);
    a.replace(&.{.{ .state, 300 }}, .parked, 120);
    a.publish();
    try t.expectEqual(base + 330 + 200, unseenBeside(null));
    a.release(.parked, 120);
    a.publish();
    try t.expectEqual(base + 650, unseenBeside(null));
    a.letGo();
    try t.expectEqual(base + 200, unseenBeside(null));
}

test "free RAM check flags when instantaneous free RAM is below a request's reservation" {
    const t = std.testing;
    try t.expect(!freeRamBelowNeed(1000, 1000));
    try t.expect(freeRamBelowNeed(999, 1000));
    try t.expect(freeRamBelowNeed(0, 1));
    try t.expect(!freeRamBelowNeed(0, 0));
    try t.expect(!freeRamBelowNeed(std.math.maxInt(u64), 0));
}

test "a request's end puts what its state holds under another line in one step, past the budget only by bytes already held" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.parked, 100, null);
    try l.reserve(.state, 250, null);
    l.replace(&.{ .{ .state, 250 }, .{ .parked, 100 } }, .parked, 180);
    try t.expectEqual(@as(u64, 780), l.committed());
    try t.expectEqual(@as(u64, 0), l.of(.state));
    try t.expectEqual(@as(u64, 180), l.of(.parked));
    // Held past the budget: the line says so, and the next reserve is refused.
    l.replace(&.{.{ .parked, 180 }}, .parked, 450);
    try t.expectEqual(@as(u64, 1050), l.committed());
    try expectError(error.OverBudget, l.reserve(.state, 1, null));
}

test "the ledger's JSON lists every line, the budget and what is committed" {
    const t = std.testing;
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeJson(lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .arena, 70 }, .{ .parked, 30 } }), &w);
    try t.expectEqualStrings("{\"lines\":{\"weights\":600,\"slots\":0,\"kv_slab\":0,\"static\":0,\"pipelines\":0,\"arena\":70,\"margin\":0,\"state\":0,\"parked\":30,\"parked_host\":0,\"host\":0,\"media\":0,\"vision_attach\":0},\"budget\":1000,\"committed\":700}", w.buffered());
}

test "a request at the context its room gives fits the room, and one token more does not, whatever its terms and its copy's cap" {
    const t = std.testing;
    const per_tokens = [_]u64{ 1, 7, 100, 10_838, 1 << 20 };
    const fixeds = [_]u64{ 0, 3, 14_810_838 };
    const pointss = [_]u64{ 0, 5, 1_000_000 };
    const caps = [_]u64{ 0, 1, 4096, 1_073_741_824 };
    const persists = [_]u64{ 0, 1, 512, 4096 };
    const window: u32 = 1 << 30;
    for (per_tokens) |per_token| for (fixeds) |fixed| for (pointss) |points| for (caps) |cap| for (persists) |persist_from| {
        const terms: RequestTerms = .{
            .per_token = per_token,
            .fixed = fixed,
            .points = points,
            .copy_cap = cap,
            .persist_from = persist_from,
        };
        var room: u64 = 0;
        while (room < 1 << 36) : (room += room / 3 + 1) {
            const ctx = contextFor(room, terms, window);
            if (ctx == 0) {
                // Not even a request of one token: nothing fits, or it is the first that does not.
                try t.expect(room < terms.at(0) or terms.at(1) > room);
                continue;
            }
            try t.expect(terms.at(ctx) <= room);
            try t.expect(ctx == window or terms.at(@as(u64, ctx) + 1) > room);
        }
    };
    // Room for two caps: the state is the free room less one cap, (10,000 - 500 - 3,000 - 3,500) / 100.
    const capped: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500, .copy_cap = 3000 };
    try t.expectEqual(@as(u32, 30), contextFor(10_000, capped, window));
    // Short of two caps the copy is the state itself: 2 * 2,000 beside no points.
    try t.expectEqual(@as(u32, 20), contextFor(4_000, .{ .per_token = 100, .copy_cap = 3000 }, window));
    try t.expectEqual(@as(u32, 0), contextFor(capped.at(0) - 1, capped, window));
    // Below persist_from, points and copy_cap are omitted; at persist_from they engage cleanly.
    const gated: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500, .copy_cap = 3000, .persist_from = 512 };
    try t.expectEqual(@as(u64, 3500 + 100 * 134), gated.at(134));
    try t.expectEqual(@as(u64, 3500 + 100 * 511), gated.at(511));
    try t.expectEqual(@as(u64, 3500 + 100 * 512 + 500 + 3000), gated.at(512));
    try t.expectEqual(@as(u32, 511), contextFor(gated.at(512) - 1, gated, window));
    try t.expectEqual(@as(u32, 512), contextFor(gated.at(512), gated, window));
}

test "snapshot never observes a torn line sum or a mid-replace dip under concurrent replace, reserve and release" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(10_000);
    try l.reserve(.weights, 6_000, null);
    try l.reserve(.parked, 2_000, null);

    var stop = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u64).init(0);
    var dipped = std.atomic.Value(u64).init(0);

    const Writer = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (i < 50_000) : (i += 1) {
                const state_b: u64 = 1_500;
                ledger.reserve(.state, state_b, null) catch continue;
                // Swap (state + parked) -> parked of the same total 2_000: committed must NEVER dip below 8_000!
                ledger.replace(&.{ .{ .state, state_b }, .{ .parked, 2_000 } }, .parked, 2_000);
            }
            done.store(true, .release);
        }
    };
    const Reader = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), torn_out: *std.atomic.Value(u64), dipped_out: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                var sum: u64 = 0;
                for (s.by_line) |b| sum += b;
                if (sum != s.committed) _ = torn_out.fetchAdd(1, .monotonic);
                if (s.committed < 8_000) _ = dipped_out.fetchAdd(1, .monotonic);
            }
        }
    };

    const w = try std.Thread.spawn(.{}, Writer.run, .{ &l, &stop });
    var readers: [3]std.Thread = undefined;
    for (&readers) |*r| r.* = try std.Thread.spawn(.{}, Reader.run, .{ &l, &stop, &torn, &dipped });
    w.join();
    for (readers) |r| r.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    try t.expectEqual(@as(u64, 0), dipped.load(.acquire));
    try t.expectEqual(@as(u64, 8_000), l.committed());
    try t.expectEqual(@as(u64, 2_000), l.of(.parked));
}

test "concurrent setLine, replaceLine and publish never underflow total or global unseen_total" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);
    var l: Ledger = .{};
    l.setBudget(20_000);
    try l.reserve(.weights, 6_000, null);
    l.holdWhole(6_000);
    defer l.letGo();

    var stop = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u64).init(0);

    const Syncer = struct {
        fn run(ledger: *Ledger, done: *const std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (!done.load(.acquire)) : (i += 1) {
                const parked: u64 = (i % 5) * 500;
                _ = ledger.setLine(.parked, parked);
                ledger.publish();
            }
        }
    };
    const Requester = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            defer done.store(true, .release);
            var i: u64 = 0;
            while (i < 25_000) : (i += 1) {
                ledger.reserveMany(&.{ .{ .state, 1_500 }, .{ .media, 500 } }, null) catch continue;
                ledger.replaceLine(&.{ .{ .state, 1_500 }, .{ .media, 500 } }, .parked, (i % 4) * 500);
                ledger.publish();
            }
        }
    };
    const Reader = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), torn_out: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                var sum: u64 = 0;
                for (s.by_line) |b| sum += b;
                if (sum != s.committed) _ = torn_out.fetchAdd(1, .monotonic);
            }
        }
    };

    const req = try std.Thread.spawn(.{}, Requester.run, .{ &l, &stop });
    var syncer: ?std.Thread = null;
    var reader: ?std.Thread = null;
    errdefer {
        stop.store(true, .release);
        if (reader) |r| r.join();
        if (syncer) |s| s.join();
        req.join();
    }
    syncer = try std.Thread.spawn(.{}, Syncer.run, .{ &l, &stop });
    reader = try std.Thread.spawn(.{}, Reader.run, .{ &l, &stop, &torn });
    req.join();
    syncer.?.join();
    reader.?.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    const s = l.snapshot();
    var sum: u64 = 0;
    for (s.by_line) |b| sum += b;
    try t.expectEqual(s.committed, sum);
    try t.expectEqual(@as(u64, 6_000), s.of(.weights));
    try t.expectEqual(@as(u64, 0), s.of(.state));
    try t.expectEqual(@as(u64, 0), s.of(.media));
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "sealFloor, cedableNow/AfterParked, atomic cede and restoreCeded preserve floor and context >= served_context" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    const terms: RequestTerms = .{ .per_token = 10, .fixed = 500 };
    l.terms = terms;
    // Budget 120_000, model bill 50_000, served_context = 2_000 (terms.at(2000) = 20_500), max_concurrent = 2:
    // floor = min(120_000, 50_000 + 2 * 20_500) = 91_000; cedable = 29_000.
    l.setBudget(120_000);
    try l.reserve(.weights, 50_000, null);
    l.context.store(contextFor(70_000, terms, 2_000), .release);
    try t.expectEqual(@as(u32, 2_000), l.context.load(.acquire));

    // Unsealed ledger (before `sealFloor`) never cedes.
    try t.expectEqual(@as(u64, 0), l.cedableNow());
    try t.expectEqual(@as(u64, 0), l.cedableAfterParked());
    try t.expectEqual(@as(u64, 0), l.cede(10_000));

    const floor: u64 = 50_000 + 2 * terms.at(2_000);
    l.sealFloor(50_000, 2_000, 2_000, floor);
    l.holdWhole(50_000);
    try t.expectEqual(base_unseen + 70_000, unseenBeside(null));
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Parked state above floor shrinks `cedableNow` while `cedableAfterParked` stays at full excess above floor.
    try l.reserve(.parked, 50_000, null); // total = 100_000 > floor (91_000)
    l.publish();
    try t.expectEqual(base_unseen + 20_000, unseenBeside(null));
    try t.expectEqual(@as(u64, 20_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Running request `.state` is never cedable even in `cedableAfterParked`.
    try l.reserve(.state, 5_000, null); // total = 105_000, total - parked = 55_000 <= floor
    try t.expectEqual(@as(u64, 15_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Clear `.state` and flush `.parked` -> full 29_000 becomes immediately cedable.
    l.release(.state, 5_000);
    l.release(.parked, 50_000);
    l.publish();
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());

    // Requesting more than available (50_000 > 29_000) cedes only down to `floor`, preserving `context >= served_context`.
    const given = l.cede(50_000);
    try t.expectEqual(@as(u64, 29_000), given);
    try t.expectEqual(floor, l.budget());
    try t.expectEqual(@as(u64, 0), l.cedableNow());
    try t.expectEqual(@as(u64, 0), l.cedableAfterParked());
    try t.expect(l.context.load(.acquire) >= 2_000);
    try t.expectEqual(base_unseen + (floor - 50_000), unseenBeside(null));

    // A further cede is a no-op; `restoreCeded` restores budget, context, and `unseenBeside` cleanly.
    try t.expectEqual(@as(u64, 0), l.cede(1_000));
    l.restoreCeded(given);
    try t.expectEqual(@as(u64, 120_000), l.budget());
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());
    try t.expectEqual(@as(u32, 2_000), l.context.load(.acquire));
    try t.expectEqual(base_unseen + 70_000, unseenBeside(null));
}

test "cede + reserveMany concurrent stress: committed never exceeds budget and unseen_total stays exact" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    const terms: RequestTerms = .{ .per_token = 1, .fixed = 100 };
    l.terms = terms;
    l.setBudget(20_000);
    try l.reserve(.weights, 6_000, null);
    l.context.store(contextFor(14_000, terms, 1_000), .release);
    l.sealFloor(6_000, 1_000, 1_000, 8_200);
    l.holdWhole(6_000);

    var stop = std.atomic.Value(bool).init(false);
    var violations = std.atomic.Value(u64).init(0);

    const Ceder = struct {
        fn run(ledger: *Ledger, done: *const std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (!done.load(.acquire)) : (i += 1) {
                const given = ledger.cede(1_500 + (i % 7) * 500);
                if (given > 0) ledger.restoreCeded(given);
            }
        }
    };
    const Requester = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            defer done.store(true, .release);
            var i: u64 = 0;
            while (i < 20_000) : (i += 1) {
                const want: u64 = 1_000 + (i % 5) * 1_000;
                ledger.reserveMany(&.{ .{ .state, want }, .{ .media, 200 } }, null) catch continue;
                ledger.release(.state, want);
                ledger.release(.media, 200);
            }
        }
    };
    const Checker = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), bad: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                if (s.committed > s.budget or s.budget < 8_200 or ledger.context.load(.acquire) < 1_000) {
                    _ = bad.fetchAdd(1, .monotonic);
                }
            }
        }
    };

    const req = try std.Thread.spawn(.{}, Requester.run, .{ &l, &stop });
    var ceder: ?std.Thread = null;
    var checker: ?std.Thread = null;
    errdefer {
        stop.store(true, .release);
        if (checker) |c| c.join();
        if (ceder) |c| c.join();
        req.join();
    }
    ceder = try std.Thread.spawn(.{}, Ceder.run, .{ &l, &stop });
    checker = try std.Thread.spawn(.{}, Checker.run, .{ &l, &stop, &violations });
    req.join();
    ceder.?.join();
    checker.?.join();

    try t.expectEqual(@as(u64, 0), violations.load(.acquire));
    try t.expectEqual(@as(u64, 20_000), l.budget());
    try t.expectEqual(@as(u64, 6_000), l.committed());
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "postCedeUnseen preserves seal floor when parked > 0 and tracks active state atomically" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    const terms: RequestTerms = .{ .per_token = 1, .fixed = 1 };
    l.terms = terms;
    // Budget 121, seen = 50, floor = 60 -> post-cede unseen MUST stay 10 (60 - 50) regardless of parked!
    l.setBudget(121);
    try l.reserve(.weights, 50, null);
    l.sealFloor(50, 4, 4, 60);
    // Before holdWhole: postCedeUnseen is 0.
    try t.expectEqual(@as(u64, 0), l.postCedeUnseen());

    l.holdWhole(50);
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Park 10 bytes: total = 60, unseenNow = 61, cedableAfterParked = 61.
    // Old `unseenNow -| cedableAfterParked` wrongly yielded 0 (double-subtracting parked); postCedeUnseen stays 10!
    try l.reserve(.parked, 10, null);
    l.publish();
    try t.expectEqual(@as(u64, 61), l.unseenNow());
    try t.expectEqual(@as(u64, 61), l.cedableAfterParked());
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Park 30 more bytes (total = 90 > floor): postCedeUnseen still stays 10.
    try l.reserve(.parked, 30, null);
    l.publish();
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Add active request `.state = 25` (total - parked = 75 > floor 60): postCedeUnseen rises to 75 - 50 = 25.
    try l.reserve(.state, 25, null);
    try t.expectEqual(@as(u64, 25), l.postCedeUnseen());

    // Unsealed ledger (before sealFloor / after letGo + re-holdWhole without sealFloor) counts full budget - seen.
    l.release(.state, 25);
    l.release(.parked, 40);
    l.letGo();
    try t.expectEqual(@as(u64, 0), l.postCedeUnseen());
    l.holdWhole(50);
    try t.expectEqual(@as(u64, 71), l.postCedeUnseen());
    // Atomic cedeSnapshot agrees with every scalar accessor and clamps unsealed floor to budget.
    const unsealed = l.cedeSnapshot();
    try t.expectEqual(@as(u64, 121), unsealed.budget);
    try t.expectEqual(@as(u64, 121), unsealed.floor);
    try t.expectEqual(@as(u64, 0), unsealed.cedable_now);
    try t.expectEqual(@as(u64, 0), unsealed.cedable_after_parked);
    try t.expectEqual(@as(u64, 71), unsealed.post_cede_unseen);
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "live_seen deducts physically-allocated state from unseen, clamps to .state, and resets on release/replaceLine/letGo" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    l.setBudget(100);
    try l.reserve(.weights, 40, null);
    l.holdWhole(40);
    try t.expectEqual(@as(u64, 60), l.unseenNow());

    // Reserve 25 on .state without allocating yet: unseen stays 60.
    try l.reserve(.state, 25, null);
    try t.expectEqual(@as(u64, 60), l.unseenNow());

    // Publishing 15 allocated live bytes drops unseen by 15 -> 45.
    l.setLiveSeen(15);
    try t.expectEqual(@as(u64, 45), l.unseenNow());
    try t.expectEqual(base_unseen + 45, unseenBeside(null));

    // Publishing above .state (e.g. 50 > 25) clamps to .state (25) -> unseen = 100 - 40 - 25 = 35.
    l.setLiveSeen(50);
    try t.expectEqual(@as(u64, 35), l.unseenNow());

    // Ending the request via replaceLine drops live_seen and restores unseen = 100 - 40 - 10(parked) = 50.
    l.replaceLine(&.{.{ .state, 25 }}, .parked, 10);
    l.publish();
    try t.expectEqual(@as(u64, 0), l.liveSeen());
    try t.expectEqual(@as(u64, 50), l.unseenNow());
    try t.expectEqual(base_unseen + 50, unseenBeside(null));

    // Direct release(.state, ...) also drops live_seen immediately without requiring publish().
    try l.reserve(.state, 20, null);
    l.setLiveSeen(20);
    try t.expectEqual(@as(u64, 30), l.unseenNow());
    l.release(.state, 20);
    try t.expectEqual(@as(u64, 0), l.liveSeen());
    try t.expectEqual(@as(u64, 50), l.unseenNow());

    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "ledger randomized state machine preserves sum == committed, budget >= floor, context >= served_context, and unseen_total with setLiveSeen" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    var prng = std.Random.DefaultPrng.init(0x109_0002);
    const rng = prng.random();
    const base_unseen = unseenBeside(null);

    for (0..500) |_| {
        var l: Ledger = .{};
        defer l.letGo();

        const terms: RequestTerms = .{
            .per_token = rng.intRangeAtMost(u64, 1024, 1 << 20),
            .fixed = rng.intRangeAtMost(u64, 0, 512 * MiB),
            .points = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0,
            .copy_cap = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0,
            .persist_from = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 8192) else 0,
        };
        l.terms = terms;

        const model_bill = rng.intRangeAtMost(u64, 1 * GiB, 64 * GiB);
        const room = rng.intRangeAtMost(u64, terms.at(1), 128 * GiB);
        const budget = model_bill +| room;
        const window: u32 = rng.intRangeAtMost(u32, 1, 1_048_576);
        const fits = contextFor(room, terms, window);
        if (fits == 0) continue;
        const served_ctx = rng.intRangeAtMost(u32, 1, fits);
        const max_conc: u64 = rng.intRangeAtMost(u64, 1, 8);
        const floor = @min(budget, model_bill +| max_conc *| terms.at(served_ctx));
        const seen = rng.intRangeAtMost(u64, 0, model_bill);

        l.setBudget(budget);
        try l.reserve(.weights, model_bill, null);
        l.context.store(fits, .release);
        l.sealFloor(model_bill, served_ctx, window, floor);
        l.holdWhole(seen);

        var ceded_total: u64 = 0;
        var active_state: u64 = 0;
        var active_media: u64 = 0;

        for (0..40) |_| {
            switch (rng.intRangeAtMost(u8, 0, 6)) {
                0 => {
                    const st = rng.intRangeAtMost(u64, 1, 8 * GiB);
                    const md = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0;
                    if (l.reserveMany(&.{ .{ .state, st }, .{ .media, md } }, null)) |_| {
                        active_state += st;
                        active_media += md;
                    } else |_| {}
                },
                1 => {
                    if (active_state > 0 or active_media > 0) {
                        const rel_s = if (active_state > 0) rng.intRangeAtMost(u64, 1, active_state) else 0;
                        const rel_m = if (active_media > 0) rng.intRangeAtMost(u64, 0, active_media) else 0;
                        const next_parked = rng.intRangeAtMost(u64, 0, 8 * GiB);
                        l.replaceLine(&.{ .{ .state, rel_s }, .{ .media, rel_m } }, .parked, next_parked);
                        l.publish();
                        active_state -= rel_s;
                        active_media -= rel_m;
                    }
                },
                2 => {
                    _ = l.setLine(.parked, rng.intRangeAtMost(u64, 0, 16 * GiB));
                    l.publish();
                },
                3 => ceded_total += l.cede(rng.intRangeAtMost(u64, 0, 64 * GiB)),
                4 => if (ceded_total > 0) {
                    const back = rng.intRangeAtMost(u64, 1, ceded_total);
                    l.restoreCeded(back);
                    ceded_total -= back;
                },
                5 => l.setLiveSeen(if (active_state > 0) rng.intRangeAtMost(u64, 0, active_state +| 2 * GiB) else 0),
                else => {
                    const cs = l.cedeSnapshot();
                    const snap = l.snapshot();
                    var sum: u64 = 0;
                    for (snap.by_line) |b| sum += b;
                    try t.expectEqual(snap.committed, sum);
                    try t.expect(l.context.load(.acquire) >= served_ctx);
                    try t.expect(cs.budget >= cs.floor);
                },
            }
        }
        l.letGo();
        try t.expectEqual(base_unseen, unseenBeside(null));
    }
}

test "Ledger isolates read-mostly sealed admission terms from mutable seqlock counters" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(Ledger) >= cl);
    const mut_base = @offsetOf(Ledger, "mut");
    const sealed_line = @offsetOf(Ledger, "terms") / cl;
    // All read-mostly sealed fields stay compactly packed on a single cache line.
    inline for (.{ "terms", "context", "phase" }) |sealed_field| {
        try t.expectEqual(sealed_line, @offsetOf(Ledger, sealed_field) / cl);
    }
    const sealed_end = @offsetOf(Ledger, "phase") + @sizeOf(@FieldType(Ledger, "phase"));
    try t.expect(sealed_end - @offsetOf(Ledger, "terms") <= cl);
    try t.expectEqual(sealed_line, (sealed_end - 1) / cl);
    // No mutable seqlock field shares that cache line.
    inline for (.{ "seq", "limit", "total", "high", "by_line", "seen", "live_seen", "unseen", "held_whole" }) |mut_field| {
        try t.expect(sealed_line != (mut_base + @offsetOf(Ledger.Mutable, mut_field)) / cl);
    }
}

test "Ledger open/sealed phase union enforces unsealed non-cedability and RequestLease idempotent release" {
    const t = std.testing;
    var l: Ledger = .{};
    defer l.letGo();

    const terms: RequestTerms = .{ .per_token = 10, .fixed = 500 };
    l.terms = terms;
    l.setBudget(100_000);
    l.setOpenRoom(40_000);
    l.setOpenMountRoom(45_000);
    l.setOpenSoleArena(true);

    // Open phase: open rooms visible, sealed queries zero/maxInt, cede refuses.
    try t.expect(!l.isSealed());
    try t.expectEqual(@as(?u64, 40_000), l.openRoom());
    try t.expectEqual(@as(?u64, 45_000), l.openMountRoom());
    try t.expect(l.openSoleArena());
    try t.expectEqual(@as(u64, 0), l.modelBillBytes());
    try t.expectEqual(@as(u32, 0), l.servedContext());
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), l.floorBytes());
    try t.expectEqual(@as(u64, 0), l.cedableNow());
    try t.expectEqual(@as(u64, 0), l.cede(10_000));

    // RequestLease: over-budget leaves 0 held, active release returns bytes once, repeat release is an idempotent no-op.
    var why: Refusal = undefined;
    try expectError(error.OverBudget, RequestLease.acquire(&l, .state, 200_000, &why));
    try t.expectEqual(@as(u64, 0), l.of(.state));

    var lease = try RequestLease.acquire(&l, .state, 20_000, &why);
    try t.expect(lease.isActive());
    try t.expectEqual(@as(u64, 20_000), l.of(.state));
    lease.release(&l);
    try t.expect(!lease.isActive());
    try t.expectEqual(@as(u64, 0), l.of(.state));
    // Double-release must not underflow or decrement again.
    lease.release(&l);
    try t.expectEqual(@as(u64, 0), l.releaseUnderflows());

    // Zero-byte lease is inactive and release is a no-op.
    var zero_lease = try RequestLease.acquire(&l, .state, 0, &why);
    try t.expect(!zero_lease.isActive());
    zero_lease.release(&l);
    try t.expectEqual(@as(u64, 0), l.releaseUnderflows());

    // Seal transitions open -> sealed: open rooms disappear, sole_arena preserved, floor/cede active.
    try l.reserve(.weights, 40_000, null);
    l.context.store(5_950, .release);
    l.sealFloor(40_000, 2_000, 10_000, 60_500);
    try t.expect(l.isSealed());
    try t.expectEqual(@as(?u64, null), l.openRoom());
    try t.expectEqual(@as(?u64, null), l.openMountRoom());
    try t.expect(l.openSoleArena());
    try t.expectEqual(@as(u64, 40_000), l.modelBillBytes());
    try t.expectEqual(@as(u32, 2_000), l.servedContext());
    try t.expectEqual(@as(u32, 10_000), l.windowTokens());
    try t.expectEqual(@as(u64, 60_500), l.floorBytes());
    try t.expectEqual(@as(u64, 10_000), l.cede(10_000));
    try t.expectEqual(@as(u64, 90_000), l.budget());

    // letGo resets atomically back to .open.
    l.letGo();
    try t.expect(!l.isSealed());
    try t.expectEqual(@as(u64, 0), l.modelBillBytes());
    try t.expectEqual(@as(u32, 0), l.servedContext());
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), l.floorBytes());
}

test "Ledger Phase seqlock delivers tear-free atomic snapshots under concurrent open/seal/letGo churn" {
    const t = std.testing;
    var l: Ledger = .{};
    defer l.letGo();
    l.setBudget(200_000);

    var done = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u64).init(0);

    const Reader = struct {
        fn run(led: *const Ledger, stop: *const std.atomic.Value(bool), bad: *std.atomic.Value(u64)) void {
            while (!stop.load(.acquire)) {
                switch (led.readPhase()) {
                    .open => |o| {
                        // Valid open states written below: (null,null,true), (40k,45k,false), (40k,null,true).
                        if (o.room) |r| {
                            if (r != 40_000) _ = bad.fetchAdd(1, .monotonic);
                        }
                        if (o.mount_room) |m| {
                            if (m != 45_000) _ = bad.fetchAdd(1, .monotonic);
                        }
                    },
                    .sealed => |s| {
                        // Valid sealed tuple: model_bill=50k, floor=70k, served=4096, window=16384.
                        if (s.model_bill_bytes != 50_000 or s.floor != 70_000 or s.served_context != 4_096 or s.window != 16_384) {
                            _ = bad.fetchAdd(1, .monotonic);
                        }
                    },
                }
                const cs = led.cedeSnapshot();
                if (cs.floor != cs.budget and cs.floor != 70_000) {
                    _ = bad.fetchAdd(1, .monotonic);
                }
            }
        }
    };

    var readers: [3]std.Thread = undefined;
    for (&readers) |*th| th.* = try std.Thread.spawn(.{}, Reader.run, .{ &l, &done, &torn });
    for (0..8_000) |_| {
        l.setOpenRoom(40_000);
        l.setOpenMountRoom(45_000);
        l.setOpenSoleArena(false);
        l.sealFloor(50_000, 4_096, 16_384, 70_000);
        l.letGo();
    }
    done.store(true, .release);
    for (readers) |th| th.join();
    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
}

// Splithunt Round-2 RED test attacking #1094 (`Ledger.decide` vs `Ledger.reserveMany` parity):
// #1094 fixed `Ledger.decide` so an over-budget snapshot (`committed > budget`) refuses even `need == 0`.
// `Ledger.reserveMany` still uses `if (it[1] > limit -| have)`, which saturates `limit -| have` to 0
// when `have > limit` and wrongly ADMITS a 0-byte reserve (`0 > 0 == false`) on an over-budget ledger.
test "splithunt2: #1094 Ledger.reserveMany must refuse 0-byte reserve when already over budget (parity with decide)" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(500);
    // `setLine` can leave `committed > budget` (as explicitly documented on `replace`/`setLine`).
    _ = l.setLine(.weights, 600);
    try t.expectEqual(Verdict.refuse, decide(l.snapshot(), 0));
    try expectError(error.OverBudget, l.reserve(.state, 0, null));
}

test "ledger: setLine and replaceLine recompute unseen immediately when parked changes" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserve(.weights, 200, null);
    l.sealFloor(200, 1, 1, 200);
    l.holdWhole(200);
    defer l.letGo();
    try t.expectEqual(@as(u64, 800), l.unseenNow());

    try t.expect(l.setLine(.parked, 300));
    try t.expectEqual(@as(u64, 500), l.unseenNow());
    try t.expect(l.setLine(.parked, 100));
    try t.expectEqual(@as(u64, 700), l.unseenNow());

    try l.reserve(.state, 250, null);
    l.replaceLine(&.{.{ .state, 250 }}, .parked, 400);
    try t.expectEqual(@as(u64, 400), l.unseenNow());
    l.replaceLine(&.{.{ .parked, 400 }}, .parked_host, 400);
    try t.expectEqual(@as(u64, 800), l.unseenNow());
}
