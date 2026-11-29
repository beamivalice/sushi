//! DeepSeek-V4.1 past its load's seal (docs/bill_redesign.md): the pool closes for the model's turns, so served
//! requests outside wide phases ask the pool nothing, reproduce plans-off tokens identically, and run cleanly against
//! the static ledger.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const contract = @import("../cooler_contract_test.zig");
const dsv41_contract = @import("dsv41_contract.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_sched = @import("dsv41_sched.zig");
const dsv41_model = @import("dsv41_model.zig");
const static_bill = @import("../static_bill.zig");
const sampler = @import("../sampler.zig");
const Generator = @import("../generate.zig").Generator;
const Tokenizer = @import("../tokenizer.zig").Tokenizer;
const arch_handle = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");

const io = std.Io.Threaded.global_single_threaded.io();

const Said = struct {
    tokens: std.ArrayList(u32) = .empty,
    closed: u64 = 0,

    fn deinit(s: *Said) void {
        s.tokens.deinit(testing.allocator);
    }
};

fn generated(ld: *contract.Load, prompt: []const u32, n: u32, sampling: sampler.SamplingParams, opts: Generator.InitOptions, planned: bool) !Said {
    const a = testing.allocator;
    const m = dsv41_state.modelOf(ld.xfm).?;
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    try testing.expectEqual(core.PoolGate.refuse, core.poolGate());
    const wide: ?core.Wide = if (planned) null else core.widePhase();
    defer if (wide) |w| w.end();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const own: ?dsv41_model.Lent = if (m.serves_rows and m.bound == null) dsv41_model.lendOwn(m) else null;
    defer if (own) |l| l.end();
    try ld.xfm.resetCache();
    if (dsv41_model.currentState(m) catch null) |st| {
        if (st.reach < prompt.len + n + 16) try dsv41_model.reserveNew(m, prompt.len + n + 16);
    } else try dsv41_model.reserveNew(m, prompt.len + n + 16);
    const before = core.stats().closed_asks;
    var out: Said = .{};
    errdefer out.deinit();
    var gen = try Generator.initWithOptions(io, a, ld.xfm, &tok, prompt, n, sampling, &.{}, opts);
    defer gen.deinit(a);
    if (opts.drafter_enabled) {
        while (try gen.nextDrafterRound(a)) |r| {
            defer a.free(r.tokens);
            try out.tokens.appendSlice(a, r.tokens);
        }
    } else while (try gen.next(a)) |t| try out.tokens.append(a, t);
    out.closed = core.stats().closed_asks - before;
    return out;
}

fn expectSame(what: []const u8, want: *const Said, got: *const Said) !void {
    errdefer std.debug.print("dsv41 close: {s}: {d} tokens planned against {d}, {d} asks of the closed pool\n", .{ what, got.tokens.items.len, want.tokens.items.len, got.closed });
    try testing.expectEqualSlices(u32, want.tokens.items, got.tokens.items);
    try testing.expectEqual(@as(u64, 0), got.closed);
}

fn checkCloseFixture(env_name: [:0]const u8) !void {
    try mlx.requireGpu();
    const raw = std.c.getenv(env_name) orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const m = dsv41_state.modelOf(ld.xfm).?;
    try testing.expect(ld.config.static_ledger != null);
    try testing.expect(m.plans != null);
    try testing.expectEqual(core.PoolGate.refuse, ld.xfm.cooler_budget.gate);

    const Case = struct { what: []const u8, sampling: sampler.SamplingParams, opts: Generator.InitOptions = .{}, need_dspark: bool = false };
    const cases = [_]Case{
        .{ .what = "greedy", .sampling = .{ .temperature = 0 } },
        .{ .what = "sampled", .sampling = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.9, .seed = 11 } },
        .{ .what = "penalties", .sampling = .{ .temperature = 0.8, .seed = 11, .repeat_penalty = 1.2, .presence_penalty = 0.4 } },
        .{ .what = "DSpark greedy", .sampling = .{ .temperature = 0 }, .opts = .{ .drafter_enabled = true }, .need_dspark = true },
        .{ .what = "DSpark sampled", .sampling = .{ .temperature = 0.8, .seed = 7 }, .opts = .{ .drafter_enabled = true }, .need_dspark = true },
    };
    const prompt = ids[0..@min(ids.len, 24)];
    for (cases) |c| {
        if (c.need_dspark and m.dspark == null) continue;
        var want = try generated(&ld, prompt, 12, c.sampling, c.opts, false);
        defer want.deinit();
        var got = try generated(&ld, prompt, 12, c.sampling, c.opts, true);
        defer got.deinit();
        try expectSame(c.what, &want, &got);
    }
}

test "dsv41 close: past the seal, served STQ text requests greedy, sampled, under penalties and in DSpark rounds ask the closed pool nothing and match plans-off tokens (DSV41_STQ_TINY)" {
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    try checkCloseFixture("DSV41_STQ_TINY");
}

test "dsv41 close: past the seal, served FP8/MXFP4 text requests ask the closed pool nothing and match plans-off tokens (DSV41_TINY)" {
    try checkCloseFixture("DSV41_TINY");
}

test "dsv41 ledger: static ledger admits, releases at end, clears parked state, and refuses oversized context naming fitting max_tokens (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();

    const prompt = ids[0..@min(ids.len, 24)];
    const need = l.terms.?.at(prompt.len + 8);
    const budget = l.budget();
    defer l.setBudget(budget);

    const before = l.committed();
    const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 8, .deferred_media = null });
    _ = sv.sch.pending.orderedRemove(0);
    try static_bill.admit(slot);
    try testing.expectEqual(need, l.of(.state));
    try testing.expectEqual(before + need, l.committed());
    sv.sch.complete(slot);
    contract.Served.scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
    sv.sch.cleanup_queue.clearRetainingCapacity();
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    dsv41_sched.releaseParked(sv.entry, .{});
    try testing.expectEqual(@as(u64, 0), dsv41_sched.parkedStateBytes(sv.entry));

    const asked: u32 = 1_000_000;
    const fit_room = l.terms.?.at(prompt.len + 16);
    l.setBudget(l.committed() -| l.of(.parked) + fit_room);
    const refused = switch (static_bill.check(&ld.config, prompt.len, asked, null)) {
        .refused => |r| r,
        .proceed => return error.TestExpectedRefusal,
    };
    try testing.expect(refused.fitting_max_tokens > 0 and refused.fitting_max_tokens < asked);
    try testing.expect(static_bill.check(&ld.config, prompt.len, refused.fitting_max_tokens, null) == .proceed);
}

test "dsv41 ledger: a joined request's end parks its state on its seat at the bytes the pool holds for it, the next turn takes the seat off the parked line, and admission's release gives every byte back (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const m = arch_handle.trunk(ld.h).arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const scheduler = contract.Served.scheduler;
    const prompt = try a.alloc(u32, 600);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    _ = try sv.requestToCleanup(prompt, 8, false);
    const seat = &m.seats[0];
    try testing.expect(seat.holder == null and seat.req.state != null);
    try testing.expect(hc.arch.dsv41.recs[0].ready and hc.arch.dsv41.recs[0].tokens.len > 0);
    try testing.expect(l.of(.parked) > 0);
    try testing.expectEqual(dsv41_sched.parkedStateBytes(sv.entry), l.of(.parked));
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    // The conversation's next turn takes the seat: its reservation holds the state, and the parked line lets go.
    const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 8 });
    _ = sv.sch.pending.orderedRemove(0);
    {
        errdefer {
            sv.sch.complete(slot);
            scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
            sv.sch.cleanup_queue.clearRetainingCapacity();
        }
        try scheduler.runPrefill(&sv.sch, slot);
        try testing.expect(seat.holder != null and seat.req.state == null);
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
        try testing.expect(l.of(.state) > 0);
    }
    // Its client leaves: the state parks again.
    slot.cancelled.store(true, .release);
    sv.sch.complete(slot);
    scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
    sv.sch.cleanup_queue.clearRetainingCapacity();
    try testing.expect(seat.holder == null and seat.req.state != null);
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    // The line is what the pool holds for the seat: admission's release gives back exactly it, less the record's
    // token ids, which are host bytes.
    hc.flushPendingDisk(arch_handle.trunk(ld.h).s);
    hc.disk.?.drainWriter();
    mlx.engine.close();
    const parked = l.of(.parked);
    try testing.expectEqual(dsv41_sched.parkedStateBytes(sv.entry), parked);
    const ids_bytes: u64 = hc.arch.dsv41.recs[0].tokens.len * @sizeOf(u32);
    const in_use = mlx.engine.poolTotal() - mlx.engine.poolFree();
    dsv41_sched.releaseParked(sv.entry, .{});
    static_bill.syncParked(sv.entry);
    hc.disk.?.drainWriter();
    mlx.engine.close();
    errdefer std.debug.print("dsv41 ledger: the seat was billed {d} B ({d} B of them token ids) and its release gave the pool {d} B\n", .{ parked, ids_bytes, in_use - (mlx.engine.poolTotal() - mlx.engine.poolFree()) });
    try testing.expectEqual(parked - ids_bytes, in_use - (mlx.engine.poolTotal() - mlx.engine.poolFree()));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expect(seat.req.state == null);
}

test "dsv41 ledger: cold miss on a taken larger LRU seat resets the evicted state at restoreEnd and cancelling before first forward parks zero bytes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..1];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const scheduler = contract.Served.scheduler;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_b = try a.alloc(u32, 20);
    defer a.free(prompt_b);
    for (prompt_b, 0..) |*t, i| t.* = ids[(i * 7 + 5) % ids.len];

    // Park a 600-token conversation on seat 0.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(m.seats[0].req.state != null);
    try testing.expect(m.seats[0].req.state.?.n >= 600);
    try testing.expect(l.of(.parked) > 0);

    // Short unrelated prompt B takes seat 0 (LRU) and cold-misses (slot.cache.step == 0).
    const slot_b = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
    _ = sv.sch.pending.orderedRemove(0);
    {
        defer {
            sv.sch.complete(slot_b);
            scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
            sv.sch.cleanup_queue.clearRetainingCapacity();
        }
        try static_bill.admit(slot_b);
        try testing.expect(arch_sched.restoreTarget(slot_b, xfm) != null);
        const r_b = slot_b.request.?.as(.dsv41).?;
        try testing.expect(r_b.state != null and r_b.state.?.n >= 600);
        // Cold miss at restoreEnd must reset the evicted state immediately before syncParked.
        arch_sched.restoreEnd(slot_b, xfm);
        try testing.expect(r_b.state == null);
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
    }
    try testing.expect(m.seats[0].req.state == null);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expect(l.committed() <= l.budget());
}

test "dsv41 seats: empty st.n==0 and unpublished or short SSD-only requests park zero bytes, clear turn and orphan live, and never evict a healthy parked seat (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.prepare(dsv41_contract, dir, true);
    ld.config.test_skip_warm = true;
    ld.config.max_concurrent = 2;
    try ld.loadServed(dir);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len >= 2);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..2];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const scheduler = contract.Served.scheduler;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_short = try a.alloc(u32, 24);
    defer a.free(prompt_short);
    for (prompt_short, 0..) |*t, i| t.* = ids[(i * 7 + 5) % ids.len];
    const prompt_c = try a.alloc(u32, 600);
    defer a.free(prompt_c);
    for (prompt_c, 0..) |*t, i| t.* = ids[(i * 11 + 2) % ids.len];

    // Healthy 600-token conversation A parks on seat 0.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    const a_parked = l.of(.parked);
    const a_n = m.seats[0].req.state.?.n;
    try testing.expect(a_parked > 0 and a_n >= 600 and hc.arch.dsv41.recs[0].ready);

    // Case 1: empty st.n == 0 state (e.g. reserved on seat 1 and cancelled before forward) parks 0 bytes.
    {
        const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_short, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot);
            scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
            sv.sch.cleanup_queue.clearRetainingCapacity();
        }
        try static_bill.admit(slot);
        try testing.expect(arch_sched.restoreTarget(slot, xfm) != null);
        const r = slot.request.?.as(.dsv41).?;
        try testing.expectEqual(@as(?u8, 1), r.seat);
        try testing.expect(r.state != null and r.state.?.n == 0);
        // Simulate leaving restoreEnd without resetting (or reserveNew on an empty seat before cancel).
        dsv41_model.unbindRows(m, null);
    }
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/seats.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Case 2: <512 SSD-only request (live.ready == false) parks 0 bytes and leaves seat 1 empty.
    _ = try sv.requestToCleanup(prompt_short, 8, false);
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/seats.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[1].points.items.len);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Case 3: unpublished seated prefill with an orphan prefill point (!live.ready) clears live and parks 0 bytes.
    {
        const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_c, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot);
            scheduler.drainSlots(&sv.sch, sv.sch.cleanup_queue.items);
            sv.sch.cleanup_queue.clearRetainingCapacity();
        }
        try scheduler.runPrefill(&sv.sch, slot);
        try testing.expectEqual(@as(?u8, 1), slot.request.?.as(.dsv41).?.seat);
        try testing.expect(!hc.arch.dsv41.recs[1].ready);
        // Mark finished without commit/publishLive (as on pad-only / skipped commit / latched error): parkState must
        // drop the unpublished state and clear any orphan prefill points.
        slot.finished = true;
    }
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/seats.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[1].points.items.len);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Next conversation C takes empty seat 1 instead of evicting healthy seat 0.
    _ = try sv.requestToCleanup(prompt_c, 8, false);
    try testing.expect(m.seats[0].req.state != null and m.seats[0].req.state.?.n == a_n);
    try testing.expect(m.seats[1].req.state != null and m.seats[1].req.state.?.n >= 600);
}
