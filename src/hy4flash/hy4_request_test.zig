const std = @import("std");
const hy4_sched_knobs = @import("hy4_sched_knobs.zig");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const static_bill = @import("../billing/static_bill.zig");
const sched = @import("../arch/sched.zig");
const slot_admission = @import("../slot_admission.zig");
const contract = @import("../cooler_contract_test.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_prefix = @import("hy4_prefix.zig");
const hy4_state = @import("hy4_state.zig");
const hy4_contract = @import("hy4_contract.zig");
const hy4_held = @import("hy4_held.zig");
const expectError = @import("../test_expect.zig").expectError;
const Load = contract.Load;
const Served = contract.Served;
const scheduler = Served.scheduler;

fn appendArrayBytes(a: std.mem.Allocator, arr: mlx.mlx_array, out: *std.ArrayList(u8)) !void {
    try mlx.check(mlx.mlx_array_eval(arr));
    const n = mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr);
    const raw: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(arr) orelse return error.HostRead);
    try out.appendSlice(a, raw[0..n]);
}

fn captureRequestBytes(a: std.mem.Allocator, m: *const hy4_model.Model, r: *const hy4_model.Request) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, std.mem.asBytes(&r.pos));
    try out.appendSlice(a, std.mem.sliceAsBytes(r.history.items));
    var arrays = try hy4_contract.stateRead(a, m, r);
    defer {
        for (arrays.items) |x| _ = mlx.mlx_array_free(x);
        arrays.deinit(a);
    }
    for (arrays.items) |arr| try appendArrayBytes(a, arr, &out);
    if (r.last_hidden) |h| try appendArrayBytes(a, h, &out);
    return out;
}

fn endSlot(sv: *Served, slot: *scheduler.Slot) void {
    sv.sch.complete(slot);
    sv.sch.drainCleanupQueue();
}

fn submitPending(sv: *Served, prompt: []const u32, n: u32, mtp: bool) !*scheduler.Slot {
    const head = if (mtp) @import("../generate.zig").MtpHeadRef.fromModel(@import("../arch/handle.zig").trunk(sv.entry.handle.?), true, null) else null;
    const slot = try sv.sch.submit(.{
        .model = sv.entry,
        .prompt_ids = prompt,
        .sampling = .{ .temperature = 0.0 },
        .eos_token_ids = &.{},
        .max_tokens = n,
        .enable_mtp = mtp,
        .mtp = head,
    });
    _ = sv.sch.pending.orderedRemove(0);
    return slot;
}

const SoloResult = struct { tokens: std.ArrayList(u32), state: std.ArrayList(u8) };

fn soloRun(sv: *Served, prompt: []const u32, n: u32, mtp: bool) !SoloResult {
    const a = testing.allocator;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    const slot = try submitPending(sv, prompt, n, mtp);
    defer endSlot(sv, slot);
    try scheduler.runPrefill(&sv.sch, slot);
    if (!scheduler.postPrefillTerminal(&sv.sch, slot)) {
        try sv.sch.decoding.append(a, slot);
        var one = [_]*scheduler.Slot{slot};
        while (slot.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one);
    }
    if (slot.error_code != null) return error.RequestFailed;
    const req = if (slot.request) |*r| r.as(.hy4flash) else null;
    var state = try captureRequestBytes(a, m, req orelse return error.TestExpectedSlotRequest);
    errdefer state.deinit(a);
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(a);
    try tokens.appendSlice(a, slot.legacy_gen.?.generated_ids.items);
    scheduler.cullDecoding(&sv.sch);
    return .{ .tokens = tokens, .state = state };
}

fn soloTokens(sv: *Served, prompt: []const u32, n: u32, mtp: bool) !std.ArrayList(u32) {
    const a = testing.allocator;
    const slot = try submitPending(sv, prompt, n, mtp);
    defer endSlot(sv, slot);
    try scheduler.runPrefill(&sv.sch, slot);
    if (!scheduler.postPrefillTerminal(&sv.sch, slot)) {
        try sv.sch.decoding.append(a, slot);
        var one = [_]*scheduler.Slot{slot};
        while (slot.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one);
    }
    if (slot.error_code != null) return error.RequestFailed;
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(a);
    try tokens.appendSlice(a, slot.legacy_gen.?.generated_ids.items);
    scheduler.cullDecoding(&sv.sch);
    return tokens;
}

/// Cached greedy DFly2 solo tokens (up to 14 tokens) for the 3 standard resident prompts `ids[0..16]`,
/// `ids[4..24]`, `ids[8..32]`, keyed by fixture directory so repeated tests share one deterministic reference.
const DflySoloCache = struct {
    var ready: bool = false;
    var dir_hash: u64 = 0;
    var toks: [3][14]u32 = undefined;
    var lens: [3]usize = .{ 0, 0, 0 };

    fn get(sv: *Served, dir: []const u8, ids: []const u32, idx: usize, n: u32) ![]const u32 {
        const h = std.hash.Wyhash.hash(0, dir);
        if (!ready or dir_hash != h) {
            const prompts = [_][]const u32{
                ids[0..@min(ids.len, 16)],
                ids[4..@min(ids.len, 24)],
                ids[8..@min(ids.len, 32)],
            };
            for (0..3) |i| {
                var got = try soloTokens(sv, prompts[i], 14, true);
                defer got.deinit(testing.allocator);
                const k = @min(got.items.len, toks[i].len);
                @memcpy(toks[i][0..k], got.items[0..k]);
                lens[i] = k;
            }
            dir_hash = h;
            ready = true;
        }
        return toks[idx][0..@min(lens[idx], @as(usize, n))];
    }
};

test "hy4 request: two requests interleaved tick by tick match solo tokens and end state (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try expectError(error.Hy4StateNotLent, hy4_prefix.checkLent(m));
    try testing.expect(!slot_admission.modelExclusiveDecode(sv.entry));
    const prompt_a = ids[0..@min(ids.len, 24)];
    const prompt_b = ids[5..@min(ids.len, 35)];
    for ([_]bool{ false, true }) |mtp| {
        if (mtp and xfm.arch_state.hy4flash.drafter == null) continue;
        var solo_a = try soloRun(&sv, prompt_a, 8, mtp);
        defer solo_a.tokens.deinit(a);
        defer solo_a.state.deinit(a);
        var solo_b = try soloRun(&sv, prompt_b, 8, mtp);
        defer solo_b.tokens.deinit(a);
        defer solo_b.state.deinit(a);
        const slot_a = try submitPending(&sv, prompt_a, 8, mtp);
        defer endSlot(&sv, slot_a);
        const slot_b = try submitPending(&sv, prompt_b, 8, mtp);
        defer endSlot(&sv, slot_b);
        try scheduler.runPrefill(&sv.sch, slot_a);
        try sv.sch.decoding.append(a, slot_a);
        try scheduler.runPrefill(&sv.sch, slot_b);
        try sv.sch.decoding.append(a, slot_b);
        var state_a: ?std.ArrayList(u8) = null;
        defer if (state_a) |*s| s.deinit(a);
        var state_b: ?std.ArrayList(u8) = null;
        defer if (state_b) |*s| s.deinit(a);
        while (slot_a.joinsTick() or slot_b.joinsTick()) {
            var active: [2]*scheduler.Slot = undefined;
            var k: usize = 0;
            if (slot_a.joinsTick()) {
                active[k] = slot_a;
                k += 1;
            }
            if (slot_b.joinsTick()) {
                active[k] = slot_b;
                k += 1;
            }
            try scheduler.runDecodeTick(&sv.sch, active[0..k]);
            if (state_a == null and !slot_a.joinsTick()) {
                state_a = try captureRequestBytes(a, m, slot_a.request.?.as(.hy4flash).?);
            }
            if (state_b == null and !slot_b.joinsTick()) {
                state_b = try captureRequestBytes(a, m, slot_b.request.?.as(.hy4flash).?);
            }
            scheduler.cullDecoding(&sv.sch);
        }
        try testing.expect(slot_a.error_code == null and slot_b.error_code == null);
        try testing.expectEqualSlices(u32, solo_a.tokens.items, slot_a.legacy_gen.?.generated_ids.items);
        try testing.expectEqualSlices(u32, solo_b.tokens.items, slot_b.legacy_gen.?.generated_ids.items);
        try testing.expectEqualSlices(u8, solo_a.state.items, state_a.?.items);
        try testing.expectEqualSlices(u8, solo_b.state.items, state_b.?.items);
    }
}

test "hy4 request: join mid-decode and cancel mid-decode leave survivor unchanged and release every cancelled byte (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    const l = ld.config.static_ledger.?;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const prompt_a = ids[0..@min(ids.len, 24)];
    const prompt_b = ids[6..@min(ids.len, 34)];
    var solo_a = try soloTokens(&sv, prompt_a, 10, false);
    defer solo_a.deinit(a);
    const slot_a = try submitPending(&sv, prompt_a, 10, false);
    var a_ended = false;
    defer if (!a_ended) endSlot(&sv, slot_a);
    try scheduler.runPrefill(&sv.sch, slot_a);
    try sv.sch.decoding.append(a, slot_a);
    var one_a = [_]*scheduler.Slot{slot_a};
    for (0..3) |_| if (slot_a.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one_a);
    const bill_a = slot_a.ledger.?.state();
    try testing.expectEqual(bill_a, l.of(.state));
    try testing.expect(sched.requestBytes(slot_a) > 0);
    try testing.expectEqual(@as(u64, 0), sched.modelStateBytes(slot_a));
    try testing.expectEqual(@as(u64, 0), sched.parkedStateBytes(sv.entry));
    const slot_b = try submitPending(&sv, prompt_b, 10, false);
    var b_ended = false;
    defer if (!b_ended) endSlot(&sv, slot_b);
    try scheduler.runPrefill(&sv.sch, slot_b);
    try sv.sch.decoding.append(a, slot_b);
    const bill_b = slot_b.ledger.?.state();
    try testing.expectEqual(bill_a + bill_b, l.of(.state));
    try testing.expect(sched.requestBytes(slot_b) > 0);
    try testing.expectEqual(@as(u64, 0), sched.modelStateBytes(slot_b));
    var pair = [_]*scheduler.Slot{ slot_a, slot_b };
    for (0..2) |_| if (slot_a.joinsTick() and slot_b.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &pair);
    slot_b.cancelled.store(true, .release);
    scheduler.cullDecoding(&sv.sch);
    try testing.expectEqual(@as(u64, 0), sched.requestBytes(slot_b));
    try testing.expectEqual(bill_a, l.of(.state));
    try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
    b_ended = true;
    endSlot(&sv, slot_b);
    try testing.expectEqual(bill_a, l.of(.state));
    while (slot_a.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one_a);
    scheduler.cullDecoding(&sv.sch);
    try testing.expect(slot_a.error_code == null);
    try testing.expectEqualSlices(u32, solo_a.items, slot_a.legacy_gen.?.generated_ids.items);
    try testing.expectEqual(@as(u64, 0), sched.requestBytes(slot_a));
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
    a_ended = true;
    endSlot(&sv, slot_a);
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
}

test "hy4 request: N running requests bill N states exactly (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    const l = ld.config.static_ledger.?;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const prompts = [_][]const u32{
        ids[0..@min(ids.len, 16)],
        ids[4..@min(ids.len, 28)],
        ids[8..@min(ids.len, 38)],
    };
    const max_toks = [_]u32{ 6, 10, 14 };
    var slots: [3]*scheduler.Slot = undefined;
    var bills_each: [3]u64 = undefined;
    var made: usize = 0;
    var done: [3]bool = @splat(false);
    defer for (0..made) |i| if (!done[i]) endSlot(&sv, slots[i]);
    var expected_state: u64 = 0;
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks[i], false);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        try sv.sch.decoding.append(a, slots[i]);
        bills_each[i] = slots[i].ledger.?.state();
        expected_state += bills_each[i];
        try testing.expectEqual(expected_state, l.of(.state));
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
        try testing.expectEqual(@as(u64, 0), sched.parkedStateBytes(sv.entry));
        try testing.expectEqual(@as(u64, 0), sched.modelStateBytes(slots[i]));
        try testing.expect(sched.requestBytes(slots[i]) > 0);
        try testing.expectEqual(
            slots[i].cache.residentBytes() + sched.requestBytes(slots[i]) + slots[i].ring_cps.bytes(),
            scheduler.slotStateBytes(slots[i]),
        );
    }
    for (0..3) |i| {
        slots[i].cancelled.store(true, .release);
        scheduler.cullDecoding(&sv.sch);
        expected_state -= bills_each[i];
        try testing.expectEqual(expected_state, l.of(.state));
        try testing.expectEqual(@as(u64, 0), sched.requestBytes(slots[i]));
        done[i] = true;
        endSlot(&sv, slots[i]);
    }
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
}

test "hy4 seats: parked seat keeps logits_fixed on the slot Request so mid-decode cancel reuse never hits PlanEscape (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const core = @import("../tensor/core.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(1);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.releaseParked();

    // Part A: direct seat handoff while req_a's logits view is STILL LIVE (simulating an uncompleted slot's
    // `pending.logits`). Even without `Generator.dropPending()`, `parkSeat`/`takeSeat` keep `logits_fixed` on the
    // slot Request so `req_b` never inherits a non-sole block and trips `error.PlanEscape` on its 2nd narrow forward.
    {
        try testing.expect(m.plans != null and m.logits_fixed[0] != null);
        var req_a: hy4_model.Request = .{ .gpa = a, .kv = m.plans.?.kv };
        defer req_a.deinit();
        var req_b: hy4_model.Request = .{ .gpa = a, .kv = m.plans.?.kv };
        defer req_b.deinit();

        m.takeSeat(&req_a, 0);
        const view_a = blk: {
            const lent = m.lend(&req_a);
            defer lent.end();
            try m.reserveFor(32);
            const p0 = try hy4_plan.run(m, ids[0..@min(ids.len, 8)], null, .last);
            _ = mlx.mlx_array_free(p0);
            break :blk try hy4_plan.run(m, ids[0..1], null, .last);
        };
        defer _ = mlx.mlx_array_free(view_a);

        // Park seat 0 while `view_a` still holds a live view on `req_a.logits_fixed`.
        m.parkSeat(&req_a);
        try testing.expect(m.seats[0].holder == null and m.seats[0].req.pos > 0);
        try testing.expect(m.seats[0].req.logits_fixed[0] == null and m.seats[0].req.logits_fixed[1] == null);
        try testing.expect(req_a.logits_fixed[0] != null and req_a.logits_fixed[1] != null);

        // `trimSeat` (`m.lend(&seat.req)` + `m.reserveFor(seat.req.pos)`) must NOT allocate logits onto parked `seat.req`.
        {
            const lent = m.lend(&m.seats[0].req);
            defer lent.end();
            try m.reserveFor(m.seats[0].req.pos);
        }
        try testing.expect(m.seats[0].req.logits_fixed[0] == null and m.seats[0].req.logits_fixed[1] == null);

        // Slot B takes seat 0 while `view_a` is STILL LIVE and runs narrow planned forwards holding one view across the next.
        m.takeSeat(&req_b, 0);
        defer m.parkSeat(&req_b);
        try testing.expect(req_b.logits_fixed[0] == null and req_b.logits_fixed[1] == null);
        const before = core.stats();
        {
            const lent = m.lend(&req_b);
            defer lent.end();
            try m.reserveFor(32);
            var held: ?mlx.mlx_array = null;
            defer if (held) |v| {
                _ = mlx.mlx_array_free(v);
            };
            for (0..3) |step| {
                const v = try hy4_plan.run(m, ids[step .. step + 1], null, .last);
                if (held) |old| {
                    _ = mlx.mlx_array_free(old);
                }
                held = v;
            }
            // Defense in depth: `pickSolePair` skips the block held by `held`, and refuses inside a plan if both are held.
            const held_idx: u1 = req_b.logits_turn ^ 1;
            req_b.logits_turn = held_idx;
            const hy4_kv = @import("hy4_kv.zig");
            try testing.expectEqual(held_idx ^ 1, try hy4_kv.pickSolePair(&req_b.logits_fixed, &req_b.logits_turn, m.s));
            const v2 = try hy4_plan.run(m, ids[3..4], null, .last);
            defer _ = mlx.mlx_array_free(v2);
            var narrow = try m.plans.?.host.beginNarrow();
            defer narrow.deinit();
            try expectError(error.Hy4LogitsBlocksHeld, hy4_kv.pickSolePair(&req_b.logits_fixed, &req_b.logits_turn, m.s));
        }
        const after = core.stats();
        try testing.expectEqual(before.wide_executions, after.wide_executions);
        try testing.expect(after.executions >= before.executions + 4);
    }
    m.dropSeat(0);

    // Part B: full scheduler mid-decode cancel path (Slot A cancelled mid-decode on a prompt long enough to capture a
    // prefill live point, culled BEFORE its connection thread completes/drains it; Slot B takes seat 0, rolls back to
    // the live point, and runs 4 narrow decode ticks before Slot A completes).
    {
        const prompt = try a.alloc(u32, 600);
        defer a.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
        const slot_a = try submitPending(&sv, prompt, 12, false);
        defer endSlot(&sv, slot_a);
        try scheduler.runPrefill(&sv.sch, slot_a);
        try sv.sch.decoding.append(a, slot_a);
        var one_a = [_]*scheduler.Slot{slot_a};
        try scheduler.runDecodeTick(&sv.sch, &one_a);
        try testing.expectEqual(@as(?[]const u8, null), slot_a.error_code);
        try testing.expect(slot_a.legacy_gen.?.pending != null);

        // Client A disconnects mid-decode: `cullDecoding` commits, drops `pending`, and parks seat 0 BEFORE `endSlot(slot_a)`.
        slot_a.cancelled.store(true, .release);
        scheduler.cullDecoding(&sv.sch);
        try testing.expect(slot_a.legacy_gen.?.pending == null);
        try testing.expect(m.seats[0].holder == null and m.seats[0].req.pos > 0);
        try testing.expect(m.seats[0].req.logits_fixed[0] == null and m.seats[0].req.logits_fixed[1] == null);

        // Slot B takes seat 0 while Slot A is still uncompleted and runs 4 narrow decode ticks with zero PlanEscape.
        const slot_b = try submitPending(&sv, prompt, 6, false);
        defer endSlot(&sv, slot_b);
        try scheduler.runPrefill(&sv.sch, slot_b);
        try testing.expect(slot_b.cached_tokens > 0);
        try testing.expectEqual(@as(?u8, 0), slot_b.request.?.as(.hy4flash).?.seat);
        try sv.sch.decoding.append(a, slot_b);
        const before_dec = core.stats();
        var one_b = [_]*scheduler.Slot{slot_b};
        for (0..4) |_| if (slot_b.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one_b);
        const after_dec = core.stats();
        try testing.expectEqual(@as(?[]const u8, null), slot_b.error_code);
        try testing.expectEqual(before_dec.wide_executions, after_dec.wide_executions);
        try testing.expect(slot_b.legacy_gen.?.generated_ids.items.len >= 3);
        scheduler.cullDecoding(&sv.sch);
    }
}

test "hy4 request: two and three resident requests join into batchedForward, match solo tokens and end state, and mid-decode cancel preserves survivors (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    const l = ld.config.static_ledger.?;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try testing.expectEqual(true, sched.batches(&ld.config));
    try testing.expectEqual(true, sched.modelBatches(xfm));
    const prompts = [_][]const u32{
        ids[0..@min(ids.len, 16)],
        ids[4..@min(ids.len, 24)],
        ids[8..@min(ids.len, 32)],
    };
    const max_toks: u32 = 8;
    var solos: [3]SoloResult = undefined;
    var solos_made: usize = 0;
    defer for (0..solos_made) |i| {
        solos[i].tokens.deinit(a);
        solos[i].state.deinit(a);
    };
    for (0..3) |i| {
        solos[i] = try soloRun(&sv, prompts[i], max_toks, false);
        solos_made = i + 1;
    }
    for ([_]usize{ 2, 3 }) |count| {
        hy4_state.joined_ticks_for_test = 0;
        var slots: [3]*scheduler.Slot = undefined;
        var made: usize = 0;
        defer for (0..made) |i| endSlot(&sv, slots[i]);
        var states: [3]?std.ArrayList(u8) = @splat(null);
        defer for (&states) |*s| if (s.*) |*v| v.deinit(a);
        for (0..count) |i| {
            slots[i] = try submitPending(&sv, prompts[i], max_toks, false);
            made = i + 1;
            try scheduler.runPrefill(&sv.sch, slots[i]);
            try sv.sch.decoding.append(a, slots[i]);
            if (i + 1 < count) {
                var act: [3]*scheduler.Slot = undefined;
                var k: usize = 0;
                for (0..made) |j| if (slots[j].joinsTick()) {
                    act[k] = slots[j];
                    k += 1;
                };
                if (k > 0) try scheduler.runDecodeTick(&sv.sch, act[0..k]);
                scheduler.cullDecoding(&sv.sch);
            }
        }
        var ticks: usize = 0;
        while (ticks < 64) : (ticks += 1) {
            var act: [3]*scheduler.Slot = undefined;
            var k: usize = 0;
            for (0..count) |i| if (slots[i].joinsTick()) {
                act[k] = slots[i];
                k += 1;
            };
            if (k == 0) break;
            try scheduler.runDecodeTick(&sv.sch, act[0..k]);
            for (0..count) |i| if (states[i] == null and !slots[i].joinsTick()) {
                states[i] = try captureRequestBytes(a, m, slots[i].request.?.as(.hy4flash).?);
            };
            scheduler.cullDecoding(&sv.sch);
        }
        try testing.expect(ticks < 64);
        try testing.expect(hy4_state.joined_ticks_for_test > 0);
        for (0..count) |i| {
            try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
            try testing.expectEqualSlices(u32, solos[i].tokens.items, slots[i].legacy_gen.?.generated_ids.items);
            try testing.expectEqualSlices(u8, solos[i].state.items, states[i].?.items);
        }
    }
    hy4_state.joined_ticks_for_test = 0;
    var slots: [3]*scheduler.Slot = undefined;
    var made: usize = 0;
    var ended_flag: [3]bool = @splat(false);
    defer for (0..made) |i| if (!ended_flag[i]) endSlot(&sv, slots[i]);
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks, false);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        try sv.sch.decoding.append(a, slots[i]);
    }
    const bill0 = slots[0].ledger.?.state();
    const bill1 = slots[1].ledger.?.state();
    const bill2 = slots[2].ledger.?.state();
    try testing.expectEqual(bill0 + bill1 + bill2, l.of(.state));
    var all3 = [_]*scheduler.Slot{ slots[0], slots[1], slots[2] };
    try scheduler.runDecodeTick(&sv.sch, &all3);
    try testing.expect(hy4_state.joined_ticks_for_test > 0);
    slots[1].cancelled.store(true, .release);
    scheduler.cullDecoding(&sv.sch);
    try testing.expectEqual(@as(u64, 0), sched.requestBytes(slots[1]));
    try testing.expectEqual(bill0 + bill2, l.of(.state));
    ended_flag[1] = true;
    endSlot(&sv, slots[1]);
    var ticks: usize = 0;
    while (ticks < 64) : (ticks += 1) {
        var act: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for ([_]usize{ 0, 2 }) |i| if (slots[i].joinsTick()) {
            act[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(ticks < 64);
    for ([_]usize{ 0, 2 }) |i| {
        try testing.expect(slots[i].error_code == null);
        try testing.expectEqualSlices(u32, solos[i].tokens.items, slots[i].legacy_gen.?.generated_ids.items);
        try testing.expectEqual(@as(u64, 0), sched.requestBytes(slots[i]));
    }
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
}

test "hy4 request: a drafting slot rides rows only on a batching load, unconstrained and unpenalised (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try testing.expect(sched.modelBatches(xfm));
    const slot = try submitPending(&sv, ids[0..@min(ids.len, 24)], 6, true);
    defer endSlot(&sv, slot);
    try scheduler.runPrefill(&sv.sch, slot);
    const gen = &slot.legacy_gen.?;
    try testing.expect(gen.drafter_on);
    try testing.expectEqual(sched.TickClass.rows_company, sched.tickClass(slot));
    var con: @import("../text/decode_constraints.zig").Constraint = undefined;
    slot.sampling.constraint = &con;
    try testing.expectEqual(sched.TickClass.none, sched.tickClass(slot));
    slot.sampling.constraint = null;
    slot.sampling.repeat_penalty = 1.1;
    try testing.expectEqual(sched.TickClass.none, sched.tickClass(slot));
    slot.sampling.repeat_penalty = 1.0;
    gen.done = true;
    try testing.expectEqual(sched.TickClass.none, sched.tickClass(slot));
    gen.done = false;
    gen.drafter_on = false;
    try testing.expectEqual(sched.TickClass.none, sched.tickClass(slot));
    gen.drafter_on = true;
    const served_was = m.serves_requests;
    m.serves_requests = false;
    defer m.serves_requests = served_was;
    try testing.expectEqual(sched.TickClass.none, sched.tickClass(slot));
}

test "hy4 request: three drafting requests join as plain rows, then the last resumes DFly2 with its solo tokens (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try testing.expect(m.serves_requests);
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const prompts = [_][]const u32{
        ids[0..@min(ids.len, 16)],
        ids[4..@min(ids.len, 24)],
        ids[8..@min(ids.len, 32)],
    };
    // The first two end early, one after the other: company drops to one and the last resumes DFly2.
    const max_toks = [3]u32{ 5, 9, 14 };
    var solos: [3][]const u32 = undefined;
    for (0..3) |i| solos[i] = try DflySoloCache.get(&sv, h.dir, ids, i, max_toks[i]);
    hy4_state.joined_ticks_for_test = 0;
    hy4_sched_knobs.group_ticks_for_test = 0;
    var slots: [3]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| endSlot(&sv, slots[i]);
    var bills: [3]u64 = undefined;
    var grown: [3]bool = @splat(false);
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks[i], true);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        try sv.sch.decoding.append(a, slots[i]);
        bills[i] = slots[i].ledger.?.state();
    }
    var ticks: usize = 0;
    while (ticks < 96) : (ticks += 1) {
        var act: [3]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (0..3) |i| if (slots[i].joinsTick()) {
            act[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        for (0..made) |i| if (!grown[i] and !slots[i].joinsTick()) {
            grown[i] = true;
            const bill = if (slots[i].ledger) |lg| lg.state() else 0;
            if (bill > 0) try testing.expectEqual(bills[i], bill);
        };
        for (0..made) |i| if (slots[i].joinsTick()) try testing.expectEqual(bills[i], slots[i].ledger.?.state());
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(hy4_state.joined_ticks_for_test > 0);
    // Drafting requests in company decode as plain rows: no tick verified a group.
    try testing.expectEqual(@as(u64, 0), hy4_sched_knobs.group_ticks_for_test);
    for (0..3) |i| {
        try testing.expect(grown[i]);
        try testing.expect(slots[i].error_code == null);
        try testing.expectEqualSlices(u32, solos[i], slots[i].legacy_gen.?.generated_ids.items);
        // The last resumed DFly2 once it decoded alone.
        var drafted: u32 = 0;
        for (slots[i].legacy_gen.?.drafter_stats.rows_hist[2..]) |c| drafted += c;
        if (i == 2) try testing.expect(drafted > 0);
    }
}

test "hy4 request: three drafting requests in company verify their drafts as groups and say their solo DFly2 tokens (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const prompts = [_][]const u32{
        ids[0..@min(ids.len, 16)],
        ids[4..@min(ids.len, 24)],
        ids[8..@min(ids.len, 32)],
    };
    const max_toks: u32 = 10;
    var solos: [3][]const u32 = undefined;
    for (0..3) |i| solos[i] = try DflySoloCache.get(&sv, h.dir, ids, i, max_toks);
    const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
    defer turn.end();
    hy4_state.joined_ticks_for_test = 0;
    var slots: [3]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| endSlot(&sv, slots[i]);
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks, true);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        // Keep 3-slot verify within `exactRowsMax()` (16 NAX -> 5/slot, 8 SIMD -> 2/slot) so solo parity holds bit-for-bit.
        slots[i].legacy_gen.?.drafter_diag = .{ .rows = @intCast(@max(2, @divFloor(@as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax())), 3))) };
        try sv.sch.decoding.append(a, slots[i]);
    }
    try testing.expect(m.plans != null);
    const hy4_sched = @import("hy4_sched.zig");
    var streams: [3]hy4_sched_knobs.CopyStreamForTest = undefined;
    for (0..3) |i| streams[i] = .{ .request = slots[i].request.?.as(.hy4flash).?, .tokens = solos[i] };
    hy4_sched_knobs.copy_streams_for_test = &streams;
    defer hy4_sched_knobs.copy_streams_for_test = null;
    const core = @import("../tensor/core.zig");
    hy4_sched_knobs.groups_on_for_test = true;
    defer hy4_sched_knobs.groups_on_for_test = false;
    hy4_sched_knobs.group_ticks_for_test = 0;
    hy4_sched_knobs.groups_refused_for_test = 0;
    const before = core.stats();
    var rounds: usize = 0;
    while (rounds < 64) : (rounds += 1) {
        var active: [3]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (0..3) |i| if (slots[i].joinsTick()) {
            active[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        var live: [3]*scheduler.Slot = undefined;
        const n = try scheduler.batchedTickRows(&sv.sch, active[0..k], &live);
        if (n == 0) continue;
        var batch: []*scheduler.Slot = live[0..n];
        var toks: [3]u32 = undefined;
        var ctxs: [3]*@import("../trunk.zig").ForwardCtx = undefined;
        for (batch, 0..) |slot, i| {
            toks[i] = slot.legacy_gen.?.next_token_id;
            ctxs[i] = &slot.legacy_gen.?.ctx;
        }
        const out = try hy4_sched.batchedForward(&sv.sch, a, xfm, &batch, toks[0..n], ctxs[0..n], &.{}, .{ .moe_positions = false, .advances_offset = true }, null);
        for (out) |o| _ = mlx.mlx_array_free(o);
        a.free(out);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(rounds < 64);
    try testing.expect(hy4_state.joined_ticks_for_test > 0);
    const after = core.stats();
    errdefer std.debug.print("group ticks {d}: exec {d} wide {d} refused {d}\n", .{ hy4_sched_knobs.group_ticks_for_test, after.executions - before.executions, after.wide_executions - before.wide_executions, hy4_sched_knobs.groups_refused_for_test });
    try testing.expect(hy4_sched_knobs.group_ticks_for_test > 0);
    try testing.expectEqual(@as(u64, 0), hy4_sched_knobs.groups_refused_for_test);
    try testing.expect(after.executions - before.executions > 0);
    try testing.expectEqual(@as(u64, 0), after.wide_executions - before.wide_executions);
    for (0..3) |i| {
        const gen = &slots[i].legacy_gen.?;
        errdefer std.debug.print("slot {d}: error {?s}, {d} tokens, {} accepted over {d} rounds, hist {any}\n", .{ i, slots[i].error_code, gen.generated_ids.items.len, gen.drafter_stats.accepted, gen.drafter_stats.rounds, gen.drafter_stats.rows_hist[1..9] });
        try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
        try testing.expectEqualSlices(u32, solos[i], gen.generated_ids.items);
        var drafted: u32 = 0;
        for (gen.drafter_stats.rows_hist[2..]) |c| drafted += c;
        try testing.expect(drafted > 0);
        try testing.expectEqual(@as(u32, 0), gen.drafter_stats.plain);
        try testing.expect(gen.drafter_stats.accepted > 0);
        try testing.expect(gen.generated_ids.items.len > gen.drafter_stats.rounds);
    }
}

fn expectBlockShapes(m: *const hy4_model.Model, slots: []const *scheduler.Slot) !void {
    const want = [2]c_int{ m.logits_rows, @intCast(m.config.vocab) };
    for (slots) |slot| {
        const r = slot.request.?.as(.hy4flash).?;
        for (r.logits_fixed) |b| try testing.expectEqualSlices(c_int, &want, mlx.getShape(b.?));
    }
}

test "hy4 request: a request's logits blocks keep one shape across a group tick, a joined tick and a solo forward, none asking the pool (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    // The joined cap above a verify block's rows is what makes the two shapes differ.
    if (m.logits_rows <= @import("hy4_forward.zig").verify_rows_max) return error.SkipZigTest;
    const prompts = [_][]const u32{ ids[0..@min(ids.len, 16)], ids[4..@min(ids.len, 24)], ids[8..@min(ids.len, 32)] };
    const max_toks: u32 = 12;
    var solos: [3][]const u32 = undefined;
    for (0..3) |i| solos[i] = try DflySoloCache.get(&sv, h.dir, ids, i, max_toks);
    const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
    defer turn.end();
    var slots: [3]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| endSlot(&sv, slots[i]);
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks, true);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        // Keep 3-slot verify within `exactRowsMax()` (16 NAX -> 5/slot, 8 SIMD -> 2/slot) so solo parity holds bit-for-bit.
        slots[i].legacy_gen.?.drafter_diag = .{ .rows = @intCast(@max(2, @divFloor(@as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax())), 3))) };
        try sv.sch.decoding.append(a, slots[i]);
    }
    try testing.expect(m.plans != null);
    const hy4_sched = @import("hy4_sched.zig");
    const core = @import("../tensor/core.zig");
    // A group tick.
    hy4_sched_knobs.groups_on_for_test = true;
    defer hy4_sched_knobs.groups_on_for_test = false;
    hy4_sched_knobs.group_ticks_for_test = 0;
    {
        var batch: []*scheduler.Slot = slots[0..];
        var toks: [3]u32 = undefined;
        var ctxs: [3]*@import("../trunk.zig").ForwardCtx = undefined;
        for (batch, 0..) |slot, i| {
            toks[i] = slot.legacy_gen.?.next_token_id;
            ctxs[i] = &slot.legacy_gen.?.ctx;
        }
        const out = try hy4_sched.batchedForward(&sv.sch, a, xfm, &batch, &toks, &ctxs, &.{}, .{ .moe_positions = false, .advances_offset = true }, null);
        for (out) |o| _ = mlx.mlx_array_free(o);
        a.free(out);
    }
    try testing.expectEqual(@as(u64, 1), hy4_sched_knobs.group_ticks_for_test);
    try expectBlockShapes(m, &slots);
    // A plain joined tick, then one request's solo planned forward.
    hy4_sched_knobs.groups_on_for_test = false;
    try scheduler.runDecodeTick(&sv.sch, slots[0..3]);
    try expectBlockShapes(m, &slots);
    try scheduler.runDecodeTick(&sv.sch, slots[0..1]);
    try expectBlockShapes(m, &slots);
    // Group rounds through the scheduler's own tick, inside the sealed turn: no wide phase, no ask past the plan.
    hy4_sched_knobs.groups_on_for_test = true;
    const wide_before = core.stats().wide_executions;
    for (0..2) |_| {
        const was_stats = core.stats();
        try scheduler.runDecodeTick(&sv.sch, slots[0..3]);
        const now = core.stats();
        // The plan's own scratch asks stay far under a logits block: a round that made one asks its bytes more.
        const block_bytes: u64 = @as(u64, @intCast(m.logits_rows)) * m.config.vocab * 4;
        try testing.expect(now.ask_bytes - was_stats.ask_bytes < block_bytes);
        try testing.expect(now.pool_bytes -| was_stats.pool_bytes < block_bytes);
        try testing.expectEqual(was_stats.closed_asks, now.closed_asks);
        try testing.expectEqual(was_stats.wide_asks, now.wide_asks);
        try expectBlockShapes(m, &slots);
    }
    try testing.expect(hy4_sched_knobs.group_ticks_for_test > 1);
    try testing.expectEqual(wide_before, core.stats().wide_executions);
    hy4_sched_knobs.groups_on_for_test = false;
    var ticks: usize = 0;
    while (ticks < 96) : (ticks += 1) {
        var act: [3]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (0..3) |i| if (slots[i].joinsTick()) {
            act[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    for (0..3) |i| {
        try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
        try testing.expectEqualSlices(u32, solos[i], slots[i].legacy_gen.?.generated_ids.items);
    }
}

/// Three drafting requests decode in group ticks whose drafts equal their solo streams (every draft accepted), so a round
/// commits as many rows as it verifies; `end_at` makes each request's end-of-turn id its solo stream's token at that index.
fn groupRoundsCut(max_toks: u32, end_at: ?usize) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const prompts = [_][]const u32{ ids[0..@min(ids.len, 16)], ids[4..@min(ids.len, 24)], ids[8..@min(ids.len, 32)] };
    var solos: [3][]const u32 = undefined;
    for (0..3) |i| solos[i] = try DflySoloCache.get(&sv, h.dir, ids, i, 12);
    const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
    defer turn.end();
    var slots: [3]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| endSlot(&sv, slots[i]);
    const exact_rows: u8 = @intCast(@max(2, @divFloor(@as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax())), 3)));
    const effective_end: ?usize = if (end_at) |at| @min(at, @as(usize, exact_rows) - 1) else null;
    for (0..3) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks, true);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        // Keep 3-slot verify within `exactRowsMax()` (16 NAX -> 5/slot, 8 SIMD -> 2/slot) so solo parity holds bit-for-bit.
        slots[i].legacy_gen.?.drafter_diag = .{ .rows = exact_rows };
        try sv.sch.decoding.append(a, slots[i]);
        if (effective_end) |at| {
            slots[i].allocator.free(slots[i].eos_token_ids);
            slots[i].eos_token_ids = try slots[i].allocator.dupe(u32, &.{solos[i][at]});
            slots[i].legacy_gen.?.eos_token_ids = slots[i].eos_token_ids;
        }
    }
    try testing.expect(m.plans != null);
    var streams: [3]hy4_sched_knobs.CopyStreamForTest = undefined;
    for (0..3) |i| streams[i] = .{ .request = slots[i].request.?.as(.hy4flash).?, .tokens = solos[i] };
    hy4_sched_knobs.copy_streams_for_test = &streams;
    defer hy4_sched_knobs.copy_streams_for_test = null;
    hy4_sched_knobs.groups_on_for_test = true;
    defer hy4_sched_knobs.groups_on_for_test = false;
    hy4_sched_knobs.group_ticks_for_test = 0;
    var rounds: usize = 0;
    while (rounds < 64) : (rounds += 1) {
        var active: [3]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (0..3) |i| if (slots[i].joinsTick()) {
            active[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, active[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(hy4_sched_knobs.group_ticks_for_test > 0);
    for (0..3) |i| {
        const gen = &slots[i].legacy_gen.?;
        try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
        // The serial round stops its verify width at the budget and at an end-of-turn draft: the generator's tokens end there.
        const want: usize = if (effective_end) |at| std.mem.indexOfScalar(u32, solos[i], solos[i][at]).? + 1 else max_toks;
        try testing.expectEqualSlices(u32, solos[i][0..want], gen.generated_ids.items);
        if (effective_end == null) try testing.expectEqual(slots[i].completion_tokens, gen.completion_tokens);
    }
}

test "hy4 request: a group round stops at max_tokens where the serial round does, the generator's count the slot's (HY4_STQ_TINY)" {
    try groupRoundsCut(6, null);
}

test "hy4 request: a group round ends on an end-of-turn draft and verifies nothing past it (HY4_STQ_TINY)" {
    try groupRoundsCut(12, 2);
}

fn submitWith(sv: *Served, prompt: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !*scheduler.Slot {
    const slot = try sv.sch.submit(.{
        .model = sv.entry,
        .prompt_ids = prompt,
        .sampling = sampling,
        .eos_token_ids = &.{},
        .max_tokens = n,
        .enable_mtp = false,
        .mtp = null,
    });
    _ = sv.sch.pending.orderedRemove(0);
    return slot;
}

fn soloTokensWith(sv: *Served, prompt: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    const a = testing.allocator;
    const slot = try submitWith(sv, prompt, n, sampling);
    defer endSlot(sv, slot);
    try scheduler.runPrefill(&sv.sch, slot);
    if (!scheduler.postPrefillTerminal(&sv.sch, slot)) {
        try sv.sch.decoding.append(a, slot);
        var one = [_]*scheduler.Slot{slot};
        while (slot.joinsTick()) try scheduler.runDecodeTick(&sv.sch, &one);
    }
    if (slot.error_code != null) return error.RequestFailed;
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(a);
    try tokens.appendSlice(a, slot.legacy_gen.?.generated_ids.items);
    scheduler.cullDecoding(&sv.sch);
    return tokens;
}

test "hy4 request: a joined tick draws each row through its own planned sample root, greedy and top-p alike (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    try testing.expect(sched.batches(&ld.config));
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try testing.expect(sched.modelBatches(xfm));
    const p = m.plans.?;
    try testing.expect(p.sample.planned);
    const greedy: @import("../sampler.zig").SamplingParams = .{ .temperature = 0 };
    const top_p: @import("../sampler.zig").SamplingParams = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 40, .seed = 7 };
    const prompt_a = ids[0..@min(ids.len, 24)];
    const prompt_b = ids[5..@min(ids.len, 35)];
    var solo_a = try soloTokensWith(&sv, prompt_a, 8, greedy);
    defer solo_a.deinit(a);
    var solo_b = try soloTokensWith(&sv, prompt_b, 8, top_p);
    defer solo_b.deinit(a);
    const slot_a = try submitWith(&sv, prompt_a, 8, greedy);
    defer endSlot(&sv, slot_a);
    const slot_b = try submitWith(&sv, prompt_b, 8, top_p);
    defer endSlot(&sv, slot_b);
    try scheduler.runPrefill(&sv.sch, slot_a);
    try sv.sch.decoding.append(a, slot_a);
    try scheduler.runPrefill(&sv.sch, slot_b);
    try sv.sch.decoding.append(a, slot_b);
    const draws = p.sample.draws;
    const joined = hy4_state.joined_ticks_for_test;
    var total_draws: u64 = 0;
    while (slot_a.joinsTick() or slot_b.joinsTick()) {
        var active: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        if (slot_a.joinsTick()) {
            active[k] = slot_a;
            k += 1;
        }
        if (slot_b.joinsTick()) {
            active[k] = slot_b;
            k += 1;
        }
        try scheduler.runDecodeTick(&sv.sch, active[0..k]);
        scheduler.cullDecoding(&sv.sch);
        total_draws = p.sample.draws - draws;
    }
    const ticks = hy4_state.joined_ticks_for_test - joined;
    try testing.expect(ticks > 0);
    // Every joined row's draw is an execution of its own mix's root.
    try testing.expectEqual(2 * ticks, total_draws);
    try testing.expect(slot_a.error_code == null and slot_b.error_code == null);
    try testing.expectEqualSlices(u32, solo_a.items, slot_a.legacy_gen.?.generated_ids.items);
    try testing.expectEqualSlices(u32, solo_b.items, slot_b.legacy_gen.?.generated_ids.items);
}

test "hy4 request: a joined tick whose shorter row ends in the drain leaves the survivor its solo tokens (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    try testing.expect(sched.modelBatches(xfm));
    const greedy: @import("../sampler.zig").SamplingParams = .{ .temperature = 0 };
    const prompt_a = ids[0..@min(ids.len, 24)];
    const prompt_b = ids[5..@min(ids.len, 35)];
    var solo_a = try soloTokensWith(&sv, prompt_a, 3, greedy);
    defer solo_a.deinit(a);
    var solo_b = try soloTokensWith(&sv, prompt_b, 9, greedy);
    defer solo_b.deinit(a);
    const slot_a = try submitWith(&sv, prompt_a, 3, greedy);
    defer endSlot(&sv, slot_a);
    try scheduler.runPrefill(&sv.sch, slot_a);
    try sv.sch.decoding.append(a, slot_a);
    // Two single ticks leave the short row at its last token, so the join tick's drain ends it.
    var one = [_]*scheduler.Slot{slot_a};
    var early: usize = 0;
    while (early < 2 and slot_a.joinsTick()) : (early += 1) try scheduler.runDecodeTick(&sv.sch, &one);
    const slot_b = try submitWith(&sv, prompt_b, 9, greedy);
    defer endSlot(&sv, slot_b);
    try scheduler.runPrefill(&sv.sch, slot_b);
    try sv.sch.decoding.append(a, slot_b);
    var ticks: usize = 0;
    while ((slot_a.joinsTick() or slot_b.joinsTick()) and ticks < 32) : (ticks += 1) {
        var active: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for ([_]*scheduler.Slot{ slot_a, slot_b }) |s| if (s.joinsTick()) {
            active[k] = s;
            k += 1;
        };
        try scheduler.runDecodeTick(&sv.sch, active[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(ticks < 32);
    errdefer std.debug.print("errors A={?s} B={?s}, B ids {any}\n", .{ slot_a.error_code, slot_b.error_code, slot_b.legacy_gen.?.generated_ids.items });
    try testing.expect(slot_a.error_code == null and slot_b.error_code == null);
    try testing.expectEqualSlices(u32, solo_a.items, slot_a.legacy_gen.?.generated_ids.items);
    try testing.expectEqualSlices(u32, solo_b.items, slot_b.legacy_gen.?.generated_ids.items);
}

test "hy4 request: two drafting requests whose shorter one ends at the joined tick's entry leave the survivor its solo DFly2 tokens (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const prompts = [_][]const u32{ ids[0..@min(ids.len, 16)], ids[4..@min(ids.len, 24)] };
    const solo_long = try DflySoloCache.get(&sv, h.dir, ids, 1, 14);
    const slots = [2]*scheduler.Slot{ try submitPending(&sv, prompts[0], 14, true), try submitPending(&sv, prompts[1], 14, true) };
    defer for (slots) |s| endSlot(&sv, s);
    for (slots) |s| {
        try scheduler.runPrefill(&sv.sch, s);
        try sv.sch.decoding.append(a, s);
    }
    // A drafting row leaves no pipeline to drain, so the short row's budget is spent as the tick starts: the batch's
    // entry ends it and leaves the other row alone.
    const short = &slots[0].legacy_gen.?;
    short.max_tokens = short.step;
    var ticks: usize = 0;
    while (ticks < 96) : (ticks += 1) {
        var act: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (slots) |s| if (s.joinsTick()) {
            act[k] = s;
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(ticks < 96);
    errdefer std.debug.print("errors {?s} {?s}\n", .{ slots[0].error_code, slots[1].error_code });
    try testing.expect(slots[0].error_code == null and slots[1].error_code == null);
    try testing.expectEqualSlices(u32, solo_long, slots[1].legacy_gen.?.generated_ids.items);
}

test "hy4 request: a drafting row its partner's entry stop leaves alone counts its pending pad once (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 4;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const prompts = [_][]const u32{ ids[0..@min(ids.len, 16)], ids[4..@min(ids.len, 24)] };
    const slots = [2]*scheduler.Slot{ try submitPending(&sv, prompts[0], 14, true), try submitPending(&sv, prompts[1], 14, true) };
    defer for (slots) |s| endSlot(&sv, s);
    for (slots) |s| {
        try scheduler.runPrefill(&sv.sch, s);
        try sv.sch.decoding.append(a, s);
    }
    const short = &slots[0].legacy_gen.?;
    short.max_tokens = short.step;
    // The survivor's pending token is the second pad of a run: counted twice it would end the request, counted once
    // it leaves a run of two.
    const survivor = &slots[1].legacy_gen.?;
    survivor.next_token_id = 0;
    survivor.consecutive_pad = 1;
    var both = [_]*scheduler.Slot{ slots[0], slots[1] };
    try scheduler.runDecodeTick(&sv.sch, &both);
    errdefer std.debug.print("pad run {d}, finished {}, error {?s}\n", .{ survivor.consecutive_pad, slots[1].finished, slots[1].error_code });
    try testing.expect(slots[0].finished and !slots[1].finished);
    try testing.expectEqual(@as(u32, 2), survivor.consecutive_pad);
    try testing.expect(slots[1].error_code == null);
}

/// A served SSD-only load of the tiny, a prompt of `len` tokens from `ids` at `stride`, asked twice with `n` greedy tokens.
fn repeatOnSsd(ld: *Load, dir: []const u8, ids: []const u32, len: usize, stride: usize, n: u32) !struct { first: u32, second: u32, same: bool, points: [8]u32, count: usize } {
    const a = testing.allocator;
    var sv: Served = undefined;
    try sv.init(ld, dir);
    defer sv.deinit();
    const prompt = try a.alloc(u32, len);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * stride + 1) % ids.len];
    var r1: u32 = 0;
    var first = try sv.request(prompt, n, &r1);
    defer first.deinit(a);
    // The seat goes between the turns, as under admission pressure: the repeat has the tier alone.
    sv.releaseParked();
    var r2: u32 = 0;
    var second = try sv.request(prompt, n, &r2);
    defer second.deinit(a);
    sv.releaseParked();
    var out: @TypeOf(repeatOnSsd(ld, dir, ids, len, stride, n) catch unreachable) = .{ .first = r1, .second = r2, .same = std.mem.eql(u32, first.items, second.items), .points = @splat(0), .count = 0 };
    for (sv.entry.prefix_cache.?.disk.?.entries.items) |e| for (e.ssm_positions) |p| if (out.count < out.points.len) {
        out.points[out.count] = p;
        out.count += 1;
    };
    return out;
}

test "hy4 request: a served SSD-first load persists a prompt's end point only at or past the persist floor, and a repeat restores from one it holds (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const floor = @import("../kv_disk_cache.zig").MIN_PERSIST_TOKENS;
    // A 512-token prompt's end point stands under the floor (the prefill's backoff): it is not persisted, so its repeat
    // re-prefills; only the reply's end, past the repeat's own reach, is written.
    const short = try repeatOnSsd(h.ld, h.dir, ids, floor, 3, 2);
    errdefer std.debug.print("512: restored {d} then {d}, points {any}\n", .{ short.first, short.second, short.points[0..short.count] });
    for (short.points[0..short.count]) |p| try testing.expect(p >= floor);
    try testing.expectEqual(@as(u32, 0), short.second);
    try testing.expect(short.same);
    // A 600-token prompt's end point is past the floor: it is persisted and its repeat restores from it.
    const long = try repeatOnSsd(h.ld, h.dir, ids, 600, 5, 2);
    errdefer std.debug.print("600: restored {d} then {d}, points {any}\n", .{ long.first, long.second, long.points[0..long.count] });
    try testing.expect(long.second >= floor and long.second < 600);
    try testing.expect(long.same);
}

test "hy4 request: a served reply's end point serves the next turn that adds to the reply; a re-issue of prompt and reply exactly restores at the prompt's end point (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const prompt = try a.alloc(u32, 600);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + 2) % ids.len];
    var r0: u32 = 0;
    var first = try sv.request(prompt, 4, &r0);
    defer first.deinit(a);
    const end = prompt.len + first.items.len;
    const turn = try a.alloc(u32, end + 1);
    defer a.free(turn);
    @memcpy(turn[0..prompt.len], prompt);
    @memcpy(turn[prompt.len..end], first.items);
    turn[end] = ids[3];
    // The seat goes before each turn, as under admission pressure, so each restores from the tier.
    sv.releaseParked();
    // The exact re-issue's restore stops one token short of the reply's end point, so it takes the prompt's.
    var exact: u32 = 0;
    var e = try sv.request(turn[0..end], 2, &exact);
    e.deinit(a);
    errdefer std.debug.print("exact re-issue of {d} tokens restored {d}\n", .{ end, exact });
    try testing.expect(exact >= kv_floor() and exact < prompt.len);
    sv.releaseParked();
    // A turn that adds a token after the reply restores at the reply's end.
    var next: u32 = 0;
    var t = try sv.request(turn, 2, &next);
    t.deinit(a);
    errdefer std.debug.print("the next turn of {d} tokens restored {d}\n", .{ turn.len, next });
    try testing.expect(next >= end);
}

test "hy4 request: a next turn whose history came back through the tokenizer, spelled its way, restores where the turn that carries the forwarded ids does and says its tokens (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var tok = try @import("../text/tokenizer.zig").loadTokenizer(testing.io, a, h.dir);
    defer tok.deinit();
    const prompt = try a.alloc(u32, 600);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + 2) % ids.len];
    // The token a template ends a turn with: an added token, which bounds the reply's text in the next prompt.
    var added = tok.special_tokens.valueIterator();
    const turn_end: u32 = while (added.next()) |id| {
        if (id.* < h.ld.config.vocab_size) break id.*;
    } else return error.SkipZigTest;
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    var want_reused: u32 = 0;
    for ([_]bool{ false, true }) |through_tokenizer| {
        var sv: Served = undefined;
        try sv.init(h.ld, h.dir);
        defer sv.deinit();
        sv.entry.tokenizer = &tok;
        var r: u32 = 0;
        var first = try sv.request(prompt, 4, &r);
        defer first.deinit(a);
        var turn: std.ArrayList(u32) = .empty;
        defer turn.deinit(a);
        try turn.appendSlice(a, prompt);
        try turn.appendSlice(a, first.items);
        if (through_tokenizer) {
            // A client sends text, and the tokenizer spells it its own way: other ids for the same bytes.
            const text = try tok.decode(a, turn.items);
            defer a.free(text);
            const spelled = try tok.encode(a, text);
            defer a.free(spelled);
            // The fixture's ids are no encoding of their text, so the two turns differ from early in the prompt.
            try testing.expect(!std.mem.eql(u32, spelled, turn.items));
            const back = try tok.decode(a, spelled);
            defer a.free(back);
            try testing.expectEqualStrings(text, back);
            turn.clearRetainingCapacity();
            try turn.appendSlice(a, spelled);
        }
        try turn.appendSlice(a, &.{ turn_end, ids[3] });
        var next = try sv.request(turn.items, 3, &r);
        defer next.deinit(a);
        if (!through_tokenizer) {
            want_reused = sv.reused;
            try want.appendSlice(a, next.items);
            try testing.expect(want_reused >= prompt.len + first.items.len);
            continue;
        }
        errdefer std.debug.print("the turn spelled by the tokenizer reused {d} tokens, the forwarded ids {d}\n", .{ sv.reused, want_reused });
        try testing.expectEqual(want_reused, sv.reused);
        try testing.expectEqualSlices(u32, want.items, next.items);
    }
}

/// One conversation through `Served`: each `say` is a request over all of it so far, whose reply and one new token join it.
const Conversation = struct {
    turn: std.ArrayList(u32) = .empty,

    fn say(self: *Conversation, served: *Served, vocab: []const u32, restored: *u32) !void {
        const a = testing.allocator;
        var reply = try served.request(self.turn.items, 4, restored);
        defer reply.deinit(a);
        try self.turn.appendSlice(a, reply.items);
        try self.turn.append(a, vocab[5]);
    }
};

test "hy4 request: two conversations that share a prompt prefix park on a seat each and neither reads or writes the SSD tier on its next turn; a third takes the least recently used seat, whose conversation restores from the tier (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const m = @import("../arch/handle.zig").trunk(h.ld.h).arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(2);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const recs = &hc.arch.hy4flash.recs;

    // A and B share their first `shared` tokens, as two chats under one system prompt do; C shares nothing.
    const len = 1300;
    const shared = 1280;
    var convs: [3]Conversation = .{ .{}, .{}, .{} };
    defer for (&convs) |*c| c.turn.deinit(a);
    for (&convs, 0..) |*c, k| for (0..len) |i| {
        const seed: usize = if (k == 1 and i < shared) 0 else k;
        try c.turn.append(a, ids[(i * (2 * seed + 3) + 17 * seed + 1) % ids.len]);
    };
    var ssd: u32 = 0;
    errdefer {
        std.debug.print("seats:", .{});
        for (m.seats, recs[0..m.seats.len]) |*seat, *rec| {
            std.debug.print(" [pos {d}, record {d} tokens, points", .{ seat.req.pos, rec.tokens.items.len });
            for (rec.points.items) |pt| std.debug.print(" {d}", .{pt.pos});
            std.debug.print("]", .{});
        }
        std.debug.print("; the last request reused {d} tokens, {d} of them from SSD\n", .{ sv.reused, ssd });
    }
    // A's two turns: the second continues the first on A's seat.
    try convs[0].say(&sv, ids, &ssd);
    try convs[0].say(&sv, ids, &ssd);
    try testing.expect(m.seats[0].holder == null and m.seats[0].req.pos > len);
    try testing.expect(sv.reused >= len and ssd == 0);
    // A's record keeps its first prompt's end point, inside the shared prefix: A's state could serve B's prompt that far.
    try testing.expect(recs[0].serves(&m.seats[0].req, m.seats[0].req.kv, convs[1].turn.items, false, std.math.maxInt(usize)) != null);
    const a_tokens = recs[0].tokens.items.len;
    try convs[1].say(&sv, ids, &ssd);
    // B is another conversation: it took the empty seat, and A's state and record stand as its turn left them.
    try testing.expect(m.seats[1].holder == null and m.seats[1].req.pos > 0);
    try testing.expect(m.seats[0].req.pos > shared);
    try testing.expectEqual(a_tokens, recs[0].tokens.items.len);
    if (h.ld.config.static_ledger) |l| {
        try testing.expect(l.of(.parked) > 0);
        try testing.expectEqual(sched.parkedStateBytes(sv.entry), l.of(.parked));
    }

    // Each conversation's next turn: its own seat's state serves it past its first prompt, the tier untouched.
    const written = hc.disk.?.point_bytes_written;
    for (convs[0..2]) |*c| {
        try c.say(&sv, ids, &ssd);
        errdefer std.debug.print("the next turn reused {d} tokens, {d} of them from SSD; the tier grew {d} B\n", .{ sv.reused, ssd, hc.disk.?.point_bytes_written - written });
        try testing.expect(sv.reused >= len);
        try testing.expect(hc.last_restored_live);
        try testing.expectEqual(@as(u32, 0), ssd);
        try testing.expectEqual(written, hc.disk.?.point_bytes_written);
    }
    // While B's next turn decodes, the live KV bytes `/props` reports count A, parked beside it.
    {
        const sch = &sv.sch;
        const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = convs[1].turn.items, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sch.pending.orderedRemove(0);
        defer {
            sch.complete(slot);
            sch.drainCleanupQueue();
        }
        try Served.scheduler.runPrefill(sch, slot);
        try sch.decoding.append(a, slot);
        const current = sch.current_model;
        sch.current_model = sv.entry;
        defer sch.current_model = current;
        Served.scheduler.cullDecoding(sch);
        const beside = sched.parkedBesideLive(sv.entry);
        try testing.expectEqual(hy4_prefix.requestHeldBytes(&m.seats[0].req), beside);
        try testing.expect(beside > 0);
        try testing.expectEqual(Served.scheduler.slotStateBytes(slot) + beside, sch.resident_live_kv_bytes.load(.monotonic));
        var one = [_]*Served.scheduler.Slot{slot};
        while (slot.joinsTick()) try Served.scheduler.runDecodeTick(sch, &one);
        Served.scheduler.cullDecoding(sch);
    }
    // C has no seat of its own and none is empty: A's, used longest ago, gives way with its record on the tier.
    try convs[2].say(&sv, ids, &ssd);
    try testing.expectEqual(@as(u32, 0), sv.reused);
    try testing.expect(hc.disk.?.point_bytes_written > written);
    try testing.expect(m.seats[1].req.pos > shared);
    // A restores from the tier.
    try convs[0].say(&sv, ids, &ssd);
    try testing.expect(ssd >= len);
}

test "hy4 request: a served conversation, plain and drafting, says the same tokens with every pool buffer poisoned (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const drafts = @import("../arch/handle.zig").trunk(h.ld.h).arch_state.hy4flash.drafter != null;
    for ([_]bool{ false, true }) |mtp| {
        if (mtp and !drafts) continue;
        var said: [2]std.ArrayList(u32) = .{ .empty, .empty };
        defer for (&said) |*s| s.deinit(a);
        // Clean, then with 0xFF (a NaN in every float width) over each buffer the pool hands out and each free one:
        // a row past the ones a store holds, read by any forward, changes the reply.
        for ([_]?u8{ null, 0xFF }, &said) |poison, *out| {
            var sv: Served = undefined;
            try sv.init(h.ld, h.dir);
            defer sv.deinit();
            mlx.engine.poison.byte = poison;
            defer mlx.engine.poison.byte = null;
            var turn: std.ArrayList(u32) = .empty;
            defer turn.deinit(a);
            for (0..1060) |i| try turn.append(a, ids[(i * 5 + 2) % ids.len]);
            var f: u32 = 0;
            // A cold prompt across chunks, a turn continued on its seat, and one that rolls the seat back.
            for ([_]usize{ 0, 0, 40 }, 0..) |cut, k| {
                turn.shrinkRetainingCapacity(turn.items.len - cut);
                try turn.append(a, ids[(7 * k + 3) % ids.len]);
                if (poison) |b| _ = mlx.engine.poison.free(b);
                var reply = try sv.requestWith(turn.items, 8, .{ .temperature = 0.0 }, mtp, &f);
                defer reply.deinit(a);
                if (k >= 1) {
                    try testing.expect(sv.reused > 0);
                    try testing.expectEqual(@as(u32, 0), f);
                    try testing.expect(sv.entry.prefix_cache.?.last_restored_live);
                }
                try out.appendSlice(a, reply.items);
                try turn.appendSlice(a, reply.items);
            }
        }
        errdefer std.debug.print("drafting {}: the poisoned conversation said other tokens\n", .{mtp});
        try testing.expectEqualSlices(u32, said[0].items, said[1].items);
    }
}

fn kv_floor() u32 {
    return @import("../kv_disk_cache.zig").MIN_PERSIST_TOKENS;
}

test "hy4 request: batched DFly2 draftBatch + grouped verify at N=2, 4, 8 across ragged depths runs on the arena with zero pool asks and zero late pipelines (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 16;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    const d = &xfm.arch_state.hy4flash.drafter.?;
    const core = @import("../tensor/core.zig");

    // 8 slots with ragged depths spanning below and above the tiny fixture's sparse selection threshold.
    const max_n: usize = @min(8, @as(usize, @intCast(@import("hy4_forward.zig").joinedRowsMax())) / 2);
    if (max_n < 2) return error.SkipZigTest;
    const max_toks: u32 = 8;
    var solos: [8]std.ArrayList(u32) = undefined;
    var solos_made: usize = 0;
    defer for (0..solos_made) |i| solos[i].deinit(a);
    var prompts_buf: [8][48]u32 = undefined;
    var prompts: [8][]const u32 = undefined;
    for (0..max_n) |i| {
        const len: usize = 10 + i * 5;
        for (prompts_buf[i][0..len], 0..) |*t, j| t.* = ids[(j * (i + 3) + i) % ids.len];
        prompts[i] = prompts_buf[i][0..len];
        solos[i] = try soloTokens(&sv, prompts[i], max_toks, true);
        solos_made = i + 1;
    }

    const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
    defer turn.end();
    var slots: [8]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| endSlot(&sv, slots[i]);
    for (0..max_n) |i| {
        slots[i] = try submitPending(&sv, prompts[i], max_toks, true);
        made = i + 1;
        try scheduler.runPrefill(&sv.sch, slots[i]);
        try sv.sch.decoding.append(a, slots[i]);
    }
    try testing.expect(m.plans != null);

    // Direct `runDraftBatch` at N=2, 4, max_n inside the sealed turn: zero closed/wide asks, zero misses, valid ids/conf.
    const late_before = mlx.engine.latePipelines();
    const st_before = core.stats();
    for ([_]usize{ 2, @min(4, max_n), max_n }) |k| {
        if (k < 2) continue;
        const n_use = @import("hy4_plan.zig").groupDraftWidth(@as(usize, m.config.dfly.draft), @intCast(@import("hy4_forward.zig").joinedRowsMax()), k);
        if (n_use == 0) continue;
        var reqs: [8]*hy4_model.Request = undefined;
        var t1s: [8]u32 = undefined;
        var out: [8]@import("hy4_dfly.zig").Drafter.Draft = undefined;
        for (0..k) |i| {
            reqs[i] = slots[i].request.?.as(.hy4flash).?;
            t1s[i] = slots[i].legacy_gen.?.next_token_id;
        }
        try @import("hy4_plan.zig").runDraftBatch(m, d, reqs[0..k], t1s[0..k], n_use, out[0..k]);
        defer for (out[0..k]) |*dr| dr.deinit();
        for (0..k) |i| {
            try testing.expectEqual(n_use + 1, out[i].ids.len);
            try testing.expectEqual(t1s[i], out[i].ids[0]);
            for (out[i].ids[1..]) |id| try testing.expect(id < m.config.vocab);
            for (out[i].conf) |cf| try testing.expect(std.math.isFinite(cf) and cf >= 0 and cf <= 1);
        }
    }
    const st_after = core.stats();
    try testing.expectEqual(st_before.closed_asks, st_after.closed_asks);
    try testing.expectEqual(st_before.wide_asks, st_after.wide_asks);
    try testing.expectEqual(st_before.wide_executions, st_after.wide_executions);

    // Now drive all `max_n` slots to completion under grouped DFly2: every slot matches solo tokens bit-for-bit!
    hy4_sched_knobs.groups_on_for_test = true;
    defer hy4_sched_knobs.groups_on_for_test = false;
    hy4_sched_knobs.group_ticks_for_test = 0;
    var rounds: usize = 0;
    while (rounds < 64) : (rounds += 1) {
        var act: [8]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (0..max_n) |i| if (slots[i].joinsTick()) {
            act[k] = slots[i];
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expect(hy4_sched_knobs.group_ticks_for_test > 0);
    try testing.expectEqual(late_before, mlx.engine.latePipelines());
    const joined_cap: usize = @intCast(@import("hy4_forward.zig").joinedRowsMax());
    const exact_grouped = max_n * @import("hy4_forward.zig").groupRows(m.config.dfly.draft, joined_cap, max_n) <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
    for (0..max_n) |i| {
        try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
        const got = slots[i].legacy_gen.?.generated_ids.items;
        if (exact_grouped) {
            try testing.expectEqualSlices(u32, solos[i].items, got);
        } else {
            // At 17..32 joined rows (e.g. 8x4 = 32 on M5 NAX), dense STQ uses precompiled INT8 `projectRowsI8` and
            // routed MoE uses sorted GEMM `moePrefillEarlyTo`, so synthetic tiny-weight greedy argmax can branch;
            // verify full token completion, valid vocab ids, zero errors, and zero late pipelines (logit cosine
            // agreement is covered by `hy4_plan_test.zig`).
            try testing.expectEqual(solos[i].items.len, got.len);
            for (got) |tok| try testing.expect(tok < m.config.vocab);
        }
    }
}

test "hy4 request: a slot without handover past the sparse threshold joins grouped DFly2 with zero PlanMiss and matches solo (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    var sv: Served = undefined;
    try sv.init(ld, h.dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;

    const thr: usize = @as(usize, m.config.indexer.group_topk) * m.config.indexer.group;
    const prompt_len: usize = @max(thr + 6, 16);
    var p0_buf: [64]u32 = undefined;
    var p1_buf: [64]u32 = undefined;
    if (prompt_len > p0_buf.len) return error.SkipZigTest;
    for (0..prompt_len) |j| {
        p0_buf[j] = ids[(j * 3 + 1) % ids.len];
        p1_buf[j] = ids[(j * 5 + 2) % ids.len];
    }
    const max_toks: u32 = 8;
    var solo0 = try soloTokens(&sv, p0_buf[0..prompt_len], max_toks, true);
    defer solo0.deinit(a);
    var solo1 = try soloTokens(&sv, p1_buf[0..prompt_len], max_toks, true);
    defer solo1.deinit(a);

    const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
    defer turn.end();
    var slot0 = try submitPending(&sv, p0_buf[0..prompt_len], max_toks, true);
    defer endSlot(&sv, slot0);
    var slot1 = try submitPending(&sv, p1_buf[0..prompt_len], max_toks, true);
    defer endSlot(&sv, slot1);
    try scheduler.runPrefill(&sv.sch, slot0);
    try scheduler.runPrefill(&sv.sch, slot1);
    try sv.sch.decoding.append(a, slot0);
    try sv.sch.decoding.append(a, slot1);

    // Simulate slot0 having completed a `keep_hidden = false` plain-pipeline step past `thr` before joining slot1:
    // drop its handover (`last_hidden` and sparse `last_picks`), leaving slot1 with intact handover so `[1, budget]`
    // must permute to `[budget, 1]` and refresh slot0's handover without hitting `PlanMiss`.
    const req0 = slot0.request.?.as(.hy4flash).?;
    const req1 = slot1.request.?.as(.hy4flash).?;
    req0.dropHidden();
    req0.dropPicks();
    try testing.expect(!m.hasHandover(req0));
    try testing.expect(m.hasHandover(req1));

    const late_before = mlx.engine.latePipelines();
    hy4_sched_knobs.groups_on_for_test = true;
    defer hy4_sched_knobs.groups_on_for_test = false;
    hy4_sched_knobs.group_ticks_for_test = 0;

    // First grouped tick: slot0 rides as plain 1 row (refreshing handover), slot1 verifies at full budget.
    var pair = [_]*scheduler.Slot{ slot0, slot1 };
    try scheduler.runDecodeTick(&sv.sch, &pair);
    scheduler.cullDecoding(&sv.sch);
    try testing.expect(m.hasHandover(req0));
    try testing.expect(hy4_sched_knobs.group_ticks_for_test >= 1);

    // Drive both slots to completion under grouped DFly2.
    var rounds: usize = 0;
    while (rounds < 32) : (rounds += 1) {
        var act: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for ([_]*scheduler.Slot{ slot0, slot1 }) |sl| if (sl.joinsTick()) {
            act[k] = sl;
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(&sv.sch, act[0..k]);
        scheduler.cullDecoding(&sv.sch);
    }
    try testing.expectEqual(late_before, mlx.engine.latePipelines());
    try testing.expectEqual(@as(?[]const u8, null), slot0.error_code);
    try testing.expectEqual(@as(?[]const u8, null), slot1.error_code);
    try testing.expectEqualSlices(u32, solo0.items, slot0.legacy_gen.?.generated_ids.items);
    try testing.expectEqualSlices(u32, solo1.items, slot1.legacy_gen.?.generated_ids.items);
}

test "hy4 seats: unpublished, errored, or empty seated requests park zero bytes, clear orphan live and turn, and never evict a healthy parked seat (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(2);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const recs = &hc.arch.hy4flash.recs;

    const p_a = ids[0..@min(ids.len, 32)];
    var p_b_buf: [32]u32 = undefined;
    var p_c_buf: [32]u32 = undefined;
    for (0..32) |i| {
        p_b_buf[i] = ids[(i * 5 + 3) % ids.len];
        p_c_buf[i] = ids[(i * 7 + 5) % ids.len];
    }

    // Healthy conversation A parks on seat 0.
    var ssd: u32 = 0;
    {
        var reply = try sv.request(p_a, 4, &ssd);
        defer reply.deinit(a);
    }
    const a_pos = m.seats[0].req.pos;
    const a_bytes = hy4_prefix.requestHeldBytes(&m.seats[0].req);
    try testing.expect(a_pos > 0 and a_bytes > 0);
    const l = h.ld.config.static_ledger.?;

    // Unpublished prefill on seat 1 (finished without publishLive, as on pad-only or latched error): must park 0
    // bytes, clear seat.turn and orphan live, and leave healthy seat 0 untouched.
    {
        const slot = try submitPending(&sv, &p_b_buf, 4, false);
        defer endSlot(&sv, slot);
        try scheduler.runPrefill(&sv.sch, slot);
        const r = slot.request.?.as(.hy4flash).?;
        try testing.expectEqual(@as(?u8, 1), r.seat);
        try testing.expect(r.pos > 0);
        slot.finished = true;
    }
    try testing.expectEqual(@as(usize, 0), m.seats[1].req.pos);
    try testing.expectEqual(@as(u64, 0), hy4_prefix.requestHeldBytes(&m.seats[1].req));
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), recs[1].tokens.items.len);
    try testing.expectEqual(@as(usize, 0), recs[1].points.items.len);
    try testing.expectEqual(a_bytes, l.of(.parked));

    // Errored seated request on seat 1 (even if live was populated): must park 0 bytes and clear live/turn.
    {
        const slot = try submitPending(&sv, &p_b_buf, 4, false);
        defer endSlot(&sv, slot);
        try scheduler.runPrefill(&sv.sch, slot);
        const r = slot.request.?.as(.hy4flash).?;
        try testing.expectEqual(@as(?u8, 1), r.seat);
        sched.publishLive(&sv.sch, slot, hc, &p_b_buf);
        slot.error_code = try slot.allocator.dupe(u8, "internal_error");
    }
    try testing.expectEqual(@as(usize, 0), m.seats[1].req.pos);
    try testing.expectEqual(@as(u64, 0), hy4_prefix.requestHeldBytes(&m.seats[1].req));
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), recs[1].tokens.items.len);
    try testing.expectEqual(a_bytes, l.of(.parked));

    // Empty r.pos == 0 seated request with an orphan Live record: must clear orphan Live and park 0 bytes.
    {
        const slot = try submitPending(&sv, &p_b_buf, 4, false);
        defer endSlot(&sv, slot);
        try static_bill.admit(slot);
        try testing.expect(sched.restoreTarget(slot, xfm) != null);
        const r = slot.request.?.as(.hy4flash).?;
        try testing.expectEqual(@as(?u8, 1), r.seat);
        try recs[1].tokens.appendSlice(a, &p_b_buf);
        recs[1].gpa = m.gpa;
        sched.restoreEnd(slot, xfm);
    }
    try testing.expectEqual(@as(usize, 0), m.seats[1].req.pos);
    try testing.expectEqual(@as(u64, 0), hy4_prefix.requestHeldBytes(&m.seats[1].req));
    try testing.expectEqual(@as(usize, 0), recs[1].tokens.items.len);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);

    // Conversation C must take empty seat 1 rather than evicting healthy seat 0.
    {
        var reply = try sv.request(&p_c_buf, 4, &ssd);
        defer reply.deinit(a);
    }
    try testing.expectEqual(a_pos, m.seats[0].req.pos);
    try testing.expect(m.seats[1].req.pos > 0);
}

test "hy4 seats: a short turn restored from a shared SSD system prompt does not let another conversation steal its seat over an empty seat, and rolling back below an unflushed tip flushes it to SSD first (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const kv_disk_cache = @import("../kv_disk_cache.zig");
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(2);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const recs = &hc.arch.hy4flash.recs;

    // Shared system prompt S of 540 tokens; persist S's checkpoint (>= 512) to SSD then drop seats so S lives on SSD.
    const sys_len: usize = 540;
    const turn_len: usize = 560;
    var prompt_b: [turn_len]u32 = undefined;
    var prompt_c: [turn_len]u32 = undefined;
    for (0..sys_len) |i| {
        const tok = ids[(i * 3 + 1) % ids.len];
        prompt_b[i] = tok;
        prompt_c[i] = tok;
    }
    for (sys_len..turn_len) |i| {
        prompt_b[i] = ids[(i * 5 + 2) % ids.len];
        prompt_c[i] = ids[(i * 7 + 3) % ids.len];
    }
    if (prompt_b[sys_len] == prompt_c[sys_len]) prompt_c[sys_len] = (prompt_c[sys_len] + 1) % @as(u32, @intCast(m.config.vocab));

    // Seed SSD with checkpoint at 512 over S.
    {
        var req_seed: hy4_model.Request = .{ .gpa = a };
        defer req_seed.deinit();
        const lent = m.lend(&req_seed);
        defer lent.end();
        m.req().kv = .engine_default;
        try m.reserveFor(600);
        _ = mlx.mlx_array_free(try m.forwardReadout(prompt_b[0..512], .none));
        var cp = try hy4_prefix.captureKept(a, m, 512);
        defer cp.deinit(a);
        var cache = try @import("../kv_cache.zig").KVCache.initWithConfig(a, m.config.layers, .engine_default);
        defer cache.deinit();
        cache.step = 512;
        var cps = [1]@import("../trunk.zig").SSMCheckpoint{cp};
        hy4_prefix.writeThrough(hc, m, &cache, prompt_b[0..512], false, .{}, null, &cps, .prompt_end, m.s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Conversation B takes empty seat 0, restores S at 512 from SSD (live.base == 512), forwards 512..560 + 12 reply
    // tokens with NO prompt-added checkpoint past 512, publishes its unflushed reply tip at 572, and parks on seat 0.
    var b_full: [turn_len + 12]u32 = undefined;
    @memcpy(b_full[0..turn_len], &prompt_b);
    for (b_full[turn_len..], 0..) |*t, i| t.* = ids[(i * 11 + 4) % ids.len];
    {
        var req_b: hy4_model.Request = .{ .gpa = a };
        defer req_b.deinit();
        hy4_prefix.seatRequest(hc, m, &req_b, .engine_default, &prompt_b, false, .{}, 0);
        try testing.expectEqual(@as(?u8, 0), req_b.seat);
        {
            const lent = m.lend(&req_b);
            defer lent.end();
            try m.reserveFor(600);
            var target = try @import("../kv_cache.zig").KVCache.initWithConfig(a, m.config.layers, .engine_default);
            defer target.deinit();
            var off: usize = 0;
            const res = try hc.lookupImpl(&target, &off, @import("../arch/prefix.zig").recurrent("hy4flash", m), m.s, &prompt_b, false, 0, null, &.{}, null, null, null, false, &.{}, .whole);
            try testing.expectEqual(@as(usize, 512), res.matched);
            try testing.expectEqual(@as(usize, 512), recs[0].base);
            _ = mlx.mlx_array_free(try m.forwardReadout(b_full[512..], .none));
            hy4_prefix.publishLive(hc, m, &b_full, false, .{});
        }
        m.parkSeat(&req_b);
    }
    try testing.expectEqual(@as(usize, 512), recs[0].base);
    try testing.expectEqual(@as(?usize, null), recs[0].pointBelow(turn_len));
    try testing.expect(recs[0].unflushed(&hc.disk.?));

    // Unrelated Conversation C shares S[0..540] (matching SSD base 512): must take EMPTY seat 1, NOT steal seat 0.
    {
        var req_c: hy4_model.Request = .{ .gpa = a };
        defer req_c.deinit();
        hy4_prefix.seatRequest(hc, m, &req_c, .engine_default, &prompt_c, false, .{}, 0);
        try testing.expectEqual(@as(?u8, 1), req_c.seat);
        m.parkSeat(&req_c);
    }
    try testing.expectEqual(b_full.len, m.seats[0].req.pos);
    try testing.expectEqual(b_full.len, recs[0].tokens.items.len);

    // Part B: rolling back seat 0 strictly below its unflushed reply tip (572 -> 512) must flush 572 to SSD first.
    {
        var req_fork: hy4_model.Request = .{ .gpa = a };
        defer req_fork.deinit();
        m.takeSeat(&req_fork, 0);
        defer m.parkSeat(&req_fork);
        const lent = m.lend(&req_fork);
        defer lent.end();
        var target = try @import("../kv_cache.zig").KVCache.initWithConfig(a, m.config.layers, .engine_default);
        defer target.deinit();
        var off: usize = 0;
        const res = hy4_prefix.rollbackLive(hc, m, &target, &off, m.s, &prompt_c, false, .{}, null) orelse return error.TestExpectedRollback;
        try testing.expectEqual(@as(usize, 512), res.matched);
    }
    hc.disk.?.drainWriter();
    try testing.expect(b_full.len >= kv_disk_cache.MIN_PERSIST_TOKENS);
    var saved_tip = false;
    for (hc.disk.?.entries.items) |*e| {
        if (std.mem.indexOfScalar(u32, e.ssm_positions, @intCast(b_full.len)) != null) saved_tip = true;
    }
    try testing.expect(saved_tip);
}

test "hy4 seats: cullDecoding republishes resident_live_kv_bytes after parking a cancelled or finished decode slot while idle (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    sv.releaseParked();
    const sch = &sv.sch;
    const prev_model = sch.current_model;
    sch.current_model = sv.entry;
    defer sch.current_model = prev_model;

    const slot_a = try submitPending(&sv, ids[0..@min(ids.len, 24)], 8, false);
    defer endSlot(&sv, slot_a);
    const slot_b = try submitPending(&sv, ids[2..@min(ids.len, 30)], 8, false);
    defer endSlot(&sv, slot_b);
    try scheduler.runPrefill(sch, slot_a);
    try scheduler.runPrefill(sch, slot_b);
    try sch.decoding.append(a, slot_a);
    try sch.decoding.append(a, slot_b);
    var pair = [_]*scheduler.Slot{ slot_a, slot_b };
    try scheduler.runDecodeTick(sch, &pair);
    // Both clients disconnect mid-decode: cullDecoding drops every decoding slot (leaving the server idle),
    // commits & parks them on their seats, and must republish resident_live_kv_bytes AFTER parking.
    slot_a.cancelled.store(true, .release);
    slot_b.cancelled.store(true, .release);
    scheduler.cullDecoding(sch);
    const parked = sched.parkedStateBytes(sv.entry);
    try testing.expect(parked > 0);
    try testing.expectEqual(parked, sch.resident_live_kv_bytes.load(.monotonic));
}

test "hy4 seats: a cancelled or failed take before publishLive leaves surviving parked seat.turn unchanged (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(1);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    var ssd: u32 = 0;
    var ra = try sv.request(prompt_a, 4, &ssd);
    ra.deinit(a);

    const turn_before = m.seats[0].turn;
    const pos_before = m.seats[0].req.pos;
    try testing.expectEqual(@as(usize, 600), turn_before.asked);
    try testing.expectEqual(@as(usize, 604), pos_before);

    const prompt_b = try a.alloc(u32, 640);
    defer a.free(prompt_b);
    @memcpy(prompt_b[0..600], prompt_a);
    for (prompt_b[600..], 600..) |*t, i| t.* = ids[(i * 7 + 2) % ids.len];

    const slot = try submitPending(&sv, prompt_b, 4, false);
    const rb = slot.request.?.as(.hy4flash).?;
    hy4_prefix.seatRequest(hc, m, rb, slot.cache.config, slot.full_prompt, slot.has_tools, .{}, slot.request_id);
    try testing.expectEqual(@as(?u8, 0), rb.seat);
    slot.cancelled.store(true, .release);
    endSlot(&sv, slot);

    try testing.expectEqual(turn_before, m.seats[0].turn);
    try testing.expectEqual(pos_before, m.seats[0].req.pos);
    try testing.expectEqual(pos_before, hc.arch.hy4flash.recs[0].tokens.items.len);
}

test "hy4 parkState syncs before trimming so an in-flight async buffer is evicted and poolFree returns 0 (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const core = @import("../tensor/core.zig");
    const h = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const seats_was = m.seats.len;
    try m.setSeats(1);
    defer m.setSeats(seats_was) catch @panic("hy4 test: a seat is still in use after its entry went");
    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();

    const slot = try submitPending(&sv, ids[0..@min(ids.len, 24)], 4, false);
    defer endSlot(&sv, slot);
    try scheduler.runPrefill(&sv.sch, slot);
    const r = slot.request.?.as(.hy4flash).?;
    try testing.expect(r.seat != null and r.pos > 0);
    // Mark finished without publishLive so parkState takes the !reusable discard branch.
    slot.finished = true;

    mlx.engine.sync() catch {};
    mlx.engine.trim();
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());

    // Bind a buffer owned by `r` to an uncommitted/in-flight pass (`store.seq > s.done`) before parkState frees it.
    const src = r.state[0].rows.?.bufs[0].array;
    {
        const w = core.widePhase();
        defer w.end();
        var neg: mlx.mlx_array = .{};
        try mlx.check(mlx.mlx_negative(&neg, src, m.s));
        defer _ = mlx.mlx_array_free(neg);
        const v = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{neg}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_async_eval(v));
    }

    @import("hy4_sched.zig").parkState(slot);
    try testing.expect(!mlx.errorPending());
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
}

test "hy4 storesExceed ignores empty trimmed pooled store with cap == 0 when reach < group (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const h = try hy4_held.acquire(.bf16_openLight);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const g: usize = m.config.indexer.group;
    try testing.expect(g > 1);

    var req: hy4_model.Request = .{ .gpa = testing.allocator };
    defer req.deinit();
    const lent = m.lend(&req);
    defer lent.end();
    req.kv = .engine_default;
    try m.reserveFor(g);

    // Positive control: a non-empty pooled store (p.cap > 0) must still exceed when reach < g.
    try testing.expect(m.storesExceed(g - 1));
    try testing.expect(!m.storesExceed(g));

    // Simulate rollbackFrom -> row_store.trim() on used == 0: deinit() zeroes p.cap while leaving st.pooled non-null.
    for (req.state[0..m.config.layers], 0..) |*st, l| {
        if (m.layers[l].indexer == null) continue;
        if (st.rows) |*r| {
            r.used = 0;
            try r.trim(m.s);
            try testing.expectEqual(@as(usize, 0), r.cap);
        }
        if (st.pooled) |*p| {
            p.used = 0;
            try p.trim(m.s);
            try testing.expectEqual(@as(usize, 0), p.cap);
        }
    }
    try testing.expect(!m.storesExceed(g - 1));
}

test "hy4 restoreEnd single-row: cold miss and unshrinkable cold fallback clear live record and points (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const serves_was = m.serves_requests;
    m.serves_requests = false;
    defer {
        m.reset();
        m.serves_requests = serves_was;
    }

    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const prefix_arch = @import("../arch/prefix.zig");
    const detach = struct {
        fn run(slot: *scheduler.Slot) void {
            if (slot.request) |*r| r.deinit();
            slot.request = null;
            slot.ctx.arch_ctx.hy4flash.request = null;
        }
    }.run;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    var prompt_miss: [24]u32 = undefined;
    for (&prompt_miss, 0..) |*t, i| t.* = (prompt_a[i] + 5) % @as(u32, @intCast(m.config.vocab));
    var prompt_b: std.ArrayList(u32) = .empty;
    defer prompt_b.deinit(a);
    try prompt_b.appendSlice(a, prompt_a);
    try prompt_b.append(a, ids[6]);

    // Part 1: single-row cold miss (`slot.cache.step == 0`) with live record still populated must clear `recs[0]` and its points.
    {
        const slot_seed = try submitPending(&sv, prompt_a, 8, false);
        detach(slot_seed);
        defer endSlot(&sv, slot_seed);
        try scheduler.runPrefill(&sv.sch, slot_seed);
        const gen = &slot_seed.legacy_gen.?;
        const tot = try a.alloc(u32, prompt_a.len + gen.generated_ids.items.len);
        defer a.free(tot);
        @memcpy(tot[0..prompt_a.len], prompt_a);
        @memcpy(tot[prompt_a.len..], gen.generated_ids.items);
        sched.publishLive(&sv.sch, slot_seed, hc, tot);
    }
    try testing.expectEqual(true, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);
    try testing.expect(hc.arch.hy4flash.recs[0].points.items.len > 0);
    {
        const slot_m = try submitPending(&sv, &prompt_miss, 4, false);
        detach(slot_m);
        defer endSlot(&sv, slot_m);
        try static_bill.admit(slot_m);
        try testing.expect(sched.restoreTarget(slot_m, xfm) != null);
        try testing.expectEqual(@as(usize, 0), slot_m.cache.step);
        sched.restoreEnd(slot_m, xfm);
        try testing.expectEqual(false, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);
        var ri: usize = 0;
        while (prefix_arch.liveRecord(&hc.arch, ri)) |rec| : (ri += 1) try testing.expectEqual(false, rec.ready);
        try testing.expectEqual(@as(usize, 0), hc.arch.hy4flash.recs[0].points.items.len);
    }

    // Part 2: single-row unshrinkable cold fallback must clear `recs[0]` and its points right after `restoreEnd`.
    {
        const slot_a = try submitPending(&sv, prompt_a, 32768, false);
        detach(slot_a);
        defer endSlot(&sv, slot_a);
        try scheduler.runPrefill(&sv.sch, slot_a);
        const gen = &slot_a.legacy_gen.?;
        const tot = try a.alloc(u32, prompt_a.len + gen.generated_ids.items.len);
        defer a.free(tot);
        @memcpy(tot[0..prompt_a.len], prompt_a);
        @memcpy(tot[prompt_a.len..], gen.generated_ids.items);
        sched.publishLive(&sv.sch, slot_a, hc, tot);
    }
    try testing.expectEqual(true, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);
    try testing.expect(hc.arch.hy4flash.recs[0].points.items.len > 0);
    {
        const slot_c = try submitPending(&sv, prompt_b.items, 4, false);
        detach(slot_c);
        defer endSlot(&sv, slot_c);
        try static_bill.admit(slot_c);
        mlx.fault.arm(1);
        const target = sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
        const fired_target = mlx.fault.didFire();
        mlx.fault.disarm();
        try testing.expectEqual(true, fired_target);
        try testing.expectEqual(false, mlx.errorPending());
        const res = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
        try testing.expect(res.matched > 0 and slot_c.cache.step == res.matched);

        mlx.fault.arm(1);
        sched.restoreEnd(slot_c, xfm);
        const fired_end = mlx.fault.didFire();
        mlx.fault.disarm();
        try testing.expectEqual(true, fired_end);
        try testing.expectEqual(false, mlx.errorPending());
        try testing.expectEqual(@as(usize, 0), slot_c.cache.step);
        try testing.expectEqual(@as(usize, 0), slot_c.moe_seq_offset);
        try testing.expectEqual(false, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);
        var ri: usize = 0;
        while (prefix_arch.liveRecord(&hc.arch, ri)) |rec| : (ri += 1) try testing.expectEqual(false, rec.ready);
        try testing.expectEqual(@as(usize, 0), hc.arch.hy4flash.recs[0].points.items.len);
    }
}

test "hy4 restoreEnd single-row: held > bill fallback reads m.own even when slot.request is non-null (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const h = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const xfm = @import("../arch/handle.zig").trunk(h.ld.h);
    const m = xfm.arch_state.hy4flash.model.?;
    const serves_was = m.serves_requests;
    m.serves_requests = false;
    defer {
        m.reset();
        m.serves_requests = serves_was;
    }

    var sv: Served = undefined;
    try sv.init(h.ld, h.dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const detach = struct {
        fn run(slot: *scheduler.Slot) void {
            if (slot.request) |*r| r.deinit();
            slot.request = null;
            slot.ctx.arch_ctx.hy4flash.request = null;
        }
    }.run;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    var prompt_b: std.ArrayList(u32) = .empty;
    defer prompt_b.deinit(a);
    try prompt_b.appendSlice(a, prompt_a);
    try prompt_b.append(a, ids[6]);

    // Seed single-row state on `m.own` and live record `recs[0]`.
    {
        const slot_a = try submitPending(&sv, prompt_a, 8, false);
        detach(slot_a);
        defer endSlot(&sv, slot_a);
        try scheduler.runPrefill(&sv.sch, slot_a);
        const gen = &slot_a.legacy_gen.?;
        const tot = try a.alloc(u32, prompt_a.len + gen.generated_ids.items.len);
        defer a.free(tot);
        @memcpy(tot[0..prompt_a.len], prompt_a);
        @memcpy(tot[prompt_a.len..], gen.generated_ids.items);
        sched.publishLive(&sv.sch, slot_a, hc, tot);
    }
    try testing.expect(m.bound == null);
    try testing.expect(m.own.pos > 0);
    try testing.expectEqual(true, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);

    // Scheduled single-row slot keeps a non-null empty `slot.request` while live state lives in `m.own`.
    // Larger max_tokens ensures `storesExceed` is false (needs grow, not shrink), so ONLY `held > bill` triggers fallback.
    const slot_c = try submitPending(&sv, prompt_b.items, 4096, false);
    defer endSlot(&sv, slot_c);
    try testing.expect(slot_c.request != null);
    try static_bill.admit(slot_c);
    mlx.fault.arm(1);
    const target = sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
    const fired_target = mlx.fault.didFire();
    mlx.fault.disarm();
    try testing.expectEqual(true, fired_target);
    try testing.expectEqual(false, mlx.errorPending());
    const res = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
    try testing.expect(res.matched > 0 and slot_c.cache.step == res.matched);

    const held_before = hy4_prefix.requestHeldBytes(&m.own);
    try testing.expect(held_before > 1);
    try testing.expect(!m.storesExceed(prompt_b.items.len + 4096));

    const orig_reach = slot_c.ledger.?.reach;
    slot_c.ledger.?.reach = held_before - 1;
    defer slot_c.ledger.?.reach = orig_reach;

    mlx.fault.arm(1);
    sched.restoreEnd(slot_c, xfm);
    const fired_end = mlx.fault.didFire();
    mlx.fault.disarm();
    try testing.expectEqual(true, fired_end);
    try testing.expectEqual(false, mlx.errorPending());
    try testing.expectEqual(@as(usize, 0), slot_c.cache.step);
    try testing.expectEqual(@as(usize, 0), slot_c.moe_seq_offset);
    try testing.expectEqual(@as(usize, 0), m.own.pos);
    try testing.expectEqual(false, hy4_prefix.liveRecord(&hc.arch.hy4flash, 0).?.ready);
    try testing.expectEqual(@as(usize, 0), hc.arch.hy4flash.recs[0].points.items.len);
}

const StreamedHy4 = struct {
    pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
        try hy4_contract.prepare(a, config, dir);
        config.expert_resident = false;
        // 6 of 8 slots/layer on HY4_STQ_TINY (not resident): streamedRowsCap(8, 2, 6, 32) unlocks joinedRows == 3.
        config.expert_cache_bytes = 6 * @as(u64, config.hy4flash.?.layers) * 26_112;
        config.expert_cache_slots = 6;
    }
};

test "hy4 request: a streamed Cooler load with working-set headroom joins concurrent requests with exact solo parity, zero PlanMiss, zero late pipelines, and exact ledger balance (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    hy4_held.releaseHeld();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.open(StreamedHy4, dir, true);
    defer _ = ld.close();
    defer static_bill.close(&ld.config);

    const eng = ld.xfm.expert_stream.?;
    try testing.expect(!eng.plan.resident);
    try testing.expect(eng.residentRoute(1) == null);
    try testing.expect(eng.plan.slots_per_layer >= 4 and eng.plan.slots_per_layer < 8);
    const joined_cap = @import("hy4_plan.zig").joinedRows(&ld.config);
    try testing.expectEqual(@as(usize, 3), joined_cap);
    try testing.expect(@import("hy4_sched.zig").batches(&ld.config));

    var sv: Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    sv.sch.queue_cap = 8;
    const xfm = @import("../arch/handle.zig").trunk(sv.entry.handle.?);
    const m = xfm.arch_state.hy4flash.model.?;
    try testing.expect(m.streamed);
    try testing.expect(m.plans != null);
    try testing.expectEqual(@as(usize, 3), m.plans.?.joined);

    const max_toks: u32 = 8;
    var prompts_buf: [3][40]u32 = undefined;
    var prompts: [3][]const u32 = undefined;
    var solos: [3]std.ArrayList(u32) = undefined;
    var solos_made: usize = 0;
    defer for (0..solos_made) |i| solos[i].deinit(a);
    for (0..3) |i| {
        const len: usize = 10 + i * 6;
        for (prompts_buf[i][0..len], 0..) |*t, j| t.* = ids[(j * (i + 3) + i) % ids.len];
        prompts[i] = prompts_buf[i][0..len];
        solos[i] = try soloTokens(&sv, prompts[i], max_toks, false);
        solos_made = i + 1;
    }

    const late_before = mlx.engine.latePipelines();
    const fills_before = eng.fill_experts_total;
    hy4_state.joined_ticks_for_test = 0;
    {
        const turn = @import("../test_support.zig").openTurn(ld.h, &ld.config);
        defer turn.end();
        var slots: [3]*scheduler.Slot = undefined;
        var made: usize = 0;
        defer for (0..made) |i| endSlot(&sv, slots[i]);
        for (0..3) |i| {
            slots[i] = try submitPending(&sv, prompts[i], max_toks, false);
            made = i + 1;
            try scheduler.runPrefill(&sv.sch, slots[i]);
            try sv.sch.decoding.append(a, slots[i]);
        }
        var rounds: usize = 0;
        while (rounds < 32) : (rounds += 1) {
            var act: [3]*scheduler.Slot = undefined;
            var k: usize = 0;
            for (0..3) |i| if (slots[i].joinsTick()) {
                act[k] = slots[i];
                k += 1;
            };
            if (k == 0) break;
            try scheduler.runDecodeTick(&sv.sch, act[0..k]);
            scheduler.cullDecoding(&sv.sch);
        }
        for (0..3) |i| {
            try testing.expectEqual(@as(?[]const u8, null), slots[i].error_code);
            try testing.expectEqualSlices(u32, solos[i].items, slots[i].legacy_gen.?.generated_ids.items);
        }
    }
    try testing.expect(hy4_state.joined_ticks_for_test > 0);
    try testing.expect(eng.fill_experts_total > fills_before);
    try testing.expectEqual(late_before, mlx.engine.latePipelines());

    // Exact ledger balance after all streamed concurrent requests close.
    mlx.engine.close();
    const l = ld.config.static_ledger.?;
    const snap = l.snapshot();
    const lines = snap.committed - snap.of(.margin) - snap.of(.host) - snap.of(.media) - snap.of(.pipelines);
    try testing.expectEqual(lines, ld.before.heldSince());
}
