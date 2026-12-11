// Unit tests for src/billing/residency.zig.
const std = @import("std");
const residency = @import("residency.zig");
const DonorAction = residency.DonorAction;
const Entry = residency.Entry;
const Incoming = residency.Incoming;
const PlanOutcome = residency.PlanOutcome;
const Policy = residency.Policy;
const RefusalReason = residency.RefusalReason;
const State = residency.State;
const Totals = residency.Totals;
const collectPinnedBlockers = residency.collectPinnedBlockers;
const planDonorCede = residency.planDonorCede;
const planLoad = residency.planLoad;
const previewCedeShortfall = residency.previewCedeShortfall;
const scanIdleEvictable = residency.scanIdleEvictable;

// ── Host-Tier Unit & Stress Tests ─────────────────────────────────────────

const testing = std.testing;
const GiB: u64 = 1 << 30;

fn ledgerEntry(
    index: usize,
    bill: u64,
    budget: u64,
    floor: u64,
    committed: u64,
    parked: u64,
    last_used_ns: i64,
    pinned: bool,
) Entry {
    const post_cede_limit = @min(budget, @max(floor, committed -| parked));
    return .{
        .index = index,
        .state = .ready,
        .pinned = pinned,
        .is_ledger = true,
        .last_used_ns = last_used_ns,
        .bytes_resident = bill,
        .post_cede_unseen = post_cede_limit -| bill,
        .cedable_now = budget -| @max(floor, committed),
        .cedable_after_parked = budget -| @max(floor, committed -| parked),
        .ledger_budget = budget,
        .ledger_floor = floor,
    };
}

fn offLedgerEntry(index: usize, bytes: u64, last_used_ns: i64, pinned: bool) Entry {
    return .{
        .index = index,
        .state = .ready,
        .pinned = pinned,
        .is_ledger = false,
        .last_used_ns = last_used_ns,
        .bytes_resident = bytes,
    };
}

test "residency_policy: single-model auto cap loads alone past 80% cap while explicit cap refuses" {
    const entries = [_]Entry{};
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;

    // Auto cap (80% = 180 GiB, static ceiling = 220 GiB): sole 200 GiB off-ledger model proceeds to preflight.
    const auto_policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const auto_res = planLoad(auto_policy, totals, &entries, .{ .estimate_bytes = 200 * GiB, .on_ledger = false }, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = true } }, auto_res);

    // Explicit `--max-resident-mem 180 GiB`: sole 200 GiB model is refused.
    const explicit_policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = true,
    };
    const exp_res = planLoad(explicit_policy, totals, &entries, .{ .estimate_bytes = 200 * GiB, .on_ledger = false }, &victims);
    switch (exp_res) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.memory_cap, r.reason);
            try testing.expectEqual(180 * GiB, r.bounds.cap);
            try testing.expectEqual(@as(u64, 0), r.bounds.held);
            try testing.expectEqual(@as(usize, 0), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
}

test "residency_policy: 2-model ledger co-residence cedes idle headroom first then parked state, never below seal floor" {
    // 256 GB profile: auto cap = 180 GiB, static ceiling = 220 GiB.
    // Resident Model 0 (unbudgeted ledger): bill 55 GiB, floor 65 GiB, budget 215 GiB, parked 15 GiB, committed 75 GiB.
    // -> cedable_now = 215 - 75 = 140 GiB; cedable_after_parked = 215 - 65 = 150 GiB; post_cede_unseen = 10 GiB.
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const entries = [_]Entry{
        ledgerEntry(0, 55 * GiB, 215 * GiB, 65 * GiB, 75 * GiB, 15 * GiB, 10, false),
    };
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;
    var donors: [8]DonorAction = undefined;

    // Case 1: Incoming Model 1 (80 GiB) -> post-cede = 65 + 80 = 145 <= 220 -> 0 unloads; idle cede = 75 GiB, parked = 0.
    const inc_idle: Incoming = .{ .target_index = 1, .estimate_bytes = 80 * GiB, .on_ledger = true };
    const r1 = planLoad(policy, totals, &entries, inc_idle, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, r1);
    const short1 = previewCedeShortfall(policy, &entries, inc_idle, &.{}, 0);
    try testing.expectEqual(75 * GiB, short1);
    const c1 = planDonorCede(&entries, 1, &.{}, short1, &donors);
    try testing.expectEqual(@as(usize, 1), c1.len);
    try testing.expectEqual(75 * GiB, c1.idle_given);
    try testing.expectEqual(@as(u64, 0), c1.parked_given);
    try testing.expectEqual(@as(u64, 0), c1.shortfall_remaining);
    try testing.expectEqual(140 * GiB, donors[0].budget_after);
    try testing.expect(donors[0].budget_after >= donors[0].floor_bytes);

    // Case 2: Incoming Model 1 (150 GiB) -> post-cede = 65 + 150 = 215 <= 220 -> 0 unloads;
    // shortfall = 215 + 150 - 220 = 145 GiB -> Pass 1 takes 140 GiB idle, Pass 2 flushes 5 GiB parked!
    const inc_parked: Incoming = .{ .target_index = 1, .estimate_bytes = 150 * GiB, .on_ledger = true };
    const r2 = planLoad(policy, totals, &entries, inc_parked, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, r2);
    const short2 = previewCedeShortfall(policy, &entries, inc_parked, &.{}, 0);
    try testing.expectEqual(145 * GiB, short2);
    const c2 = planDonorCede(&entries, 1, &.{}, short2, &donors);
    try testing.expectEqual(@as(usize, 1), c2.len);
    try testing.expectEqual(140 * GiB, c2.idle_given);
    try testing.expectEqual(5 * GiB, c2.parked_given);
    try testing.expectEqual(145 * GiB, c2.total_given);
    try testing.expectEqual(70 * GiB, donors[0].budget_after);
    try testing.expect(donors[0].budget_after >= donors[0].floor_bytes);

    // Case 3: Incoming Model 1 (160 GiB) -> post-cede = 65 + 160 = 225 > 220 -> must unload Model 0, 0 cedes!
    const inc_evict: Incoming = .{ .target_index = 1, .estimate_bytes = 160 * GiB, .on_ledger = true };
    const r3 = planLoad(policy, totals, &entries, inc_evict, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, r3);
    try testing.expectEqual(@as(usize, 0), victims[0]);
    const short3 = previewCedeShortfall(policy, &entries, inc_evict, victims[0..1], 0);
    try testing.expectEqual(@as(u64, 0), short3);
    const c3 = planDonorCede(&entries, 1, victims[0..1], short3, &donors);
    try testing.expectEqual(@as(usize, 0), c3.len);
}

test "residency_policy: 3-model co-residence ranks donors largest-cedable then idle-before-parked then LRU, and enforces count cap" {
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    // Donor 0 (older, parked): bill 40, floor 50, budget 100, committed 70, parked 20 -> cedable_now=30, after_parked=50.
    // Donor 1 (newer, clean idle): bill 40, floor 50, budget 100, committed 40, parked 0 -> cedable_now=50, after_parked=50.
    const entries = [_]Entry{
        ledgerEntry(0, 40 * GiB, 100 * GiB, 50 * GiB, 70 * GiB, 20 * GiB, 10, false),
        ledgerEntry(1, 40 * GiB, 100 * GiB, 50 * GiB, 40 * GiB, 0, 20, false),
    };
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;
    var donors: [8]DonorAction = undefined;

    // Incoming Model 2 (70 GiB): post-cede = 50 + 50 + 70 = 170 <= 220, count = 3 <= 3 -> 0 unloads!
    // Without ceding: 100 + 100 + 70 = 270 > 220 -> shortfall = 50 GiB.
    // Donor 1 ties Donor 0 on cedable_after_parked (50 GiB) but wins on cedable_now (50 vs 30), so Pass 1 takes
    // all 50 GiB from Donor 1's idle room with ZERO parked-state flush on Donor 0!
    const inc: Incoming = .{ .target_index = 2, .estimate_bytes = 70 * GiB, .on_ledger = true };
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, planLoad(policy, totals, &entries, inc, &victims));
    const shortfall = previewCedeShortfall(policy, &entries, inc, &.{}, 0);
    try testing.expectEqual(50 * GiB, shortfall);
    const cede = planDonorCede(&entries, 2, &.{}, shortfall, &donors);
    try testing.expectEqual(@as(usize, 1), cede.len);
    try testing.expectEqual(@as(usize, 1), donors[0].index);
    try testing.expectEqual(50 * GiB, donors[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), donors[0].parked_bytes);

    // If shortfall is 90 GiB (incoming 110 GiB): Pass 1 takes 50 from Donor 1 + 30 from Donor 0 (idle = 80),
    // then Pass 2 takes 10 parked from Donor 0 (parked = 10, total = 90).
    const inc_big: Incoming = .{ .target_index = 2, .estimate_bytes = 110 * GiB, .on_ledger = true };
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, planLoad(policy, totals, &entries, inc_big, &victims));
    const cede_big = planDonorCede(&entries, 2, &.{}, previewCedeShortfall(policy, &entries, inc_big, &.{}, 0), &donors);
    try testing.expectEqual(@as(usize, 2), cede_big.len);
    try testing.expectEqual(@as(usize, 1), donors[0].index);
    try testing.expectEqual(50 * GiB, donors[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), donors[0].parked_bytes);
    try testing.expectEqual(@as(usize, 0), donors[1].index);
    try testing.expectEqual(30 * GiB, donors[1].idle_bytes);
    try testing.expectEqual(10 * GiB, donors[1].parked_bytes);
    try testing.expectEqual(@as(u64, 0), cede_big.shortfall_remaining);

    // With max_resident_models = 2, count cap evicts LRU Donor 0 (last_used_ns=10) and keeps Donor 1!
    var cap2 = policy;
    cap2.max_resident_models = 2;
    const r_cap2 = planLoad(cap2, totals, &entries, inc_big, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, r_cap2);
    try testing.expectEqual(@as(usize, 0), victims[0]);
    // After evicting Donor 0, Donor 1 (budget 100) + incoming 110 = 210 <= 220 -> 0 cede needed!
    try testing.expectEqual(@as(u64, 0), previewCedeShortfall(cap2, &entries, inc_big, victims[0..1], 0));
}

test "residency_policy: pinned active-request protection distinguishes memory_cap from count_cap accurately" {
    var victims: [8]usize = undefined;
    var pinned_buf: [8]usize = undefined;

    // 2 models resident under max_resident_models = 2: Model 0 is pinned (80 GiB), Model 1 is idle (10 GiB).
    // Incoming Model 2 needs 50 GiB under explicit 100 GiB cap: evicting idle Model 1 satisfies count_cap (2 <= 2),
    // but 80 + 50 = 130 > 100 fails on memory_cap because Model 0 is pinned!
    const policy: Policy = .{
        .max_resident_models = 2,
        .max_resident_mem = 100 * GiB,
        .mem_cap_binds_alone = true,
    };
    const entries = [_]Entry{
        offLedgerEntry(0, 80 * GiB, 5, true),
        offLedgerEntry(1, 10 * GiB, 10, false),
    };
    const res = planLoad(policy, Totals.fromEntries(&entries), &entries, .{ .target_index = 2, .estimate_bytes = 50 * GiB }, &victims);
    switch (res) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.memory_cap, r.reason);
            try testing.expectEqual(100 * GiB, r.bounds.cap);
            try testing.expectEqual(90 * GiB, r.bounds.held);
            try testing.expectEqual(@as(usize, 1), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
    const n_pin = collectPinnedBlockers(&entries, 2, &pinned_buf);
    try testing.expectEqual(@as(usize, 1), n_pin);
    try testing.expectEqual(@as(usize, 0), pinned_buf[0]);

    // When BOTH models are pinned under max_resident_models = 2, count_cap itself fails first!
    const both_pinned = [_]Entry{
        offLedgerEntry(0, 20 * GiB, 5, true),
        offLedgerEntry(1, 20 * GiB, 10, true),
    };
    const res_cnt = planLoad(policy, Totals.fromEntries(&both_pinned), &both_pinned, .{ .target_index = 2, .estimate_bytes = 20 * GiB }, &victims);
    switch (res_cnt) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.count_cap, r.reason);
            try testing.expectEqual(@as(usize, 2), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
}

test "residency_policy: mixed ledger and off-ledger under auto cap prefers off-ledger victim when only non-ledger cap trips" {
    const policy: Policy = .{
        .max_resident_models = 4,
        .max_resident_mem = 96 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 160 * GiB,
    };
    // Older ledger model (40 GiB floor, last_used=1) + newer off-ledger model (60 GiB, last_used=2).
    // Incoming off-ledger model (50 GiB): total = 40 + 60 + 50 = 150 <= 160 static ceiling,
    // but non_ledger = 60 + 50 = 110 > 96 auto cap -> MUST evict off-ledger Model 1, keeping older ledger Model 0!
    const entries = [_]Entry{
        ledgerEntry(0, 35 * GiB, 80 * GiB, 40 * GiB, 35 * GiB, 0, 1, false),
        offLedgerEntry(1, 60 * GiB, 2, false),
    };
    var victims: [8]usize = undefined;
    const res = planLoad(policy, Totals.fromEntries(&entries), &entries, .{ .target_index = 2, .estimate_bytes = 50 * GiB, .on_ledger = false }, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, res);
    try testing.expectEqual(@as(usize, 1), victims[0]);
}

test "residency_policy: scanIdleEvictable selects oldest expired unpinned entry and computes exact next wake delay" {
    const entries = [_]Entry{
        .{ .index = 0, .state = .ready, .pinned = true, .last_used_ms = 100 }, // expired, but pinned -> skip
        .{ .index = 1, .state = .ready, .pinned = false, .last_used_ms = 900 }, // 100 ms remaining
        .{ .index = 2, .state = .ready, .pinned = false, .last_used_ms = 800 }, // 0 ms remaining -> due!
        .{ .index = 3, .state = .ready, .pinned = false, .last_used_ms = 750 }, // older due -> wins!
        .{ .index = 4, .state = .unloaded, .pinned = false, .last_used_ms = 1 }, // unloaded -> skip
    };
    const due = scanIdleEvictable(&entries, 1000, 200);
    try testing.expectEqual(@as(?usize, 3), due.victim_index);
    try testing.expectEqual(@as(?i64, 0), due.min_remaining_ms);

    const waiting = scanIdleEvictable(&entries, 950, 250);
    try testing.expectEqual(@as(?usize, null), waiting.victim_index);
    try testing.expectEqual(@as(?i64, 50), waiting.min_remaining_ms);

    const all_pinned = [_]Entry{.{ .index = 0, .state = .ready, .pinned = true, .last_used_ms = 100 }};
    const empty = scanIdleEvictable(&all_pinned, 10_000, 100);
    try testing.expectEqual(@as(?usize, null), empty.victim_index);
    try testing.expectEqual(@as(?i64, null), empty.min_remaining_ms);
}

test "residency_policy: deterministic 256 GB multi-model co-residence stress preserves all caps, floors, pins, and rollback parity" {
    // Models a 6-pack fleet on a 256 GB machine (auto cap = 180 GiB, static ceiling = 220 GiB, max_resident_models = 3).
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const Spec = struct { bill: u64, floor: u64, is_ledger: bool };
    const specs = [_]Spec{
        .{ .bill = 52 * GiB, .floor = 62 * GiB, .is_ledger = true }, // medium ledger pack A
        .{ .bill = 58 * GiB, .floor = 68 * GiB, .is_ledger = true }, // medium ledger pack B
        .{ .bill = 76 * GiB, .floor = 88 * GiB, .is_ledger = true }, // large ledger pack C
        .{ .bill = 105 * GiB, .floor = 120 * GiB, .is_ledger = true }, // XL ledger pack D
        .{ .bill = 38 * GiB, .floor = 38 * GiB, .is_ledger = false }, // small off-ledger pack E
        .{ .bill = 95 * GiB, .floor = 95 * GiB, .is_ledger = false }, // medium off-ledger pack F
    };

    const SimModel = struct {
        state: State = .unloaded,
        pinned: bool = false,
        last_used_ns: i64 = 0,
        last_used_ms: i64 = 0,
        budget: u64 = 0,
        committed: u64 = 0,
        parked: u64 = 0,
    };

    var fleet: [specs.len]SimModel = @splat(.{});
    var prng = std.Random.DefaultPrng.init(0x5051_256B_0006);
    const rand = prng.random();
    var lru_clock: i64 = 1;
    var now_ms: i64 = 1000;

    const buildEntries = struct {
        fn run(fl: *const [specs.len]SimModel, out: *[specs.len]Entry) void {
            for (fl, specs, 0..) |m, sp, i| {
                if (m.state == .ready and sp.is_ledger) {
                    out[i] = ledgerEntry(i, sp.bill, m.budget, sp.floor, m.committed, m.parked, m.last_used_ns, m.pinned);
                    out[i].last_used_ms = m.last_used_ms;
                } else if (m.state == .ready) {
                    out[i] = offLedgerEntry(i, sp.bill, m.last_used_ns, m.pinned);
                    out[i].last_used_ms = m.last_used_ms;
                } else {
                    out[i] = .{ .index = i, .state = m.state, .is_ledger = sp.is_ledger };
                }
            }
        }
    }.run;

    var round: usize = 0;
    while (round < 600) : (round += 1) {
        now_ms += rand.intRangeAtMost(i64, 5, 250);
        const action = rand.intRangeAtMost(u8, 0, 9);
        const idx = rand.uintLessThan(usize, specs.len);

        if (action <= 4) {
            // Attempt to load model `idx` if unloaded.
            if (fleet[idx].state == .ready) {
                // Touch (use & release).
                lru_clock += 1;
                fleet[idx].last_used_ns = lru_clock;
                fleet[idx].last_used_ms = now_ms;
                // Optionally grow parked prefix cache within ledger budget.
                if (specs[idx].is_ledger and !fleet[idx].pinned) {
                    const room = fleet[idx].budget -| fleet[idx].committed;
                    const add_park = @min(room, rand.intRangeAtMost(u64, 0, 12) * GiB);
                    fleet[idx].parked += add_park;
                    fleet[idx].committed += add_park;
                }
            } else {
                var snap: [specs.len]Entry = undefined;
                buildEntries(&fleet, &snap);
                const totals = Totals.fromEntries(&snap);
                const inc: Incoming = .{
                    .target_index = idx,
                    .estimate_bytes = specs[idx].floor,
                    .on_ledger = specs[idx].is_ledger,
                    .already_reserved = false,
                };
                var victims: [specs.len]usize = undefined;
                const plan = planLoad(policy, totals, &snap, inc, &victims);

                switch (plan) {
                    .refuse => |r| {
                        // Pinned protection invariant: refusal only happens when pinned models block or explicit cap hit.
                        try testing.expect(r.pinned_count > 0 or policy.mem_cap_binds_alone);
                    },
                    .admit => |ad| {
                        // Invariant: no pinned model may EVER be selected as a victim.
                        for (victims[0..ad.victims_len]) |v_idx| {
                            try testing.expect(!fleet[v_idx].pinned);
                            try testing.expectEqual(State.ready, fleet[v_idx].state);
                        }

                        // Compute donor cedes on surviving ledger donors before mutating.
                        const shortfall = previewCedeShortfall(policy, &snap, inc, victims[0..ad.victims_len], 0);
                        var cede_buf: [specs.len]DonorAction = undefined;
                        const cede_plan = planDonorCede(&snap, idx, victims[0..ad.victims_len], shortfall, &cede_buf);

                        // Simulate occasional pre-seal rollback (15% of loads): donor budgets must restore bit-exactly.
                        const simulate_rollback = (round % 7 == 0);
                        if (simulate_rollback) {
                            var saved_budgets: [specs.len]u64 = undefined;
                            for (fleet, 0..) |m, k| saved_budgets[k] = m.budget;
                            for (cede_buf[0..cede_plan.len]) |act| {
                                fleet[act.index].budget -= act.total_bytes;
                                try testing.expect(fleet[act.index].budget >= specs[act.index].floor);
                            }
                            // Rollback restores exact pre-cede budgets.
                            for (cede_buf[0..cede_plan.len]) |act| {
                                fleet[act.index].budget += act.total_bytes;
                            }
                            for (fleet, 0..) |m, k| try testing.expectEqual(saved_budgets[k], m.budget);
                        } else {
                            // Commit evictions.
                            for (victims[0..ad.victims_len]) |v_idx| {
                                fleet[v_idx] = .{};
                            }
                            // Commit donor cedes (flushing parked bytes first if Pass 2 ran).
                            for (cede_buf[0..cede_plan.len]) |act| {
                                const d = &fleet[act.index];
                                if (act.parked_bytes > 0) {
                                    const drop = @min(d.parked, act.parked_bytes);
                                    d.parked -= drop;
                                    d.committed -= drop;
                                }
                                try testing.expectEqual(d.budget - act.total_bytes, act.budget_after);
                                d.budget = act.budget_after;
                                try testing.expect(d.budget >= specs[act.index].floor);
                                try testing.expect(d.budget >= d.committed);
                            }
                            // Admit target model with remaining room under static ceiling.
                            var held_after: u64 = 0;
                            for (fleet, specs, 0..) |m, sp, k| {
                                if (k == idx or m.state != .ready) continue;
                                held_after +|= if (sp.is_ledger) m.budget else sp.bill;
                            }
                            lru_clock += 1;
                            fleet[idx] = .{
                                .state = .ready,
                                .pinned = false,
                                .last_used_ns = lru_clock,
                                .last_used_ms = now_ms,
                                .budget = if (specs[idx].is_ledger) @max(specs[idx].floor, policy.static_ceiling_bytes -| held_after) else 0,
                                .committed = if (specs[idx].is_ledger) specs[idx].bill else 0,
                                .parked = 0,
                            };
                        }
                    },
                }
            }
        } else if (action <= 6) {
            // Toggle pin (simulate request start / completion) on a ready model.
            if (fleet[idx].state == .ready) {
                fleet[idx].pinned = !fleet[idx].pinned;
                if (!fleet[idx].pinned) {
                    lru_clock += 1;
                    fleet[idx].last_used_ns = lru_clock;
                    fleet[idx].last_used_ms = now_ms;
                }
            }
        } else if (action == 7) {
            // Explicit unload of an idle model.
            if (fleet[idx].state == .ready and !fleet[idx].pinned) {
                fleet[idx] = .{};
            }
        } else {
            // Periodic idle-eviction sweep (window = 1500 ms).
            var snap: [specs.len]Entry = undefined;
            buildEntries(&fleet, &snap);
            const scan = scanIdleEvictable(&snap, now_ms, 1500);
            if (scan.victim_index) |v_idx| {
                try testing.expect(!fleet[v_idx].pinned);
                try testing.expect(now_ms - fleet[v_idx].last_used_ms >= 1500);
                fleet[v_idx] = .{};
            }
        }

        // Global invariants checked after EVERY single step.
        var ready_count: u32 = 0;
        var post_cede_total: u64 = 0;
        var nl_total: u64 = 0;
        for (fleet, specs) |m, sp| {
            if (m.state != .ready) continue;
            ready_count += 1;
            if (sp.is_ledger) {
                try testing.expect(m.budget >= sp.floor);
                try testing.expect(m.budget >= m.committed);
                try testing.expect(m.committed >= m.parked);
                post_cede_total +|= @min(m.budget, @max(sp.floor, m.committed -| m.parked));
            } else {
                post_cede_total +|= sp.bill;
                nl_total +|= sp.bill;
            }
        }
        try testing.expect(ready_count <= policy.max_resident_models);
        if (ready_count > 1) {
            try testing.expect(post_cede_total <= policy.static_ceiling_bytes);
            try testing.expect(nl_total <= policy.max_resident_mem);
        }
    }
}

test "residency_policy: planDonorCede Pass-2 ranks by post-Pass-1 remaining parked headroom matching runtime" {
    // Donor A: idle=100, parked=10 (total cedable=110 -> ranked first in Pass 1).
    // Donor B: idle=0, parked=50 (total cedable=50 -> ranked second in Pass 1, but first in Pass 2 after A's idle is gone).
    const entries = [_]Entry{
        .{
            .index = 0,
            .state = .ready,
            .last_used_ns = 10,
            .is_ledger = true,
            .ledger_budget = 210,
            .ledger_floor = 100,
            .cedable_now = 100,
            .cedable_after_parked = 110,
        },
        .{
            .index = 1,
            .state = .ready,
            .last_used_ns = 20,
            .is_ledger = true,
            .ledger_budget = 150,
            .ledger_floor = 100,
            .cedable_now = 0,
            .cedable_after_parked = 50,
        },
    };
    var out: [4]DonorAction = undefined;

    // Shortfall 120: Pass 1 takes 100 idle from A; Pass 2 takes 20 parked from B ONLY (leaving A's parked untouched).
    const plan120 = planDonorCede(&entries, null, &.{}, 120, &out);
    try testing.expectEqual(@as(usize, 2), plan120.len);
    try testing.expectEqual(@as(u64, 120), plan120.total_given);
    try testing.expectEqual(@as(u64, 100), plan120.idle_given);
    try testing.expectEqual(@as(u64, 20), plan120.parked_given);
    try testing.expectEqual(@as(u64, 0), plan120.shortfall_remaining);
    try testing.expectEqual(@as(usize, 0), out[0].index);
    try testing.expectEqual(@as(u64, 100), out[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 100), out[0].total_bytes);
    try testing.expectEqual(@as(usize, 1), out[1].index);
    try testing.expectEqual(@as(u64, 0), out[1].idle_bytes);
    try testing.expectEqual(@as(u64, 20), out[1].parked_bytes);
    try testing.expectEqual(@as(u64, 20), out[1].total_bytes);

    // Shortfall 155: Pass 1 takes 100 idle from A; Pass 2 drains all 50 parked from B, then 5 parked from A.
    const plan155 = planDonorCede(&entries, null, &.{}, 155, &out);
    try testing.expectEqual(@as(usize, 2), plan155.len);
    try testing.expectEqual(@as(u64, 155), plan155.total_given);
    try testing.expectEqual(@as(u64, 100), plan155.idle_given);
    try testing.expectEqual(@as(u64, 55), plan155.parked_given);
    try testing.expectEqual(@as(u64, 0), plan155.shortfall_remaining);
    try testing.expectEqual(@as(u64, 100), out[0].idle_bytes);
    try testing.expectEqual(@as(u64, 5), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 50), out[1].parked_bytes);

    // Equal post-Pass-1 parked_avail ties break by LRU ascending (older last_used_ns flushed first).
    const tied = [_]Entry{
        .{
            .index = 0,
            .state = .ready,
            .last_used_ns = 90,
            .is_ledger = true,
            .ledger_budget = 220,
            .ledger_floor = 100,
            .cedable_now = 100,
            .cedable_after_parked = 120,
        },
        .{
            .index = 1,
            .state = .ready,
            .last_used_ns = 10,
            .is_ledger = true,
            .ledger_budget = 120,
            .ledger_floor = 100,
            .cedable_now = 0,
            .cedable_after_parked = 20,
        },
    };
    const plan_tie = planDonorCede(&tied, null, &.{}, 110, &out);
    try testing.expectEqual(@as(u64, 100), plan_tie.idle_given);
    try testing.expectEqual(@as(u64, 10), plan_tie.parked_given);
    try testing.expectEqual(@as(u64, 0), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 10), out[1].parked_bytes);
}

test "residency_policy: rankDonors, collectPinnedBlockers and planDonorCede keep the reference insertion-sort order bit-exactly" {
    const rankDonors = residency.rankDonors;
    const donorBetter = residency.donorBetter;

    // A 40-entry fleet with heavy ties on all four keys and entries in scrambled `entries` order, so any ordering
    // change (sort, tie-break, or top-K truncation) would show.
    var fleet: [40]Entry = undefined;
    for (&fleet, 0..) |*e, i| {
        const lru: i64 = @intCast((i * 7) % 5);
        const parked: u64 = ((i * 13) % 4) * 100;
        e.* = .{
            .index = 39 - i,
            .state = if (i % 11 == 3) .unloaded else .ready,
            .pinned = i % 3 == 0,
            .is_ledger = i % 9 != 5,
            .last_used_ns = lru,
            .bytes_resident = 1000,
            .cedable_now = ((i * 5) % 3) * 10,
            .cedable_after_parked = parked +| (((i * 5) % 3) * 10),
            .ledger_budget = 2000,
            .ledger_floor = 500,
        };
    }

    const Ref = struct {
        fn eligible(e: Entry, target: ?usize, evicted: []const usize) bool {
            if (e.state != .ready or !e.is_ledger or e.cedable_after_parked == 0) return false;
            if (target) |t| if (e.index == t) return false;
            for (evicted) |v| if (v == e.index) return false;
            return true;
        }
        fn rank(entries: []const Entry, target: ?usize, evicted: []const usize, out: []usize) usize {
            if (out.len == 0) return 0;
            var count: usize = 0;
            for (entries) |e| {
                if (!eligible(e, target, evicted)) continue;
                if (count < out.len) {
                    out[count] = e.index;
                    count += 1;
                    var j = count - 1;
                    while (j > 0) : (j -= 1) {
                        if (!donorBetter(e, byIdx(entries, out[j - 1]))) break;
                        out[j] = out[j - 1];
                        out[j - 1] = e.index;
                    }
                } else {
                    if (!donorBetter(e, byIdx(entries, out[count - 1]))) continue;
                    out[count - 1] = e.index;
                    var j = count - 1;
                    while (j > 0) : (j -= 1) {
                        if (!donorBetter(e, byIdx(entries, out[j - 1]))) break;
                        out[j] = out[j - 1];
                        out[j - 1] = e.index;
                    }
                }
            }
            return count;
        }
        fn byIdx(entries: []const Entry, idx: usize) Entry {
            for (entries) |e| if (e.index == idx) return e;
            return undefined;
        }
        fn pinned(entries: []const Entry, target: ?usize, out: []usize) usize {
            // Collect ALL pinned entries, sort by (last_used_ns asc, index asc), then truncate to out.len,
            // so the oldest blockers are kept regardless of array order.
            var all: [256]usize = undefined;
            var count: usize = 0;
            for (entries) |e| {
                if (e.state != .ready or !e.pinned) continue;
                if (target) |t| if (e.index == t) continue;
                if (count < all.len) {
                    all[count] = e.index;
                    count += 1;
                }
            }
            var i: usize = 1;
            while (i < count) : (i += 1) {
                const key = all[i];
                const key_e = byIdx(entries, key);
                var j = i;
                while (j > 0) : (j -= 1) {
                    const prev = byIdx(entries, all[j - 1]);
                    if (prev.last_used_ns < key_e.last_used_ns or
                        (prev.last_used_ns == key_e.last_used_ns and prev.index <= key_e.index)) break;
                    all[j] = all[j - 1];
                }
                all[j] = key;
            }
            const n = @min(count, out.len);
            for (all[0..n], 0..) |idx, k| out[k] = idx;
            return n;
        }
    };

    var evicted_buf: [3]usize = undefined;
    for ([_]usize{ 0, 1, 3 }) |n_evicted| {
        for (0..n_evicted) |i| evicted_buf[i] = fleet[i * 6].index;
        const evicted = evicted_buf[0..n_evicted];
        for ([_]?usize{ null, 0, 7, 39 }) |target| {
            for ([_]usize{ 0, 1, 2, 5, 16, 64 }) |cap| {
                var got: [64]usize = undefined;
                var want: [64]usize = undefined;
                const n_got = rankDonors(&fleet, target, evicted, got[0..cap]);
                const n_want = Ref.rank(&fleet, target, evicted, want[0..cap]);
                try testing.expectEqual(n_want, n_got);
                try testing.expectEqualSlices(usize, want[0..n_want], got[0..n_got]);

                var pin_got: [64]usize = undefined;
                var pin_want: [64]usize = undefined;
                const p_got = collectPinnedBlockers(&fleet, target, pin_got[0..cap]);
                const p_want = Ref.pinned(&fleet, target, pin_want[0..cap]);
                try testing.expectEqual(p_want, p_got);
                try testing.expectEqualSlices(usize, pin_want[0..p_want], pin_got[0..p_got]);
            }

            // Pass 1 + Pass 2 across every shortfall: the plan must match the reference two-pass allocation.
            for ([_]u64{ 1, 50, 100, 150, 260, 400, 900, 5000 }) |want_bytes| {
                var plan_buf: [64]DonorAction = undefined;
                const plan = planDonorCede(&fleet, target, evicted, want_bytes, &plan_buf);

                var order: [64]usize = undefined;
                const n_order = Ref.rank(&fleet, target, evicted, order[0..64]);

                var ref_out: [64]DonorAction = undefined;
                for (order[0..n_order], 0..) |idx, slot| {
                    const e = Ref.byIdx(&fleet, idx);
                    ref_out[slot] = .{
                        .index = idx,
                        .budget_before = e.ledger_budget,
                        .budget_after = e.ledger_budget,
                        .floor_bytes = e.ledger_floor,
                    };
                }
                var ref_left = want_bytes;
                var ref_idle: u64 = 0;
                for (ref_out[0..n_order]) |*act| {
                    if (ref_left == 0) break;
                    const e = Ref.byIdx(&fleet, act.index);
                    const take = @min(ref_left, e.cedable_now);
                    if (take == 0) continue;
                    act.idle_bytes = take;
                    act.total_bytes +|= take;
                    act.budget_after -|= take;
                    ref_left -= take;
                    ref_idle +|= take;
                }
                var ref_parked: u64 = 0;
                while (ref_left > 0) {
                    var best: ?usize = null;
                    var best_avail: u64 = 0;
                    var best_lru: i64 = 0;
                    var best_idx: usize = 0;
                    for (ref_out[0..n_order], 0..) |act, pos| {
                        if (act.parked_bytes > 0) continue;
                        const e = Ref.byIdx(&fleet, act.index);
                        const avail = e.cedable_after_parked -| e.cedable_now;
                        if (avail == 0) continue;
                        const better = if (best == null)
                            true
                        else if (avail != best_avail)
                            avail > best_avail
                        else if (e.last_used_ns != best_lru)
                            e.last_used_ns < best_lru
                        else
                            e.index < best_idx;
                        if (better) {
                            best = pos;
                            best_avail = avail;
                            best_lru = e.last_used_ns;
                            best_idx = e.index;
                        }
                    }
                    const pos = best orelse break;
                    const take = @min(ref_left, best_avail);
                    ref_out[pos].parked_bytes = take;
                    ref_out[pos].total_bytes +|= take;
                    ref_out[pos].budget_after -|= take;
                    ref_left -= take;
                    ref_parked +|= take;
                }
                var ref_active: usize = 0;
                for (ref_out[0..n_order]) |act| {
                    if (act.total_bytes == 0) continue;
                    ref_out[ref_active] = act;
                    ref_active += 1;
                }

                try testing.expectEqual(ref_active, plan.len);
                try testing.expectEqual(ref_idle, plan.idle_given);
                try testing.expectEqual(ref_parked, plan.parked_given);
                try testing.expectEqual(ref_idle +| ref_parked, plan.total_given);
                try testing.expectEqual(ref_left, plan.shortfall_remaining);
                for (ref_out[0..ref_active], plan_buf[0..plan.len]) |want_act, got_act| {
                    try testing.expectEqual(want_act.index, got_act.index);
                    try testing.expectEqual(want_act.idle_bytes, got_act.idle_bytes);
                    try testing.expectEqual(want_act.parked_bytes, got_act.parked_bytes);
                    try testing.expectEqual(want_act.total_bytes, got_act.total_bytes);
                    try testing.expectEqual(want_act.budget_before, got_act.budget_before);
                    try testing.expectEqual(want_act.budget_after, got_act.budget_after);
                    try testing.expectEqual(want_act.floor_bytes, got_act.floor_bytes);
                }
            }
        }
    }
}

test "residency_policy: rankDonors and planDonorCede keep the exact top donors past the 256-donor stack" {
    // 600 eligible donors, the better the later: any donor dropped because a fixed stack filled would be a winner.
    var fleet: [600]Entry = undefined;
    for (&fleet, 0..) |*e, i| {
        e.* = .{
            .index = i,
            .state = .ready,
            .is_ledger = true,
            .last_used_ns = @intCast(i),
            .bytes_resident = 1000,
            .cedable_now = 10 + i,
            .cedable_after_parked = 10 + i,
            .ledger_budget = 5000,
            .ledger_floor = 500,
        };
    }
    var ranked: [8]usize = undefined;
    const n = residency.rankDonors(&fleet, null, &.{}, &ranked);
    try testing.expectEqual(@as(usize, 8), n);
    for (ranked, 0..) |idx, k| try testing.expectEqual(599 - k, idx);

    // Excluding the target and an evicted donor shifts the top without losing the tail.
    const n2 = residency.rankDonors(&fleet, 599, &.{598}, &ranked);
    try testing.expectEqual(@as(usize, 8), n2);
    for (ranked, 0..) |idx, k| try testing.expectEqual(597 - k, idx);

    var out: [4]DonorAction = undefined;
    const plan = planDonorCede(&fleet, null, &.{}, 1, &out);
    try testing.expectEqual(@as(usize, 1), plan.len);
    try testing.expectEqual(@as(usize, 599), out[0].index);
}

test "residency_policy: collectPinnedBlockers returns exact oldest top-K across ties, empty out, states, target exclusion, and past 256-entry compaction" {
    // Small slice: oldest blockers sit at the end, ties break by smallest index, non-ready entries are ignored.
    const entries = [_]Entry{
        .{ .index = 0, .state = .ready, .pinned = true, .last_used_ns = 300 },
        .{ .index = 1, .state = .ready, .pinned = true, .last_used_ns = 200 },
        .{ .index = 2, .state = .ready, .pinned = true, .last_used_ns = 100 },
        .{ .index = 3, .state = .ready, .pinned = true, .last_used_ns = 200 },
        .{ .index = 4, .state = .loading, .pinned = true, .last_used_ns = 1 },
        .{ .index = 5, .state = .evicting, .pinned = true, .last_used_ns = 2 },
        .{ .index = 6, .state = .error_state, .pinned = true, .last_used_ns = 3 },
        .{ .index = 7, .state = .ready, .pinned = false, .last_used_ns = 4 },
        .{ .index = 8, .state = .ready, .pinned = true, .last_used_ns = 100 },
    };
    var empty: [0]usize = .{};
    try testing.expectEqual(@as(usize, 0), collectPinnedBlockers(&entries, null, &empty));

    var out: [3]usize = undefined;
    const n = collectPinnedBlockers(&entries, null, &out);
    try testing.expectEqual(@as(usize, 3), n);
    try testing.expectEqualSlices(usize, &.{ 2, 8, 1 }, out[0..n]);

    // Excluding target_index 2 promotes index 3 into the top 3.
    const n_excl = collectPinnedBlockers(&entries, 2, &out);
    try testing.expectEqual(@as(usize, 3), n_excl);
    try testing.expectEqualSlices(usize, &.{ 8, 1, 3 }, out[0..n_excl]);

    // 600 pinned ready entries with oldest timestamps at the tail: exercises compaction past the 256-entry stack.
    var fleet: [600]Entry = undefined;
    for (&fleet, 0..) |*e, i| {
        e.* = .{
            .index = i,
            .state = .ready,
            .pinned = true,
            // Descending timestamps with pairs tied so index order breaks every pair.
            .last_used_ns = @intCast((600 - i) / 2),
        };
    }
    var top8: [8]usize = undefined;
    const n_big = collectPinnedBlockers(&fleet, null, &top8);
    try testing.expectEqual(@as(usize, 8), n_big);
    // Smallest last_used_ns = 0 at index 599, then 1 at (597, 598), 2 at (595, 596), 3 at (593, 594), 4 at 591.
    try testing.expectEqualSlices(usize, &.{ 599, 597, 598, 595, 596, 593, 594, 591 }, top8[0..n_big]);

    const n_big_excl = collectPinnedBlockers(&fleet, 599, &top8);
    try testing.expectEqual(@as(usize, 8), n_big_excl);
    try testing.expectEqualSlices(usize, &.{ 597, 598, 595, 596, 593, 594, 591, 592 }, top8[0..n_big_excl]);
}
