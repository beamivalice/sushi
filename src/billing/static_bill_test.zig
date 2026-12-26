// Unit tests for src/billing/static_bill.zig.
const std = @import("std");
const ledger = @import("ledger.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const model_mod = @import("../model.zig");
const arch_media = @import("../arch/media.zig");
const model_registry = @import("../model_registry.zig");
const kv_quant = @import("../kv_quant.zig");
const pc = @import("../prefix_cache_client.zig");
const ModelConfig = model_mod.ModelConfig;
const static_bill = @import("static_bill.zig");
const Before = static_bill.Before;
const ContextRefusal = static_bill.ContextRefusal;
const budgetWithin = static_bill.budgetWithin;
const cedeFromDonorWith = static_bill.cedeFromDonorWith;
const check = static_bill.check;
const contextRefusalLine = static_bill.contextRefusalLine;
const holdBillProtecting = static_bill.holdBillProtecting;
const kvRefusal = static_bill.kvRefusal;
const mb = static_bill.mb;
const must_wait = static_bill.must_wait;
const postReleaseRefusal = static_bill.postReleaseRefusal;
const sealContext = static_bill.sealContext;
const sealFloorBytes = static_bill.sealFloorBytes;
const too_big = static_bill.too_big;

const testing = std.testing;

test "static bill: a load given --memory-budget-gb opens its ledger at that budget, never past the room the machine leaves" {
    const gib: u64 = 1 << 30;
    var config: ModelConfig = .{};
    try testing.expectEqual(100 * gib, budgetWithin(100 * gib, &config));
    config.expert_memory_budget_tenths = 480;
    try testing.expectEqual(48 * gib, budgetWithin(100 * gib, &config));
    try testing.expectEqual(40 * gib, budgetWithin(40 * gib, &config));
}

test "static bill: a request at another KV width than its load's is refused naming the load's width on a load on the ledger, and passes at the load's width or on a load off it" {
    var config: ModelConfig = .{};
    var buf: [384]u8 = undefined;
    const own = bills_policy.configuredKvQuantFor(&config);
    const other: kv_quant.KVQuantConfig = if (own.scheme == .off) .affine(8) else .dense;
    try testing.expect(try kvRefusal(&buf, &config, other) == null);
    var l: ledger.Ledger = .{};
    config.static_ledger = &l;
    try testing.expect(try kvRefusal(&buf, &config, own) == null);
    const why = (try kvRefusal(&buf, &config, other)).?;
    var want: [32]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, why, try std.fmt.bufPrint(&want, "serves only kv_quant {s},", .{own.wireName()})) != null);
}

test "static bill: a refused context names where it came from, and the widest chunk that holds it or that none does" {
    var buf: [640]u8 = undefined;
    const base: ContextRefusal = .{ .context = .{ .tokens = 65536, .source = .setting }, .needed = 9000 * mb, .bill = 40000 * mb, .budget = 48000 * mb, .room = 8000 * mb, .fits = 60000, .chunk = 8192, .min = 512, .rung = 2048 };
    const setting = contextRefusalLine(&buf, base);
    try testing.expect(std.mem.indexOf(u8, setting, "the model's ctx_size setting of 65536 tokens") != null);
    try testing.expect(std.mem.indexOf(u8, setting, "--ctx-size") == null);
    try testing.expect(std.mem.indexOf(u8, setting, "a prefill chunk of 2048 rows holds it: pass --prefill-chunk-max 2048") != null);
    var flag = base;
    flag.context.source = .flag;
    flag.rung = null;
    const none = contextRefusalLine(&buf, flag);
    try testing.expect(std.mem.indexOf(u8, none, "--ctx-size of 65536 tokens") != null);
    try testing.expect(std.mem.indexOf(u8, none, "no prefill chunk down to the min of 512 rows holds it: lower --ctx-size") != null);
}

test "static bill: a context one byte short of the room names a need above the room it names" {
    var buf: [640]u8 = undefined;
    const line = contextRefusalLine(&buf, .{ .context = .{ .tokens = 65536, .source = .setting }, .needed = 8000 * mb + 1, .bill = 40000 * mb, .budget = 48000 * mb, .room = 8000 * mb, .fits = 65535, .chunk = 8192, .min = 512, .rung = null });
    try testing.expect(std.mem.indexOf(u8, line, "needs 8001 MB beside the model bill") != null);
    try testing.expect(std.mem.indexOf(u8, line, "leaves 8000 MB") != null);
}

test "static bill: postReleaseRefusal yields wait when unreleasable .parked short falls while another request runs" {
    const num_lines = std.enums.values(ledger.Line).len;
    var by_line: [num_lines]u64 = @splat(0);
    by_line[@backingInt(ledger.Line.weights)] = 40 * mb;
    by_line[@backingInt(ledger.Line.state)] = 10 * mb;
    by_line[@backingInt(ledger.Line.parked)] = 25 * mb;
    const pinned_running: ledger.Snapshot = .{ .budget = 100 * mb, .committed = 75 * mb, .by_line = by_line };
    try testing.expect(postReleaseRefusal(pinned_running, 25 * mb) == null);
    try testing.expectEqualStrings(must_wait, postReleaseRefusal(pinned_running, 40 * mb).?);
    try testing.expectEqualStrings(too_big, postReleaseRefusal(pinned_running, 61 * mb).?);

    var idle_by_line: [num_lines]u64 = @splat(0);
    idle_by_line[@backingInt(ledger.Line.weights)] = 40 * mb;
    idle_by_line[@backingInt(ledger.Line.parked)] = 25 * mb;
    const pinned_idle: ledger.Snapshot = .{ .budget = 100 * mb, .committed = 65 * mb, .by_line = idle_by_line };
    try testing.expectEqualStrings(too_big, postReleaseRefusal(pinned_idle, 40 * mb).?);
}

test "static bill: pipelinesRemainder excludes aliased Metal buffer delta across initial loads, multi-model loads, and rollbacks" {
    // 1. Plain load (no arena-tail aliasing): Metal delta past held + MLX is real pipelines.
    const held_plain: u64 = (8_579 + 102_725 + 498 + 2_167) * mb;
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_plain,
        4 * mb,
        4 * mb + held_plain + 29 * mb,
        0,
        0,
        0,
        0,
        0,
    ));

    // 2. Arena-tail aliased load (reproducing streamed DS4.1 at --ssd-budget-gb 108):
    //    Metal counts both the 2,167 MB arena and the 1,894 MB aliased layer slabs wrapped over its tail.
    const held_aliased: u64 = (8_579 + 96_823 + 497 + 2_167) * mb;
    const aliased_layer: u64 = 1_894 * mb;
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_aliased,
        4 * mb,
        4 * mb + held_aliased + aliased_layer + 29 * mb,
        0,
        0,
        0,
        0,
        aliased_layer,
    ));

    // 3. Combined with free-pool trim (`released_free`) and MLX delta.
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_aliased,
        500 * mb,
        500 * mb + held_aliased + aliased_layer + 16 * mb - 128 * mb + 29 * mb,
        64 * mb,
        80 * mb,
        128 * mb,
        0,
        aliased_layer,
    ));

    // 4. Multi-model baseline: model A already holds `aliased_layer` at `Before.now()`.
    //    4a. Model B does not alias: aliased delta is 0.
    const base_metal: u64 = 110_000 * mb;
    const held_b: u64 = 12_000 * mb;
    try testing.expectEqual(12 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal + held_b + 12 * mb,
        0,
        0,
        0,
        aliased_layer,
        aliased_layer,
    ));
    //    4b. Model B also aliases 512 MB: only B's +512 MB delta is excluded.
    const aliased_b: u64 = 512 * mb;
    try testing.expectEqual(12 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal + held_b + aliased_b + 12 * mb,
        0,
        0,
        0,
        aliased_layer,
        aliased_layer + aliased_b,
    ));

    // 5. Mid-window unalias / rollback (`aliased_now < aliased_before`): signed delta cancels Metal's drop.
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal - aliased_layer + held_b + 29 * mb,
        0,
        0,
        0,
        aliased_layer,
        0,
    ));

    // 6. Negative remainder clamps cleanly to 0.
    try testing.expectEqual(@as(u64, 0), Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal,
        0,
        0,
        0,
        0,
        aliased_layer,
    ));
}

test "cedeFromDonorWith: flushes parked state above seal floor before atomic cede and skips flush when idle suffices" {
    const base_unseen = ledger.unseenBeside(null);

    var l: ledger.Ledger = .{};
    defer l.letGo();
    const terms: ledger.RequestTerms = .{ .per_token = 10, .fixed = 1_000 };
    l.terms = terms;
    // Budget 120_000: model bill 49_300, max_concurrent 2 * terms.at(500) (6_000) = 12_000 -> floor 61_300.
    l.setBudget(120_000);
    try l.reserve(.weights, 49_300, null);
    l.context.store(ledger.contextFor(120_000 - 49_300, terms, 500), .release);
    l.sealFloor(49_300, 500, 500, 61_300);
    l.holdWhole(49_300);

    // Park 25_000 bytes (total = 74_300 > floor 61_300): cedableNow = 45_700, cedableAfterParked = 58_700.
    try l.reserve(.parked, 25_000, null);
    l.publish();
    try testing.expectEqual(@as(u64, 45_700), l.cedableNow());
    try testing.expectEqual(@as(u64, 58_700), l.cedableAfterParked());

    const Probe = struct {
        l: *ledger.Ledger,
        flushes: u32 = 0,
        asked_bytes: u64 = 0,
        fn flush(self: *@This(), bytes: u64) void {
            self.flushes += 1;
            self.asked_bytes += bytes;
            const parked_now = self.l.of(.parked);
            const drop = @min(bytes, parked_now);
            self.l.release(.parked, drop);
            self.l.publish();
        }
    };

    // 1. Asking 30_000 <= cedableNow (45_700): cedes immediately without flushing parked cache.
    var p = Probe{ .l = &l };
    const r1 = cedeFromDonorWith(&l, 30_000, &p, Probe.flush);
    try testing.expectEqual(@as(u64, 30_000), r1.given);
    try testing.expect(!r1.flushed);
    try testing.expectEqual(@as(u32, 0), p.flushes);
    try testing.expectEqual(@as(u64, 90_000), l.budget());
    try testing.expectEqual(@as(u64, 15_700), l.cedableNow());
    try testing.expectEqual(@as(u64, 28_700), l.cedableAfterParked());

    // 2. Asking 28_000 > cedableNow (15_700), <= cedableAfterParked (28_700): flushes exact 12_300 shortfall first, then cedes 28_000.
    const r2 = cedeFromDonorWith(&l, 28_000, &p, Probe.flush);
    try testing.expectEqual(@as(u64, 28_000), r2.given);
    try testing.expect(r2.flushed);
    try testing.expectEqual(@as(u32, 1), p.flushes);
    try testing.expectEqual(@as(u64, 12_300), p.asked_bytes);
    try testing.expectEqual(@as(u64, 62_000), l.budget());
    try testing.expect(l.budget() >= l.floorBytes());
    try testing.expect(l.context.load(.acquire) >= 500);

    // 3. Rollback restores all ceded bytes cleanly.
    l.restoreCeded(r1.given + r2.given);
    try testing.expectEqual(@as(u64, 120_000), l.budget());

    // 4. Even if `flush_fn` runs while parked bytes are protected/unchanged, `res.flushed` reports true so
    //    callers refresh `Before.now()` whenever `flush_fn` ran.
    const NoopFlush = struct {
        ran: bool = false,
        fn flush(self: *@This(), _: u64) void {
            self.ran = true;
        }
    };
    var nf: NoopFlush = .{};
    const r3 = cedeFromDonorWith(&l, 58_700, &nf, NoopFlush.flush);
    try testing.expect(nf.ran);
    try testing.expect(r3.flushed);
    l.restoreCeded(r3.given);
    try testing.expectEqual(@as(u64, 120_000), l.budget());
    l.letGo();
    try testing.expectEqual(base_unseen, ledger.unseenBeside(null));
}

test "static bill: sealFloorBytes preserves vision headroom when keeps_tower is true so donor cede cannot break admitted media requests" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_head_dim = 72,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2048,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    const terms: ledger.RequestTerms = .{ .per_token = 1 * mib, .fixed = 0 };
    const ctx: u32 = 10240; // 10 GiB
    const model_bill: u64 = 10 * gib;
    const budget: u64 = 30 * gib;

    // Text-only (keeps_tower == false): floor is model_bill + terms.at(ctx).
    cfg.keeps_tower = false;
    const text_floor = sealFloorBytes(&cfg, budget, model_bill, terms, ctx);
    try testing.expectEqual(model_bill + terms.at(ctx), text_floor);

    // Vision resident (keeps_tower == true): floor includes largestImageEncodeBytes.
    cfg.keeps_tower = true;
    const media_headroom = arch_media.largestImageEncodeBytes(&cfg);
    try testing.expect(media_headroom > 0);
    const vlm_floor = sealFloorBytes(&cfg, budget, model_bill, terms, ctx);
    try testing.expectEqual(@min(budget, text_floor +| media_headroom), vlm_floor);

    // After donor cede down to vlm_floor, an already-HTTP-admitted full-context + single-image request still admits.
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.terms = terms;
    l.setBudget(budget);
    try l.reserve(.weights, model_bill, null);
    l.sealFloor(model_bill, ctx, ctx, vlm_floor);
    l.holdWhole(model_bill);
    _ = l.cede(budget);
    try testing.expectEqual(ledger.Verdict.admit, ledger.decide(l.snapshot(), terms.at(ctx) +| media_headroom));
}

test "static bill: holdBillProtecting subtracts live-protected parked entries from available headroom" {
    const a = testing.allocator;
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(20 * gib);
    try l.reserve(.weights, 8 * gib, null);
    try l.reserve(.state, 4 * gib, null);
    try l.reserve(.parked, 6 * gib, null);
    l.terms = .{ .per_token = 1 * mib };

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 65536 };
    cfg.static_ledger = &l;

    var hc = pc.HotPrefixCache.initWithMem(a, 4, 8 * gib);
    const toks = try a.dupe(u32, &.{ 1, 2, 3, 4 });
    defer a.free(toks);
    try hc.entries.append(a, .{
        .id = 7,
        .tokens = toks,
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 4, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 6 * gib,
        .checkout = null,
    });
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.prefix_cache = hc;
    defer lm.prefix_cache.?.entries.deinit(a);

    // Without protect_ids, full roomAfter(.parked) = 8 GiB is available.
    const unprotected = holdBillProtecting(&cfg, &lm, 1, 6143, null, &.{}).?;
    try testing.expectEqual(@as(u64, 6 * gib), unprotected.needed);
    try testing.expectEqual(@as(u64, 8 * gib), unprotected.available);

    // With entry 7 protected by a live slot, available drops to 8 - 6 = 2 GiB so scheduler holds the candidate.
    const protected = holdBillProtecting(&cfg, &lm, 1, 6143, null, &.{7}).?;
    try testing.expectEqual(@as(u64, 6 * gib), protected.needed);
    try testing.expectEqual(@as(u64, 2 * gib), protected.available);
}

test "static bill: sealContext keeps serve_defaults.context for auto, admits explicit --ctx-size up to window, and preserves donor cede invariants" {
    const server_state = @import("../runtime_state.zig");
    const saved_ctx = server_state.shared().server_config.max_context_size;
    defer server_state.shared().server_config.max_context_size = saved_ctx;
    server_state.shared().server_config.max_context_size = 0;

    var cfg = ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_048_576,
        .serve_defaults = .{ .context = 1_000_000 },
    };
    const terms: ledger.RequestTerms = .{ .per_token = 1000, .fixed = 100 * mb };
    const plenty: u64 = 4 << 30;

    // 1. Omitted --ctx-size seals at serve_defaults.context (1,000,000).
    const auto_sc = sealContext(&cfg, plenty, terms);
    try testing.expectEqual(bills_ledger.ContextSource.auto, auto_sc.ctx.source);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.fits);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.window);

    // 2. Explicit --ctx-size 1,048,576 seals at 1,048,576 with window=1,048,576 so donor cede preserves next_ctx >= served_context.
    server_state.shared().server_config.max_context_size = 1_048_576;
    const full_sc = sealContext(&cfg, plenty, terms);
    try testing.expectEqual(bills_ledger.ContextSource.flag, full_sc.ctx.source);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.fits);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.window);

    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.terms = terms;
    const model_bill_bytes: u64 = 10 << 30;
    const budget: u64 = model_bill_bytes + plenty;
    l.setBudget(budget);
    try l.reserve(.weights, model_bill_bytes, null);
    l.context.store(full_sc.fits, .release);
    const floor = sealFloorBytes(&cfg, budget, model_bill_bytes, terms, full_sc.ctx.tokens);
    l.sealFloor(model_bill_bytes, full_sc.ctx.tokens, full_sc.window, floor);
    l.holdWhole(model_bill_bytes);
    const ceded = l.cede(budget);
    try testing.expect(ceded > 0);
    try testing.expectEqual(@as(u32, 1_048_576), l.context.load(.acquire));

    // 3. Tight room holding 1,020,000 tokens refuses --ctx-size 1,048,576 with accurate fits=1,020,000 (not capped at 1M).
    const room_1020k = terms.at(1_020_000);
    const tight_sc = sealContext(&cfg, room_1020k, terms);
    try testing.expectEqual(@as(u32, 1_048_576), tight_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_020_000), tight_sc.fits);
    try testing.expect(tight_sc.ctx.tokens > tight_sc.fits);

    // 4. static_bill.check() under --ctx-size 1,048,576 reports maximum up to 1,048,576 (not falsely capped at 1,000,000).
    var l_check: ledger.Ledger = .{};
    defer l_check.letGo();
    l_check.terms = terms;
    l_check.setBudget(model_bill_bytes + room_1020k);
    try l_check.reserve(.weights, model_bill_bytes, null);
    cfg.static_ledger = &l_check;
    defer cfg.static_ledger = null;
    const chk = check(&cfg, 1_020_000, 28_576, null);
    try testing.expect(chk == .refused);
    try testing.expectEqual(@as(u32, 1_020_000), chk.refused.maximum);
}

test "static_bill: Line.vision_attach is excluded from modelBill, single-charged across concurrent media, and released immediately" {
    var l: ledger.Ledger = .{};
    defer l.letGo();
    const budget: u64 = 4 << 30;
    const weights: u64 = 1 << 30;
    const attach: u64 = 512 << 20;
    const state_a: u64 = 256 << 20;
    const state_b: u64 = 256 << 20;
    l.setBudget(budget);
    try l.reserve(.weights, weights, null);

    var why: ledger.Refusal = undefined;
    const r1: ledger.Reservation = .{ .reach = state_a, .vision_attach = attach };
    const r2: ledger.Reservation = .{ .reach = state_b, .vision_attach = attach };
    try testing.expectEqual(state_a + attach, r1.additionalNeed(l.snapshot()));
    try r1.take(&l, &why);

    // Excluded from modelBill, included in freeable(.running), and single-charged for r2.
    const s1 = l.snapshot();
    try testing.expectEqual(weights, s1.modelBill());
    try testing.expectEqual(attach, s1.of(.vision_attach));
    try testing.expectEqual(state_b, r2.additionalNeed(s1));
    try r2.take(&l, &why);
    try testing.expectEqual(attach, l.of(.vision_attach));
    try testing.expectEqual(weights + state_a + state_b + attach, l.committed());

    // First release keeps Line.vision_attach alive for r2; second release clears it immediately while .state stays.
    l.releaseVisionAttach();
    try testing.expectEqual(attach, l.of(.vision_attach));
    l.releaseVisionAttach();
    try testing.expectEqual(@as(u64, 0), l.of(.vision_attach));
    try testing.expectEqual(weights + state_a + state_b, l.committed());

    // sealFloorBytes includes vision_attach_bytes when dynamic vision is enabled.
    const terms: ledger.RequestTerms = .{ .per_token = 1024, .fixed = 64 << 20 };
    var cfg_off: ModelConfig = .{ .has_vision = true, .keeps_tower = false, .vision_dynamic = false, .vision_attach_bytes = 0 };
    var cfg_dyn: ModelConfig = .{ .has_vision = true, .keeps_tower = false, .vision_dynamic = true, .vision_attach_bytes = attach };
    const floor_off = sealFloorBytes(&cfg_off, budget, weights, terms, 1024);
    const floor_dyn = sealFloorBytes(&cfg_dyn, budget, weights, terms, 1024);
    try testing.expect(floor_dyn >= floor_off + attach);
}

test "M-01: modelHostBill, ledgerBesideLoadBytesFor, open, and seal match 1:1 with zero Engram double-count" {
    const arch_config = @import("../arch/config.zig");
    const bills_machine = @import("machine.zig");
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;

    // 1. Deterministic hostOverheadBytes: 256 MiB resident, 512 MiB streamed.
    var res_cfg = ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = false };
    var str_cfg = ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 256 * mib), bills_policy.hostOverheadBytes(&res_cfg));
    try testing.expectEqual(@as(u64, 512 * mib), bills_policy.hostOverheadBytes(&str_cfg));

    // 2. Across DSv4.1, Hy4.1, and Qwen4: engramHostBytes is pure CPU host RAM (excludes GPU loop bytes),
    //    residentExtra = engramHostBytes + gpu_loop_bytes, and ledgerBesideLoadBytesFor does NOT double-count Engram.
    const margin = bills_machine.billMarginBytes();
    const arena_floor: u64 = 2 * gib;
    const serving: u64 = 4 * gib;

    // 2a. DeepSeek-V4.1 with active loop (GPU loop_bytes excluded from engramHostBytes).
    if (try arch_config.releaseOwnBox("dsv41")) |box| {
        var cfg = ModelConfig{
            .model_type = "deepseek_v41",
            .own_cfg = box,
            .expert_streaming = true,
            .loop = .{ .active = true, .planned_active = true, .probed = true, .depth = 2, .resident_bytes = 300 * mib },
        };
        const engram_planned = arch_config.engramHostBytes(&cfg);
        const extra = arch_config.residentExtra(&cfg);
        try testing.expect(extra > engram_planned); // GPU loop_bytes included in residentExtra only
        try testing.expectEqual(engram_planned, bills_policy.actualOrPlannedEngramHostBytes(&cfg));

        // Algebraic 1:1 identity between pre-load budget solver (W includes residentExtra) and static_bill.open/seal:
        const gpu_held: u64 = 80 * gib + (extra - engram_planned);
        const w_budget: u64 = gpu_held + engram_planned;
        const beside = bills_ledger.ledgerBesideLoadBytesFor(&cfg, arena_floor);
        try testing.expectEqual(
            margin +| bills_policy.heldPointsBill(&cfg) +| bills_policy.hostOverheadBytes(&cfg) +| arena_floor,
            beside,
        );
        const solved_budget: u64 = w_budget + beside + serving;
        // Post-load open sees GPU-only `gpu_held` and subtracts `margin + modelHostBill(&cfg)`:
        const open_room = solved_budget -| gpu_held -| margin -| bills_policy.modelHostBill(&cfg);
        try testing.expectEqual(arena_floor + serving, open_room);

        // Stamped actual Engram host bytes (`0` when mmap-only) overrides planned estimate and propagates via adoptLoaded.
        var loaded = cfg;
        loaded.engram_host_bytes = 0;
        arch_config.adoptLoaded(&cfg, &loaded);
        try testing.expectEqual(@as(?u64, 0), cfg.engram_host_bytes);
        try testing.expectEqual(@as(u64, 0), bills_policy.actualOrPlannedEngramHostBytes(&cfg));
        try testing.expectEqual(
            bills_policy.heldPointsBill(&cfg) +| bills_policy.hostOverheadBytes(&cfg),
            bills_policy.modelHostBill(&cfg),
        );
    }

    // 2b. Hy4.1-Flash: adoptLoaded propagates stamped engram_host_bytes even without arch-specific adoptLoaded hook.
    if (try arch_config.releaseOwnBox("hy4flash")) |box| {
        var cfg = ModelConfig{
            .model_type = "hy_v4_flash",
            .own_cfg = box,
            .expert_streaming = true,
        };
        const engram_planned = arch_config.engramHostBytes(&cfg);
        try testing.expectEqual(engram_planned, arch_config.residentExtra(&cfg));
        const gpu_held: u64 = 40 * gib;
        const w_budget: u64 = gpu_held + engram_planned;
        const solved_budget = w_budget + bills_ledger.ledgerBesideLoadBytesFor(&cfg, arena_floor) + serving;
        const open_room = solved_budget -| gpu_held -| margin -| bills_policy.modelHostBill(&cfg);
        try testing.expectEqual(arena_floor + serving, open_room);

        var loaded = cfg;
        loaded.engram_host_bytes = 447 * mib;
        arch_config.adoptLoaded(&cfg, &loaded);
        try testing.expectEqual(@as(?u64, 447 * mib), cfg.engram_host_bytes);
        try testing.expectEqual(@as(u64, 447 * mib), bills_policy.actualOrPlannedEngramHostBytes(&cfg));
    }

    // 2c. Qwen4: engramHostBytes excludes GPU loop bytes and stamped 0 (mmap+page_cache) avoids over-billing.
    if (arch_config.tagOfType("qwen4_exp") != null) {
        var cfg = ModelConfig{
            .model_type = "qwen4_exp",
            .ple_layer_idx = 0,
            .vocab_size = 151_936,
            .hidden_size = 2560,
            .ple_embed_dim = 2560,
            .ngram_size = 3,
            .heads_per_ngram = 8,
            .ngram_vocab_base = 151_936,
            .ngram_vocab_divisor = 4,
            .ngram_row_bytes = 320,
            .expert_streaming = false,
            .loop = .{ .active = true, .planned_active = true, .probed = true, .depth = 2, .resident_bytes = 200 * mib },
        };
        const engram_planned = arch_config.engramHostBytes(&cfg);
        try testing.expectEqual(engram_planned + 200 * mib, arch_config.residentExtra(&cfg));
        const gpu_held: u64 = 8 * gib + 200 * mib;
        const w_budget: u64 = gpu_held + engram_planned;
        const solved_budget = w_budget + bills_ledger.ledgerBesideLoadBytesFor(&cfg, arena_floor) + serving;
        const open_room = solved_budget -| gpu_held -| margin -| bills_policy.modelHostBill(&cfg);
        try testing.expectEqual(arena_floor + serving, open_room);

        cfg.engram_host_bytes = 0; // mmap+page_cache arm
        try testing.expectEqual(@as(u64, 0), bills_policy.actualOrPlannedEngramHostBytes(&cfg));
    }
}

test "M-02: VisionEmbCache accounts live bytes on Line.parked_host, clamps to room, evicts on admission/donor cede, and triggers 0 over-park alarms" {
    const vision_emb_cache = @import("../vision_emb_cache.zig");
    const media_types = @import("../media_types.zig");
    const a = testing.allocator;

    var l: ledger.Ledger = .{};
    defer l.letGo();
    const budget: u64 = 200 * mb;
    const weights: u64 = 100 * mb;
    const terms: ledger.RequestTerms = .{ .per_token = 1 * mb, .fixed = 0 };
    l.terms = terms;
    l.setBudget(budget);
    try l.reserve(.weights, weights, null);
    l.context.store(100, .release);
    const floor: u64 = 120 * mb;
    l.sealFloor(weights, 20, 100, floor);
    l.holdWhole(weights);

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .has_vision = true,
        .keeps_tower = true,
        .max_position_embeddings = 100,
    };
    cfg.static_ledger = &l;

    var ve = media_types.VisionEncoder{
        .allocator = a,
        .s = .{ .ctx = null },
        .emb_cache = vision_emb_cache.VisionEmbCache.init(a, 64 * mb),
    };
    defer ve.emb_cache.deinit();

    var lm: model_registry.LoadedModel = undefined;
    lm.id = "m02-test";
    lm.config = &cfg;
    lm.handle = null;
    lm.prefix_cache = null;
    lm.vision_encoder = &ve;

    // 1. Text-only / empty cache: 0 bytes on Line.parked.
    try testing.expectEqual(@as(u64, 0), static_bill.parkedBytes(&lm));
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 0), l.of(.parked_host));

    // 2. Populating 3 x 20 MiB = 60 MiB in VisionEmbCache bills 60 MiB on Line.parked_host (committed = 160 MiB).
    const payload = try a.alloc(u8, 20 * mb);
    defer a.free(payload);
    @memset(payload, 0xab);
    const k1 = vision_emb_cache.keyEncoded(4, 4, "img-1");
    const k2 = vision_emb_cache.keyEncoded(4, 4, "img-2");
    const k3 = vision_emb_cache.keyEncoded(4, 4, "img-3");
    ve.emb_cache.putCopyWithinRoom(k1, 4, 4, 1, payload, l.room());
    static_bill.syncParked(&lm);
    ve.emb_cache.putCopyWithinRoom(k2, 4, 4, 1, payload, l.room());
    static_bill.syncParked(&lm);
    ve.emb_cache.putCopyWithinRoom(k3, 4, 4, 1, payload, l.room());
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 60 * mb), static_bill.parkedBytes(&lm));
    try testing.expectEqual(@as(u64, 60 * mb), l.of(.parked_host));
    try testing.expectEqual(@as(u64, 160 * mb), l.committed());

    // 3. Admission needing 70 MiB sees 40 MiB free + 60 MiB parked -> evicts >= 30 MiB (2 entries = 40 MiB) from VisionEmbCache!
    const trunk = @import("../trunk.zig");
    const generate = @import("../generate.zig");
    const prefix_policy = @import("../prefix_policy.zig");
    const sampler_types = @import("../sampler_types.zig");
    const kv_disk_client = @import("../kv_disk_client.zig");
    const DummySlot = struct {
        model: *model_registry.LoadedModel,
        ledger: ?static_bill.Reservation = null,
        request: ?@import("../arch/handle.zig").SlotRequest = null,
        ctx: trunk.ForwardCtx = undefined,
        legacy_gen: ?generate.Generator = null,
        full_prompt: []const u32,
        sampling: sampler_types.SamplingParams = .{},
        max_tokens: u32,
        completion_tokens: usize = 0,
        deferred_media: ?*const media_types.DeferredMedia = null,
        vision_embeddings: ?*anyopaque = null,
        vision_key: u64 = 0,
        cache_key: u64 = 0,
        media_start: ?usize = null,
        media_chain: []const prefix_policy.MediaSpan = &.{},
        mrope: struct { pos: ?[]const i32 = null } = .{},
        has_tools: bool = false,
        enable_thinking: bool = false,
        enable_mtp: bool = false,
        mtp: ?*anyopaque = null,
        cache: trunk.KVCache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        moe_seq_offset: usize = 0,
        ssm_entries: ?[]const trunk.SSMCacheEntry = null,
        exec_phase: union(enum) {
            idle,
            prefilling: struct { driver: ?*const struct { lookup: ?*const anyopaque = null, job: ?*const anyopaque = null, hot_matched: usize = 0 } = null },
        } = .idle,
        restored_disk: ?kv_disk_client.RestoredRows = null,
        top_logprobs: ?u32 = null,
        cancelled: std.atomic.Value(bool) = .init(false),
        state: enum { idle, decoding } = .idle,
        finished: bool = false,
        cached_tokens: usize = 0,
        request_id: u64 = 1,
    };
    const prompt: [70]u32 = @splat(1);
    var slot = DummySlot{ .model = &lm, .full_prompt = &prompt, .max_tokens = 0 };
    try static_bill.admit(&slot);
    try testing.expectEqual(@as(u64, 20 * mb), ve.emb_cache.total_bytes);
    try testing.expectEqual(@as(u64, 20 * mb), l.of(.parked_host));
    try testing.expectEqual(@as(u64, 190 * mb), l.committed());
    try testing.expect(l.committed() <= l.budget());

    // 4. Mid-request VisionEmbCache insert with only 10 MiB ledger room remaining:
    //    inserting a 20 MiB image evicts the existing 20 MiB entry (k3) so committed stays <= budget!
    const k4 = vision_emb_cache.keyEncoded(4, 4, "img-4");
    const before_insert = ve.emb_cache.total_bytes;
    ve.emb_cache.putCopyWithinRoom(k4, 4, 4, 1, payload, l.room());
    try testing.expectEqual(before_insert, ve.emb_cache.total_bytes);
    try testing.expect(ve.emb_cache.contains(k4));
    try testing.expect(!ve.emb_cache.contains(k3));
    static_bill.syncParked(&lm);
    try testing.expect(l.committed() <= l.budget());

    // 5. requestEnded sees synced `was == 20 MiB` -> zero `over_park_alarms_for_test`!
    const alarms_before = static_bill.over_park_alarms_for_test;
    static_bill.requestEnded(&slot);
    try testing.expectEqual(alarms_before, static_bill.over_park_alarms_for_test);
    try testing.expectEqual(@as(u64, 20 * mb), l.of(.parked_host));
    try testing.expectEqual(@as(u64, 120 * mb), l.committed());

    // 6. Donor ceding (`cedeFromDonor`) flushes VisionEmbCache above floor when idle room alone is insufficient.
    //    budget=200M, floor=120M, weights=100M, parked=20M -> cedableNow=80M. Add 20M more parked so committed=140M,
    //    cedableNow=60M, cedableAfterParked=80M, then ask for 75M -> flushes >=15M (1 entry = 20M) from VisionEmbCache.
    const k5 = vision_emb_cache.keyEncoded(4, 4, "img-5");
    ve.emb_cache.putCopyWithinRoom(k5, 4, 4, 1, payload, l.room());
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 40 * mb), l.of(.parked_host));
    const cede = static_bill.cedeFromDonor(&lm, 75 * mb, &.{});
    try testing.expect(cede.flushed);
    try testing.expectEqual(@as(u64, 75 * mb), cede.given);
    try testing.expectEqual(@as(u64, 20 * mb), ve.emb_cache.total_bytes);
    try testing.expectEqual(@as(u64, 20 * mb), l.of(.parked_host));
    l.restoreCeded(cede.given);
}

test "billing: explicit ablated bool replaces pricing_ablation_tls and BillingEnv evaluates purely" {
    const runtime_cells = @import("../runtime_cells.zig");
    const trunk = @import("../trunk.zig");
    const server_state = @import("../runtime_state.zig");
    const settings_resolve = @import("../settings_resolve.zig");
    const bills_machine = @import("machine.zig");
    comptime {
        std.debug.assert(!@hasDecl(runtime_cells, "pricing_ablation_tls"));
        std.debug.assert(!@hasDecl(bills_policy, "priceAblation"));
        std.debug.assert(!@hasDecl(bills_policy, "setPricingAblation"));
        std.debug.assert(!@hasDecl(bills_policy, "isPricingAblation"));
    }

    // 1. Explicit `ablated` parameter in `static_bill.reservationWithAblation` / `checkWithAblation` /
    //    `holdBillProtectingWithAblation` bills the ablation projection strictly when `ablated == true`.
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(200 * mb);
    try l.reserve(.weights, 80 * mb, null);
    l.terms = .{ .per_token = 1 * mb, .fixed = 10 * mb };
    l.context.store(120, .release);

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 65536 };
    cfg.static_ledger = &l;
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.prefix_cache = null;
    lm.vision_encoder = null;

    // 65 tokens -> normal bill = 10M + 65M = 75M (fits 120M room, projection == 0);
    // ablated on an arch without an ablation_workspace hook sets projection = maxInt(u64) (refuses cleanly!).
    const r_plain = static_bill.reservationWithAblation(&cfg, 65, 0, null, false);
    const r_ablated = static_bill.reservationWithAblation(&cfg, 65, 0, null, true);
    try testing.expectEqual(@as(u64, 75 * mb), r_plain.total());
    try testing.expectEqual(@as(u64, 0), r_plain.projection);
    try testing.expectEqual(std.math.maxInt(u64), r_ablated.projection);
    try testing.expectEqual(std.math.maxInt(u64), r_ablated.total());
    try testing.expect(static_bill.checkWithAblation(&cfg, 65, 0, null, false) == .proceed);
    try testing.expect(static_bill.checkWithAblation(&cfg, 65, 0, null, true) == .refused);

    const normal_hold = static_bill.holdBillProtectingWithAblation(&cfg, &lm, 65, 0, null, &.{}, false).?;
    const ablated_hold = static_bill.holdBillProtectingWithAblation(&cfg, &lm, 65, 0, null, &.{}, true).?;
    try testing.expectEqual(@as(u64, 75 * mb), normal_hold.needed);
    try testing.expectEqual(std.math.maxInt(u64), ablated_hold.needed);
    try testing.expectEqual(normal_hold.available, ablated_hold.available);

    // 2. Pure `BillingEnv` evaluation ignores poisoned ambient process globals.
    const saved_ctx = server_state.shared().server_config.max_context_size;
    const saved_kv = server_state.shared().configured_kv_quant;
    const saved_mtp = server_state.shared().configured_mtp;
    const saved_cmax = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_cmin = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_mtp_kv = trunk.Trunk.mtpHeadKvQuantFlag().*;
    const saved_margin = bills_machine.billMarginOverride().*;
    defer {
        server_state.shared().server_config.max_context_size = saved_ctx;
        server_state.shared().configured_kv_quant = saved_kv;
        server_state.shared().configured_mtp = saved_mtp;
        settings_resolve.shared().launch.prefill_chunk_max = saved_cmax;
        settings_resolve.shared().launch.prefill_chunk_min = saved_cmin;
        trunk.Trunk.mtpHeadKvQuantFlag().* = saved_mtp_kv;
        bills_machine.billMarginOverride().* = saved_margin;
    }
    server_state.shared().server_config.max_context_size = 99999;
    server_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    server_state.shared().configured_mtp = true;
    settings_resolve.shared().launch.prefill_chunk_max = 4096;
    settings_resolve.shared().launch.prefill_chunk_min = 4096;
    trunk.Trunk.mtpHeadKvQuantFlag().* = true;
    bills_machine.billMarginOverride().* = 999 * mb;

    const env: bills_policy.BillingEnv = .{
        .ctx_size = 16384,
        .kv_quant_flag = trunk.KVQuantConfig.affine(4),
        .mtp_flag = false,
        .mtp_head_kv_quant = false,
        .margin_bytes = 256 * mb,
        .resolve_env = .{
            .prefill_chunk_max = 2048,
            .prefill_chunk_min = 512,
            .total_mem_bytes = 64 * (@as(u64, 1) << 30),
        },
    };
    var dense_cfg = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 65536 };
    try testing.expectEqual(@as(u32, 16384), bills_policy.manualContextEnv(&dense_cfg, env));
    try testing.expectEqual(@as(u64, 4), bills_policy.defaultKvBitsEnv(&dense_cfg, env));
    try testing.expect(!bills_policy.mtpHeadDefaultOnEnv(&dense_cfg, env));
    try testing.expectEqual(@as(u64, 16), bills_policy.headKvBitsOrDefaultEnv(&dense_cfg, env));
    var bbuf: [256]u8 = undefined;
    const b = bills_ledger.prefillChunkBoundsEnv(&bbuf, &dense_cfg, env).bounds;
    try testing.expectEqual(@as(u32, 512), b.min);
    try testing.expectEqual(@as(u32, 2048), b.max);
    const expected_beside = 256 * mb + bills_policy.heldPointsBill(&dense_cfg) + bills_policy.hostOverheadBytes(&dense_cfg) + 128 * mb;
    try testing.expectEqual(expected_beside, bills_ledger.ledgerBesideLoadBytesForEnv(&dense_cfg, 128 * mb, env));
}

test "static bill: cached host vision embeddings sit on parked_host and never shrink the promised GPU reading" {
    const cache = @import("../vision_emb_cache.zig");
    const gpu = @import("../gpu_mem.zig");
    const promised = @import("machine.zig").promisedActive;
    const saved = gpu.shared().active_bytes_override;
    defer gpu.shared().active_bytes_override = saved;
    gpu.shared().active_bytes_override = 4096;
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(8192);
    try l.reserve(.weights, 4096, null);
    l.sealFloor(4096, 1, 32, 4097);
    l.holdWhole(4096);
    var cfg = ModelConfig{ .static_ledger = &l, .has_vision = true };
    var ve = @import("../media_types.zig").VisionEncoder{
        .allocator = testing.allocator,
        .s = .{ .ctx = null },
        .emb_cache = cache.VisionEmbCache.init(testing.allocator, 4096),
    };
    defer ve.emb_cache.deinit();
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.handle = null;
    lm.prefix_cache = null;
    lm.vision_encoder = &ve;
    const before = promised(4096, null);
    ve.emb_cache.putCopyWithinRoom(cache.keyEncoded(4, 4, "img"), 4, 64, 1, &@as([1024]u8, @splat(0)), l.room());
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 1024), l.of(.parked_host));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 1024), l.snapshot().classBytes(.parked));
    try testing.expectEqual(before, promised(4096, null));
}
