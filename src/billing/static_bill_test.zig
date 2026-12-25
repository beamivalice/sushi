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
