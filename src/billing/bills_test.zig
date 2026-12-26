//! Unit tests for `src/bills.zig` (host tier, MLX-free).

const std = @import("std");
const testing = std.testing;
const test_note = @import("../test_note.zig");
const settings_resolve = @import("../settings_resolve.zig");
const cooler_side = @import("../cooler_side.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const model_settings = @import("../model_settings.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefill_plan = @import("../prefill_plan.zig");
const expert_plan = @import("../expert_plan.zig");
const mtp_mod = @import("../mtp.zig");
const fixtures = @import("fixtures_test.zig");
const arch_registry = @import("../arch/registry.zig");
const launch_state = @import("../runtime_state.zig");
const bills = @import("root.zig");
const bills_machine = @import("machine.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");

fn refusedPick(pick: bills_ledger.ChunkBoundsPick) ![]const u8 {
    return switch (pick) {
        .refused => |line| line,
        else => error.TestExpectedRefusal,
    };
}

test "every enabled arch's bill is part of the build" {
    inline for (std.enums.values(arch_registry.Tag)) |tag| _ = arch_registry.Mod(tag).bill;
}

test "a load that fixed a chunk narrower than the SSD tier's hold grid walks and checkpoints at the grid, as an adaptive one does" {
    const model_load = @import("../model_load.zig");
    for ([_]u32{ 512, 2048, 4096, 8192 }) |chunk| {
        var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .static_prefill_chunk = chunk };
        // No point is taken off the grid the tier holds its points on, and a chunk splits only on that grid.
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), bills_ledger.walkStride(&cfg, 256, chunk));
        try std.testing.expectEqual(@as(usize, 8192), bills_ledger.walkStrideBase(&cfg, chunk, false));
        // A named max is the grid the owner asked for.
        cfg.overrides.prefill_chunk_max = 2048;
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), bills_ledger.walkStride(&cfg, 256, @min(chunk, 2048)));
        try std.testing.expectEqual(@as(u64, 0), bills_ledger.walkStride(&cfg, 0, chunk));
    }
}

test "Sushi quant memory production context CPU audit" {
    const raw = std.c.getenv("SUSHI_MEMORY_AUDIT_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.span(raw);
    var cfg = try model_parse.parseConfig(std.testing.io, std.testing.allocator, path);
    defer cfg.deinit(std.testing.allocator);
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    const saved_width = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved_width;
    launch_state.shared().server_config.max_context_size = 500000;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    const budget: u64 = 16 << 30;
    const bill = bills.loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expect(bills_ledger.sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    if (bill.max_context < cfg.contextCap()) try std.testing.expect(bills_ledger.sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
}

test "Sushi quant memory rejects an oversized context with an exact maximum at KV8" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;
    const saved_width = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved_width;
    launch_state.shared().server_config.max_context_size = 500000;
    launch_state.shared().configured_kv_quant = null;
    launch_state.shared().configured_mtp = false;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .trellis_k4;
    const budget = bills_ledger.sushiContextBytesAt(&cfg, 128000, 8).bytes;
    const bill = bills.loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expectEqual(@as(u32, 500000), bill.requested_context);
    try std.testing.expect(bill.needed > budget);
    try std.testing.expectEqual(@as(u32, 128000), bill.max_context);
    try std.testing.expect(bills_ledger.sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    try std.testing.expect(bills_ledger.sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
    try std.testing.expectEqual(@as(u64, 2048), bills_ledger.sushiContextBytesAt(&cfg, 128000, 8).chunk);
    try std.testing.expect(bills_ledger.maxSushiContextForBudget(&cfg, 4, budget) > bill.max_context);
    try std.testing.expectEqual(@as(u32, 0), bills_ledger.maxSushiContextForBudget(&cfg, 8, 0));
    launch_state.shared().configured_mtp = true;
    try std.testing.expect(bills.loadServingBill(&cfg, budget).?.max_context < bill.max_context);
    launch_state.shared().server_config.max_context_size = 0;
    cfg.overrides.ctx = 4096;
    cfg.overrides.kv_quant = trunk.KVQuantConfig.affine(4);
    const settings = bills.loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u32, 4096), settings.requested_context);
    try std.testing.expectEqual(@as(u64, 4), settings.kv_bits);
    launch_state.shared().server_config.max_context_size = 8192;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    try std.testing.expectEqual(@as(u32, 8192), bills.loadServingBill(&cfg, budget).?.requested_context);
    try std.testing.expectEqual(@as(u64, 8), bills.loadServingBill(&cfg, budget).?.kv_bits);
    cfg.expert_layout = .mxfp4_individual;
    try std.testing.expectEqual(@as(?@import("../scheduler/services.zig").LoadServingBill, null), bills.loadServingBill(&cfg, budget));
    cfg.expert_layout = .trellis_k4;
    cfg.expert_streaming = true;
    try std.testing.expectEqual(@as(?@import("../scheduler/services.zig").LoadServingBill, null), bills.loadServingBill(&cfg, budget));
}

test "a load's served warm prefills at most the widest ladder chunk the headroom holds with nothing borrowed, stepping down as it shrinks" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_borrow_bytes = 4 << 30;
    const kv_bits: u64 = 8;
    const unborrowed = struct {
        fn cost(c: *const model_mod.ModelConfig, w: u64) u64 {
            var own = c.*;
            own.expert_borrow_bytes = 0;
            return bills_policy.prefillChunkCost(&own, 8, w, 0, .{});
        }
    }.cost;
    try t.expectEqual(@as(u32, 8192), bills_policy.widestChunkAdmitted(&cfg, kv_bits, 8192, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 4096), bills_policy.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 8192) - 1));
    try t.expectEqual(@as(u32, 4096), bills_policy.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 4096)));
    try t.expectEqual(@as(u32, 2048), bills_policy.widestChunkAdmitted(&cfg, kv_bits, 2048, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 0), bills_policy.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 512) - 1));
}

test "planHotCache: the budget is MONOTONE in the ask" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The defect: a bigger ask stepped the chunk down, shrank the reserve and bought MORE cache
    // (10GB -> 3873 MB, 24GB -> 5703 MB, same box).
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const ctx_tokens: u64 = 262144;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);

    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const plan = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, ask, 0);
        try t.expect(plan.budget >= prev);
        try t.expect(plan.budget <= @max((ceiling -| weights) -| plan.ctx_kv -| plan.reserve, 1));
        prev = plan.budget;
    }

    // The two live asks now agree: the sizer no longer sees the ask.
    const at10 = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 10 * GiB, 0);
    const at24 = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 24 * GiB, 0);
    try t.expect(at24.budget >= at10.budget);
    try t.expectEqual(at10.chunk, at24.chunk);
}

test "planHotCache: an out-of-the-box boot gets the whole remaining headroom, never the 1-byte floor" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // One boot with no flags: `requested == 0` used to hand the sizer a zero reserve, so it took
    // a wide rung and the clamp returned its 1-byte floor.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);
    const ctx_tokens: u64 = 262144;
    const per_tok: u64 = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) + bills_policy.statePerTokenBilled(&cfg);
    const sizer_ctx_kv: u64 = per_tok * ctx_tokens + cfg.qsaRingBytes();

    const boot = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 0, 0);
    // Everything left over: the cache is the residual claimant.
    try t.expectEqual(@max((ceiling -| weights) -| boot.ctx_kv -| boot.reserve, 1), boot.budget);
    // A cache worth having, or the ladder bottomed out and the box is too small.
    try t.expect(boot.budget >= bills_policy.HOT_CACHE_FLOOR_BYTES or
        boot.chunk == bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]);

    // The rung is the widest that clears both ask-independent bars.
    const serving: u64 = ceiling - weights;
    const cap: u64 = @min(serving / bills_policy.PREFILL_RESERVE_BUDGET_SHARE, (serving -| sizer_ctx_kv) -| bills_policy.HOT_CACHE_FLOOR_BYTES);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        if (c <= boot.chunk) break;
        try t.expect(bills_policy.prefillTransientReserve(&cfg, kv_bits, c) > cap);
    }

    // An explicit ask can only take a slice of the same headroom.
    const huge = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 1024 * GiB, 0);
    try t.expectEqual(boot.budget, huge.budget);
    try t.expect(bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 4 * GiB, 0).budget <= boot.budget);
}

test "a given --prefill-chunk-max is the widest chunk a request may run, not a pin" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.longCtxTestConfig();
    cfg.head_dim = 128; // fused dim: boundedPrefillChunk returns its base untouched
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    // Squeezed so the machine sizer would step below the flag.
    const ceiling: u64 = weights + 6 * GiB;

    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.chunkBoundsOf(&cfg).max);
    const sized = bills_ledger.resolvePrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0);
    try t.expect(sized < 4096); // the machine would have narrowed it

    // The sizer's width inside the bounds is what the load pins: a squeezed box still sizes down.
    try t.expectEqual(sized, switch (bills_ledger.loadChunkWithin(bills_ledger.chunkBoundsOf(&cfg), sized)) {
        .chunk => |c| c,
        .refused => unreachable,
    });
    // A bill given the named max uses it: the load's override is the width, not the sizer's.
    try t.expectEqual(@as(u32, 4096), bills_ledger.billedPrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0, 4096));

    // The other reader agrees the forward's width is the rung, never wider than the max.
    try t.expectEqual(@as(usize, 4096), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        4096,
        bills_ledger.checkpointStrideBase(&cfg),
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));

    // With the per-request ladder off the pin is the width, and the clamp reserves it; on the ladder it
    // only caps a width every request re-bills (`clampReserveWidth`).
    bills_ledger.shared().per_request_chunk_override = false;
    defer bills_ledger.shared().per_request_chunk_override = null;
    const plan = bills_ledger.planHotCache(&cfg, kv_bits, ceiling, weights, 8192, 0, 2 * GiB, 4096);
    try t.expectEqual(@as(u32, 4096), plan.chunk);
    try t.expectEqual(bills_policy.prefillTransientReserve(&cfg, kv_bits, 4096), plan.reserve);
    try t.expect(plan.reserve > bills_policy.prefillTransientReserve(&cfg, kv_bits, sized));
}

test "an auto context never passes the model's max_kv_tokens: the model's window is held to it, and an unset cap leaves it" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .max_position_embeddings = 1 << 20 };
    cfg.max_kv_tokens = 4096;
    try t.expectEqual(@as(u32, 4096), cfg.contextCap());
    cfg.max_kv_tokens = 1 << 30;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
    cfg.max_kv_tokens = 0;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
}

test "prefillMemoryNeeded: the wider chunk bills every chunk-scaled term at the wider width" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 300_000;
    const ffn: u64 = bills_policy.prefillFfnWidth(&cfg);
    const stream_narrow: u64 = bills_policy.prefillStreamBytesPerToken(&cfg, 4096);
    const stream_wide: u64 = bills_policy.prefillStreamBytesPerToken(&cfg, 8192);
    const dq: u64 = bills_policy.prefillDequantWeightBytes(&cfg);
    const keys: u64 = cfg.prefillAttnKeys(seq);

    const narrow = bills_policy.prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 4096, keys, stream_narrow, dq, .{});
    const wide = bills_policy.prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 8192, keys, stream_wide, dq, .{});

    const mlp_step: u64 = 8 * 4096 * @max(@as(u64, cfg.hidden_size), ffn) * 2;
    const envelope_step: u64 = @max(3 * mlp_step, mlp_step + 4096 * stream_wide);
    try t.expect(wide >= narrow + envelope_step * 5 / 4);
    try t.expect(bills_policy.qsaMaskBytes(&cfg, 8192, seq) > bills_policy.qsaMaskBytes(&cfg, 4096, seq));
}

test "admissionLogLevel: free on the first request after a load and at the edge, quiet in the middle" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;

    // A fresh load is always free.
    try t.expectEqual(log.Level.info, bills.admissionLogLevel(1 * GiB, 100 * GiB, true));

    // Inside 10% of what is available.
    try t.expectEqual(log.Level.info, bills.admissionLogLevel(95 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, bills.admissionLogLevel(120 * GiB, 100 * GiB, false)); // already over
    // The boundary itself: exactly 0.9 is quiet.
    try t.expectEqual(log.Level.debug, bills.admissionLogLevel(90 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, bills.admissionLogLevel(90 * GiB + 1, 100 * GiB, false));

    try t.expectEqual(log.Level.debug, bills.admissionLogLevel(1 * GiB, 100 * GiB, false));

    try t.expectEqual(log.Level.info, bills.admissionLogLevel(1 * GiB, 0, false));

    try t.expectEqual(log.Level.info, bills.admissionLogLevel(std.math.maxInt(u64), 1, false));
    try t.expectEqual(log.Level.debug, bills.admissionLogLevel(1, std.math.maxInt(u64), false));
}

test "admissionVerdict names the same three arms the guard acts on" {
    const t = std.testing;
    try t.expectEqual(bills.AdmissionVerdict.admit, bills.admissionVerdict(.{ .needed = 10, .available = 20 }));
    try t.expectEqual(bills.AdmissionVerdict.admit, bills.admissionVerdict(.{ .needed = 20, .available = 20 }));
    // Fits once the cache gives back what it can prove: `reclaimable`, never `evictable`.
    try t.expectEqual(bills.AdmissionVerdict.evict, bills.admissionVerdict(.{ .needed = 30, .available = 20, .reclaimable = 10 }));
    try t.expectEqual(bills.AdmissionVerdict.refuse, bills.admissionVerdict(.{ .needed = 30, .available = 20, .evictable = 1000, .reclaimable = 0 }));
    try t.expectEqual(bills.AdmissionVerdict.refuse, bills.admissionVerdict(.{ .needed = 100, .available = 20, .reclaimable = 10 }));

    try t.expectEqualStrings("admit", bills.AdmissionVerdict.admit.name());
    try t.expectEqualStrings("evict", bills.AdmissionVerdict.evict.name());
    try t.expectEqualStrings("refuse", bills.AdmissionVerdict.refuse.name());
}

test "a prompt that does not fit unloads idle models, oldest first, until it fits" {
    const t = std.testing;
    const Fake = struct {
        bill: bills.AdmissionBill,
        idle: []const u64, // resident bytes, least recently used first
        unloaded: usize = 0,
        fn unloadOne(f: *@This()) bool {
            if (f.unloaded == f.idle.len) return false;
            f.bill.available += f.idle[f.unloaded];
            f.unloaded += 1;
            return true;
        }
    };
    // Already fits: nothing is unloaded.
    var a = Fake{ .bill = .{ .needed = 5, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(bills.fitAfterUnloadingIdle(&a.bill, &a, Fake.unloadOne));
    try t.expectEqual(@as(usize, 0), a.unloaded);
    // One idle model is enough: the second stays resident.
    var b = Fake{ .bill = .{ .needed = 10_558, .available = 9_466 }, .idle = &.{ 14_730, 8_000 } };
    try t.expect(bills.fitAfterUnloadingIdle(&b.bill, &b, Fake.unloadOne));
    try t.expectEqual(@as(usize, 1), b.unloaded);
    // Every idle model goes and it still does not fit: refused.
    var c = Fake{ .bill = .{ .needed = 50, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(!bills.fitAfterUnloadingIdle(&c.bill, &c, Fake.unloadOne));
    try t.expectEqual(@as(usize, 2), c.unloaded);
}

test "a refusal names the credit it COMPARED, never the residency it cannot take" {
    const t = std.testing;
    const mb: u64 = 1024 * 1024;

    // The live shape: the whole residency is the checked-out entry.
    const pinned_only = bills.AdmissionBill{
        .needed = 13_664 * mb,
        .available = 13_374 * mb,
        .evictable = 7_802 * mb,
        .reclaimable = 0,
        .chunk = 512,
    };
    try t.expectEqual(@as(u64, 0), pinned_only.evictionCredit());
    try t.expectEqual(7_802 * mb, bills.pinnedResidentBytes(pinned_only));
    try t.expect(!pinned_only.fits());
    try t.expect(!pinned_only.fitsAfterEviction());
    try t.expectEqual(
        pinned_only.needed <= pinned_only.available +| pinned_only.evictionCredit(),
        pinned_only.fitsAfterEviction(),
    );

    // The same residency, genuinely reclaimable: the credit is real and the request is admitted to evict.
    var reclaimable = pinned_only;
    reclaimable.reclaimable = 7_802 * mb;
    try t.expectEqual(7_802 * mb, reclaimable.evictionCredit());
    try t.expectEqual(@as(u64, 0), bills.pinnedResidentBytes(reclaimable));
    try t.expect(reclaimable.fitsAfterEviction());
}

test "every served model advertises 93% of the memory ceiling, capped at its own maximum" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = testing;
    var qwen = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer qwen.deinit(t.allocator);
    for ([_]*const model_mod.ModelConfig{&qwen}) |cfg| {
        try t.expectEqual(@as(u32, 1_048_576), cfg.contextCap());
        try t.expectEqual(@as(u32, 88064), bills_policy.autoContextFrom(94729, cfg.contextCap(), 0));
        try t.expectEqual(cfg.contextCap(), bills_policy.autoContextFrom(4_000_000, cfg.contextCap(), 0));
        try t.expectEqual(@as(u32, 974_848), bills_policy.autoContextFrom(1_048_576, cfg.contextCap(), 0));
    }
}

test "expertPoolBytes: only DeepSeek-V4.1 takes a ledger pool, within the RAM-wide cap" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("dsv41")) return error.SkipZigTest;
    const ds = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(ds.expertPoolBytes() > 0);
    try testing.expect(ds.expertPoolBytes() <= bills_machine.poolFreeCapBytes(128 << 30));
    for ([_][]const u8{"qwen4_exp"}) |arch| {
        const c = model_mod.ModelConfig{ .model_type = arch };
        try testing.expectEqual(@as(u64, 0), c.expertPoolBytes());
    }
}

test "kvBytesPerToken bills only the CACHING layers, at the arch's own K and V widths" {
    const t = std.testing;
    // Uniform arch: every layer caches, K and V are both head_dim wide.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 24;
    dense.num_key_value_heads = 8;
    dense.head_dim = 128;
    try t.expectEqual(@as(u32, 24), dense.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), dense.kvBytesPerToken());

    // A hybrid with 6 of 24 layers attention, whose MLA stores
    // a 192-wide key against a 128-wide value. Billing it as a uniform arch
    // charged 196608 B/token against a real 61440 — a 3.2x over-bill that
    // pinned auto-context to under a third of what fits.
    var ling = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    ling.num_hidden_layers = 24;
    ling.num_attention_heads = 16;
    ling.num_key_value_heads = 16;
    ling.head_dim = 128;
    ling.full_attention_interval = 4;
    ling.mla_kv_lora_rank = 512;
    ling.mla_qk_nope_head_dim = 128;
    ling.mla_qk_rope_head_dim = 64;
    ling.mla_v_head_dim = 128;
    try t.expectEqual(@as(u32, 6), ling.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), ling.kvBytesPerToken());
    try t.expect(ling.kvBytesPerToken() * 3 < 24 * 2 * 16 * 128 * 2);

    // MLA caches per ATTENTION head — it decompresses the latent to all of
    // them, so there is no grouping to bill against. Ling 3.0 ships 16/16, so
    // only an asymmetric config can tell the two spellings apart, and reading
    // `num_key_value_heads` here UNDER-bills (2 of 16 heads = 8x light) —
    // which surfaces as an uncatchable Metal OOM, not a refusal.
    var mla_grouped = ling;
    mla_grouped.num_key_value_heads = 2;
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), mla_grouped.kvBytesPerToken());
    // ...while a NON-MLA arch still bills its KV heads, grouping and all.
    var gqa = dense;
    gqa.num_attention_heads = 32;
    gqa.num_key_value_heads = 8;
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), gqa.kvBytesPerToken());

    // A hybrid WITHOUT MLA still drops its linear layers from the bill.
    var gdn = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    gdn.num_hidden_layers = 40;
    gdn.num_key_value_heads = 2;
    gdn.head_dim = 256;
    gdn.full_attention_interval = 4;
    try t.expectEqual(@as(u32, 10), gdn.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 10 * 2 * 512 * 2), gdn.kvBytesPerToken());
}

test "prefillMemoryNeeded: quantized KV is billed at its real width, not fp16" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    // 26B-A4B shape at 100K ctx, chunk 512 (what the bounded chunk picks there).
    // fp16: kv 30x2x100000x8x256x2 = 24.576 GB; scores 16x512x100000x2 = 1.6384 GB;
    //       mlp 3x8x512x2816x2 = 69.2 MB; x1.25 margin.
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640),
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // 4-bit: kv billed at (2*4+1)/16 bytes/elem (payload + group scale/bias)
    // = 6.912 GB, plus the 0.8192 GB per-layer dense dequant transient.
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640),
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
    // Direction: quantized admission must be under half the fp16 bill.
    try t.expect(bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}) * 2 <
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}));
}

test "prefillMemoryNeeded: working set is chunk-bounded — the 255K MoE prompt is admittable" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    // The PR-#69 failure case: Qwen3.6-35B-A3B shape (whose checkpoint OMITS
    // intermediate_size, so the struct default 15360 leaks into ffn) at 262144
    // tokens with 4-bit KV. kv 6.04 GB + scores 4.29 GB + dequant 0.54 GB +
    // mlp 0.377 GB, x1.25 = ~13.1 GiB — admittable on a big Mac.
    const needed = bills_policy.prefillMemoryNeeded(262_144, 16, 2, 81920, 256, 256, 2048, 15360, 4, 512, 262_144, 0, 0, .{});
    try t.expectEqual(@as(u64, 14_061_404_160 + 671_088_640), needed);
    try t.expect(needed < 16 << 30);
    // A seq-scaled envelope (8 x seq x ffn x 2 working bytes, ~64 GB, on top
    // of fp16 KV, ~21.5 GB) would refuse this prompt with a spurious 400.
    const old_estimate: u64 = (40 * 2 * 262_144 * 2 * 256 * 2 + 8 * 262_144 * 15360 * 2) * 5 / 4;
    try t.expect(needed < old_estimate / 7);
}

test "prefillMemoryNeeded: unfused head dims bill the materialized score scratch" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    // Same shape, head_dim 128 vs 256 (kv scaled by hdim too, so compare the
    // full bills computed by hand): hd=128 fp16 -> kv 12.288 GB + 0 scores +
    // mlp 69.2 MB, x1.25.
    try t.expectEqual(
        @as(u64, 15_446_507_520 + 671_088_640),
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 122880, 128, 128, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // hd=256 adds the [heads, chunk, seq] score tensor (the guard must see
    // what the composed SDPA path actually allocates). Decomposition: the
    // hd-128 bill + the KV doubling from 128->256 (12.288 GB x1.25) + the
    // score tensor (16x512x100000x2 = 1.6384 GB x1.25).
    const with_scores = bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{});
    try t.expectEqual(@as(u64, 15_446_507_520 + 671_088_640 + 15_360_000_000 + 2_048_000_000), with_scores);
}

test "prefillMemoryNeeded: the SCORE width decides the score term, not the stored width" {
    const attn_kernels = @import("../attn_kernels.zig");
    // MLA contracts scores over qk_head_dim 192 while storing
    // values at v_head_dim 128 and declaring head_dim 128. mlx has a fused
    // vector kernel for that pair at DECODE and falls back to the composed
    // path at prefill widths, so the [heads, chunk, seq] score tensor is real —
    // but `prefillHeadDimFused(128)` is true, so passing the stored width for
    // both billed it at ZERO. Under-billing ends in an uncatchable Metal OOM
    // instead of a 400, which is the whole reason this guard exists.
    const t = std.testing;
    const kv_per_tok: u64 = 6 * 16 * (192 + 128) * 2; // 6 caching layers of 24
    const stored: u64 = 128;
    const scored: u64 = 192;
    // `sushi_attn_pd` serves qk 192 now, so the composed sheet survives only
    // under the kill switch — which is precisely where confusing the two
    // widths would zero a sheet that is really there.
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    const honest = bills_policy.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    const blind = bills_policy.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, stored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    // The difference is exactly the score tensor: heads x chunk x seq x 2, x1.25.
    const score_bytes: u64 = 16 * 4096 * 32_768 * 2;
    try t.expectEqual(honest - blind, score_bytes * 5 / 4);
    try t.expect(honest > 2 * blind);
    // The two widths are independent: at fp16 (no dequant transient) the
    // stored width touches nothing the score term reads.
    try t.expectEqual(
        honest,
        bills_policy.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, scored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
    // With the kernel serving the width there is no sheet to attribute, so the
    // two widths agree — at zero, not by accident.
    attn_kernels.shared().fused256_override = true;
    try t.expectEqual(
        blind,
        bills_policy.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
}

test "prefillMemoryNeeded: fused hd-256 kernel drops the score bill, keeps KV + dequant" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    // Default (sushi_attn_p256 active): the composed score scratch never exists,
    // so hd 256 bills exactly the hd-256 KV + mlp — the unfused bill minus the
    // 1.6384 GB x1.25 score term from the test above.
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640 - 2_048_000_000),
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // The quantized-KV dequant transient is a denseView property, NOT a score
    // property — it must survive the fused kernel (fires on every kv-quant
    // request regardless of head_dim).
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640 - 2_048_000_000),
        bills_policy.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
}

test "prefillMemoryNeeded: a GDN trunk's prefill peaks stay covered" {
    const attn_kernels = @import("../attn_kernels.zig");
    // Peak GPU bytes above steady state for ONE request on a clean boot
    // (prefix cache off, `--no-mtp --no-drafter`, /props
    // peak_bytes minus active_bytes, M4 Max) — byte-identical across repeat
    // boots, so these are exact figures, not samples. An estimate BELOW a peak
    // we have actually seen ends in an uncatchable Metal OOM instead of a 400.
    // The rows are the measured peaks minus the exact conv_state pin the
    // compaction removed ((linear_layers - 5) x chunk x qkv x 2).
    const t = std.testing;
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;

    // Hidden 5120, ffn 17408, 64 layers / 16 caching, hd 256,
    // 48 GatedDeltaNet layers x (2x16x128 + 48x128) elems x 2 B of stream.
    const q27_stream: u64 = 5 * (2 * 16 * 128 + 48 * 128) * 2;
    const q27_dq: u64 = 3 * 17408 * 5120 * 2;
    try t.expect(bills_policy.prefillMemoryNeeded(9320, 24, 4, 65536, 256, 256, 5120, 17408, 16, 2048, 9320, q27_stream, q27_dq, .{}) >= 2_174_449_280);
    try t.expect(bills_policy.prefillMemoryNeeded(9270, 24, 4, 65536, 256, 256, 5120, 17408, 16, 8192, 9270, q27_stream, q27_dq, .{}) >= 3_623_797_120);
    // Hidden 2560, ffn 9216, 32 layers / 8 caching, 24 GDN layers.
    const q4_stream: u64 = 5 * (2 * 16 * 128 + 32 * 128) * 2;
    const q4_dq: u64 = 3 * 9216 * 2560 * 2;
    try t.expect(bills_policy.prefillMemoryNeeded(9340, 16, 4, 32768, 256, 256, 2560, 9216, 16, 1024, 9340, q4_stream, q4_dq, .{}) >= 1_329_232_896);
    try t.expect(bills_policy.prefillMemoryNeeded(9270, 16, 4, 32768, 256, 256, 2560, 9216, 16, 8192, 9270, q4_stream, q4_dq, .{}) >= 2_559_863_168);
    // A MoE trunk: hidden 2816, top_k 8 x moe 704.
    const g4_stream: u64 = 4 * 8 * 2 * (2816 + 704) * 2;
    const g4_dq: u64 = 3 * 5632 * 2816 * 2;
    try t.expect(bills_policy.prefillMemoryNeeded(8204, 16, 8, 245760, 256, 256, 2816, 5632, 16, 4096, 8204, g4_stream, g4_dq, .{}) >= 3_960_000_000);
}

test "prefillMemoryNeeded: the new terms fire only where the measurement put them" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    const q27 = .{ .seq = 9320, .h = 24, .kvh = 4, .kvpt = 65536, .hd = 256, .hidden = 5120, .ffn = 17408 };
    const stream: u64 = 48 * (2 * 16 * 128 + 48 * 128) * 2;
    const dq: u64 = 3 * 17408 * 5120 * 2;

    // The stream term is per CHUNK-TOKEN: it scales with the forward width and
    // not with the prompt, which is what the whole chunk-bounded model says.
    const at2k = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, stream, 0, .{});
    const at8k = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 8192, q27.seq, stream, 0, .{});
    const flat2k = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{});
    const mlp2k: u64 = 8 * 2048 * q27.ffn * 2;
    const floor: u64 = 512 * 1024 * 1024;
    // The stream arm wins on this arch — that IS the fix — so the bill is one
    // MLP envelope plus the streams, not the three-envelope floor.
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + mlp2k + 2048 * stream + floor) * 5 / 4), at2k);
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + 3 * mlp2k + floor) * 5 / 4), flat2k);
    try t.expect(at2k > flat2k);
    try t.expect(at8k > at2k);

    // A longer prompt at the same chunk adds KV only — the stream term does
    // not move, or it would be the per-token multiplier this class is about.
    const long = bills_policy.prefillMemoryNeeded(4 * q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, 4 * q27.seq, stream, 0, .{});
    try t.expectEqual(long - at2k, 3 * q27.seq * q27.kvpt * 5 / 4);

    // The dequant-weight term is chunk-INDEPENDENT (it is weights) but only
    // bills where the route can fire: at or above PREFILL_DQ_GEMM_MIN_M.
    const dq_wide = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, dq, .{});
    try t.expectEqual(dq_wide - flat2k, dq * 5 / 4);
    const narrow_with = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, dq, .{});
    const narrow_without = bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, 0, .{});
    try t.expectEqual(narrow_with, narrow_without);
    // A dense checkpoint passes 0 and is billed nothing for it.
    try t.expectEqual(flat2k, bills_policy.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{}));

    // An arch with neither keeps the 3-envelope bill it had, plus the floor —
    // no plain-attention arch's admission tightens by more than the floor.
    const dense_only = bills_policy.prefillMemoryNeeded(9827, 32, 2, 53248, 128, 128, 6656, 19968, 16, 2048, 9827, 0, 0, .{});
    const pre_fix: u64 = (9827 * 53248 + 3 * 8 * 2048 * 19968 * 2) * 5 / 4;
    try t.expectEqual(dense_only - pre_fix, 512 * 1024 * 1024 * 5 / 4);
}

test "prefillDequantWeightBytes: affine-quantized weights only, and it reads the route's kill switch" {
    const verify_moe = @import("../verify_moe.zig");
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.hidden_size = 6656;
    cfg.intermediate_size = 19968;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.quant_mode = .affine;
    try t.expectEqual(@as(u64, 3 * 19968 * 6656 * 2), bills_policy.prefillDequantWeightBytes(&cfg));

    // Dense bf16: the route never runs, and the measurement agrees — a bf16
    // checkpoint's prefill peak sits below the quantized one by this term.
    var dense = cfg;
    dense.quant_bits = 0;
    try t.expectEqual(@as(u64, 0), bills_policy.prefillDequantWeightBytes(&dense));

    // Non-affine (mxfp4/mxfp8) stays in mlx_quantized_matmul — no dequantized
    // copy exists to bill.
    var mxfp8 = cfg;
    mxfp8.quant_mode = .mxfp8;
    try t.expectEqual(@as(u64, 0), bills_policy.prefillDequantWeightBytes(&mxfp8));

    // The estimator must not bill an allocation the kill switch removed.
    verify_moe.shared().prefill_dq_gemm_override = false;
    defer verify_moe.shared().prefill_dq_gemm_override = null;
    try t.expectEqual(@as(u64, 0), bills_policy.prefillDequantWeightBytes(&cfg));
}

test "prefillMemoryNeeded: a sparse-attention arch bills its KEY BOUND, not the whole prompt" {
    const attn_kernels = @import("../attn_kernels.zig");
    const t = std.testing;
    // DeepSeek-V4-Flash shape (live 2026-07-31): 64 heads, ONE latent kv head,
    // 43 layers, head_dim 512 — outside every fused kernel, so the score term
    // fires. But DSV4 attends to sliding_window(128) + index_topk(512) + sink
    // keys per query, NEVER the whole prompt (`tk = wk + n_sel`). Billing a dense 5806-wide key axis put a 5806-token prompt at
    // ~10.3 GB and 400-rejected it on a 1M-context model with 8.6 GB free.
    // The live request verbatim: 5806 tokens at kv-quant 8, chunk 5632, with
    // 8629 MB free. Pre-fix it billed 10277 MB — a dense 5806-wide key axis
    // PLUS the 15360 intermediate_size struct default — and 400'd.
    const available: u64 = 8629 * 1024 * 1024;
    const before = bills_policy.prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 15360, 8, 5632, 5806, 0, 0, .{});
    try t.expectEqual(@as(u64, 10296 + 640), before / (1024 * 1024));
    try t.expect(before > available);
    // Fixed: 641 keys (window 128 + top-512 + sink) and the width the config
    // actually states (top_k 6 x moe_intermediate 2048 = 12288, what
    // prefillFfnWidth resolves for this checkpoint) — 4848 MB, admitted.
    const after = bills_policy.prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 12288, 8, 5632, 641, 0, 0, .{});
    try t.expectEqual(@as(u64, 4867 + 640), after / (1024 * 1024));
    try t.expect(after < available);
    // The score term is the ONLY one the key bound may touch: same call with a
    // fused head_dim has no score scratch, so the bound changes nothing.
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    try t.expectEqual(
        bills_policy.prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 5806, 0, 0, .{}),
        bills_policy.prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 641, 0, 0, .{}),
    );
}

test "the load-time bill prices the MTP head a served pack runs by default" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_force = launch_state.shared().server_config.default_force_mtp;
    defer launch_state.shared().server_config.default_force_mtp = saved_force;
    launch_state.shared().server_config.default_force_mtp = false;
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const head = bills_policy.mtpHeadKvBytesPerToken(&cfg) + bills_policy.mtpHeadStateBytesPerToken(&cfg);
    try t.expect(head > 0);
    try t.expect(bills_policy.mtpHeadDefaultOn(&cfg));
    var off = cfg;
    off.overrides.mtp = false;
    try t.expect(!bills_policy.mtpHeadDefaultOn(&off));
    try t.expectEqual(bills_policy.sessionBytesPerToken(&off, 8) + head, bills_policy.sessionBytesPerToken(&cfg, 8));
    var streamed = cfg;
    streamed.expert_streaming = true;
    try t.expect(!bills_policy.mtpHeadDefaultOn(&streamed));
    // A streamed load that kept its head bills it like a resident one.
    streamed.stream_mtp_head = true;
    try t.expect(bills_policy.mtpHeadDefaultOn(&streamed));
    try t.expectEqual(bills_policy.sessionBytesPerToken(&off, 8) + head, bills_policy.sessionBytesPerToken(&streamed, 8));
}

test "the guard credits only PROVABLY reclaimable cache bytes, never the entry a restore will pin" {
    const t = std.testing;
    // The guard admitted on `available + evictable >= needed`, but the evictable 1,564 MB was
    // the one entry this prompt then restored from; the provable credit is residency minus the largest entry.
    const MB: u64 = 1024 * 1024;
    var bill = bills.AdmissionBill{ .needed = 37_394 * MB, .available = 37_130 * MB, .evictable = 1_564 * MB, .reclaimable = 0 };
    try t.expect(!bill.fits());
    try t.expect(!bill.fitsAfterEviction()); // it DID, before this fix
    bill.reclaimable = 1_564 * MB;
    try t.expect(bill.fitsAfterEviction());
}

test "prefillHeadroomNow subtracts the SSD writer's staged HOST bytes" {
    // Staged host bytes come out of the same unified pool the widen bar reads.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(90 * GiB, bills_policy.prefillHeadroomFrom(120 * GiB, 30 * GiB, 0));
    try t.expectEqual(89 * GiB, bills_policy.prefillHeadroomFrom(120 * GiB, 30 * GiB, GiB));
    // Saturating: a permit larger than the headroom refuses every widen.
    try t.expectEqual(@as(u64, 0), bills_policy.prefillHeadroomFrom(120 * GiB, 119 * GiB, 8 * GiB));
}

test "the published hot-cache budget is retired when the cache is dropped" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{};
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    cfg.prefix_cache.setResolvedRamBytes(4096);
    try t.expectEqual(@as(u64, 4096), bills_policy.resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.clearResolvedRamBytes();
    // Back to the ask, the honest pre-load answer.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, bills_policy.resolvedPrefixCacheMemFor(&cfg));

    // A resolved zero is a real budget (`--prefix-cache-mem 0` under SSD-first); the sentinel is maxInt.
    cfg.prefix_cache.setResolvedRamBytes(0);
    try t.expectEqual(@as(u64, 0), bills_policy.resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.clearResolvedRamBytes();
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, bills_policy.resolvedPrefixCacheMemFor(&cfg));
}

test "pinnedResidentBytes names the entry a restore would share, and only that" {
    const t = std.testing;
    // Residency the eviction pass cannot return: the connection thread's one signal that this prompt is warm.
    try t.expectEqual(@as(u64, 0), bills.pinnedResidentBytes(.{ .evictable = 0, .reclaimable = 0 }));
    try t.expectEqual(@as(u64, 0), bills.pinnedResidentBytes(.{ .evictable = 4096, .reclaimable = 4096 }));
    // The live 768k reading: 24,826 MB resident, 10,294 MB reclaimable.
    const mb: u64 = 1024 * 1024;
    try t.expectEqual(@as(u64, 14_532 * mb), bills.pinnedResidentBytes(.{ .evictable = 24_826 * mb, .reclaimable = 10_294 * mb }));
    // Saturating: the two numbers are published from different sites.
    try t.expectEqual(@as(u64, 0), bills.pinnedResidentBytes(.{ .evictable = 1, .reclaimable = 2 }));
}

test "prefillChunkCap: the chunk sizer's two long-context changes are qwen4_exp-only" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // Both sizer changes (dropping the ask, the ctx bar) moved the prefill width on every arch;
    // the ungated arithmetic is the previous `resolvePrefillChunk`.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const ceiling: u64 = 120 * GiB;
    const weights: u64 = 69 * GiB;
    const ask: u64 = 10 * GiB;
    const ctx_kv: u64 = 20 * GiB;

    // Every other arch: the ask is spoken for, the context is not, no HOT_CACHE_FLOOR.
    for ([_][]const u8{"not_a_served_arch"}) |mt| {
        var cfg = fixtures.longCtxTestConfig();
        cfg.model_type = mt;
        const baseline: u64 = (ceiling - (weights + ask)) / bills_policy.PREFILL_RESERVE_BUDGET_SHARE;
        try t.expectEqual(baseline, bills_policy.prefillChunkCap(&cfg, ceiling, weights, ctx_kv, ask));
        try t.expectEqual(baseline, bills_policy.prefillChunkCap(&cfg, ceiling, weights, 48 * GiB, ask));
        try t.expect(bills_policy.prefillChunkCap(&cfg, ceiling, weights, ctx_kv, 0) > baseline);
    }

    // qwen4_exp: the ask is ignored, and the ctx bar binds.
    var q4 = fixtures.longCtxTestConfig();
    q4.model_type = "qwen4_exp";
    const serving: u64 = ceiling - weights;
    const share_bar: u64 = serving / bills_policy.PREFILL_RESERVE_BUDGET_SHARE;
    const want: u64 = @min(share_bar, (serving - ctx_kv) -| bills_policy.HOT_CACHE_FLOOR_BYTES);
    try t.expectEqual(want, bills_policy.prefillChunkCap(&q4, ceiling, weights, ctx_kv, ask));
    try t.expectEqual(
        bills_policy.prefillChunkCap(&q4, ceiling, weights, ctx_kv, 0),
        bills_policy.prefillChunkCap(&q4, ceiling, weights, ctx_kv, 24 * GiB),
    );
    try t.expect(bills_policy.prefillChunkCap(&q4, ceiling, weights, 48 * GiB, ask) < share_bar);
}

test "the 64 GB Sushi-STQ-2.75bpw recipe's bills at both GDN widths: 250000 context, kv8, MTP, 32000 new tokens" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const mb: u64 = 1024 * 1024;
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    cfg.expert_layout = .trellis_k4;
    const saved_head = trunk.Trunk.mtpHeadKvQuantFlag().*;
    defer trunk.Trunk.mtpHeadKvQuantFlag().* = saved_head;
    trunk.Trunk.mtpHeadKvQuantFlag().* = true;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 250_000;
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    launch_state.shared().configured_mtp = true;
    const warm = bills_policy.WarmPrefix{ .mtp_on = true };
    // Cooler's exact bills (no 5/4 MLX net): f32 GDN state is strictly larger than bf16 GDN state across all rungs.
    const f32_512 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb;
    const f32_2048 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb;
    const f32_4096 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb;
    try t.expectEqual(@as(u64, 6_632), f32_512);
    try t.expect(f32_2048 > f32_512 and f32_4096 > f32_2048);
    cfg.gdn_state_f32 = false;
    const bf16_512 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb;
    const bf16_2048 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb;
    const bf16_4096 = bills_ledger.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb;
    try t.expect(bf16_512 < f32_512 and bf16_2048 < f32_2048 and bf16_4096 < f32_4096);
    try t.expect(bf16_2048 > bf16_512 and bf16_4096 > bf16_2048);
}

test "an SSD tier bounds the checkpoints a Qwen prefill holds, at both GDN widths" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    const saved = .{ launch_state.shared().ssm_checkpoint_stride, launch_state.shared().ssm_checkpoint_max };
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved[0];
        launch_state.shared().ssm_checkpoint_max = saved[1];
    }
    launch_state.shared().ssm_checkpoint_stride = 256;
    launch_state.shared().ssm_checkpoint_max = 16;
    const seq: u64 = 250_000;
    for ([_]bool{ true, false }) |f32_state| {
        cfg.gdn_state_f32 = f32_state;
        const per_cp = cfg.ssmCheckpointBytes() + cfg.pleCheckpointBytes();
        try t.expectEqual(if (f32_state) @as(u64, 115_458_048 + 184_320) else 58_834_944 + 184_320, per_cp);

        const no_tier = fixtures.TierGuard.pin(true, 0);
        defer no_tier.restore();
        try t.expectEqual(@as(u64, 16) * per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        no_tier.restore();

        // A write-through prefill holds two states; one it cannot serve is thinned to two and holds a third
        // while one is captured: the bill covers the larger.
        const ssd_only = fixtures.TierGuard.pin(false, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        // A prompt under one stride captures its prompt-end snapshot alone and bills just that.
        try t.expectEqual(per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, 300, 0, 512));
        // A tier that did not come up bills as without one: with RAM retention off no cache attaches, so no checkpoint
        // is taken, and with it on every one stays in RAM.
        cfg.prefix_cache.setDiskDeclined(true);
        try t.expectEqual(@as(u64, 0), bills_ledger.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        const declined_with_ram = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 16) * per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        declined_with_ram.restore();
        cfg.prefix_cache.setDiskDeclined(false);
        ssd_only.restore();

        // A RAM tier beside the SSD one keeps its entry's newest two out of the same states.
        const both = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        both.restore();
    }
}

test "ctxSizingCacheReserve: the advertised context is unchanged on every other arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The constant changes the advertised `context_length` at every ask except the 2 GiB default,
    // and an agent CLI budgets against that number for a whole session.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();

    var q4 = fixtures.longCtxTestConfig(); // declares qwen4_exp
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";

    for ([_]u64{ 0, 2 * GiB, 10 * GiB, 60 * GiB }) |ask| {
        launch_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = ask, .source = .flag };
        try t.expectEqual(bills_policy.CTX_SIZING_CACHE_RESERVE, bills_policy.ctxSizingCacheReserve(&q4));
        try t.expectEqual(ask, bills_policy.ctxSizingCacheReserve(&other));
    }

    // At the default ask the two agree: a default boot is unchanged on every arch.
    launch_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = bills_policy.CTX_SIZING_CACHE_RESERVE, .source = .flag };
    try t.expectEqual(bills_policy.ctxSizingCacheReserve(&q4), bills_policy.ctxSizingCacheReserve(&other));

    // The reserve really moves the advertised context on the ungated arch.
    const kv_bits: u64 = 8;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(other.kvBytesPerToken(), kv_bits) +| bills_policy.statePerTokenBilled(&other);
    const ceiling: u64 = 120 * GiB;
    const active: u64 = 69 * GiB;
    const transient = bills_policy.prefillTransientReserve(&other, kv_bits, 4096);
    const small = bills_policy.safeContextForBudget(ceiling, active, 2 * GiB +| transient, per_tok, 0);
    const big = bills_policy.safeContextForBudget(ceiling, active, 40 * GiB +| transient, per_tok, 0);
    try t.expect(big < small);
}

test "prefillAdmissionBill: the evict-to-admit arms are driven by the two credits alone" {
    // Both admit arms are driven entirely by the two credits, so zeroing them restores the
    // previous single `needed > available` refusal.
    const t = std.testing;
    const MB: u64 = 1024 * 1024;

    const gated = bills.AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 15 * MB };
    try t.expect(!gated.fits());
    try t.expect(gated.fitsAfterEviction()); // evict-and-admit
    try t.expectEqual(bills.AdmissionVerdict.evict, bills.admissionVerdict(gated));

    const deferral = bills.AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 0 };
    try t.expect(!deferral.fitsAfterEviction());
    try t.expect(bills.pinnedResidentBytes(deferral) > 0); // warm deferral

    // Where the arch does not evict, the bill carries neither credit, and both arms go dead.
    const ungated = bills.AdmissionBill{ .needed = 30 * MB, .available = 20 * MB };
    try t.expectEqual(ungated.fits(), ungated.fitsAfterEviction());
    try t.expectEqual(@as(u64, 0), bills.pinnedResidentBytes(ungated));
    try t.expectEqual(bills.AdmissionVerdict.refuse, bills.admissionVerdict(ungated));
    // A bill that fits still admits on both arms.
    const roomy = bills.AdmissionBill{ .needed = 10 * MB, .available = 20 * MB };
    try t.expectEqual(bills.AdmissionVerdict.admit, bills.admissionVerdict(roomy));
}

test "a prompt of several chunks reserves its prompt plus reply on Cooler, and is billed the cache its reply grows it to" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpOomConfig();
    try t.expect(cfg.reservesKvCapacity());
    const chunk: u64 = 1024;
    for ([_]u64{ 1025, 5000, 32767 }) |seq| {
        try t.expectEqual(seq + 2048, prefill_plan.reservedPrefillTokens(&cfg, seq, 2048, chunk, 0));
        // The reply grows the cache past the prompt by the Cooler request-end policy.
        const cap = bills_policy.cacheCapacityTokens(&cfg, seq, 2048, chunk, bills_ledger.getEffectiveContextLength(&cfg), 0, 8);
        try t.expect(cap >= seq + 2048);
        try t.expect(bills.prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{}).reserved_kv_bytes >= (cap - seq) * bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8));
    }
    try t.expectEqual(chunk + 2048, prefill_plan.reservedPrefillTokens(&cfg, chunk, 2048, chunk, 0));
}

test "disabled prefix cache: sizing releases the cache reserve on every arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_disk = launch_state.shared().prefix_cache_disk_flag;
    const saved_mem = launch_state.shared().prefix_cache_mem_flag;
    defer {
        launch_state.shared().prefix_cache_disk_flag = saved_disk;
        launch_state.shared().prefix_cache_mem_flag = saved_mem;
    }
    var gated = fixtures.longCtxTestConfig();
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";
    const configs = [_]*model_mod.ModelConfig{ &gated, &other };
    for ([_]u64{ 0, 2 << 30, 60 << 30 }) |ask| {
        launch_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = ask, .source = .flag };
        launch_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
        launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
    }
    launch_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = 10 << 30, .source = .flag };
    try testing.expectEqual(bills_policy.CTX_SIZING_CACHE_RESERVE, bills_policy.ctxSizingCacheReserve(&gated));
    try testing.expectEqual(@as(u64, 10 << 30), bills_policy.ctxSizingCacheReserve(&other));
    try testing.expectEqual(@as(u64, 10 << 30), bills_policy.legacyPrefixCacheAsk(&other));
    try testing.expectEqual(@as(u64, 8 << 30), bills_policy.defaultPrefixCacheAskFor(&other, launch_state.PREFIX_CACHE_MEM_DEFAULT, false, 8 << 30));
    // `--prefix-cache-mem off --prefix-cache-disk 12GB` keeps no idle RAM.
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 12 << 30, .source = .flag };
    launch_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
}

test "a Qwen request commits its whole cache at admission, as admission counts what it is still to grow" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const cfg = fixtures.qwen4ExpOomConfig();
    const ctx = bills_ledger.getEffectiveContextLength(&cfg);
    const chunk = bills_ledger.chunkBoundsOf(&cfg).max;
    // A long prompt reserves the prompt, the reply and a chunk; a short one grows to its reply by the cache's steps.
    for ([_]u64{ 40_000, 1_000 }) |seq| {
        const cap = bills_policy.cacheCapacityTokens(&cfg, seq, 4096, chunk, ctx, 0, 8);
        try std.testing.expect(cap >= seq + 4096);
        const stored = bills_ledger.cacheCommitBytes(&cfg, seq, 4096, 8, chunk, false);
        const tail = @max(bills_ledger.decodeRegrowBytes(&cfg, seq, 4096, 8, chunk, .{}), bills_ledger.commitTrimBytes(&cfg, seq, 4096, 8, chunk, .{}));
        try std.testing.expect(stored > 0);
        try std.testing.expectEqual(stored + tail, bills_ledger.admissionCommitBytes(&cfg, seq, 4096, 8, chunk, .{}));
    }
}

test "bill pin: kvBytesPerTokenAtBits" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 1, 98_304, 12_345_678 }) |dense| for ([_]u64{ 4, 6, 8, 16 }) |bits| got.add(bills_policy.kvBytesPerTokenAtBits(dense, bits));
    try fixtures.pinEq("kvBytesPerTokenAtBits", &.{
        0,       0,       0,       1,        27648, 39936, 55296, 98304,
        3472221, 5015431, 6944443, 12345678,
    }, got.slice());
}

test "bill pin: slotRingBytes" {
    try fixtures.pinConfigs("slotRingBytes", &.{ 98304, 98304, 6303744, 6303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.slotRingBytes(c, b));
        }
    }.run);
}

test "bill pin: batchedDecodeRowsBytes" {
    try fixtures.pinConfigs("batchedDecodeRowsBytes", &.{ 0, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.batchedDecodeRowsBytes(c));
        }
    }.run);
}

test "bill pin: statePerTokenBilled" {
    try fixtures.pinConfigs("statePerTokenBilled", &.{ 2304, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.statePerTokenBilled(c));
        }
    }.run);
}

test "bill pin: sessionBytesPerToken" {
    try fixtures.pinConfigs("sessionBytesPerToken", &.{ 18368, 29120, 890, 890 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.sessionBytesPerToken(c, b));
        }
    }.run);
}

test "bill pin: the MTP head terms" {
    try fixtures.pinConfigs("mtpHead", &.{ 2048, 8192, 192, 1, 0, 0, 0, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.mtpHeadKvBytesPerToken(c));
            g.add(bills_policy.mtpHeadQsaRingBytes(c));
            g.add(bills_policy.mtpHeadStateBytesPerToken(c));
            g.add(bills_policy.mtpHeadDefaultOn(c));
        }
    }.run);
}

test "bill pin: prefillFfnWidth prefillStreamBytesPerToken prefillDequantWeightBytes" {
    try fixtures.pinConfigs("prefillWidths", &.{ 7040, 614400, 108134400, 15360, 0, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.prefillFfnWidth(c));
            g.add(bills_policy.prefillStreamBytesPerToken(c, @max(c.pinned_prefill_chunk, 1)));
            g.add(bills_policy.prefillDequantWeightBytes(c));
        }
    }.run);
}

test "bill pin: prefillMemoryNeeded" {
    try fixtures.pinConfigs("prefillMemoryNeeded", &.{
        1156234240, 946532375,  1167114240, 939458583,  1599728640, 1301327895, 1610608640, 1294254103,
        2525194240, 1900388375, 3286794240, 2635202583, 4056279040, 3125256215, 4817879040, 3860070423,
        1153812840, 938451255,  1144060340, 921015463,  1603553640, 1298243895, 1593801140, 1280808103,
        1903497840, 972951255,  1220822840, 982425463,  3319075440, 2105413335, 2636400440, 2114887543,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const terms = bills_policy.PrefillRequestTerms{ .reserved_kv_bytes = 1 << 20, .state_bytes = 2 << 20, .checkpoint_bytes = 3 << 20, .shared_resident_bytes = 1 << 19, .grow_coexist_bytes = 5, .qsa_ring_bytes = 7, .mtp_head_kv_bytes = 11, .uplift_16ths = 16, .dequant_scratch_bytes = 17 << 20 };
            for ([_]u64{ 1000, 70_000 }) |seq| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pin_bits) |b| {
                for ([_]bills_policy.PrefillRequestTerms{ .{}, terms }) |t|
                    g.add(bills_policy.prefillMemoryNeeded(seq, c.num_attention_heads, c.num_key_value_heads, c.kvBytesPerToken(), c.head_dim, c.prefillScoreHeadDim(), c.hidden_size, bills_policy.prefillFfnWidth(c), b, chunk, c.prefillAttnKeys(seq), bills_policy.prefillStreamBytesPerToken(c, @min(chunk, @max(seq, 1))), bills_policy.prefillDequantWeightBytes(c), t));
            };
        }
    }.run);
}

test "bill pin: prefillTransientReserve and prefillTransientReserveAtKv" {
    try fixtures.pinConfigs("prefillTransientReserve", &.{
        912883712, 1505280000, 3790831616, 4369645568, 911835136, 1371062272, 3782443008, 4235427840,
        588627968, 593936384,  2782396416, 2783182848, 588627968, 593936384,  2782396416, 2783182848,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| for ([_]u64{ 512, 4096 }) |chunk| {
                g.add(bills_policy.prefillTransientReserve(c, b, chunk));
                g.add(bills_policy.prefillTransientReserveAtKv(c, b, chunk, 100_000));
            };
        }
    }.run);
}

test "bill pin: the per-forward scratch terms" {
    try fixtures.pinConfigs("scratchTerms", &.{
        0,         0,         0, 4231168, 280000,    0, 0, 0,
        134217728, 323608576, 0, 0,       0,         134217728, 612368384, 0,
        0,         0,         0, 0,       0,         0, 0, 0,
        0,         0,         0, 0,       0,         0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1, 512, 4096 }) |fwd| {
                g.add(bills_policy.slidingBandScoreBytes(c, fwd));
                g.add(bills_policy.fp8DequantScratchBytes(c, fwd));
                g.add(bills_policy.trunkDecodeScratchBytes(c, fwd));
                g.add(bills_policy.kvDequantScratchBytes(c, 70_000, fwd));
                g.add(bills_policy.qsaMaskBytes(c, fwd, 70_000));
            }
        }
    }.run);
}

test "bill pin: prefillChunkCap" {
    try fixtures.pinConfigs("prefillChunkCap", &.{ 10737418240, 10737418240, 3221225472, 3221225472, 10737418240, 9663676416, 3221225472, 2147483648 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for ([_]u64{ 0, 4 * fixtures.pin_gib }) |ask|
                g.add(bills_policy.prefillChunkCap(c, m[0], m[1], 2 * fixtures.pin_gib, ask));
        }
    }.run);
}

test "bill pin: resolvePrefillChunk and billedPrefillChunk" {
    try fixtures.pinConfigs("resolvePrefillChunk", &.{
        8192, 8192, 1024, 8192, 8192, 1024, 2048, 2048,
        1024, 2048, 2048, 1024, 8192, 8192, 1024, 8192,
        8192, 1024, 8192, 8192, 1024, 8192, 8192, 1024,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for (fixtures.pin_bits) |b| {
                g.add(bills_ledger.resolvePrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib));
                g.add(bills_ledger.billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 0));
                g.add(bills_ledger.billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 1024));
            };
        }
    }.run);
}

test "bill pin: contextNeutralChunk and advertisedContextAt" {
    try fixtures.pinConfigs("advertisedContextAt", &.{ 974848, 2048, 974848, 2048, 1000000, 2048, 1000000, 2048 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 2048 }) |chunk| {
                g.add(bills_ledger.advertisedContextAt(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, chunk));
                g.add(bills_ledger.contextNeutralChunk(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2048));
            }
        }
    }.run);
}

test "bill pin: sizerCtxKvBytes" {
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    launch_state.shared().server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("sizerCtxKvBytes", &.{ 1836898304, 2912098304, 95303744, 95303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_ledger.sizerCtxKvBytes(c, b));
        }
    }.run);
}

test "bill pin: sushiContextBytesAt and the max-context search" {
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    launch_state.shared().server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("maxSushiContext", &.{
        4177435744, 512, 1048576, 1048576, 200000, 885282880, 512, 1048576,
        1048576,    200000,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const at = bills_ledger.sushiContextBytesAt(c, 100_000, 8);
            g.add(at.bytes);
            g.add(at.chunk);
            g.add(bills_ledger.maxSushiContextForBudget(c, 8, 40 * fixtures.pin_gib));
            g.add(bills_ledger.maxSushiContextAtWidth(c, 8, 40 * fixtures.pin_gib, 1024, .{}));
            g.add(bills_ledger.maxSushiContextUpTo(c, 200_000, 16, 40 * fixtures.pin_gib, null, .{ .mtp_on = true }));
        }
    }.run);
}

test "bill pin: loadServingBill" {
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    launch_state.shared().server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("loadServingBill", &.{
        0, 1, 100000, 4177435744, 1048576, 8, 512, 0,
        0,
    }, .{ 7, 2 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .trellis_k4;
            for ([_]*const fixtures.PinCfg{ c, &exl3 }) |cfg| {
                const bill = bills.loadServingBill(cfg, 40 * fixtures.pin_gib);
                g.add(bill != null);
                if (bill) |b| {
                    g.add(b.requested_context);
                    g.add(b.needed);
                    g.add(b.max_context);
                    g.add(b.kv_bits);
                    g.add(b.chunk);
                }
            }
        }
    }.run);
}

test "bill pin: memoryContextAt and memoryContextAtChunk" {
    try fixtures.pinConfigs("memoryContextAt", &.{ 1048576, 1048576, 541688, 541688, 1075751, 1075751, 1075751, 1075751 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| {
                g.add(bills_ledger.memoryContextAt(c, m[0], m[1]));
                g.add(bills_ledger.memoryContextAtChunk(c, 8, m[0], m[1], 512));
            }
        }
    }.run);
}

test "bill pin: the cache reserve and the context margins" {
    try fixtures.pinConfigs("ctxReserve", &.{
        0, 2147483648, 536870912, 0, 930, 930, 930, 185344,
        185344, 185344, 1048576, 2789376, 1048576, 0, 0, 2147483648,
        536870912, 0, 930, 930, 930, 185344, 185344, 185344,
        1048576, 2789376, 1000000, 1075751,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.ctxSizingCacheReserve(c));
            g.add(bills_policy.ctxCacheShare(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(bills_policy.ctxCacheShare(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(bills_policy.billedAutoContext(c));
            for ([_]u32{ 1000, 200_000, 3_000_000 }) |m| {
                g.add(bills_policy.billedAdvertisedContext(c, m));
                g.add(bills_policy.safeAutoContext(m));
                g.add(bills_policy.autoContextFrom(m, c.contextCap(), c.defaultContext()));
            }
            g.add(bills_policy.memoryContextForMargined(c.defaultContext()));
        }
    }.run);
}

test "bill pin: contextForBudget and safeContextForBudget" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 1 << 20 }) |per_tok| for ([_]u64{ 0, 2 * fixtures.pin_gib }) |reserve| {
        got.add(bills_policy.contextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok));
        got.add(bills_policy.safeContextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok, 131_072));
        got.add(bills_policy.safeContextForBudget(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, reserve, per_tok, 0));
    };
    try fixtures.pinEq("safeContextForBudget", &.{
        0,    1024,  1024,  0,    1024, 1024, 26214, 26214,
        1024, 24903, 24903, 1024,
    }, got.slice());
}

test "bill pin: clampedPrefixCacheMem and ssdFirstPrefixCacheMem" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 2 * fixtures.pin_gib, 80 * fixtures.pin_gib }) |req| {
        got.add(bills_policy.clampedPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.clampedPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.ssdFirstPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.ssdFirstPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
    }
    try fixtures.pinEq("clampedPrefixCacheMem", &.{
        37580963840, 1, 4294967296,  4294967296, 2147483648, 1, 6442450944, 4294967296,
        37580963840, 1, 41875931136, 4294967296,
    }, got.slice());
}

test "bill pin: planHotCache" {
    try fixtures.pinConfigs("planHotCache", &.{
        8192,        512,        912883712,  1836898304, 40199890944, 1024,      512,        912883712,
        1836898304,  40199890944, 8192,      512,        912883712,   1836898304, 2147483648, 1024,
        512,         912883712,  1836898304, 2147483648, 8192,        512,       588627968,  95303744,
        42265741248, 1024,       512,        588627968,  95303744,    42265741248, 8192,     512,
        588627968,   95303744,   2147483648, 1024,       512,         588627968, 95303744,   2147483648,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, 2 * fixtures.pin_gib }) |req| for ([_]u32{ 0, 1024 }) |over| {
                const p = bills_ledger.planHotCache(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 100_000, 0, req, over);
                g.add(p.chunk);
                g.add(p.reserve_chunk);
                g.add(p.reserve);
                g.add(p.ctx_kv);
                g.add(p.budget);
            };
        }
    }.run);
}

test "bill pin: resolvedContextForLoad" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.resolvedContextForLoad(50_000, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 40_000, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 16_000, 20_000));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 0, 262_144, 0));
    try fixtures.pinEq("resolvedContextForLoad", &.{ 50000, 40000, 22528, 20000, 952 }, got.slice());
}

test "bill pin: clampReserveWidth and perRequestFloorWidth" {
    try fixtures.pinConfigs("clampReserveWidth", &.{ 512, 512, 4096, 512, 512, 512, 2048, 512 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_ledger.clampReserveWidth(c, 2048));
            g.add(bills_ledger.perRequestFloorWidth(c));
            g.add(bills_ledger.ladderTop(c));
            g.add(bills_ledger.chunkBoundsOf(c).min);
        }
    }.run);
}

test "bill pin: the unnamed hot-cache ask" {
    try fixtures.pinConfigs("defaultPrefixCacheAsk", &.{
        0, 0, 0, 0, 3221225472, 3221225472, 2147483648, 2147483648,
        5368709120, 5368709120, 5368709120, 5368709120, 0, 0, 0, 0,
        3221225472, 3221225472, 2147483648, 2147483648, 5368709120, 5368709120, 5368709120, 5368709120,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, launch_state.PREFIX_CACHE_MEM_DEFAULT, 5 * fixtures.pin_gib }) |req| for ([_]bool{ false, true }) |explicit| {
                g.add(bills_policy.defaultPrefixCacheAsk(req, explicit, 3 * fixtures.pin_gib));
                g.add(bills_policy.defaultPrefixCacheAskFor(c, req, explicit, 3 * fixtures.pin_gib));
            };
        }
    }.run);
}

test "bill pin: oneSessionEntryBytes and oneSessionFor" {
    try fixtures.pinConfigs("oneSession", &.{
        2334296064,  2334296064, 37192060928, 4683870208, 1073741824, 2334296064, 96290880, 96290880,
        40631723968, 1244207168, 1073741824,  96290880,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_ledger.oneSessionEntryBytes(c, 8, 100_000, 1024));
            const one = bills_ledger.oneSessionFor(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, 100_000, 1024);
            g.add(one.session);
            g.add(one.room);
            g.add(one.bill);
            g.add(one.claim);
            g.add(one.ask());
        }
    }.run);
}

test "bill pin: diskBytesPerToken" {
    try fixtures.pinConfigs("diskBytesPerToken", &.{ 30798, 41550, 1660, 1660 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.diskBytesPerToken(c, b));
        }
    }.run);
}

test "bill pin: reservedCacheTokens" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 100, 5000, 200_000 }) |seq| for ([_]u64{ 0, 4096 }) |max| got.add(bills_policy.reservedCacheTokens(seq, max, 2048, 262_144));
    try fixtures.pinEq("reservedCacheTokens", &.{ 0, 0, 0, 0, 202048, 206144 }, got.slice());
}

test "bill pin: prefillRequestTerms" {
    try fixtures.pinConfigs("prefillRequestTerms", &.{
        61378560,  12533760,  115642368, 0,          0,        98304,     0,         16,
        2048000,   61378560,  13578240,  115642368,  0,        0,         106496,    11141120,
        16,        2048000,   61378560,  12533760,   0,        70778880,  0,         98304,
        0,         16,        2048000,   61378560,   13578240, 231284736, 0,         0,
        106496,    11141120,  16,        2048000,    109117440, 12533760, 115642368, 0,
        0,         98304,     0,         16,         2048000,  109117440, 13578240,  115642368,
        0,         0,         106496,    11141120,   16,       2048000,   109117440, 12533760,
        0,         125829120, 0,         98304,      0,        16,        2048000,   109117440,
        13578240,  231284736, 0,         0,          106496,   11141120,  16,        2048000,
        147972096, 255688704, 346927104, 0,          0,        98304,     0,         16,
        134217728, 147972096, 276996096, 346927104,  0,        0,         106496,    226721792,
        16,        134217728, 147972096, 255688704,  346927104, 829440000, 69120000, 98304,
        0,         16,        134217728, 147972096,  276996096, 462569472, 0,        0,
        106496,    226721792, 16,        134217728,  263061504, 255688704, 346927104, 0,
        0,         98304,     0,         16,         134217728, 263061504, 276996096, 346927104,
        0,         0,         106496,    226721792,  16,       134217728, 263061504, 255688704,
        346927104, 1474560000, 122880000, 98304,     0,        16,        134217728, 263061504,
        276996096, 462569472, 0,         0,          106496,   226721792, 16,        134217728,
        0, 0, 0, 0, 0, 0, 0, 20,
        0, 0, 0, 0, 0, 0, 0, 0,
        20, 0, 0, 0, 0, 0, 0, 0,
        0, 20, 0, 0, 0, 0, 0, 0,
        0, 0, 20, 0, 0, 0, 0, 0,
        0, 0, 0, 20, 0, 0, 0, 0,
        0, 0, 0, 0, 20, 0, 0, 0,
        0, 0, 0, 0, 0, 20, 0, 0,
        0, 0, 0, 0, 0, 0, 20, 0,
        0, 0, 0, 0, 0, 0, 0, 20,
        0, 0, 0, 0, 0, 0, 0, 0,
        20, 0, 0, 0, 0, 0, 0, 0,
        0, 20, 0, 0, 0, 0, 0, 0,
        0, 0, 20, 0, 0, 0, 0, 0,
        0, 0, 0, 20, 0, 0, 0, 0,
        0, 0, 0, 0, 20, 0, 0, 0,
        0, 0, 0, 0, 0, 20, 0, 0,
        0, 0, 0, 0, 0, 0, 20, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for (fixtures.pinWarms()) |w| {
                const t = bills.prefillRequestTerms(c, seq, 4096, b, 2048, w);
                g.add(t.reserved_kv_bytes);
                g.add(t.state_bytes);
                g.add(t.checkpoint_bytes);
                g.add(t.shared_resident_bytes);
                g.add(t.grow_coexist_bytes);
                g.add(t.qsa_ring_bytes);
                g.add(t.mtp_head_kv_bytes);
                g.add(t.uplift_16ths);
                g.add(t.dequant_scratch_bytes);
            };
        }
    }.run);
}

test "bill pin: growCoexistBytes and the eval-window terms" {
    try fixtures.pinConfigs("growCoexist", &.{
        0,  0, 491520000, 0, 409600000, 4915200000, 1, 16,
        16, 0, 0,         491520000, 0, 409600000, 4915200000, 4,
        16, 16,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pinWarms()) |w| g.add(bills_policy.growCoexistBytes(c, w, 100_000, 120_000, 98_304));
            g.add(bills_policy.oldBuffersInEvalWindow(c, 50_000, 2048, 98_304));
            g.add(bills_policy.oldBuffersInEvalWindow(c, 50_000, 1, 98_304));
            g.add(bills_policy.attnLayersPerEvalWindow(c, 4));
            g.add(bills_policy.billUplift16ths(c, 1000));
            g.add(bills_policy.billUplift16ths(c, 200_000));
        }
    }.run);
}

test "bill pin: prefillNeededAtChunk" {
    try fixtures.pinConfigs("prefillNeededAtChunk", &.{
        1434629360, 1446823152, 1201774592, 1562465520, 1747871360, 1760065152, 1561450112, 1875707520,
        1491072240, 1503266032, 1203167232, 1618908400, 1804314240, 1816508032, 1562842752, 1932150400,
        4009335904, 4257373280, 3249015904, 4373015648, 5463814144, 5711851520, 4703494144, 5827493888,
        5065407584, 5313444960, 3713727584, 5429087328, 6519885824, 6767923200, 5168205824, 6883565568,
        710403216,  710403216,  663970960,  710403216,  975791248,  975791248,  975791248,  975791248,
        710403216,  710403216,  663970960,  710403216,  975791248,  975791248,  975791248,  975791248,
        888903744,  888903744,  888903744,  888903744,  1969166400, 1969166400, 1969166400, 1969166400,
        888903744,  888903744,  888903744,  888903744,  1969166400, 1969166400, 1969166400, 1969166400,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pinWarms()) |w|
                g.add(bills_ledger.prefillNeededAtChunk(c, seq, 4096, b, chunk, w));
        }
    }.run);
}

test "bill pin: defaultRequestBill" {
    try fixtures.pinConfigs("defaultRequestBill", &.{ 815323140, 2019794596 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills.defaultRequestBill(c));
        }
    }.run);
}

test "bill: an empty request holds the one row its forward runs, so a config with no default context bills its default request" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    for (fx.all()) |c| {
        const hold = bills_policy.requestHold(c, 0, 0, 2048, bills_ledger.getEffectiveContextLength(c), 0);
        try testing.expectEqual(@as(u64, 1), hold.end);
        try testing.expect(bills.defaultRequestBill(c) > 0);
    }
}

test "bill: a checkpoint's pooled-bank copy is priced at any row count the max-context search asks, past a c_int too" {
    try test_note.needArchs(&.{"qwen4"});
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    const c = &fx.qwen;
    try testing.expect(c.qsaHistoryBytesPerToken() > 0);
    const ratio: u64 = @max(c.indexer_compress_ratio, 1);
    for ([_]u64{ 4096, 1 << 31, 1 << 32, std.math.maxInt(u32) }) |rows| {
        const want = @as(u64, c.attnCacheLayerCount()) * bills_policy.pooledCacheBytes(c, rows / ratio * c.qsaPooledRowBytes());
        try testing.expectEqual(want, bills_policy.commitQsaCopyBytes(c, rows));
    }
}

test "bill: commitTrimBytesForHold prices MTP head QSA serially with trunk QSA handoff" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.trunk_quant = null;
    cfg.quant_bits = 0;
    try testing.expect(cooler_side.formatGap(&cfg) == null);
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const hold: trunk.Hold = .{ .reserve = 4096, .end = 4096 };
    const blocks: u64 = hold.end / ratio;
    const one_bank = bills_policy.pooledCacheBytes(&cfg, blocks *| cfg.qsaPooledRowBytes());
    try testing.expect(one_bank > 0);
    // Under --mtp-head-kv-quant (kv_bits=8, head_bits=8), the widest KV buffer cut (544 B/tok)
    // is smaller than the trunk QSA pooled-bank handoff (816 B/tok). Because the MTP head's KV
    // and QSA bank shrink and settle BEFORE `handoffHistory`, they never overlap the trunk banks.
    const trunk_only = bills_policy.commitTrimBytesForHold(&cfg, 8, hold, false, 8);
    const with_head = bills_policy.commitTrimBytesForHold(&cfg, 8, hold, true, 8);
    try testing.expectEqual(@as(u64, cfg.attnCacheLayerCount()) * one_bank, trunk_only);
    try testing.expectEqual(trunk_only, with_head);

    // When a trunk has no QSA banks of its own, a QSA MTP head still bills its 1 bank.
    var head_only_cfg = cfg;
    head_only_cfg.indexer_budget = 0;
    try testing.expectEqual(@as(u64, 0), bills_policy.commitQsaCopyBytesFor(&head_only_cfg, hold.end, false));
    try testing.expectEqual(one_bank, bills_policy.commitQsaCopyBytesFor(&head_only_cfg, hold.end, true));

    // Public commitTrimBytes path under --mtp-head-kv-quant + kv8 prices the trunk's attn banks
    // at `mtp_hold.end` (larger than trunk-only only by MTP's speculative rows past end).
    const saved_head = trunk.Trunk.mtpHeadKvQuantOverridePtr().*;
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer {
        trunk.Trunk.mtpHeadKvQuantOverridePtr().* = saved_head;
        launch_state.shared().configured_kv_quant = saved_kv;
    }
    trunk.Trunk.mtpHeadKvQuantOverridePtr().* = true;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const mtp_hold = bills_policy.requestHold(&cfg, 4000, 96, cfg.prefillStartWidth(), bills_ledger.getEffectiveContextLength(&cfg), bills_policy.speculativeRowsPastEnd(&cfg, .{ .mtp_on = true }));
    const mtp_one_bank = bills_policy.pooledCacheBytes(&cfg, (mtp_hold.end / ratio) *| cfg.qsaPooledRowBytes());
    try testing.expectEqual(
        @as(u64, cfg.attnCacheLayerCount()) * mtp_one_bank,
        bills_ledger.commitTrimBytes(&cfg, 4000, 96, 8, cfg.prefillStartWidth(), .{ .mtp_on = true }),
    );
}

test "bill pin: chooseRequestPrefillChunk and requestPrefillPick" {
    try fixtures.pinConfigs("chooseRequestPrefillChunk", &.{
        4096, 4096, 4096, 2048, 4096, 4096, 4096, 2048,
        2048, 2048, 2048, 2048, 4096, 4096, 4096, 2048,
        2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for ([_]u64{ 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |avail| {
                g.add(bills_ledger.chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{}));
                g.add(bills_ledger.chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{ .mtp_on = true }));
                g.add(bills_ledger.requestPrefillPick(c, seq, 4096, 8, avail, false, .{}));
                g.add(bills_ledger.requestPrefillPick(c, seq, 4096, 8, avail, true, .{}));
            };
        }
    }.run);
}

test "bill pin: rungWidth" {
    try fixtures.pinConfigs("rungWidth", &.{
        4096, 4096, 512, 8192, 4096, 512, 4096, 4096,
        512, 8192, 4096, 512, 4096, 4096, 512, 4096,
        4096, 512, 2048, 4096, 512, 2048, 4096, 512,
        1024, 4096, 512, 1024, 4096, 512, 512, 4096,
        512, 512, 4096, 512, 8192, 2048, 512, 8192,
        2048, 512, 8192, 2048, 512, 8192, 2048, 512,
        4096, 2048, 512, 4096, 2048, 512, 2048, 2048,
        512, 2048, 2048, 512, 1024, 2048, 512, 1024,
        2048, 512, 512, 2048, 512, 512, 2048, 512,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (bills_policy.PREFILL_CHUNK_LADDER) |rung| for ([_]bool{ false, true }) |gated| {
                g.add(bills_ledger.rungWidth(c, 100_000, rung, gated));
                g.add(bills_ledger.chunkBoundsOf(c).max);
                g.add(bills_ledger.chunkBoundsOf(c).min);
            };
        }
    }.run);
}

test "bill pin: prefillChunkCost and the adaptive width" {
    try fixtures.pinConfigs("adaptivePrefillWidth", &.{
        3404144640, 6268510208, 512, 512, 0, 1, 512, 512,
        0,          1,          512, 1024, 0, 0, 2048, 2048,
        0,          0,          512, 1024, 0, 0, 2048, 4096,
        0,          0,          1,   1,    685096960, 2877964288, 512, 512,
        0,          0,          1024, 1024, 0, 1, 512, 1024,
        0,          0,          2048, 4096, 0, 0, 512, 1024,
        0,          0,          2048, 4096, 0, 0, 1,   1,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 4096 }) |width| g.add(bills_policy.prefillChunkCost(c, 8, width, 100_000, .{}));
            for ([_]u64{ fixtures.pin_gib, 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |headroom| for ([_]u32{ 512, 2048 }) |current| {
                var st = mtp_plan.AdaptiveWidthState{};
                g.add(bills_ledger.adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(bills_ledger.adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(st.supporting);
                g.add(st.ratcheted);
            };
            g.add(bills_ledger.adaptivePrefillChunkEnabled(c));
            g.add(bills_ledger.perRequestPrefillChunkEnabled(c));
        }
    }.run);
}

test "bill pin: admissionAvailable and prefillHeadroomFrom" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.admissionAvailable(100 * fixtures.pin_gib, 60 * fixtures.pin_gib));
    got.add(bills_policy.admissionAvailable(60 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(bills_policy.prefillHeadroomFrom(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_policy.prefillHeadroomFrom(60 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    try fixtures.pinEq("admissionAvailable", &.{ 42949672960, 0, 41875931136, 0 }, got.slice());
}

test "bill pin: creditedAdmissionBill and its verdict" {
    try fixtures.pinConfigs("creditedAdmissionBill", &.{
        10737418240, 12884901888, 5368709120, 3221225472, 1024, 1, 1, 0,
        2147483648,  12884901888, 10737418240, 5368709120, 3221225472, 1024, 0, 1,
        1,           2147483648,  12884901888, 11811160064, 5368709120, 3221225472, 1024, 0,
        1,           1,           2147483648,  165347712,   10737418240, 12884901888, 0, 0,
        1024,        1,           1,           0,           0,           12884901888, 10737418240, 0,
        0,           1024,        0,           0,           2,           0,           12884901888, 11811160064,
        0,           0,           1024,        0,           0,           2,           0,           0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 10 * fixtures.pin_gib, 12 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 10 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 11 * fixtures.pin_gib } }) |m| {
                const bill = bills.creditedAdmissionBill(c, m[0], m[1], 5 * fixtures.pin_gib, 3 * fixtures.pin_gib, 1024);
                g.add(bill.needed);
                g.add(bill.available);
                g.add(bill.evictable);
                g.add(bill.reclaimable);
                g.add(bill.chunk);
                g.add(bill.fits());
                g.add(bill.fitsAfterEviction());
                g.add(bills.admissionVerdict(bill));
                g.add(bills.pinnedResidentBytes(bill));
            }
            g.add(bills_ledger.admissionCommitBytes(c, 5000, 4096, 8, bills_ledger.chunkBoundsOf(c).max, .{}));
        }
    }.run);
}

test "bill pin: admissionLogLevel" {
    var got = fixtures.PinGot{};
    for ([_]bool{ false, true }) |first| for ([_]u64{ 5, 9, 10 }) |needed| got.add(bills.admissionLogLevel(needed, 10, first));
    try fixtures.pinEq("admissionLogLevel", &.{ 3, 3, 2, 2, 2, 2 }, got.slice());
}

test "bill pin: the refusal sentences" {
    const a = std.testing.allocator;
    const bill = bills.AdmissionBill{ .needed = 13_664 << 20, .available = 13_374 << 20, .evictable = 7_802 << 20, .reclaimable = 2_000 << 20, .chunk = 512 };
    const plain = try bills.memoryRefusalMessage(a, 5000, 4096, 1200, bill, false);
    defer a.free(plain);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.0 GB is available.\nmax_tokens 1200 fits: lower max_tokens to 1200 or less, shorten the prompt, or free memory (quit other apps or unload another model).", plain);
    var tight = bill;
    tight.reclaimable = 200 << 20;
    tight.smaller_pack = true;
    const cached = try bills.memoryRefusalMessage(a, 5000, 4096, 0, tight, true);
    defer a.free(cached);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.2 GB is available, counting the 0.1 GB the prefix cache can give back.\nThe prompt alone does not fit: shorten it, free memory (quit other apps or unload another model), or use a smaller pack of this model.", cached);
    const fits = try bills.memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024, .asked_max_tokens = 96_000, .fitting_max_tokens = 2000, .smaller_pack = true });
    defer a.free(fits);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available. max_tokens 2000 fits (asked 96000); maximum context: 64000 tokens.\nTo serve it:\n- Lower max_tokens to 2000 or less.\n- Shorten the prompt.\n- Quit other apps or unload another model on the Models page, then retry.\n- Use a smaller pack of this model.", fits);
    const alone = try bills.memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024 });
    defer a.free(alone);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available, and the prompt alone does not fit. Maximum context: 64000 tokens.\nTo serve it:\n- Shorten the prompt so that it and its reply fit in 64000 tokens.\n- Quit other apps or unload another model on the Models page, then retry.", alone);
}

test "a memory refusal names a max_tokens and a maximum context its own request admits, on every served pack's bill" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    launch_state.shared().server_config.max_context_size = 100_000;
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var named: usize = 0;
    const served_cfgs = [_]*const model_mod.ModelConfig{ &fx.qwen, &fx.dsv };
    for (served_cfgs) |cfg| {
        var c = cfg.*;
        c.expert_layout = .trellis_k4;
        const seq: u64 = 64;
        const asked: u32 = 90_000;
        const needed = bills_ledger.prefillNeededAtChunk(&c, seq, asked, 8, 1024, .{});
        const alone = bills_ledger.prefillNeededAtChunk(&c, seq, 1, 8, 1024, .{});
        const available = alone + (needed - alone) / 2;
        const r = bills.requestContextRefusal(&c, seq, asked, trunk.KVQuantConfig.affine(8), .{ .needed = needed, .available = available, .chunk = 1024 }, .{}) orelse return error.TestExpectedRefusalFigures;
        errdefer std.debug.print("{s}: max_tokens {d} and maximum context {d} named against {d} MB\n", .{ c.model_type, r.fitting_max_tokens, r.maximum, available >> 20 });
        try std.testing.expect(r.fitting_max_tokens > 0 and r.fitting_max_tokens < asked);
        try std.testing.expect(bills_ledger.prefillNeededAtChunk(&c, seq, r.fitting_max_tokens, 8, 1024, .{}) <= available);
        try std.testing.expect(bills_ledger.prefillNeededAtChunk(&c, seq, @intCast(r.maximum - seq), 8, 1024, .{}) <= available);
        named += 1;
    }
    try std.testing.expectEqual(served_cfgs.len, named);
}

test "bill pin: requestContextRefusal" {
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    launch_state.shared().server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("requestContextRefusal", &.{
        1, 94096, 100000, 32212254720, 22548578304, 8, 1024, 1,
        94096, 100000, 32212254720, 22548578304, 8, 1024,
    }, .{ 7, 7 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .trellis_k4;
            const bill = bills.AdmissionBill{ .needed = 30 * fixtures.pin_gib, .available = 20 * fixtures.pin_gib, .reclaimable = fixtures.pin_gib, .chunk = 1024 };
            const r = bills.requestContextRefusal(&exl3, 90_000, 4096, trunk.KVQuantConfig.affine(8), bill, .{});
            g.add(r != null);
            if (r) |x| {
                g.add(x.requested);
                g.add(x.maximum);
                g.add(x.needed);
                g.add(x.available);
                g.add(x.kv_bits);
                g.add(x.chunk);
            }
        }
    }.run);
}

test "bill pin: the SSD ask and tier" {
    try fixtures.pinConfigs("diskAsk", &.{
        21474836480, 0, 0, 1, 21474836480, 0, 21474836480, 0,
        0, 1, 21474836480, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const ask = bills_policy.diskAskFor(c);
            g.add(ask.bytes);
            g.add(ask.explicit());
            g.add(ask.source == .model_key or ask.source == .server_key);
            g.add(bills_policy.diskTierOn(c));
            g.add(bills_policy.diskBytesFor(c));
            g.add(bills_policy.resolvedPrefixCacheMemFor(c));
        }
    }.run);
}

test "a warm restore whose buffers hold the prompt but not the reservation bills one window of old rows" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // seq <= C < R: the prefill grows each KV layer to R before it writes, one eval at a time
    // (`KVCache.growToReservation`), so only one window's C-row buffers are alive beside the new.
    const t = std.testing;
    const saved_disk = launch_state.shared().prefix_cache_disk_flag;
    defer launch_state.shared().prefix_cache_disk_flag = saved_disk;
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    var q4 = fixtures.qwen4RequestTestConfig();
    q4.pinned_context = 1 << 20;
    const kv_bits: u64 = 8;
    const seq: u64 = 130_000;
    const matched: u64 = 125_000;
    const capacity: u64 = 131_072;
    const chunk: u64 = 2048;
    const cfg = &q4;
    const kv = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const reserved = bills_policy.cacheCapacityTokens(cfg, seq, 32_000, chunk, bills_ledger.getEffectiveContextLength(cfg), 0, kv_bits);
    try t.expect(seq <= capacity and capacity < reserved);
    const window = capacity * kv / cfg.kvPerTokenLayerCount() * bills_policy.attnLayersPerEvalWindow(cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
    try t.expect(window > 0 and window < capacity * kv);
    for ([_]bool{ true, false }) |donate| {
        const warm = bills_policy.WarmPrefix{ .matched_tokens = matched, .capacity_tokens = capacity, .will_donate = donate };
        const terms = bills.prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, warm);
        const kv_bill = seq * kv + terms.reserved_kv_bytes + terms.grow_coexist_bytes - terms.shared_resident_bytes;
        // A donated grow frees each old buffer after its window; a share's stay with the entry.
        const peak = if (donate) reserved * kv - capacity * kv + window else reserved * kv;
        try t.expect(kv_bill >= peak);
        try t.expectEqual(if (donate) window else 0, terms.grow_coexist_bytes);
    }
    // Nothing grows for a restore that already holds the reservation.
    const roomy = bills.prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = reserved, .will_donate = true });
    try t.expectEqual(@as(u64, 0), roomy.grow_coexist_bytes);
}

test "bill pin: the manual context and the KV scheme" {
    const saved = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved;
    try fixtures.pinConfigs("manualContext", &.{
        0, 8, 8, 2, 262144, 0, 16, 0,
        0, 262144,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.manualContext(c));
            g.add(bills_policy.defaultKvBits(c));
            const kv = bills_policy.kvCacheFor(c);
            g.add(kv.config.bits);
            g.add(kv.config.scheme);
            g.add(bills_ledger.getEffectiveContextLength(c));
        }
    }.run);
}

test "the Sushi resident bill prices affine, dense BF16, and trellis coarse rerank heads" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var affine_cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    affine_cfg.vocab_size = 128;
    affine_cfg.hidden_size = 64;
    affine_cfg.quant_bits = 8;
    var bf16_cfg = affine_cfg;
    bf16_cfg.quant_bits = 0;
    const non_stq: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const trellis: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
    const coarse3 = mtp_mod.rerankCoarseBytes(128, 64, 3);
    const coarse2 = mtp_mod.rerankCoarseBytes(128, 64, 2);
    try testing.expect(coarse3 > coarse2 and coarse2 > 0);
    const pool_class = @import("../tensor/pool_class.zig");
    const coarse3_pool = pool_class.poolBytes(128 * 64 * 3 / 8) + 2 * pool_class.poolBytes(128 * (64 / 64) * 2);
    const coarse2_pool = pool_class.poolBytes(128 * 64 * 2 / 8) + 2 * pool_class.poolBytes(128 * (64 / 64) * 2);
    // Affine, dense BF16, and 4D STQ trellis heads all bill their Cooler pool size classes at the configured coarse width.
    try testing.expectEqual(coarse3_pool, bills_policy.rerankCoarseBill(non_stq, &affine_cfg, true, 3));
    try testing.expectEqual(coarse3_pool, bills_policy.rerankCoarseBill(trellis, &affine_cfg, true, 3));
    try testing.expectEqual(coarse3_pool, bills_policy.rerankCoarseBill(non_stq, &bf16_cfg, true, 3));
    try testing.expectEqual(coarse2_pool, bills_policy.rerankCoarseBill(trellis, &affine_cfg, true, 2));
    try testing.expectEqual(coarse2_pool, bills_policy.rerankCoarseBill(non_stq, &bf16_cfg, true, 2));
    try testing.expectEqual(@as(u64, 0), bills_policy.rerankCoarseBill(non_stq, &affine_cfg, false, 3));
    try testing.expectEqual(@as(u64, 0), bills_policy.rerankCoarseBill(trellis, &affine_cfg, false, 3));
}

test "on a Cooler load the coarse rerank head is billed as the pool holds it, each buffer at its size class" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The Qwen STQ head: its 227 MiB of 3-bit packed rows take a 232 MiB class.
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
    config.vocab_size = 248320;
    config.hidden_size = 2560;
    config.quant_bits = 8;
    const affine: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const trellis: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
    const rows: u64 = 248320;
    const packed3 = rows * 2560 * 3 / 8;
    const packed2 = rows * 2560 * 2 / 8;
    const side = rows * (2560 / 64) * 2;
    const pool_class = @import("../tensor/pool_class.zig");
    const held3 = pool_class.poolBytes(packed3) + 2 * pool_class.poolBytes(side);
    const held2 = pool_class.poolBytes(packed2) + 2 * pool_class.poolBytes(side);
    try testing.expect(held3 > mtp_mod.rerankCoarseBytes(248320, 2560, 3));
    try testing.expect(held2 > mtp_mod.rerankCoarseBytes(248320, 2560, 2));
    try testing.expectEqual(held3, bills_policy.rerankCoarseBill(affine, &config, true, 3));
    try testing.expectEqual(held3, bills_policy.rerankCoarseBill(trellis, &config, true, 3));
    try testing.expectEqual(held2, bills_policy.rerankCoarseBill(trellis, &config, true, 2));
    // Dense BF16 (`quant_bits == 0`) bills its pool size classes identically on Cooler.
    var bf16_cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    bf16_cfg.vocab_size = 248320;
    bf16_cfg.hidden_size = 2560;
    try testing.expectEqual(held3, bills_policy.rerankCoarseBill(affine, &bf16_cfg, true, 3));
    try testing.expectEqual(held2, bills_policy.rerankCoarseBill(affine, &bf16_cfg, true, 2));
}

test "a streamed load bills its trunk, expert cache, fill union and bounce buffers, and its warm's narrowest chunk" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const gib: u64 = 1 << 30;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true, .expert_cache_bytes = 12 * gib, .expert_fill_peak_bytes = 2 * gib, .expert_bounce_bytes = gib / 2 };
    const warm = bills_ledger.warmNeedBytes(&cfg);
    try testing.expect(warm > 0);
    try testing.expectEqual(6 * gib + 12 * gib + 2 * gib + gib / 2 + warm, bills_ledger.loadRequirementBytes(&cfg, 6 * gib, true, 0));
    try testing.expectEqual(bills_ledger.loadRequirementBytes(&cfg, 6 * gib, true, 0), bills_policy.streamedLoadRequirementBytes(6 * gib, 12 * gib, 2 * gib, gib / 2, warm));
}

test "bill pin: billedFillPeakBytes and loadStagingBytes" {
    try fixtures.pinLoadConfigs("fillPeak", &.{ 0, 3221225472, 0, 5766119616 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(bills_policy.billedFillPeakBytes(c, 3 << 30));
            g.add(bills_policy.loadStagingBytes(c, 3 << 30, 2 << 30));
        }
    }.run);
}

test "bill pin: loadWarmupBytes" {
    try fixtures.pinLoadConfigs("loadWarmupBytes", &.{ 134217728, 1342177280, 134217728, 1342177280 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(bills_policy.loadWarmupBytes(c, false));
            g.add(bills_policy.loadWarmupBytes(c, true));
        }
    }.run);
}

test "bill pin: loadRequirementBytes" {
    try fixtures.pinLoadConfigs("loadRequirementBytes", &.{
        65833068660, 85899345920, 65833068660, 85899345920, 77638023284, 77638023284, 77638023284, 77638023284,
        64965397320, 64965397320, 64965397320, 64965397320, 77850299208, 77850299208, 77850299208, 77850299208,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            var streamed = c.*;
            streamed.expert_streaming = true;
            streamed.expert_cache_bytes = 10 << 30;
            streamed.expert_bounce_bytes = 1 << 30;
            streamed.expert_workspace_bytes = 1 << 30;
            for ([_]*const model_mod.ModelConfig{ c, &streamed }) |cfg| for ([_]bool{ false, true }) |mtp| for ([_]u64{ 0, 20 << 30 }) |context|
                g.add(bills_ledger.loadRequirementBytes(cfg, 60 << 30, mtp, context));
        }
    }.run);
}

test "bill pin: streamedLoadRequirementBytes and expertStreamingGateBytes" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.streamedLoadRequirementBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30, 1 << 30));
    got.add(bills_policy.expertStreamingGateBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30));
    got.add(bills_policy.expertStreamingGateBytes(std.math.maxInt(u64), 1, 1, 1));
    try fixtures.pinEq("streamedLoadRequirementBytes", &.{ 20401094656, 19327352832, 18446744073709551615 }, got.slice());
}

test "bill pin: rerankCoarseBill and the coarse head bytes" {
    try fixtures.pinLoadConfigs("rerankCoarseBill", &.{
        0, 0, 0, 0, 0, 0, 283115520, 283115520,
        0, 0, 0, 0, 0, 0, 0,         450887680,
        450887680, 0,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            const affine: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
            const trellis: model_weights.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
            for ([_]bool{ false, true }) |mtp| for ([_]u32{ 0, 3 }) |bits| {
                g.add(bills_policy.rerankCoarseBill(affine, c, mtp, bits));
                g.add(bills_policy.rerankCoarseBill(trellis, c, mtp, bits));
            };
            g.add(bills_policy.coarseHeadBytes(c));
        }
    }.run);
}

test "bill pin: the registry gate estimates" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.gateEstimateBytes(null, 48, 2560));
    got.add(bills_policy.gateEstimateBytes(64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(null, null, 64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(97 << 30, 64 << 30, 64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(null, null, 0, 48, 2560));
    try fixtures.pinEq("gateEstimateBytes", &.{ 2162688, 75591424409, 68719476736, 104152956928, 1966080 }, got.slice());
}

test "bill pin: the preflight's available figures" {
    var got = fixtures.PinGot{};
    const gib: u64 = 1 << 30;
    got.add(bills_machine.effectiveAvailableBytes(98 * gib, 0, 36 * gib));
    got.add(bills_machine.effectiveAvailableBytes(4 * gib, 6 * gib, 0));
    got.add(bills_machine.effectiveSushiAvailableBytes(88 * gib, 0, 94 * gib, 40 * gib, null));
    got.add(bills_machine.effectiveSushiAvailableBytes(25 * gib, 0, 29 * gib, 0, 28 * gib));
    got.add(bills_machine.memInsufficientForLoad(70 * gib, 36 * gib, 71 * gib));
    got.add(bills_machine.memInsufficientForLoad(0, 36 * gib, 71 * gib));
    try fixtures.pinEq("effectiveAvailableBytes", &.{ 38654705664, 6442450944, 57982058496, 26843545600, 1, 0 }, got.slice());
}

test "bill pin: fp8ExpertScratchBytes" {
    var got = fixtures.PinGot{};
    const geometry = expert_plan.Geometry{ .layers = 4, .first_moe_layer = 1, .experts = 16, .hidden = 128, .intermediate = 64 };
    got.add(bills_policy.fp8ExpertScratchBytes(.fp8_individual, geometry));
    got.add(bills_policy.fp8ExpertScratchBytes(.mxfp4_individual, geometry));
    try fixtures.pinEq("fp8ExpertScratchBytes", &.{ 1179648, 0 }, got.slice());
}

test "a long cold prompt admitted at the edge runs its first chunk at a width whose bill fits the memory admission read, on every arch's geometry" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const bits: u64 = 8;
    inline for (.{"qwen4"}) |arch| if (fixtures.archBuilt(arch)) {
        const json: []const u8 = @embedFile("../fixtures/model-configs/qwen4_exp.json");
        var config = try model_parse.parseConfigFromJson(t.allocator, json);
        defer config.deinit(t.allocator);
        config.pinned_context = 1_048_576;
        const reserves = config.reservesKvCapacity();
        for ([_]u64{ 65_536, 200_000 }) |seq| for ([_]bool{ false, true }) |mtp| {
            const warm: bills_policy.WarmPrefix = .{ .mtp_on = mtp };
            const max_tokens: u32 = 32_768;
            // The least memory admission takes this prompt at, at the widest rung it picks with room.
            const least: u64 = blk: {
                const w = bills_ledger.chooseRequestPrefillChunk(&config, seq, max_tokens, bits, std.math.maxInt(u64) / 4, 0, warm);
                break :blk bills_ledger.prefillNeededAtChunk(&config, seq, max_tokens, bits, w, warm);
            };
            const cap: u32 = @intCast(@min(prefill_plan.effectivePrefillChunk(config.prefillScoreHeadDim(), config.num_attention_heads, seq, config.has_sliding_window, config.isMoe(), config.longCtxGated(), 0, bills_ledger.chunkBoundsOf(&config).max, bills_ledger.chunkBoundsOf(&config).max_given), bills_ledger.chunkBoundsOf(&config).max));
            var avail = least;
            while (avail < least + 4096 * MiB) : (avail += 64 * MiB) {
                const billed = bills_ledger.chooseRequestPrefillChunk(&config, seq, max_tokens, bits, avail, 0, warm);
                if (bills_ledger.prefillNeededAtChunk(&config, seq, max_tokens, bits, billed, warm) > avail) continue;
                // As the chunk loop picks it: a reserving cache starts at the billed width; one that grows row by row
                // starts wide and takes the hook's word on it at a cold start.
                var st: mtp_plan.AdaptiveWidthState = .{ .width_min = billed, .width_max = billed };
                const start: u32 = @intCast(prefill_plan.firstChunkWidth(&config, billed, cap, true));
                if (reserves) try t.expectEqual(billed, start) else try t.expectEqual(@max(billed, cap), start);
                var width = start;
                if (!reserves) {
                    const hooked = bills_ledger.adaptivePrefillWidth(&config, bits, 0, bills_policy.liveHeadroomFrom(&config, avail, 0, 0, 0), start, cap, &st);
                    if (hooked != 0) width = hooked;
                }
                // A cache that reserves grows its whole reservation inside the first chunk, which holds the request's
                // stored terms beside its own transient; one that grows row by row holds the rows the hook priced.
                const peak = if (reserves)
                    bills_ledger.prefillNeededAtChunk(&config, seq, max_tokens, bits, width, warm) - bills_policy.prefillTransientReserveAtKv(&config, bits, width, seq) + bills_policy.prefillTransientReserveAtKv(&config, bits, width, width)
                else
                    bills_policy.prefillChunkCost(&config, bits, width, 0, .{});
                if (peak > avail) {
                    std.debug.print("{s}: {d} tokens, MTP {}, admitted with {d} MB at width {d}: the first chunk runs {d} rows and holds about {d} MB\n", .{ arch, seq, mtp, avail / MiB, billed, width, peak / MiB });
                    return error.TestUnexpectedResult;
                }
            }
        };
    };
}

test "a refused request's message never shows its need equal to what is available" {
    const mb: u64 = 1 << 20;
    for ([_]u32{ 0, 2048 }) |fitting| {
        const msg = try bills.memoryContextRefusalMessage(testing.allocator, .{ .requested = 70000, .maximum = 65536, .needed = 5000 * mb + 1, .available = 5000 * mb + mb - 1, .kv_bits = 8, .chunk = 2048, .asked_max_tokens = 4096, .fitting_max_tokens = fitting });
        defer testing.allocator.free(msg);
        errdefer std.debug.print("{s}\n", .{msg});
        try testing.expect(std.mem.indexOf(u8, msg, "needs 4.9 GB and 4.8 GB is available") != null);
    }
}

test "a request a non-Sushi bill refuses shows its need above what is available and names the max_tokens that fits" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const bill = bills.AdmissionBill{ .needed = 635 * mib + 600 * 1024, .available = 635 * mib + 100 * 1024, .chunk = 512 };
    const text = try bills.memoryRefusalMessage(a, 98, 100, 40, bill, false);
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "needs 636 MB, and 635 MB is available") != null);
    try testing.expect(std.mem.indexOf(u8, text, "max_tokens 40 fits") != null);
}

test "a context refusal whose prompt alone does not fit names no zero maximum, and says what can help" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const text = try bills.memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib + 1, .available = 274 * mib + mib / 2, .kv_bits = 8, .chunk = 512 });
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Maximum context: 0") == null);
    try testing.expect(std.mem.indexOf(u8, text, "the request needs 277 MB and 274 MB is available, and the prompt alone does not fit.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Quit other apps or unload another model on the Models page, then retry.") != null);
}

test "a request refusal offers a smaller pack only when the load found one, and one built without that fact offers none" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    // Built without the fact: the default names none.
    const context = try bills.memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib, .available = 274 * mib, .kv_bits = 8, .chunk = 512 });
    defer a.free(context);
    const plain = try bills.memoryRefusalMessage(a, 98, 100, 0, .{ .needed = 636 * mib, .available = 635 * mib, .chunk = 512 }, false);
    defer a.free(plain);
    for ([_][]const u8{ context, plain }) |text| {
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "smaller") == null);
    }
    // The load's stamp reaches both texts through the bill and the context refusal built from its config.
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var c = fx.all()[0].*;
    c.expert_layout = .trellis_k4;
    for ([_]bool{ false, true }) |smaller| {
        c.smaller_pack = smaller;
        const bill = bills.creditedAdmissionBill(&c, 636 * mib, 635 * mib, 0, 0, 1024);
        try testing.expectEqual(smaller, bill.smaller_pack);
        const r = bills.requestContextRefusal(&c, 64, 90_000, trunk.KVQuantConfig.affine(8), bill, .{}) orelse return error.TestExpectedRefusalFigures;
        const named = try bills.memoryContextRefusalMessage(a, r);
        defer a.free(named);
        const fixed = try bills.memoryRefusalMessage(a, 98, 100, 0, bill, false);
        defer a.free(fixed);
        for ([_][]const u8{ named, fixed }) |text| {
            errdefer std.debug.print("{s}\n", .{text});
            try testing.expectEqual(smaller, std.mem.indexOf(u8, text, "smaller pack of this model") != null);
        }
    }
}

test "a request whose prompt does not fill the context holds no more cache than one that fills it" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpOomConfig();
    var over: usize = 0;
    // The advertised context is sized with the prompt filling it (`maxSushiContextUpTo`): a shorter prompt and the
    // reply the context leaves it must be billed under that, at every speculative depth.
    for ([_]u32{ 4100, 9000, 70_000 }) |ctx| for ([_]u64{ 0, mtp_mod.MAX_DEPTH }) |past| for ([_]?u64{ 8, null }) |bits| {
        cfg.pinned_context = ctx;
        const full = bills_policy.cacheCapacityTokens(&cfg, ctx, 0, 2048, ctx, past, bits);
        var seq: u64 = 1;
        while (seq < ctx) : (seq += 97) {
            if (bills_policy.cacheCapacityTokens(&cfg, seq, ctx - seq, 2048, ctx, past, bits) > full) over += 1;
        }
    };
    try t.expectEqual(@as(usize, 0), over);
}

test "no flag: every arch family's chunk bounds are the ones it ran with before (max = its ladder top, min = 512)" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("dsv41")) return error.SkipZigTest;
    const t = std.testing;
    const saved = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved;
    settings_resolve.shared().launch = .{};
    const cases = [_]struct { config: model_mod.ModelConfig, base_max: u32, wide_max: u32 }{
        .{ .config = fixtures.qwen4RequestTestConfig(), .base_max = 4096, .wide_max = 4096 },
        .{ .config = model_mod.ModelConfig{ .model_type = "deepseek_v41" }, .base_max = 2048, .wide_max = 8192 },
    };
    const wide_host = @import("../status.zig").getTotalMemBytes() >= settings_resolve.wide_default_chunk_min_ram_bytes;
    for (cases) |c| {
        try t.expectEqual(c.base_max, settings_resolve.defaultChunkMaxForMem(&c.config, 128 << 30));
        try t.expectEqual(c.wide_max, settings_resolve.defaultChunkMaxForMem(&c.config, 512 << 30));
        const want_max = if (wide_host) c.wide_max else c.base_max;
        const b = bills_ledger.chunkBoundsOf(&c.config);
        try t.expectEqual(want_max, b.max);
        try t.expectEqual(@as(u32, 512), b.min);
        try t.expect(!b.max_given and !b.min_given);
        try t.expectEqual(want_max, bills_ledger.ladderTop(&c.config));
        try t.expectEqual(@as(u32, c.wide_max), c.config.prefillStartWidth());
    }
}

test "prefill chunk bounds: every served model takes both flags and both keys, and refuses any other value by name" {
    const saved = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved;
    var buf: [256]u8 = undefined;
    const served = [_][]const u8{ "qwen4_exp", "deepseek_v41", "mistral5" };
    var seen: usize = 0;
    for (served) |model_type| {
        if (arch_registry.ofModelType(model_type) == null) continue;
        seen += 1;
        var config = model_mod.ModelConfig{ .model_type = model_type };
        // No flag, no key: the model's own default max and the 512 floor.
        settings_resolve.shared().launch = .{};
        const quiet = bills_ledger.chunkBoundsOf(&config);
        try testing.expectEqual(settings_resolve.defaultChunkMax(&config), quiet.max);
        try testing.expectEqual(@as(u32, 512), quiet.min);
        try testing.expect(!quiet.max_given and !quiet.min_given);
        // The flag names both, widest and narrowest.
        settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
        const flagged = bills_ledger.chunkBoundsOf(&config);
        try testing.expectEqual(@as(u32, 4096), flagged.max);
        try testing.expectEqual(@as(u32, 1024), flagged.min);
        try testing.expect(flagged.max_given and flagged.min_given);
        // The model's own keys as well, the flag outranking them.
        settings_resolve.shared().launch = .{};
        config.overrides.prefill_chunk_max = 2048;
        config.overrides.prefill_chunk_min = 512;
        try testing.expectEqual(@as(u32, 2048), bills_ledger.chunkBoundsOf(&config).max);
        try testing.expect(bills_ledger.chunkBoundsOf(&config).max_given);
        // A value that is not a rung, from either source, is refused by name.
        settings_resolve.shared().launch = .{ .prefill_chunk_max = 3000 };
        try testing.expectEqualStrings("--prefill-chunk-max 3000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
        settings_resolve.shared().launch = .{};
        config.overrides.prefill_chunk_min = 1000;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 1000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
        // A min above the max is refused by name.
        config.overrides.prefill_chunk_min = 4096;
        config.overrides.prefill_chunk_max = 1024;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 4096 is above model-settings.json prefill_chunk_max 1024", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
    }
    try testing.expect(seen > 0);
}

test "prefill chunk bounds: a named min above the arch's widest width is refused by name" {
    const t = std.testing;
    const saved = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved;
    var buf: [256]u8 = undefined;
    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 4, .hidden_size = 384, .num_attention_heads = 4, .head_dim = 192, .has_sliding_window = true, .sliding_window = 128 };
    // A flag-only min raises the resolver's max to 8192, but the arch holds the width at 4096.
    settings_resolve.shared().launch = .{ .prefill_chunk_min = 8192 };
    try t.expectEqualStrings("--prefill-chunk-min 8192 is above the 4096 rows this model's prefill width can reach; lower --prefill-chunk-min", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &cfg)));
    // The same min from the model key names its source.
    settings_resolve.shared().launch = .{};
    cfg.overrides.prefill_chunk_min = 8192;
    try t.expectEqualStrings("model-settings.json prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower model-settings.json prefill_chunk_min", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &cfg)));
    // A min at the ceiling still runs.
    cfg.overrides.prefill_chunk_min = 4096;
    try t.expectEqual(@as(u32, 4096), bills_ledger.chunkBoundsOf(&cfg).min);
}

test "prefill chunk bounds: a settings save that leaves a min above the arch's widest width is refused by name, as the load would" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 4, .hidden_size = 384, .num_attention_heads = 4, .head_dim = 192, .has_sliding_window = true, .sliding_window = 128 };
    const fit = @import("../arch/flags.zig").settingsFit(&cfg);
    var buf: [256]u8 = undefined;
    const min = struct {
        fn edit(v: ?std.json.Value) [1]model_settings.Edit {
            return .{.{ .key = "prefill_chunk_min", .value = v }};
        }
    };
    const refused = model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 8192 }), &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("prefill_chunk_min", refused.key);
    try t.expectEqualStrings("prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower prefill_chunk_min", refused.why);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .string = "8192" }), &buf) != null);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 4096 }), &buf) == null);
    try t.expectEqual(@as(u32, 4096), model_settings.limit("prefill_chunk_min", fit).max);
    // A save that only removes the max still leaves the saved 8192 min the load refuses.
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "prefill_chunk_min", .{ .integer = 8192 });
    try existing.put(t.allocator, "prefill_chunk_max", .{ .integer = 8192 });
    try t.expect(model_settings.refuseEdits(fit, existing, &.{.{ .key = "prefill_chunk_max", .value = null }}, &buf) != null);
}

test "a reload that lowers max_kv_tokens holds the frozen auto context under the cap" {
    const model_load = @import("../model_load.zig");
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    cfg.pinned_context = 200_000;
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 4096 });
    try testing.expectEqual(@as(u32, 4096), cfg.contextCap());
    try testing.expectEqual(@as(u32, 4096), bills_ledger.getEffectiveContextLength(&cfg));
    // Raising the cap again never grows the frozen context.
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 100_000 });
    try testing.expectEqual(@as(u32, 4096), bills_ledger.getEffectiveContextLength(&cfg));
}

test "bill hot-path dedup, regrow early-out, and shared hold/terms match the naive per-layer reference" {
    const t = std.testing;
    const Naive = struct {
        fn capacity(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
            const KV = trunk.KVCache;
            const hold = bills_policy.requestHold(config, seq, max_tokens, chunk, ctx, past_end);
            const ratio: u64 = @max(config.indexer_compress_ratio, 1);
            const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
            _ = kv_bits;
            return KV.heldRows(0, hold.end, hold, &.{});
        }

        fn regrow(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
            if (!config.reservesKvCapacity()) return 0;
            const hold = bills_policy.requestHold(config, seq, max_tokens, chunk, bills_ledger.getEffectiveContextLength(config), bills_policy.speculativeRowsPastEnd(config, warm));
            const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
            var head_row: u64 = if (bills_policy.headBilled(config, warm)) bills_policy.mtpHeadKvBytesPerToken(config) else 0;
            var most: u64 = bills_policy.ringCompactionBytes(config, kv_bits);
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                const parts = bills_policy.layerBufferRowBytes(config, li, kv_bits);
                if (head_row > 0) {
                    most = @max(most, bills_policy.lastRegrowBytes(config, start, seq, hold, &.{}, head_row));
                    head_row = 0;
                }
                most = @max(most, bills_policy.lastRegrowBytes(config, start, seq, hold, &.{}, std.mem.max(u64, &parts)));
            }
            return most;
        }

        fn trim(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
            if (!config.reservesKvCapacity()) return 0;
            const hold = bills_policy.requestHold(config, seq, max_tokens, chunk, bills_ledger.getEffectiveContextLength(config), bills_policy.speculativeRowsPastEnd(config, warm));
            const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
            const head_bits = bills_policy.headKvBitsOrDefault(config);
            const head_init = bills_policy.headBilled(config, warm);
            var head = head_init;
            var widest: u64 = 0;
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                widest = @max(widest, std.mem.max(u64, &bills_policy.layerBufferRowBytes(config, li, kv_bits)));
                if (head) {
                    widest = @max(widest, std.mem.max(u64, &bills_policy.layerBufferRowBytes(config, li, head_bits)));
                    head = false;
                }
            }
            const qsa_head = head_init and bills_policy.mtpHeadQsaRingBytes(config) > 0;
            return @max(bills_policy.pooledCacheBytes(config, rows *| widest), bills_policy.commitQsaCopyBytesFor(config, hold.end, qsa_head));
        }

        fn storage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) bills_policy.CacheStorage {
            const ctx = bills_ledger.getEffectiveContextLength(config);
            const past = bills_policy.speculativeRowsPastEnd(config, warm);
            const rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, kv_bits), seq);
            const state_rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, null), seq);
            const head = bills_policy.headBilled(config, warm);
            const head_state: u64 = if (head) bills_policy.mtpHeadStateBytesPerToken(config) else 0;
            const head_bits = bills_policy.headKvBitsOrDefault(config);
            const head_rows = if (head) @max(capacity(config, seq, max_tokens, chunk, ctx, past, head_bits), seq) else 0;
            return .{
                .rows = rows,
                .kv = bills_policy.pooledCacheBytes(config, rows *| bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits)),
                .state = bills_policy.pooledCacheBytes(config, state_rows *| (bills_policy.statePerTokenBilled(config) +| head_state)),
                .head_kv = if (head) bills_policy.pooledCacheBytes(config, head_rows *| bills_policy.mtpHeadKvBytesPerToken(config)) else 0,
                .regrow = regrow(config, seq, max_tokens, kv_bits, chunk, warm),
            };
        }
    };

    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var prng = std.Random.DefaultPrng.init(0xb1115);
    const rnd = prng.random();
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    const seqs = [_]u64{ 1, 16, 257, 2048, edge - 1, edge, edge + 1, 65_536 };
    const ctx: u32 = 131_072;

    const n_threads: usize = 8;
    const Ctx = struct {
        bases: []const *const model_mod.ModelConfig,
        start: usize,
        end: usize,
        err: ?anyerror = null,

        fn run(c: *@This()) void {
            for (c.start..c.end) |idx| {
                const base = c.bases[idx];
                var cfg = base.*;
                cfg.pinned_context = ctx;
                for ([_]u64{ 0, 4, 8, 16 }) |kv_bits| {
                    for ([_]u64{ 0, 512, 2048 }) |chunk| {
                        for (seqs) |seq| {
                            const max_toks: u32 = @intCast(@min(@as(u64, ctx) - seq, @as(u64, 4096)));
                            const warms = [_]bills_policy.WarmPrefix{
                                .{},
                                .{ .mtp_on = true },
                                .{ .matched_tokens = @min(seq, 256), .capacity_tokens = 256, .will_donate = true },
                                .{ .matched_tokens = @min(seq, 1024), .capacity_tokens = seq + 1024, .mtp_on = true, .thought = true },
                            };
                            for (warms) |warm| {
                                const past = bills_policy.speculativeRowsPastEnd(&cfg, warm);
                                if (c.err != null) return;
                                if (Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, kv_bits) != bills_policy.cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, kv_bits)) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                                if (Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, null) != bills_policy.cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, null)) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                                if (Naive.regrow(&cfg, seq, max_toks, kv_bits, chunk, warm) != bills_ledger.decodeRegrowBytes(&cfg, seq, max_toks, kv_bits, chunk, warm)) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                                if (Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm) != bills_ledger.commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm)) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                                if (!std.meta.eql(Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm), bills_ledger.cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm))) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                                const terms = bills.prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                                if (!std.meta.eql(bills_ledger.requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm), bills_ledger.requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms))) {
                                    c.err = error.TestExpectedEqual;
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    const bases = fx.all();
    const total = bases.len;
    var ctxs: [n_threads]Ctx = undefined;
    var threads: [n_threads]std.Thread = undefined;
    var spawned: usize = 0;
    const n_active = @min(n_threads, total);
    var i: usize = 0;
    while (i < n_active) : (i += 1) {
        const start = (total * i) / n_active;
        const end = (total * (i + 1)) / n_active;
        ctxs[i] = .{ .bases = &bases, .start = start, .end = end, .err = null };
        if (i + 1 == n_active) break;
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    if (n_active > 0) Ctx.run(&ctxs[n_active - 1]);
    for (threads[0..spawned]) |th| th.join();
    var first_err: ?anyerror = null;
    for (ctxs[0..n_active]) |c| {
        if (c.err) |e| {
            if (first_err == null) first_err = e;
        }
    }
    if (first_err) |e| return e;

    for (fx.all()) |base| {
        {
            var cfg = base.*;
            cfg.pinned_context = ctx;
            // Randomized fuzz sweep across arbitrary prompt, reply, chunk, kv_bits, and restored capacities.
            for (0..40) |_| {
                const seq: u64 = 1 + rnd.uintLessThan(u64, ctx);
                const max_toks: u32 = @intCast(rnd.uintLessThan(u64, @as(u64, ctx) - seq + 1));
                const bits_choices = [_]u64{ 0, 4, 8, 16 };
                const kv_bits = bits_choices[rnd.uintLessThan(usize, bits_choices.len)];
                const chunk = rnd.uintLessThan(u64, 4097);
                const matched = if (rnd.boolean()) rnd.uintLessThan(u64, seq + 1) else 0;
                const warm: bills_policy.WarmPrefix = .{
                    .matched_tokens = matched,
                    .capacity_tokens = if (matched > 0) rnd.uintLessThan(u64, ctx + 4096) else 0,
                    .will_donate = rnd.boolean(),
                    .mtp_on = rnd.boolean(),
                    .thought = rnd.boolean(),
                };
                try t.expectEqual(
                    Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_ledger.cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                try t.expectEqual(
                    Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_ledger.commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                const terms = bills.prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                try t.expectEqual(
                    bills_ledger.requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_ledger.requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms),
                );
            }
        }
    }
}

test "a load bills weights, then the larger of the measured warmup, warm need, and the context bill" {
    try test_note.needArchs(&.{"qwen4"});
    const gib: u64 = 1 << 30;
    var f = try fixtures.LoadBillFixtures.init();
    defer f.deinit();
    const warm = bills_ledger.warmNeedBytes(&f.qwen);
    try testing.expect(warm > 0);
    // On Cooler, a resident load bills weights + max(warmup, context_bill, warmNeedBytes).
    try testing.expectEqual(44 * gib + @max(gib / 8, warm), bills_ledger.loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    try testing.expectEqual(44 * gib + @max(gib * 5 / 4, warm), bills_ledger.loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    // A requested context's admission bill replaces warmup and warm once it is the larger.
    try testing.expectEqual(44 * gib + 6 * gib, bills_ledger.loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
    try testing.expectEqual(44 * gib + @max(gib * 5 / 4, warm), bills_ledger.loadRequirementBytes(&f.qwen, 44 * gib, true, gib));
    try testing.expectEqual(44 * gib + @max(gib * 9 / 4, warm), bills_ledger.loadRequirementBytes(&f.qwen, 44 * gib, true, gib * 9 / 4));
}

test "R4M-05: fittingMaxTokensBy handles maxInt(u32) without u32 midpoint overflow" {
    const Need = struct {
        pub fn at(_: @This(), tokens: u32) u64 {
            return @as(u64, tokens) * 1024;
        }
    };
    const res = bills.fittingMaxTokensBy(std.math.maxInt(u32), 1 << 30, Need{});
    try testing.expectEqual(@as(u32, 1 << 20), res);
    // Also verify exact upper-bound convergence when every token count fits.
    try testing.expectEqual(std.math.maxInt(u32), bills.fittingMaxTokensBy(std.math.maxInt(u32), std.math.maxInt(u64), Need{}));
}

test "bill: Class.s rate-grouped prefill bills the routed INT8 gate at its actual forward rows" {
    const trellis = @import("sushi_trellis");
    const device = trellis.device;
    const t = std.testing;
    const m5_max = device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false);
    const m5_ultra = device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    const was_pf = trellis.kernels.int8PrefillForcePtr().*;
    defer trellis.kernels.int8PrefillForcePtr().* = was_pf;
    const was_moe = trellis.kernels.int8MoeForcePtr().*;
    defer trellis.kernels.int8MoeForcePtr().* = was_moe;
    trellis.kernels.int8PrefillForcePtr().* = true;
    trellis.kernels.int8MoeForcePtr().* = null;

    const Case = struct {
        experts: u32,
        topk: u32,
        hidden: u32,
        inter: u32,
        tile_order: trellis.format.TileOrder,
        rows: u64,
        want_i8: bool,
    };
    const rate = struct {
        fn grouped(c: *const model_mod.ModelConfig, rows: u64, int8: bool) u64 {
            const groups: u64 = c.expert_rate_groups;
            const pools: u64 = @min(2 * groups, trellis.group_layout.max_groups);
            const down: u64 = if (!c.expert_streaming or pools == 1) 1 else pools + 1;
            const top_k: u64 = @max(@as(u64, c.num_experts_per_tok), 1);
            const h: u64 = c.hidden_size;
            const i: u64 = c.moe_intermediate_size;
            _ = rows;
            return if (int8)
                top_k * (2 * (h + h / 32) + down * h * 2 + 2 * i * 2 + (i + i / 32))
            else
                top_k * 2 * (h * (2 + down) + 3 * i);
        }
        fn bill(c: *const model_mod.ModelConfig, rows: u64, want_i8: bool) u64 {
            const ffn = bills_policy.prefillFfnWidth(c);
            const mlp_row: u64 = 8 * @max(@as(u64, c.hidden_size), ffn) * 2;
            const stream = grouped(c, rows, want_i8);
            return bills_policy.PREFILL_RUNTIME_FLOOR_BYTES + rows * (mlp_row + stream);
        }
        fn make(experts: u32, topk: u32, hidden: u32, inter: u32, tile_order: trellis.format.TileOrder) model_mod.ModelConfig {
            return .{
                .model_type = "not_a_served_arch",
                .num_hidden_layers = 0,
                .has_sliding_window = false,
                .hidden_size = hidden,
                .moe_intermediate_size = inter,
                .num_experts = experts,
                .num_experts_per_tok = topk,
                .expert_layout = .trellis_k4,
                .expert_streaming = true,
                .expert_rate_groups = 11,
                .expert_tile_order = tile_order,
                .expert_fill_peak_bytes = 0,
            };
        }
    };
    const cases = [_]Case{
        // DSv4.1 geometry: E=384, k=6 -> 32*E = 12288 slots, rows 2047 is below, 2048 is the floor.
        .{ .experts = 384, .topk = 6, .hidden = 2560, .inter = 1024, .tile_order = .pack, .rows = 2047, .want_i8 = false },
        .{ .experts = 384, .topk = 6, .hidden = 2560, .inter = 1024, .tile_order = .pack, .rows = 2048, .want_i8 = true },
        .{ .experts = 384, .topk = 6, .hidden = 2560, .inter = 1024, .tile_order = .pack, .rows = 2049, .want_i8 = true },
        // Pair-major Class.s stays F16/bf16 at wide rows, including above the floor.
        .{ .experts = 384, .topk = 6, .hidden = 2560, .inter = 1024, .tile_order = .pair_major, .rows = 2048, .want_i8 = false },
        .{ .experts = 384, .topk = 6, .hidden = 2560, .inter = 1024, .tile_order = .pair_major, .rows = 8192, .want_i8 = false },
        // Qwen4 geometry: E=512, k=10 -> 32*E = 16384 slots, rows 1638 below, 1639 at the floor.
        .{ .experts = 512, .topk = 10, .hidden = 2560, .inter = 1024, .tile_order = .pack, .rows = 1638, .want_i8 = false },
        .{ .experts = 512, .topk = 10, .hidden = 2560, .inter = 1024, .tile_order = .pack, .rows = 1639, .want_i8 = true },
        .{ .experts = 512, .topk = 10, .hidden = 2560, .inter = 1024, .tile_order = .pair_major, .rows = 4096, .want_i8 = false },
    };
    {
        const scope = device.withProfile(m5_max);
        defer scope.end();
        for (cases) |c| {
            const cfg = rate.make(c.experts, c.topk, c.hidden, c.inter, c.tile_order);
            trellis.kernels.int8MoeForcePtr().* = null;
            const got = bills_policy.prefillTransientReserveAtKv(&cfg, 16, c.rows, c.rows);
            const want = rate.bill(&cfg, c.rows, c.want_i8);
            errdefer std.debug.print("rows={d} tile={s} want_i8={} got={d} want={d}\n", .{ c.rows, @tagName(c.tile_order), c.want_i8, got, want });
            try t.expectEqual(want, got);
        }
        // Explicit force/disable overrides win on both layouts.
        for ([_]struct { order: trellis.format.TileOrder, force: ?bool, want_i8: bool }{
            .{ .order = .pair_major, .force = true, .want_i8 = true },
            .{ .order = .pair_major, .force = false, .want_i8 = false },
            .{ .order = .pack, .force = true, .want_i8 = true },
            .{ .order = .pack, .force = false, .want_i8 = false },
        }) |ov| {
            const cfg = rate.make(384, 6, 2560, 1024, ov.order);
            trellis.kernels.int8MoeForcePtr().* = ov.force;
            const got = bills_policy.prefillTransientReserveAtKv(&cfg, 16, 2048, 2048);
            const want = rate.bill(&cfg, 2048, ov.want_i8);
            errdefer std.debug.print("force={?} tile={s} want_i8={} got={d} want={d}\n", .{ ov.force, @tagName(ov.order), ov.want_i8, got, want });
            try t.expectEqual(want, got);
        }
    }
    // Other classes keep their pre-gate INT8 selection on both layouts and at every width.
    {
        const scope = device.withProfile(m5_ultra);
        defer scope.end();
        trellis.kernels.int8MoeForcePtr().* = null;
        for ([_]trellis.format.TileOrder{ .pack, .pair_major }) |order| {
            const cfg = rate.make(384, 6, 2560, 1024, order);
            for ([_]u64{ 17, 2048, 8192 }) |rows| {
                const got = bills_policy.prefillTransientReserveAtKv(&cfg, 16, rows, rows);
                try t.expectEqual(rate.bill(&cfg, rows, true), got);
            }
        }
    }
    // Generic request billing (`prefillNeededAtChunk`) and chunk-ladder transient reserve (`prefillTransientReserve`)
    // stay monotonic across Class.s pack-order 32*E gates (`1638 -> 1639` on E=512 k=10; `1023 -> 1024` on E=256 k=8).
    {
        const scope = device.withProfile(m5_max);
        defer scope.end();
        trellis.kernels.int8MoeForcePtr().* = null;
        const cfg = rate.make(512, 10, 2560, 1024, .pack);
        const bill_1638 = bills_ledger.prefillNeededAtChunk(&cfg, 1638, 16, 16, 2048, .{});
        const bill_1639 = bills_ledger.prefillNeededAtChunk(&cfg, 1639, 16, 16, 2048, .{});
        try t.expect(bill_1639 >= bill_1638);
        const qwen35 = rate.make(256, 8, 2560, 1024, .pack);
        try t.expect(bills_policy.prefillTransientReserveAtKv(&qwen35, 16, 1023, 1023) > bills_policy.prefillTransientReserveAtKv(&qwen35, 16, 1024, 1024));
        try t.expect(bills_policy.prefillTransientReserve(&qwen35, 16, 1024) >= bills_policy.prefillTransientReserve(&qwen35, 16, 1023));
    }
}

test "bill env: held-points and legacy cache ask ignore ambient prefix_cache_disk_flag and ssm_checkpoint_stride" {
    const t = testing;
    const prefix_policy = @import("../prefix_policy.zig");
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_disk = launch_state.shared().prefix_cache_disk_flag;
    const saved_mem = launch_state.shared().prefix_cache_mem_flag;
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().prefix_cache_disk_flag = saved_disk;
        launch_state.shared().prefix_cache_mem_flag = saved_mem;
    }

    // 1. `ledgerBesideLoadBytesForEnv` calls `heldPointsBill(config)` (reading live `prefix_cache_disk_flag` /
    //    `ssm_checkpoint_stride`) instead of `env`, leaking live server flags into pure BillingEnv calls.
    if (comptime @hasField(arch_registry.Tag, "qwen4")) {
        var qcfg = fixtures.qwen4RequestTestConfig();
        qcfg.max_concurrent = 4;
        const env: bills_policy.BillingEnv = .{
            .margin_bytes = 512 << 20,
            .resolve_env = .{
                .prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag },
                .prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag },
            },
        };
        launch_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
        launch_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
        launch_state.shared().ssm_checkpoint_stride = 8192;
        const clean_beside = bills_ledger.ledgerBesideLoadBytesForEnv(&qcfg, 0, env);

        // Poison ambient disk tier while `env` explicitly disables prefix cache disk.
        launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
        const poisoned_beside = bills_ledger.ledgerBesideLoadBytesForEnv(&qcfg, 0, env);
        try t.expectEqual(clean_beside, poisoned_beside);
    }

    // 2. `legacyPrefixCacheAskEnv` reads ambient `launch_state.shared().ssm_checkpoint_stride`:
    //    when ambient stride is 0, it collapses to 0 even when `env` enables RAM prefix cache.
    {
        var cfg = fixtures.qwen4RequestTestConfig();
        const env: bills_policy.BillingEnv = .{
            .resolve_env = .{
                .prefix_cache_mem_flag = prefix_policy.RamCacheAsk{ .enabled = true, .bytes = 4 << 30, .source = .flag },
                .prefix_cache_disk_flag = prefix_policy.DiskCacheAsk{ .mode = .off, .bytes = 0, .source = .flag },
            },
        };
        launch_state.shared().ssm_checkpoint_stride = 8192;
        const clean_ask = bills_policy.legacyPrefixCacheAskEnv(&cfg, env);
        try t.expect(clean_ask > 0);
        launch_state.shared().ssm_checkpoint_stride = 0;
        const poisoned_ask = bills_policy.legacyPrefixCacheAskEnv(&cfg, env);
        try t.expectEqual(clean_ask, poisoned_ask);
    }
}
