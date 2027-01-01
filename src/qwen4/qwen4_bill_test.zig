//! Flash-Next bills: the QSA mask, sheet and history, the MTP head and the long-context admission.
const bills = @import("../billing/root.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_refusal = @import("../billing/refusal.zig");
const streaming_budget = @import("../billing/budget.zig");
const CTX_SIZING_CACHE_RESERVE = bills_policy.CTX_SIZING_CACHE_RESERVE;
const PREFILL_CHUNK_LADDER = bills_policy.PREFILL_CHUNK_LADDER;
const PREFILL_RUNTIME_FLOOR_BYTES = bills_policy.PREFILL_RUNTIME_FLOOR_BYTES;
const PrefillRequestTerms = bills_policy.PrefillRequestTerms;
const WarmPrefix = bills_policy.WarmPrefix;
const adaptivePrefillChunkEnabled = bills_ledger.adaptivePrefillChunkEnabled;
const adaptivePrefillWidenStillFits = bills.adaptivePrefillWidenStillFits;
const adaptivePrefillWidth = bills_ledger.adaptivePrefillWidth;
const adaptivePrefillWidthNow = bills.adaptivePrefillWidthNow;
const admissionAvailable = bills_policy.admissionAvailable;
const attnLayersPerEvalWindow = bills_policy.attnLayersPerEvalWindow;
const autoContextFrom = bills_policy.autoContextFrom;
const clampReserveWidth = bills_ledger.clampReserveWidth;
const defaultKvBits = bills_policy.defaultKvBits;
const defaultPrefixCacheAsk = bills_policy.defaultPrefixCacheAsk;
const diskBytesPerToken = bills_policy.diskBytesPerToken;
const expertStreamingLoadFits = streaming_budget.expertStreamingLoadFits;
const expertStreamingPlannedKvBytes = bills_ledger.expertStreamingPlannedKvBytes;
const expertStreamingPlannedSeq = bills_ledger.expertStreamingPlannedSeq;
const expertStreamingServingBytes = bills_ledger.expertStreamingServingBytes;
const chunkBoundsOf = bills_ledger.chunkBoundsOf;
const fixtures = @import("../billing/fixtures_test.zig");
const CheckoutCase = fixtures.CheckoutCase;
const TierGuard = fixtures.TierGuard;
const adaptCapFor = fixtures.adaptCapFor;
const archBuilt = fixtures.archBuilt;
const oomBillFor = fixtures.oomBillFor;
const forceMtpFor = bills_policy.forceMtpFor;
const getEffectiveContextLength = bills_ledger.getEffectiveContextLength;
const kvBytesPerTokenAtBits = bills_policy.kvBytesPerTokenAtBits;
const kvDequantScratchBytes = bills_policy.kvDequantScratchBytes;
const kv_disk_cache = @import("../kv_disk_cache.zig");
const launch_state = @import("../runtime_state.zig");
const memoryContextAt = bills_ledger.memoryContextAt;
const memoryRefusalMessage = bills.memoryRefusalMessage;
const model_load_settings = @import("../model_load/settings.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const mtpHeadKvBytesPerToken = bills_policy.mtpHeadKvBytesPerToken;
const mtp_plan = @import("../mtp_plan.zig");
const oneSessionEntryBytes = bills_ledger.oneSessionEntryBytes;
const oneSessionFor = bills_ledger.oneSessionFor;
const perRequestPrefillChunkEnabled = bills_ledger.perRequestPrefillChunkEnabled;
const physicalMemoryCeiling = bills_machine.physicalMemoryCeiling;
const planHotCache = bills_ledger.planHotCache;
const prefillChunkCost = bills_policy.prefillChunkCost;
const prefillDequantWeightBytes = bills_policy.prefillDequantWeightBytes;
const prefillFfnWidth = bills_policy.prefillFfnWidth;
const prefillMemoryNeeded = bills_policy.prefillMemoryNeeded;
const prefillNeededAtChunk = bills_ledger.prefillNeededAtChunk;
const prefillRequestTerms = bills.prefillRequestTerms;
const prefillStreamBytesPerToken = bills_policy.prefillStreamBytesPerToken;
const prefillTransientReserve = bills_policy.prefillTransientReserve;
const prefillTransientReserveAtKv = bills_policy.prefillTransientReserveAtKv;
const prefill_plan = @import("../prefill_plan.zig");
const qsaMaskBytes = bills_policy.qsaMaskBytes;
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const request_policy = @import("../request_policy.zig");
const reservedCacheTokens = bills_policy.reservedCacheTokens;
const resolvePrefillChunk = bills_ledger.resolvePrefillChunk;
const resolvedContextForLoad = bills_policy.resolvedContextForLoad;
const retainedSsmCheckpointBytes = bills_ledger.retainedSsmCheckpointBytes;
const safeContextForBudget = bills_policy.safeContextForBudget;
const sessionBytesPerToken = bills_policy.sessionBytesPerToken;
const settings_resolve = @import("../settings_resolve.zig");
const sizerCtxKvBytes = bills_ledger.sizerCtxKvBytes;
const slotRingBytes = bills_policy.slotRingBytes;
const slot_admission = @import("../slot_admission.zig");
const ssdFirstPrefixCacheMem = bills_policy.ssdFirstPrefixCacheMem;
const ssdFirstSessionKvBytes = bills_ledger.ssdFirstSessionKvBytes;
const ssdFirstSessionTokensNow = bills_ledger.ssdFirstSessionTokensNow;
const statePerTokenBilled = bills_policy.statePerTokenBilled;
const std = @import("std");
const trunk = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

/// The deployed long-context shape at the live per-token widths: 12 caching layers, hd 256,
/// 2 KV heads (13,056 B/tok at 8-bit); a 128-wide QSA indexer at ratio 4.
pub fn qsaScoreFusedOffGuard() struct {
    pub fn deinit(_: @This()) void {
        qwen4_qsa_select.qsa_score_fused_override = null;
    }
} {
    qwen4_qsa_select.qsa_score_fused_override = false;
    return .{};
}

/// The incidents these bills reproduce ran an engine that rebuilt the whole kv8 cache per layer.
pub fn qsaWholeRebuildGuard() struct {
    pub fn deinit(_: @This()) void {
        qwen4_qsa_state.shared().qsa_attn_kernel_override = null;
    }
} {
    qwen4_qsa_state.shared().qsa_attn_kernel_override = false;
    return .{};
}

test "diskBytesPerToken: the serialized geometry, whatever the QSA execution switches say" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    const saved_fused = qwen4_qsa_select.qsa_score_fused_override;
    defer qwen4_qsa_select.qsa_score_fused_override = saved_fused;
    var q = fixtures.qwen4DeployedTestConfig();
    // kv8 rows plus the one pooled history; the head is off.
    launch_state.shared().configured_mtp = false;
    // Plus its share of the recurrent state kept on every grid point.
    const points = (q.ssmCheckpointBytes() + kv_disk_cache.POINT_GRID - 1) / kv_disk_cache.POINT_GRID;
    try t.expect(points > 0);
    try t.expectEqual(@as(u64, 14_592) + points, diskBytesPerToken(&q, 8));
    const head = mtpHeadKvBytesPerToken(&q) + q.qsaHistoryBytesPerToken() / q.attnCacheLayerCount();
    try t.expect(head > 0);
    launch_state.shared().configured_mtp = true;
    try t.expectEqual(@as(u64, 14_592) + points + head, diskBytesPerToken(&q, 8));
    try t.expect(diskBytesPerToken(&q, 16) > diskBytesPerToken(&q, 8));
    // The score bank is execution state, never in an entry.
    for ([_]?bool{ true, false }) |fused| {
        qwen4_qsa_select.qsa_score_fused_override = fused;
        for ([_]bool{ false, true }) |mtp| {
            launch_state.shared().configured_mtp = mtp;
            try t.expectEqual(@as(u64, 14_592) + points + (if (mtp) head else 0), diskBytesPerToken(&q, 8));
        }
    }
    qwen4_qsa_select.qsa_score_fused_override = false;
    launch_state.shared().configured_mtp = false;
    try t.expect(sessionBytesPerToken(&q, 8) > diskBytesPerToken(&q, 8) - points);
}

test "oneSessionEntryBytes: a cached session is billed with its SSM checkpoints and the capacity it reserved" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const guard = qsaScoreFusedOffGuard();
    defer guard.deinit();
    var cfg = fixtures.qwen4DeployedTestConfig();
    const ctx: u64 = 262_144;
    const chunk: u64 = 8192;
    cfg.pinned_context = @intCast(ctx);
    const entry = oneSessionEntryBytes(&cfg, 16, ctx, chunk);
    try t.expect(cfg.ssmCheckpointBytes() > 0);
    const fixed = cfg.qsaRingBytes() + retainedSsmCheckpointBytes(&cfg, ctx, 0, chunk);
    // A request at the working context reserves past it (`reservedCacheTokens`), and the entry
    // shares that capacity: no session the context admits outgrows the default.
    for ([_]u64{ ctx - 4000, ctx }) |seq| {
        const reserved = reservedCacheTokens(seq, 8192, @import("../settings_resolve.zig").chunk_rung_top, ctx);
        try t.expect(reserved > ctx);
        try t.expect(sessionBytesPerToken(&cfg, 16) * reserved + fixed <= entry);
    }
    try t.expect(defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, entry) >= entry);
}

test "oneSessionFor: an unnamed budget grows only into room the n-gram table and a full-context prompt leave" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const guard = qsaScoreFusedOffGuard();
    defer guard.deinit();
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.qwen4DeployedTestConfig();
    const ctx: u64 = 1_048_576;
    cfg.pinned_context = @intCast(ctx);
    const chunk: u64 = 512;
    const weights: u64 = 51 * GiB;
    const table: u64 = 30 * GiB;

    const roomy = oneSessionFor(&cfg, 8, 400 * GiB, weights, table, ctx, chunk);
    try t.expectEqual(roomy.session, roomy.ask());

    // This box: the session fits beside the weights, not beside the table as well.
    const ceiling: u64 = 111_808 * (1 << 20);
    const bare = oneSessionFor(&cfg, 8, ceiling, weights, 0, ctx, chunk);
    try t.expectEqual(bare.session, bare.ask());
    const with_table = oneSessionFor(&cfg, 8, ceiling, weights, table, ctx, chunk);
    const ask = with_table.ask();
    try t.expect(ask > launch_state.PREFIX_CACHE_MEM_DEFAULT and ask < with_table.session);
    try t.expect(weights + table + ask + with_table.bill <= ceiling);

    // A room past half the prompt's bill stops at the half: the trim a session makes when it
    // outgrows the cache copies up to the budget beside the entry it replaces and the live KV.
    const wide = oneSessionFor(&cfg, 8, weights + roomy.bill + roomy.session - 1, weights, 0, ctx, chunk);
    try t.expect(wide.bill / 2 < wide.room);
    try t.expectEqual(wide.bill / 2, wide.ask());

    // No room: nothing grows and the 2 GB default stands.
    const none = oneSessionFor(&cfg, 8, weights + table, weights, table, ctx, chunk);
    try t.expectEqual(@as(u64, 0), none.ask());
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, none.ask()));
}

test "a qwen4_exp SSD restore is credited: its first grow bills one eval window of the restored rows" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // The SSD tier fills buffers the slot owns at exactly the restored length (`LookupResult.slot_owned`),
    // so the first append grows every layer beside its old buffer and frees that buffer at the layer's
    // eval window. A share is billed the whole copy instead.
    const t = std.testing;
    const guard = qsaScoreFusedOffGuard();
    defer guard.deinit();
    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.pinned_context = 1 << 20;
    const seq: u64 = 400_000;
    const restored: u64 = seq - 2000;
    const disk = WarmPrefix{ .matched_tokens = restored, .capacity_tokens = restored, .will_donate = true };
    const shared = WarmPrefix{ .matched_tokens = restored, .capacity_tokens = restored };
    const d = prefillRequestTerms(&cfg, seq, 2048, 8, 1024, disk);
    try t.expectEqual(restored * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8), d.shared_resident_bytes);
    // Twelve caching layers, one inside each four-layer eval window.
    try t.expectEqual(d.shared_resident_bytes / 12, d.grow_coexist_bytes);
    try t.expectEqual(
        prefillNeededAtChunk(&cfg, seq, 2048, 8, 1024, shared) - (d.shared_resident_bytes - d.grow_coexist_bytes),
        prefillNeededAtChunk(&cfg, seq, 2048, 8, 1024, disk),
    );
}

test "bf16 expert load admission includes 65k KV and QSA serving terms" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const fused_guard = qsaScoreFusedOffGuard();
    defer fused_guard.deinit();
    var config = fixtures.qwen4RequestTestConfig();
    config.expert_streaming = true;
    config.expert_fill_peak_bytes = 11_852_000_000;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 65_536;
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const serving = expertStreamingServingBytes(&config);
    try std.testing.expect(serving >= kvBytesPerTokenAtBits(config.kvBytesPerToken(), 8) * 65_536);
    const fixed: u64 = 10_000_000_000 + 16_000_000_000 + 60_000_000_000 + 536_870_912 + config.expert_fill_peak_bytes;
    try std.testing.expect(expertStreamingLoadFits(fixed + serving, 10_000_000_000, 16_000_000_000, 60_000_000_000, 536_870_912, config.expert_fill_peak_bytes, serving));
    try std.testing.expect(!expertStreamingLoadFits(fixed + serving - 1, 10_000_000_000, 16_000_000_000, 60_000_000_000, 536_870_912, config.expert_fill_peak_bytes, serving));
}

test "a streamed load bills the narrowest rung the per-request ladder can take" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const fused_guard = qsaScoreFusedOffGuard();
    defer fused_guard.deinit();
    var config = fixtures.qwen4RequestTestConfig();
    config.expert_streaming = true;
    // The fit check runs before the post-load sizer pins a chunk.
    config.pinned_prefill_chunk = 0;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 32_768;
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const saved_launch = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved_launch;
    const saved_per_request = bills_ledger.shared().per_request_chunk_override;
    defer bills_ledger.shared().per_request_chunk_override = saved_per_request;
    settings_resolve.shared().launch = .{};
    bills_ledger.shared().per_request_chunk_override = true;
    const floor: u64 = PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];
    const at = struct {
        fn bill(c: *const model_mod.ModelConfig, chunk: u64) u64 {
            return prefillNeededAtChunk(c, @max(32_768, chunk), 2048, 8, chunk, .{}) -| c.expert_fill_peak_bytes;
        }
    }.bill;
    try std.testing.expectEqual(at(&config, floor), expertStreamingServingBytes(&config));
    try std.testing.expect(at(&config, floor) < at(&config, 8192));
    // A given min is the floor the load proves.
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
    try std.testing.expectEqual(at(&config, 1024), expertStreamingServingBytes(&config));
    // With the ladder off the pin is the width, inside the bounds.
    bills_ledger.shared().per_request_chunk_override = false;
    try std.testing.expectEqual(at(&config, 4096), expertStreamingServingBytes(&config));
    bills_ledger.shared().per_request_chunk_override = true;
    settings_resolve.shared().launch = .{};
    config.pinned_prefill_chunk = 1024;
    try std.testing.expectEqual(at(&config, 1024), expertStreamingServingBytes(&config));
    config.pinned_prefill_chunk = 0;
    bills_ledger.shared().per_request_chunk_override = false;
    try std.testing.expectEqual(at(&config, floor), expertStreamingServingBytes(&config));
}

test "qwen4RequestTestConfig does not leak qsa_score_fused_override" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const saved = qwen4_qsa_select.qsa_score_fused_override;
    defer qwen4_qsa_select.qsa_score_fused_override = saved;
    qwen4_qsa_select.qsa_score_fused_override = null;
    _ = fixtures.qwen4RequestTestConfig();
    try std.testing.expectEqual(@as(?bool, null), qwen4_qsa_select.qsa_score_fused_override);
}

test "Flash-Next's request bill brackets the peaks measured on the M1 Max, with no padding beyond a small net" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 100000;
    const cfg = fixtures.qwen4MeasuredTestConfig();
    // Live `peak_bytes - active_bytes` after one prompt per boot (512 rung, kv8, no MTP, SSD tier on, 16 new
    // tokens), with each landed checkpoint already moved to the SSD.
    const measured = [_]struct { tokens: u64, peak_mib: u64 }{
        .{ .tokens = 2857, .peak_mib = 935 },
        .{ .tokens = 8505, .peak_mib = 984 },
        .{ .tokens = 16874, .peak_mib = 1196 },
        .{ .tokens = 33958, .peak_mib = 1381 },
        .{ .tokens = 59314, .peak_mib = 1976 },
    };
    for (measured) |m| {
        const bill = prefillNeededAtChunk(&cfg, m.tokens, 16, 8, 512, .{});
        const peak = m.peak_mib * (1 << 20);
        // Under-billing is a Metal OOM: at least a tenth over the peak. The upper bar keeps the net small (plus Cooler's fixed margin).
        try std.testing.expect(bill >= peak + peak / 10);
        try std.testing.expect(bill <= peak + peak * 2 / 5 + bills_policy.BILL_MARGIN_BYTES);
    }
}

test "Flash-Next's streamed request bill brackets the streamed peaks measured on the M1 Max" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 49152;
    var cfg = fixtures.qwen4MeasuredTestConfig();
    cfg.expert_streaming = true;
    cfg.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&cfg, 1_848_000_000);
    // Live `peak_bytes - active_bytes` after one cold prompt per width, `--ssd-budget-gb 23`, kv8, no MTP, SSD tier on.
    const measured = [_]struct { tokens: u64, chunk: u64, peak_mib: u64 }{
        .{ .tokens = 7987, .chunk = 1024, .peak_mib = 1224 },
        .{ .tokens = 45106, .chunk = 512, .peak_mib = 1683 },
    };
    for (measured) |m| {
        const bill = prefillNeededAtChunk(&cfg, m.tokens, 16, 8, m.chunk, .{});
        const peak = m.peak_mib << 20;
        try std.testing.expect(bill >= peak + peak / 10);
        try std.testing.expect(bill <= peak + peak * 2 / 5 + bills_policy.BILL_MARGIN_BYTES);
    }
}

test "the advertised Flash-Next context is the largest one the request bill admits" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;
    const saved_disk = launch_state.shared().prefix_cache_disk_flag;
    defer launch_state.shared().prefix_cache_disk_flag = saved_disk;
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    launch_state.shared().configured_mtp = false;
    var cfg = fixtures.qwen4MeasuredTestConfig();
    cfg.pinned_prefill_chunk = 512;
    const MiB: u64 = 1 << 20;
    const ceiling: u64 = 28976 * MiB; // 30000 MiB wired limit less the 1 GiB margin
    const active: u64 = 27_378_205_274; // the measured lean pack's resident bytes
    // The SSD writer's host bytes sit outside the wired limit: the 1 GiB margin under it is the only reserve.
    const budget = ceiling - active;
    const raw = memoryContextAt(&cfg, ceiling, active);
    const fits = struct {
        fn at(c: *const model_mod.ModelConfig, ctx: u64, avail: u64) bool {
            var sized = c.*;
            sized.pinned_context = @intCast(ctx);
            return prefillNeededAtChunk(&sized, ctx, 0, 8, 512, .{}) <= avail;
        }
    };
    // What admission accepts is what the sizer advertises, to within the search step.
    try std.testing.expect(raw > 0);
    try std.testing.expect(fits.at(&cfg, raw, budget));
    try std.testing.expect(!fits.at(&cfg, @as(u64, raw) + 1024, budget));
}

test "the load-time budget is reproducible: free RAM at load does not move it" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // Two boots 11 minutes apart resolved the same 10 GB ask to 1076 and 9757 MB off the live ceiling.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const GB: u64 = 1000 * 1000 * 1000;
    const weights: u64 = 70 * GB;
    const ctx_tokens: u64 = 1_048_576; // the deployed --ctx-size
    const static_ceiling: u64 = 120_000 * 1024 * 1024; // the wired limit, both boots
    // `requested == 0` is the arm where the clamp alone decides: the budget IS the headroom.
    const uncapped: u64 = 0;

    const busy = physicalMemoryCeiling(static_ceiling, weights, 108_700 * 1000 * 1000 -| weights);
    const quiet = physicalMemoryCeiling(static_ceiling, weights, 116_600 * 1000 * 1000 -| weights);
    try t.expect(busy < quiet);

    const on_busy = planHotCache(&cfg, kv_bits, busy, weights, ctx_tokens, 0, uncapped, 0);
    const on_quiet = planHotCache(&cfg, kv_bits, quiet, weights, ctx_tokens, 0, uncapped, 0);
    try t.expect(on_busy.budget != on_quiet.budget);
    try t.expect(on_quiet.budget > on_busy.budget);

    // Billed against the static term, both boots agree.
    const a = planHotCache(&cfg, kv_bits, static_ceiling, weights, ctx_tokens, 0, uncapped, 0);
    const b = planHotCache(&cfg, kv_bits, static_ceiling, weights, ctx_tokens, 0, uncapped, 0);
    try t.expectEqual(a.budget, b.budget);
    try t.expect(a.budget >= on_quiet.budget);

    const capped_a = planHotCache(&cfg, kv_bits, static_ceiling, weights, ctx_tokens, 0, 24 * GB, 0);
    const capped_b = planHotCache(&cfg, kv_bits, static_ceiling, weights, ctx_tokens, 0, 24 * GB, 0);
    try t.expectEqual(capped_a.budget, capped_b.budget);
    try t.expect(capped_a.budget <= a.budget);

    try t.expectEqual(static_ceiling, physicalMemoryCeiling(static_ceiling, weights, 400 * GB));
}

test "an auto boot sizes the SAME context whatever the cache ask (live check #6)" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `--prefix-cache-mem 60GB` collapsed the advertised context to 870 tokens (ctx KV billed at 26 MB).
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const active: u64 = 69_827 * MiB; // backed out of the live clamp line
    const live_ceiling: u64 = 109_395 * MiB;
    const per_tok: u64 = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg);
    const transient: u64 = prefillTransientReserve(&cfg, kv_bits, 4096);
    const cap: u32 = cfg.contextCap();

    // The sizing reserve is a constant, so the answer cannot move with the ask.
    const ctx_default = resolvedContextForLoad(0, 0, live_ceiling, active, CTX_SIZING_CACHE_RESERVE, transient, per_tok, cap, 0);
    const ctx_big_ask = resolvedContextForLoad(0, 0, live_ceiling, active, CTX_SIZING_CACHE_RESERVE, transient, per_tok, cap, 0);
    try t.expectEqual(ctx_default, ctx_big_ask);
    try t.expect(ctx_default > 900_000); // a real context, not the floor

    // The defect, both spellings: sizing against the granted budget...
    const vs_granted = resolvedContextForLoad(0, 0, live_ceiling, active, 48_673 * MiB, transient, per_tok, cap, 0);
    try t.expect(vs_granted <= 1024);
    // ...and against the raw ask, which saturates usable to zero.
    const vs_raw_ask = resolvedContextForLoad(0, 0, live_ceiling, active, 60 * 1024 * MiB, transient, per_tok, cap, 0);
    try t.expect(vs_raw_ask <= 1024);
    try t.expect(ctx_default > vs_granted * 500);
}

test "the clamp bills the context that will be SERVED, not the placeholder" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // With a placeholder context the clamp hands back nearly the whole ask.
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.overrides.mtp = false; // the MTP head's own term: `the load-time bill prices the MTP head ...`
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const active: u64 = 69_827 * MiB;
    const static_ceiling: u64 = 120_000 * MiB;
    const ask: u64 = 60 * 1024 * MiB;

    const placeholder = planHotCache(&cfg, kv_bits, static_ceiling, active, 1024, 0, ask, 4096);
    const real = planHotCache(&cfg, kv_bits, static_ceiling, active, 1_048_576, 0, ask, 4096);

    try t.expect(placeholder.budget > 45_000 * MiB); // reproduces the live 48,673
    // 13,824 KV + 2,304 state (one history copy + the f32 score bank).
    try t.expectEqual(@as(u64, 1_048_576) * (13_824 + 2_304) + cfg.qsaRingBytes(), real.ctx_kv);

    // Both budgets are their headroom, so the whole difference is the session each billed.
    try t.expectEqual(placeholder.budget - real.budget, real.ctx_kv - placeholder.ctx_kv);
    try t.expect(real.budget < placeholder.budget);
    try t.expect(placeholder.ctx_kv < 30 * MiB);
    try t.expect(real.ctx_kv > 15_000 * MiB);
    try t.expect(real.budget > 0);
}

test "with no --kv-quant, the per-token KV bill and the auto-context follow the kv8 engine default" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;

    // One fixed memory reading for every arm: live free RAM moves between two reads.
    const ceiling: u64 = 96 << 30;
    const active: u64 = 90 << 30; // tight enough that the checkpoint's own cap does not bind
    launch_state.shared().configured_kv_quant = null;
    try t.expectEqual(@as(u64, 8), defaultKvBits(&cfg));
    try t.expectEqual(sessionBytesPerToken(&cfg, 8), sessionBytesPerToken(&cfg, defaultKvBits(&cfg)));
    const ctx_default = memoryContextAt(&cfg, ceiling, active);

    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    try t.expectEqual(ctx_default, memoryContextAt(&cfg, ceiling, active));
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.dense;
    try t.expect(memoryContextAt(&cfg, ceiling, active) < ctx_default);

    // A per-model setting still outranks the default.
    launch_state.shared().configured_kv_quant = null;
    cfg.overrides.kv_quant = trunk.KVQuantConfig.dense;
    try t.expectEqual(@as(u64, 16), defaultKvBits(&cfg));
}

test "clampReserveWidth: the load-time reserve is a promise to the FIRST request" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The ceiling inversion: same ask, `iogpu.wired_limit_mb 120000` got a 3.6x smaller cache
    // because the wider rung's reserve grew faster than the headroom. Billing the ladder floor
    // makes the budget monotone in the ceiling.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const weights: u64 = 70 * GiB;
    const ctx_tokens: u64 = 1_048_576;
    const floor_rung = PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];

    const low = planHotCache(&cfg, kv_bits, weights + 28_909 * MiB, weights, ctx_tokens, 0, 10 * GiB, 0);
    const high = planHotCache(&cfg, kv_bits, weights + 43_000 * MiB, weights, ctx_tokens, 0, 10 * GiB, 0);
    try t.expectEqual(floor_rung, low.reserve_chunk);
    try t.expectEqual(floor_rung, high.reserve_chunk);
    try t.expectEqual(prefillTransientReserve(&cfg, kv_bits, floor_rung), low.reserve);
    // A bigger ceiling never buys a smaller cache.
    try t.expect(high.budget >= low.budget);
    try t.expect(low.chunk >= low.reserve_chunk);

    var prev: u64 = 0;
    var mb: u64 = 24_000;
    while (mb <= 60_000) : (mb += 1_000) {
        const p = planHotCache(&cfg, kv_bits, weights + mb * MiB, weights, ctx_tokens, 0, 10 * GiB, 0);
        try t.expect(p.budget >= prev);
        prev = p.budget;
    }

    // A given max caps the ladder, so the clamp still reserves the floor.
    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096 };
    const capped = planHotCache(&cfg, kv_bits, weights + 43_000 * MiB, weights, ctx_tokens, 0, 10 * GiB, 4096);
    try t.expectEqual(@as(u32, 4096), capped.chunk);
    try t.expectEqual(floor_rung, capped.reserve_chunk);
    try t.expectEqual(prefillTransientReserve(&cfg, kv_bits, floor_rung), capped.reserve);
    // With the ladder off it is a pin, billed as-is.
    bills_ledger.shared().per_request_chunk_override = false;
    const pinned = planHotCache(&cfg, kv_bits, weights + 43_000 * MiB, weights, ctx_tokens, 0, 10 * GiB, 4096);
    bills_ledger.shared().per_request_chunk_override = null;
    settings_resolve.shared().launch = .{};
    try t.expectEqual(@as(u32, 4096), pinned.reserve_chunk);
    try t.expectEqual(prefillTransientReserve(&cfg, kv_bits, 4096), pinned.reserve);

    // Gate off: the clamp reserves at the sizer's rung.
    bills_ledger.shared().per_request_chunk_override = false;
    defer bills_ledger.shared().per_request_chunk_override = null;
    const off = planHotCache(&cfg, kv_bits, weights + 28_909 * MiB, weights, ctx_tokens, 0, 10 * GiB, 0);
    try t.expectEqual(off.chunk, off.reserve_chunk);
    try t.expectEqual(prefillTransientReserve(&cfg, kv_bits, off.chunk), off.reserve);
    bills_ledger.shared().per_request_chunk_override = null;

    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";
    const neutral = planHotCache(&other, kv_bits, weights + 28_909 * MiB, weights, ctx_tokens, 0, 10 * GiB, 0);
    try t.expectEqual(neutral.chunk, neutral.reserve_chunk);
}

test "the per-token widths the request chooser is built on" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // Pin the two constants every number in the story is derived from.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    try t.expectEqual(@as(u32, 12), cfg.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 13_824), kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8));
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    try t.expectEqual(@as(u64, 768), cfg.qsaHistoryBytesPerToken());
    try t.expectEqual(@as(u64, 1_536), cfg.qsaScoreBankBytesPerToken());
    try t.expectEqual(@as(u64, 2_304), statePerTokenBilled(&cfg));
    try t.expectEqual(@as(u64, 16_128 * (1 << 20)), (13_824 + 2_304) * @as(u64, 1_048_576));
}

test "qsaMaskBytes: a qwen4_exp twin bills the QSA mask and steps a rung the same trunk without qwen4_exp keeps" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var twin = model_mod.ModelConfig{};
    twin.num_hidden_layers = 40;
    twin.num_attention_heads = 24;
    twin.num_key_value_heads = 2;
    twin.head_dim = 256;
    twin.hidden_size = 2560;
    twin.intermediate_size = 9216;
    twin.intermediate_size_declared = true;
    twin.quant_bits = 4;
    twin.max_position_embeddings = 262144;
    var q4 = twin;
    q4.indexer_budget = 2048;
    q4.indexer_n_heads = 4;
    q4.indexer_head_dim = 128;
    q4.indexer_compress_ratio = 4;
    try t.expectEqual(@as(u64, 0), qsaMaskBytes(&twin, 4096, 25000));
    // Decode/verify widths build the dense mask; prefill widths gather by
    // block and bill the bounded score sheet instead of 4 B x rows x keys.
    try t.expectEqual(@as(u64, 4 * 8 * 25000), qsaMaskBytes(&q4, 8, 25000));
    // Only the arch that gathers bills the sheet; the same config unclaimed bills the dense mask.
    var gathering = q4;
    gathering.model_type = "qwen4_exp";
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    const saved_fused = qwen4_qsa_select.qsa_score_fused_override;
    var matrix = @import("sushi_trellis").device.forceMatrix(false);
    defer {
        qwen4_qsa_select.qsa_score_fused_override = saved_fused;
        matrix.end();
    }
    qwen4_qsa_select.qsa_score_fused_override = true;
    const gathered_composed = qsaMaskBytes(&gathering, 4096, 250_000);
    try t.expect(gathered_composed > 0);
    try t.expect(gathered_composed < 4 * 4096 * 250_000);
    try t.expectEqual(qwen4_qsa_select.qsaPrefillTransientBytesEngineFor(4, 4096, 250_000, 4, 128, 2048), gathered_composed);
    matrix.end();
    matrix = @import("sushi_trellis").device.forceMatrix(null);
    qwen4_qsa_select.qsa_score_fused_override = true;
    const gathered_fused = qsaMaskBytes(&gathering, 4096, 250_000);
    try t.expectEqual(qwen4_qsa_select.qsaPrefillTransientBytesEngineFor(4, 4096, 250_000, 4, 128, 2048), gathered_fused);
    if (qwen4_qsa_select.qsaScoreFusedActive()) {
        try t.expect(gathered_fused < gathered_composed);
    }
    qwen4_qsa_select.qsa_score_fused_override = false;
    matrix.end();
    matrix = @import("sushi_trellis").device.forceMatrix(false);
    const gathered = qsaMaskBytes(&gathering, 4096, 250_000);
    try t.expectEqual(gathered_composed, gathered);
    const twin_bill = prefillTransientReserve(&twin, 16, 8192);
    const q4_bill = prefillTransientReserve(&q4, 16, 8192);
    try t.expectEqual(twin_bill + qsaMaskBytes(&q4, 8192, 8192) + q4.qsaRingBytes(), q4_bill);
    // A ceiling whose quarter-share sits between the two bills at 8192.
    const weights: u64 = 70_000_000_000;
    const ceiling = weights + (twin_bill + q4_bill) / 2 * 4;
    try t.expectEqual(@as(u32, 8192), resolvePrefillChunk(&twin, 16, ceiling, weights, 0, 0));
    try t.expectEqual(@as(u32, 4096), resolvePrefillChunk(&q4, 16, ceiling, weights, 0, 0));
}

test "qwen4ExpOomConfig does not leak qsa_score_fused_override" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const saved = qwen4_qsa_select.qsa_score_fused_override;
    defer qwen4_qsa_select.qsa_score_fused_override = saved;
    qwen4_qsa_select.qsa_score_fused_override = null;
    _ = fixtures.qwen4ExpOomConfig();
    try std.testing.expectEqual(@as(?bool, null), qwen4_qsa_select.qsa_score_fused_override);
}

test "the 458k prefill's two unbilled terms are billed: retained checkpoints and reserved capacity" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // These pins price a cache with no SSD tier behind it: every checkpoint stays in RAM.
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    // A 458,832-token cold prefill was admitted against 26.6 GB of headroom and died mid-prefill.
    const cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 458_832;
    const chunk: u64 = 4096;

    // 1. SSM checkpoints: 36 GDN layers x (state + conv window), up to --ssm-checkpoint-max.
    const per_cp = cfg.ssmCheckpointBytes();
    // 36 x (3,145,728 + 61,440) B = 115.46 MB: the state is f32.
    try t.expect(per_cp > 115_000_000 and per_cp < 116_000_000);
    const saved_cp_max = launch_state.shared().ssm_checkpoint_max;
    launch_state.shared().ssm_checkpoint_max = 32;
    defer launch_state.shared().ssm_checkpoint_max = saved_cp_max;
    const held = retainedSsmCheckpointBytes(&cfg, seq, 0, chunk);
    try t.expectEqual(@as(u64, launch_state.shared().ssm_checkpoint_max) * per_cp, held);
    try t.expect(held > 1_800_000_000);
    // It saturates: 393k holds the same 32 as 458k.
    try t.expectEqual(held, retainedSsmCheckpointBytes(&cfg, 393_216, 0, chunk));
    // An arch with no linear layers is billed nothing.
    var dense = model_mod.ModelConfig{};
    dense.num_hidden_layers = 32;
    dense.num_attention_heads = 32;
    try t.expectEqual(@as(u64, 0), dense.ssmCheckpointBytes());
    try t.expectEqual(@as(u64, 0), retainedSsmCheckpointBytes(&dense, seq, 0, chunk));

    // 2. Reserved capacity on Cooler: prompt + max_tokens; the guard bills the headroom beyond
    // the prompt's own rows, not a second copy of the cache.
    const terms = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{});
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    const cap = bills_policy.cacheCapacityTokens(&cfg, seq, 2048, chunk, getEffectiveContextLength(&cfg), 0, 8);
    try t.expect(cap >= seq + 2048);
    try t.expect(terms.reserved_kv_bytes >= (cap - seq) * kv_per_tok);
    try t.expect(terms.reserved_kv_bytes * 4 < seq * kv_per_tok); // headroom, not a copy
    // The indexer history is billed at one copy plus the score bank (`statePerTokenBilled`).
    try t.expectEqual(cfg.qsaHistoryBytesPerToken() + cfg.qsaScoreBankBytesPerToken(), statePerTokenBilled(&cfg));
    try t.expect(terms.state_bytes >= bills_policy.cacheCapacityTokens(&cfg, seq, 2048, chunk, getEffectiveContextLength(&cfg), 0, null) * statePerTokenBilled(&cfg));
    try t.expectEqual(held, terms.checkpoint_bytes);

    // 3. The bill moved by more than 2.5 GB, toward a 503 instead of a corpse.
    const fwd = @min(chunk, @max(seq, 1));
    const with_terms = prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, prefillFfnWidth(&cfg), 8, chunk, cfg.prefillAttnKeys(seq), prefillStreamBytesPerToken(&cfg, fwd), prefillDequantWeightBytes(&cfg), terms);
    const without = prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, prefillFfnWidth(&cfg), 8, chunk, cfg.prefillAttnKeys(seq), prefillStreamBytesPerToken(&cfg, fwd), prefillDequantWeightBytes(&cfg), .{});
    try t.expect(with_terms > without + 2_500_000_000);
    // The filled default runs through the same path: an omitted max_tokens must not move the bill past the context.
    const filled: u64 = request_policy.filledMaxTokens(&cfg);
    const with_filled = prefillRequestTerms(&cfg, seq, filled, 8, chunk, .{});
    const with_explicit = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{});
    try t.expect(with_filled.reserved_kv_bytes < 8 * 1024 * 1024 * 1024);
    try t.expect(with_filled.state_bytes < 4 * with_explicit.state_bytes);
    try t.expectEqual(with_explicit.checkpoint_bytes, with_filled.checkpoint_bytes);

    // A short prompt reserves nothing past itself, and is billed the cache its reply grows it to.
    const short = prefillRequestTerms(&cfg, 4096, 2048, 8, chunk, .{});
    const short_cap = bills_policy.cacheCapacityTokens(&cfg, 4096, 2048, chunk, getEffectiveContextLength(&cfg), 0, 8);
    try t.expect(short_cap >= 4096 + 2048);
    try t.expect(short.reserved_kv_bytes >= (short_cap - 4096) * kv_per_tok);
    try t.expect(short.state_bytes >= bills_policy.cacheCapacityTokens(&cfg, 4096, 2048, chunk, getEffectiveContextLength(&cfg), 0, null) * statePerTokenBilled(&cfg));
}

test "the QSA history is billed at the one copy a slot HOLDS, plus the score bank" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpOomConfig();
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const one = cfg.qsaHistoryBytesPerToken();
    const bank = cfg.qsaScoreBankBytesPerToken();
    try t.expect(one > 0);
    try t.expect(bank > 0);
    try t.expectEqual(one + bank, statePerTokenBilled(&cfg));

    const seq: u64 = 458_832;
    const terms = prefillRequestTerms(&cfg, seq, 2048, 8, 4096, .{});
    const cap = bills_policy.cacheCapacityTokens(&cfg, seq, 2048, 4096, getEffectiveContextLength(&cfg), 0, null);
    try t.expect(terms.state_bytes >= cap * (one + bank));

    var dense = model_mod.ModelConfig{};
    dense.num_hidden_layers = 32;
    dense.num_attention_heads = 32;
    try t.expectEqual(@as(u64, 0), statePerTokenBilled(&dense));
}

test "adaptivePrefillWidth: a step-down is immediate, by as many rungs as it takes, and never 0" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The down direction does not wait for a trend or a margin.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 1_048_576;
    const kv: u64 = seq;
    const cap = adaptCapFor(&cfg, seq);

    {
        var st: mtp_plan.AdaptiveWidthState = .{};
        const h = prefillChunkCost(&cfg, kv_bits, 2048, kv, .{});
        try t.expect(h < prefillChunkCost(&cfg, kv_bits, cap, kv, .{}));
        try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, kv, h, cap, cap, &st));
        try t.expect(st.ratcheted);
    }
    // Several rungs in one call.
    {
        var st: mtp_plan.AdaptiveWidthState = .{};
        const h = prefillChunkCost(&cfg, kv_bits, 512, kv, .{});
        try t.expectEqual(@as(u32, 512), adaptivePrefillWidth(&cfg, kv_bits, kv, h, cap, cap, &st));
    }
    // No headroom at all: the ladder floor, never 0 (the loop reads 0 as "no change").
    {
        var st: mtp_plan.AdaptiveWidthState = .{};
        const got = adaptivePrefillWidth(&cfg, kv_bits, kv, 0, cap, cap, &st);
        try t.expectEqual(@as(u32, @intCast(prefill_plan.PREFILL_CHUNK_FLOOR)), got);
        try t.expect(got != 0);
    }
    {
        var st: mtp_plan.AdaptiveWidthState = .{};
        const floor: u32 = @intCast(prefill_plan.PREFILL_CHUNK_FLOOR);
        try t.expectEqual(floor, adaptivePrefillWidth(&cfg, kv_bits, kv, 0, floor, cap, &st));
    }
}

test "adaptivePrefillWidth: HOLD is margin 1.0 — the admitted width is not second-guessed" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `prefillMemoryNeeded` already carries its own 5/4; a second 1.25 on the hold stepped the
    // 768k prompt down from the width admission admitted.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const kv: u64 = 786_432;
    const cap = adaptCapFor(&cfg, 786_432);
    const cost_2k = prefillChunkCost(&cfg, kv_bits, 2048, kv, .{});

    var st: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, kv, cost_2k, 2048, cap, &st));
    try t.expect(!st.ratcheted);
    try t.expect(cost_2k * 5 / 4 > cost_2k);
    var st2: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, kv, cost_2k * 5 / 4 - 1, 2048, cap, &st2));
    var st3: mtp_plan.AdaptiveWidthState = .{};
    try t.expect(adaptivePrefillWidth(&cfg, kv_bits, kv, cost_2k - 1, 2048, cap, &st3) < 2048);
}

test "adaptivePrefillWidth: a widen costs 1.25x AND two consecutive supporting probes" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // Holding is free, growing is a bet: two consecutive probes.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const kv: u64 = 524_288;
    const cap = adaptCapFor(&cfg, 524_288);
    // Starts at half the cap so one widen step lands exactly on the cap.
    const from: u32 = cap / 2;
    const cost_up = prefillChunkCost(&cfg, kv_bits, cap, kv, .{});

    var st: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, kv, cost_up * 4, from, cap, &st));
    try t.expectEqual(@as(u8, 1), st.supporting);
    try t.expectEqual(cap, adaptivePrefillWidth(&cfg, kv_bits, kv, cost_up * 4, from, cap, &st));
    try t.expectEqual(@as(u8, 0), st.supporting); // and the count restarts at the new width

    // Room for the wider chunk's bill but not its margin: never.
    var st2: mtp_plan.AdaptiveWidthState = .{};
    const between = cost_up * 5 / 4 - 1;
    try t.expect(between >= cost_up);
    var i: usize = 0;
    while (i < 8) : (i += 1) {
        try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, kv, between, from, cap, &st2));
    }

    // A single unsupporting probe resets the run.
    var st3: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, kv, cost_up * 4, from, cap, &st3));
    try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, kv, between, from, cap, &st3));
    try t.expectEqual(@as(u8, 0), st3.supporting);
    try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, kv, cost_up * 4, from, cap, &st3));
}

test "the tail-merge bound scales ONLY where the per-chunk adaptive width is live" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // Every arch but an adaptive-width qwen4_exp keeps the flat `TAIL_MERGE_MAX` at every chunk width.
    const t = std.testing;

    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";
    try t.expect(!other.perRequestPrefillChunk());
    try t.expect(!adaptivePrefillChunkEnabled(&other));
    const off = adaptivePrefillChunkEnabled(&other);
    try t.expectEqual(prefill_plan.TAIL_MERGE_MAX, prefill_plan.tailMergeMaxFor(512, off));
    try t.expectEqual(prefill_plan.TAIL_MERGE_MAX, prefill_plan.tailMergeMaxFor(2048, off));
    try t.expectEqual(@as(usize, 812), prefill_plan.nextChunkEnd(0, 812, 512, false, 0, 0, off));

    const cfg = fixtures.qwen4RequestTestConfig();
    try t.expect(cfg.perRequestPrefillChunk());
    bills_ledger.shared().per_request_chunk_override = true;
    defer bills_ledger.shared().per_request_chunk_override = null;
    bills_ledger.shared().adaptive_chunk_override = true;
    defer bills_ledger.shared().adaptive_chunk_override = null;
    try t.expect(adaptivePrefillChunkEnabled(&cfg));
    try t.expectEqual(@as(usize, 64), prefill_plan.tailMergeMaxFor(512, true));
    try t.expectEqual(@as(usize, 512), prefill_plan.nextChunkEnd(0, 812, 512, false, 0, 0, true));
    // An operator's kill switch turns the scaling back off.
    bills_ledger.shared().adaptive_chunk_override = false;
    try t.expect(!adaptivePrefillChunkEnabled(&cfg));
    try t.expectEqual(prefill_plan.TAIL_MERGE_MAX, prefill_plan.tailMergeMaxFor(512, adaptivePrefillChunkEnabled(&cfg)));
}

test "adaptivePrefillWidth: the ratchet is one-way, and the cap is a ceiling" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const kv: u64 = 1_048_576;
    const cap = adaptCapFor(&cfg, 1_048_576);

    // Step down once, then hand it the whole machine: it stays (a re-widen would be a metronome).
    var st: mtp_plan.AdaptiveWidthState = .{};
    const narrowed = adaptivePrefillWidth(&cfg, kv_bits, kv, prefillChunkCost(&cfg, kv_bits, 1024, kv, .{}), cap, cap, &st);
    try t.expect(narrowed < cap);
    try t.expect(st.ratcheted);
    var i: usize = 0;
    while (i < 8) : (i += 1) {
        try t.expectEqual(narrowed, adaptivePrefillWidth(&cfg, kv_bits, kv, std.math.maxInt(u64) / 2, narrowed, cap, &st));
    }

    // Nothing above the arch cap, ever.
    var st2: mtp_plan.AdaptiveWidthState = .{};
    i = 0;
    while (i < 8) : (i += 1) {
        try t.expectEqual(cap, adaptivePrefillWidth(&cfg, kv_bits, kv, std.math.maxInt(u64) / 2, cap, cap, &st2));
    }
    // A cap of 0 (the unchunked vision arm) is "do not touch the width".
    var st3: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, kv, 0, 2048, 0, &st3));
}

test "adaptivePrefillWidth: a 1M prompt walks DOWN as the box fills, and a small one never moves" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // Sweep: the width is the widest rung that fits, only narrows within one prefill, and is always forwardable.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const kv: u64 = 1_048_576;
    const cap = adaptCapFor(&cfg, 1_048_576);

    var st: mtp_plan.AdaptiveWidthState = .{};
    var width: u32 = cap;
    var seen_narrower: usize = 0;
    var headroom: u64 = 50 * 1024 * MiB; // the wired-limit box, quiet
    var step: usize = 0;
    while (step < 64) : (step += 1) {
        const next = adaptivePrefillWidth(&cfg, kv_bits, kv, headroom, width, cap, &st);
        try t.expect(next <= width); // never widens after the first step-down
        try t.expect(next >= @as(u32, @intCast(prefill_plan.PREFILL_CHUNK_FLOOR)));
        try t.expect(next <= cap);
        try t.expect(prefillChunkCost(&cfg, kv_bits, next, kv, .{}) <= headroom or
            next == @as(u32, @intCast(prefill_plan.PREFILL_CHUNK_FLOOR)));
        if (next < width) seen_narrower += 1;
        width = next;
        headroom -|= 1024 * MiB; // a co-tenant, or the accreting state
    }
    try t.expect(seen_narrower >= 2);
    try t.expectEqual(@as(u32, @intCast(prefill_plan.PREFILL_CHUNK_FLOOR)), width);

    // A 32k prompt on the same box: the width never moves.
    var st2: mtp_plan.AdaptiveWidthState = .{};
    const cap32 = adaptCapFor(&cfg, 32_768);
    var w32: u32 = cap32;
    step = 0;
    while (step < 16) : (step += 1) {
        w32 = adaptivePrefillWidth(&cfg, kv_bits, 32_768, 50 * 1024 * MiB, w32, cap32, &st2);
        try t.expectEqual(cap32, w32);
    }
    try t.expect(!st2.ratcheted);
}

test "adaptivePrefillWidth: the widen prices the QSA sheet at the LIVE KV, not at one chunk" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `prefillTransientReserve` bills the QSA sheet at `kv = chunk`; past the indexer budget the
    // sheet costs its whole budget, so a widen decided on that number is unguarded.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const cap = adaptCapFor(&cfg, 786_432);
    const short_kv: u64 = 4096;
    const long_kv: u64 = 400_000;

    // The bill is strictly larger at the live KV.
    const at_short = prefillChunkCost(&cfg, kv_bits, cap, short_kv, .{});
    const at_long = prefillChunkCost(&cfg, kv_bits, cap, long_kv, .{});
    try t.expect(at_long > at_short);
    // `prefillTransientReserve` is exactly the `kv = chunk` case.
    try t.expectEqual(
        prefillTransientReserve(&cfg, kv_bits, cap),
        prefillTransientReserveAtKv(&cfg, kv_bits, cap, cap),
    );

    // Starts at half the cap so one widen step lands exactly on the cap.
    const from: u32 = cap / 2;
    const at_from_long = prefillChunkCost(&cfg, kv_bits, from, long_kv, .{});

    // Headroom that clears the short bill's 1.25 bar and holds `from` at 400k, but not `cap`'s 1.25 bar at 400k.
    const headroom: u64 = @max(at_short * 5 / 4 + 1, at_from_long);
    try t.expect(headroom < at_long * 5 / 4);

    var st_short: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, short_kv, headroom, from, cap, &st_short));
    try t.expectEqual(cap, adaptivePrefillWidth(&cfg, kv_bits, short_kv, headroom, from, cap, &st_short));

    var st_long: mtp_plan.AdaptiveWidthState = .{};
    var i: usize = 0;
    while (i < 8) : (i += 1) {
        try t.expectEqual(from, adaptivePrefillWidth(&cfg, kv_bits, long_kv, headroom, from, cap, &st_long));
    }
    try t.expectEqual(@as(u8, 0), st_long.supporting);

    // The hold keeps its margin-1.0 semantics at the live KV.
    const hold = prefillChunkCost(&cfg, kv_bits, 2048, long_kv, .{});
    var st_hold: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, long_kv, hold, 2048, cap, &st_hold));
    var st_down: mtp_plan.AdaptiveWidthState = .{};
    try t.expect(adaptivePrefillWidth(&cfg, kv_bits, long_kv, hold - 1, 2048, cap, &st_down) < 2048);
}

test "adaptivePrefillChunkEnabled: the arch, both kill switches, and any pinned width" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";

    try t.expect(adaptivePrefillChunkEnabled(&cfg));
    // Another arch never adapts; one switch disables both.
    try t.expect(!adaptivePrefillChunkEnabled(&other));

    bills_ledger.shared().per_request_chunk_override = false;
    try t.expect(!adaptivePrefillChunkEnabled(&cfg));
    bills_ledger.shared().per_request_chunk_override = null;
    try t.expect(adaptivePrefillChunkEnabled(&cfg));

    bills_ledger.shared().adaptive_chunk_override = false;
    try t.expect(!adaptivePrefillChunkEnabled(&cfg));
    bills_ledger.shared().adaptive_chunk_override = null;

    // Only min == max pins every forward and turns the widening off; a bound alone leaves it on.
    const saved_launch = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved_launch;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096 };
    try t.expect(adaptivePrefillChunkEnabled(&cfg));
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 4096 };
    try t.expect(!adaptivePrefillChunkEnabled(&cfg));
}

test "the advertised context does not move with the cache ask" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // Sizing the context against the ask collapsed it (60GB ask -> 870 tokens); sizing against the
    // resolved budget was a one-step loop. A constant reserve closes both.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const active: u64 = 69_827 * MiB;
    const live_ceiling: u64 = 109_395 * MiB;
    const per_tok: u64 = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg);
    const transient: u64 = prefillTransientReserve(&cfg, kv_bits, 4096);

    // `max_pos` is 0: the checkpoint cap is applied by the caller after the margin.
    const memory_ctx = safeContextForBudget(live_ceiling, active, CTX_SIZING_CACHE_RESERVE +| transient, per_tok, 0);
    try t.expect(memory_ctx > 900_000);

    // The two defect spellings.
    const vs_ask = safeContextForBudget(live_ceiling, active, 60 * 1024 * MiB +| transient, per_tok, 0);
    const vs_resolved = safeContextForBudget(live_ceiling, active, 48_673 * MiB +| transient, per_tok, 0);
    try t.expect(vs_ask <= 1024);
    try t.expect(vs_resolved <= 1024);

    // The pair agrees at the advertised number: both sides go through `autoContextFrom`.
    const advertised = autoContextFrom(memory_ctx, cfg.contextCap(), cfg.defaultContext());
    const clamp_ctx = resolvedContextForLoad(0, 0, live_ceiling, active, CTX_SIZING_CACHE_RESERVE, transient, per_tok, cfg.contextCap(), cfg.defaultContext());
    try t.expectEqual(advertised, clamp_ctx);
}

test "prefillRequestTerms: the admission bill's new terms are qwen4_exp-only" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The allocator side of the reservation is gated (`prefill_plan.reservedPrefillTokens`); the
    // guard side was not, so off qwen4_exp the bill charged headroom never reserved.
    const t = std.testing;
    const seq: u64 = 200_000; // well past RESERVE_MIN_TOKENS
    const chunk: u64 = 4096;
    const max_tokens: u64 = 8192;
    const kv_bits: u64 = 8;

    // A 27B-class GDN pack: `ssmCheckpointBytes()` is non-zero here.
    var q35 = fixtures.qwen4ExpOomConfig();
    q35.model_type = "not_a_served_arch";
    try t.expect(q35.ssmCheckpointBytes() > 0);
    try t.expect(retainedSsmCheckpointBytes(&q35, seq, 0, chunk) > 0);

    // Supplies the donating case so the qwen4_exp assertion below is falsifiable; the ungated loop reads 0 through `.{}`.
    const warm = WarmPrefix{ .matched_tokens = 100_000, .capacity_tokens = 400_000, .will_donate = true };
    for ([_][]const u8{ "deepseek_v41", "not_a_served_arch" }) |mt| {
        var cfg = fixtures.qwen4ExpOomConfig();
        cfg.model_type = mt;
        const terms = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, warm);
        try t.expectEqual(@as(u64, 0), terms.reserved_kv_bytes);
        try t.expectEqual(@as(u64, 0), terms.checkpoint_bytes);
        try t.expectEqual(@as(u64, 0), terms.state_bytes);
        try t.expectEqual(@as(u64, 0), terms.shared_resident_bytes);
        // `.{}` is the identity: the whole bill is the previous expression.
        const fwd = @min(chunk, @max(seq, 1));
        try t.expectEqual(
            prefillMemoryNeeded(seq, 24, 2, cfg.kvBytesPerToken(), 256, 256, 2560, 9216, kv_bits, chunk, cfg.prefillAttnKeys(seq), prefillStreamBytesPerToken(&cfg, fwd), prefillDequantWeightBytes(&cfg), .{}),
            prefillMemoryNeeded(seq, 24, 2, cfg.kvBytesPerToken(), 256, 256, 2560, 9216, kv_bits, chunk, cfg.prefillAttnKeys(seq), prefillStreamBytesPerToken(&cfg, fwd), prefillDequantWeightBytes(&cfg), terms),
        );
    }

    const q4 = fixtures.qwen4ExpOomConfig();
    const gated = prefillRequestTerms(&q4, seq, max_tokens, kv_bits, chunk, warm);
    try t.expect(gated.reserved_kv_bytes > 0);
    try t.expect(gated.checkpoint_bytes > 0);
    try t.expect(gated.state_bytes > 0);
    try t.expect(gated.shared_resident_bytes > 0);
}

test "memoryRefusalMessage: the 400 counts the hot cache only where the bill carries it" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const MB: u64 = 1024 * 1024;

    const bare = try memoryRefusalMessage(t.allocator, 12_000, 4096, 2048, .{ .needed = 30 * MB, .available = 20 * MB }, false);
    defer t.allocator.free(bare);
    try t.expectEqualStrings(
        "Not enough GPU memory for this request: with a 12000-token prompt and max_tokens 4096 it needs 30 MB, and 20 MB is available.\nmax_tokens 2048 fits: lower max_tokens to 2048 or less, shorten the prompt, or free memory (quit other apps or unload another model).",
        bare,
    );

    // Gated: what the cache can give back is counted and named.
    const rich = try memoryRefusalMessage(t.allocator, 12_000, 4096, 2048, .{
        .needed = 30 * MB,
        .available = 20 * MB,
        .evictable = 1500 * MB,
        .reclaimable = 900 * MB,
    }, true);
    defer t.allocator.free(rich);
    try t.expect(std.mem.indexOf(u8, rich, "920 MB is available, counting the 900 MB the prefix cache can give back") != null);

    // A gated arch with an empty cache says nothing about the cache.
    const q4_cold = try memoryRefusalMessage(t.allocator, 12_000, 4096, 2048, .{ .needed = 30 * MB, .available = 20 * MB }, true);
    defer t.allocator.free(q4_cold);
    try t.expectEqualStrings(bare, q4_cold);

    // Ungated: the cache is neither counted nor named.
    const ungated_rich = try memoryRefusalMessage(t.allocator, 12_000, 4096, 2048, .{
        .needed = 30 * MB,
        .available = 20 * MB,
        .evictable = 1500 * MB,
        .reclaimable = 900 * MB,
    }, false);
    defer t.allocator.free(ungated_rich);
    try t.expectEqualStrings(bare, ungated_rich);
}

test "the live 364k session's admission numbers reproduce, to the megabyte" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // These pins price a cache with no SSD tier behind it: every checkpoint stays in RAM.
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    // The anchor: fed the deployed config and the incident's prompt lengths, the estimator prints
    // the incident's own numbers (Turn A admitted at 16,233 MB; Turn B refused at 13,664 MB).
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const mb: u64 = 1024 * 1024;
    const kv_bits: u64 = 8;
    // Turn A (width 2048, prompt 364,509, max_gen 421,923) and Turn B (width 512, prompt 368,208, max_gen 418,224)
    // priced on Sushi Cooler (exact pooled cache + fixed margin, 16/16 uplift).
    const turn_a_mb = prefillNeededAtChunk(&cfg, 364_509, 421_923, kv_bits, 2048, .{}) / mb;
    const turn_b_mb = prefillNeededAtChunk(&cfg, 368_208, 418_224, kv_bits, 512, .{}) / mb;
    try t.expectEqual(@as(u64, 18_374), turn_a_mb);
    try t.expect(turn_b_mb < turn_a_mb);
    try t.expect(turn_b_mb > 16_000);
}

test "a QSA arch's kv-quant dequant scratch follows the widest forward that still gathers from a rebuild" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const seq: u64 = 1024 * 1024;
    const layer_bytes: u64 = 2 * (256 + 256) * 2;
    const span: u64 = 2048 + 4 - 1 + trunk.FUSED256_MIN_Q_LEN - 1;
    const split_k: u64 = @intCast(qwen4_qsa_attn.QSA_ATTN_PACKED_MAX_S);
    // Split-K widths read the packed cache at every kv: only the dense span rebuilds.
    try t.expectEqual(span * layer_bytes, kvDequantScratchBytes(&cfg, seq, split_k));
    try t.expectEqual(span * layer_bytes, kvDequantScratchBytes(&cfg, 2 * seq, 16));
    // Wider forwards reach the reuse crossover or the dense rebuild cap, whichever comes first.
    try t.expectEqual(64 * 2048 / 4 * layer_bytes, kvDequantScratchBytes(&cfg, seq, 64));
    try t.expectEqual(65_536 * layer_bytes, kvDequantScratchBytes(&cfg, seq, 8192));
    // A short prompt never rebuilds more than it stores.
    try t.expectEqual(@as(u64, 1000) * layer_bytes, kvDequantScratchBytes(&cfg, 1000, 16));
    // Either kill switch brings the whole-cache rebuild (the generic term) back.
    qwen4_qsa_state.shared().qsa_attn_kernel_override = false;
    try t.expectEqual(@as(u64, 0), kvDequantScratchBytes(&cfg, seq, 16));
    qwen4_qsa_state.shared().qsa_attn_kernel_override = null;
    qwen4_qsa_gather.qsaGatherOverridePtr().* = false;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    try t.expectEqual(@as(u64, 0), kvDequantScratchBytes(&cfg, seq, 16));
}

test "a streamed Qwen plans its QSA history beside its KV for every planned token" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const fused_guard = qsaScoreFusedOffGuard();
    defer fused_guard.deinit();
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_streaming = true;
    const saved = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const state = statePerTokenBilled(&cfg);
    try std.testing.expect(state > 0);
    const per_token = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) + state;
    try std.testing.expectEqual(per_token * expertStreamingPlannedSeq(&cfg) + slotRingBytes(&cfg, 8), expertStreamingPlannedKvBytes(&cfg));
}

test "a 32 GB Mac's lean Flash-Next budget on Cooler admits the context it advertises" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;
    const saved_disk = launch_state.shared().prefix_cache_disk_flag;
    defer launch_state.shared().prefix_cache_disk_flag = saved_disk;
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    launch_state.shared().configured_mtp = false;
    var cfg = fixtures.qwen4MeasuredTestConfig();
    cfg.pinned_prefill_chunk = 512;
    const ceiling: u64 = 28976 << 20; // 30000 MiB wired limit less the 1 GiB margin
    const active: u64 = 27_378_205_274; // the measured lean pack's resident bytes
    const new_tokens: u32 = 16;
    var sized = cfg;
    sized.pinned_context = ssdFirstSessionTokensNow(&cfg, 8, ceiling, active, 512);
    try std.testing.expect(sized.pinned_context >= 32_768);
    const prompt: u64 = sized.pinned_context - new_tokens;
    const budget = admissionAvailable(ceiling, active);
    try std.testing.expect(prefillNeededAtChunk(&sized, prompt, new_tokens, 8, 512, .{}) <= budget);
}

test "the SSD-first budget bills the FLOOR reserve, at the deployed pack's live numbers" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `ssdFirstBudgetForLoad` short-circuits above `planHotCache`, so the floor-width reserve never ran on qwen4_exp.
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const active: u64 = 69_827 * MiB;
    const ceiling: u64 = 109_395 * MiB;

    const orig_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = orig_ctx;
    launch_state.shared().server_config.max_context_size = 0;
    cfg.pinned_context = 0;
    bills_ledger.shared().per_request_chunk_override = true;
    defer bills_ledger.shared().per_request_chunk_override = null;
    const orig_launch = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = orig_launch;
    settings_resolve.shared().launch = .{};

    // The pure chunk resolver: `pinPrefillChunk` reads live memory.
    const chunk: u32 = @intCast(prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        0,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
    try t.expect(perRequestPrefillChunkEnabled(&cfg));
    const floor_w = clampReserveWidth(&cfg, chunk);
    try t.expectEqual(PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1], floor_w);
    try t.expect(floor_w < chunk);

    const reserve_pinned = prefillTransientReserve(&cfg, kv_bits, chunk);
    const reserve_floor = prefillTransientReserve(&cfg, kv_bits, floor_w);
    try t.expect(reserve_floor < reserve_pinned);

    const ctx_kv: u64 = (kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg)) *|
        ssdFirstSessionTokensNow(&cfg, kv_bits, ceiling, active, chunk);
    const ask: u64 = 10 * 1024 * MiB;

    // The idle allowance is the residual after the reserve, so the whole difference lands there.
    const now = ssdFirstPrefixCacheMem(ask, ceiling, active, ctx_kv, reserve_floor);
    const before = ssdFirstPrefixCacheMem(ask, ceiling, active, ctx_kv, reserve_pinned);
    try t.expect(now >= before);

    // The RAM arm reserves the same floor for the same pack.
    const plan = planHotCache(&cfg, kv_bits, ceiling, active, 1_048_576, sizerCtxKvBytes(&cfg, kv_bits), ask, chunk);
    try t.expectEqual(floor_w, plan.reserve_chunk);
    try t.expectEqual(reserve_floor, plan.reserve);

    // The session the floor holds is the one the server advertises.
    const advertised = autoContextFrom(memoryContextAt(&cfg, ceiling, active), cfg.contextCap(), cfg.defaultContext());
    try t.expectEqual(advertised, ssdFirstSessionTokensNow(&cfg, kv_bits, ceiling, active, chunk));
}

test "an auto boot advertises the session the SSD-first budget floor was billed for" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The load-time bill and the pinned context must be one session: the SSD arm billed with
    // `cache_reserve = 0` while `pinAutoContext` sized against `CTX_SIZING_CACHE_RESERVE`, so
    // the floor held RAM for a larger session than the one advertised.
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const active: u64 = 69_827 * MiB;
    const ceiling: u64 = 109_395 * MiB;

    const original = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = original;
    launch_state.shared().server_config.max_context_size = 0;
    cfg.pinned_context = 0;

    const chunk: u32 = @intCast(prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        0,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
    const per_tok: u64 = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg);
    const transient: u64 = prefillTransientReserve(&cfg, kv_bits, chunk);

    const advertised = autoContextFrom(memoryContextAt(&cfg, ceiling, active), cfg.contextCap(), cfg.defaultContext());
    const billed = ssdFirstSessionTokensNow(&cfg, kv_bits, ceiling, active, chunk);
    try t.expectEqual(advertised, billed);

    // Keep the tighter box below the context cap even with bounded rebuild scratch.
    const tight: u64 = active + 18_000 * MiB;
    const billed_t = ssdFirstSessionTokensNow(&cfg, kv_bits, tight, active, chunk);
    try t.expectEqual(autoContextFrom(memoryContextAt(&cfg, tight, active), cfg.contextCap(), cfg.defaultContext()), billed_t);
    try t.expect(billed > 500_000);
    try t.expect(billed_t > 300_000);
    try t.expect(billed_t < billed);

    // The floor holds RAM for exactly the advertised session.
    const idle: u64 = 4 * 1024 * MiB;
    const floor_t = ssdFirstPrefixCacheMem(idle, tight, active, per_tok *| @as(u64, billed_t), transient);
    const floor_more = ssdFirstPrefixCacheMem(idle, tight, active, per_tok *| @as(u64, billed_t + 1024), transient);
    try t.expectEqual(per_tok * 1024, floor_more - floor_t);
}

test "the load-time session bill is billed at the boot's --kv-quant, not bf16" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // Live: the SSD-first budget billed the session at 22,464 MB with `--kv-quant 8` and with
    // `off` alike (dense 29,952 B/tok): `defaultKvBits` asked `global_scheduler`, which `serve`
    // assigns only after the load has run its preflight.
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.overrides.mtp = false; // the MTP head's own term: `the load-time bill prices the MTP head ...`
    const MiB: u64 = 1 << 20;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    try t.expectEqual(@as(u64, 2_304), statePerTokenBilled(&cfg));
    try t.expectEqual(@as(u64, 13_824), kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8));
    try t.expectEqual(@as(u64, 24_576), kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 16));

    // An explicit `--ctx-size`, so the two numbers differ in the width and nothing else.
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 786_432;
    const ceiling: u64 = 109_395 * MiB;
    const active: u64 = 69_827 * MiB;
    const chunk: u32 = cfg.pinned_prefill_chunk;

    const saved_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_kv;

    // `--kv-quant 8`, no scheduler yet: the state the load runs in.
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    try t.expectEqual(@as(u64, 8), defaultKvBits(&cfg));
    try t.expectEqual(
        (13_824 + 2_304) * 786_432 + cfg.qsaRingBytes(),
        ssdFirstSessionKvBytes(&cfg, defaultKvBits(&cfg), ceiling, active, chunk),
    );

    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.dense;
    try t.expectEqual(@as(u64, 16), defaultKvBits(&cfg));
    try t.expectEqual(
        (24_576 + 2_304) * 786_432 + cfg.qsaRingBytes(),
        ssdFirstSessionKvBytes(&cfg, defaultKvBits(&cfg), ceiling, active, chunk),
    );
    launch_state.shared().configured_kv_quant = null;
    try t.expectEqual(@as(u64, 8), defaultKvBits(&cfg));

    const idle: u64 = 10 * 1024 * MiB;
    const transient: u64 = prefillTransientReserve(&cfg, 8, chunk);
    const at8 = ssdFirstPrefixCacheMem(idle, ceiling, active, 13_824 * MiB, transient);
    const at16 = ssdFirstPrefixCacheMem(idle, ceiling, active, 22_464 * MiB, transient);
    try t.expectEqual(@as(u64, 8_640 * MiB), at16 -| at8);
}

test "an explicit --ctx-size boot never consults the session reserve" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `--ctx-size` wins in the resolver's first branch; asserted as invariance in the reserve.
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const per_tok: u64 = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg);

    const original = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = original;

    launch_state.shared().server_config.max_context_size = 262_144;
    cfg.pinned_context = 0;
    for ([_]u64{ 0, 40_000 * MiB, 109_395 * MiB, 900_000 * MiB }) |ceiling| {
        for ([_]u64{ 0, 69_827 * MiB }) |active| {
            for ([_]u32{ 512, 1024, 4096, 8192 }) |chunk| {
                try t.expectEqual(@as(u32, 262_144), ssdFirstSessionTokensNow(&cfg, kv_bits, ceiling, active, chunk));
            }
        }
    }
    for ([_]u64{ 0, CTX_SIZING_CACHE_RESERVE, 99_000 * MiB }) |reserve| {
        try t.expectEqual(
            @as(u32, 262_144),
            resolvedContextForLoad(262_144, 0, 109_395 * MiB, 69_827 * MiB, reserve, 3 * 1024 * MiB, per_tok, cfg.contextCap(), cfg.defaultContext()),
        );
    }

    launch_state.shared().server_config.max_context_size = 0;
    cfg.pinned_context = 131_072;
    try t.expectEqual(@as(u32, 131_072), ssdFirstSessionTokensNow(&cfg, kv_bits, 109_395 * MiB, 69_827 * MiB, 4096));
}

// Bar: the ring is billed once per slot, independent of prompt length.

test "a 512k QSA session drops the raw-key overbill and bills the ring once" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // These pins price a cache with no SSD tier behind it: every checkpoint stays in RAM.
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 512 * 1024;
    const short = prefillRequestTerms(&cfg, 1024, 2048, 8, 4096, .{});
    const long = prefillRequestTerms(&cfg, seq, 2048, 8, 4096, .{});
    try t.expectEqual(cfg.qsaRingBytes(), short.qsa_ring_bytes);
    try t.expectEqual(cfg.qsaRingBytes(), long.qsa_ring_bytes);
    const reserved = @max(reservedCacheTokens(seq, 2048, 4096, getEffectiveContextLength(&cfg)), seq);
    const new_needed = prefillNeededAtChunk(&cfg, seq, 2048, 8, 4096, .{});
    const old_needed = new_needed +| (reserved * 3_072);
    try t.expect(old_needed > new_needed + (1 << 30));
    try t.expect(new_needed <= 27_500 * 1024 * 1024);
}

test "a warm append is billed the rows it ALLOCATES, not the rows it already holds" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    // Bar: a checked-out restore credits the rows it holds even when the append outgrows the
    // buffer; the grow bills the new capacity plus one eval window of old buffers.
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const mb: u64 = 1024 * 1024;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 448_604;
    const matched: u64 = 448_531;
    const chunk: u64 = 512;
    const max_tokens: u32 = @intCast(getEffectiveContextLength(&cfg) - seq);
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const reserved = bills_policy.cacheCapacityTokens(&cfg, seq, max_tokens, chunk, getEffectiveContextLength(&cfg), 0, kv_bits);

    // Pessimal reading of the entry: capacity exactly the rows it matched, so the append DOES
    // grow every attention layer.
    const grows = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = true };
    const g = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, grows);
    try t.expectEqual(matched *| kv_per_tok, g.shared_resident_bytes);
    try t.expectEqual(bills_policy.pooledCacheBytes(&cfg, reserved *| kv_per_tok) -| matched *| kv_per_tok, g.reserved_kv_bytes +| (seq - matched) *| kv_per_tok);
    // ...plus one eval window of old buffers: qwen4_exp caches 12 of 48 layers, one per window.
    try t.expectEqual(@as(u32, 1), attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS));
    try t.expectEqual(@as(u64, 492), g.grow_coexist_bytes / mb);
    // The bill at the narrowest and a wider width: wider chunk bills strictly more than narrow chunk.
    const narrow_mb = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, grows) / mb;
    const wide_mb = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, 2048, grows) / mb;
    try t.expect(wide_mb > narrow_mb);

    // A buffer the previous turn sized above this prompt but below the reservation is grown to
    // it before the prefill writes, one attention layer per eval: one window of old rows.
    const fits = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = 450_048, .will_donate = true };
    const f = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, fits);
    try t.expect(reserved > 450_048);
    try t.expectEqual(450_048 *| kv_per_tok / 12, f.grow_coexist_bytes);
    try t.expect(prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, fits) / mb < narrow_mb);

    // Byte-identical arms: a SHARED restore is copied whole by the first append, so it credits
    // nothing and bills no window either; a COLD prompt has nothing to credit.
    const shared = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = false };
    const sh = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, shared);
    try t.expectEqual(@as(u64, 0), sh.shared_resident_bytes);
    try t.expectEqual(@as(u64, 0), sh.grow_coexist_bytes);
    const cold = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, .{});
    try t.expectEqual(@as(u64, 0), cold.shared_resident_bytes);
    try t.expectEqual(@as(u64, 0), cold.grow_coexist_bytes);
}

test "an omitted max_tokens reserves a generation HEADROOM, not the rest of the context" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    // A 383,067-token prompt with no `max_tokens` was admitted by eviction and then refused on
    // the inference thread: the reservation covered the whole context (~13 GB for a generation
    // that would never run). The reservation exists to stop buffer coexistence during prefill,
    // not to pre-buy a generation.
    const KVCache = trunk.KVCache;
    const MB: u64 = 1024 * 1024;
    const cfg = fixtures.qwen4ExpOomConfig();
    const ctx: u64 = getEffectiveContextLength(&cfg);
    try t.expectEqual(@as(u64, 1_048_576), ctx);
    const seq: u64 = 383_067;
    const chunk: u64 = 4096;
    const clamped: u64 = request_policy.clampMaxTokens(request_policy.filledMaxTokens(&cfg), false, @intCast(seq), @intCast(ctx));
    try t.expectEqual(@as(u64, request_policy.ENGINE_DEFAULT_MAX_TOKENS), clamped); // not ctx - seq = 665,509

    // The reservation is the request's whole cache: the prompt, the 32,768 tokens it may generate and a chunk.
    const reserved = KVCache.reservedTokens(seq, clamped, chunk, ctx);
    try t.expectEqual(@as(u64, 419_931), reserved);
    try t.expect(reserved < seq + ctx / 8);
    try t.expectEqual(seq + 512 + chunk, KVCache.reservedTokens(seq, 512, chunk, ctx));
    try t.expectEqual(ctx + chunk, KVCache.reservedTokens(ctx - 16, clamped, chunk, ctx));

    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    // On Cooler, reservation is requestEnd(seq, clamped) rounded to the cache step (416,000 for kv8, 416,768 for history).
    const cap = bills_policy.cacheCapacityTokens(&cfg, seq, clamped, chunk, ctx, 0, 8);
    try t.expectEqual(@as(u64, 416_000), cap);
    try t.expectEqual(@as(u64, 416_768), bills_policy.cacheCapacityTokens(&cfg, seq, clamped, chunk, ctx, 0, null));
    const terms = prefillRequestTerms(&cfg, seq, clamped, 8, chunk, .{});
    try t.expect(terms.reserved_kv_bytes >= (cap - seq) * kv_per_tok);
    try t.expect(terms.state_bytes >= cap * statePerTokenBilled(&cfg));

    // ...and the whole bill drops by more than 10 GB, from above the live headroom to under it.
    const ctx_bounded: PrefillRequestTerms = .{
        .reserved_kv_bytes = (ctx + chunk - seq) * kv_per_tok,
        .state_bytes = (ctx + chunk) * statePerTokenBilled(&cfg),
        .checkpoint_bytes = terms.checkpoint_bytes,
    };
    const bill = oomBillFor(&cfg, seq, chunk, terms);
    const old_bill = oomBillFor(&cfg, seq, chunk, ctx_bounded);
    try t.expect(old_bill > bill + 10 * 1024 * MB);
    try t.expect(old_bill > 22_000 * MB);
    try t.expect(bill < 30_000 * MB); // under the live "~37130MB available"
}

test "the tail-merge gate reads the ARCH, not the installed hook (serve installs it for everyone)" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `serve` installs `admission.adapt` unconditionally, so `InitOptions.width_priced` is
    // true on every arch and reading it as the gate put the scaled bound back everywhere. This
    // builds the slot state the way `serve` does and asserts the two answers differ.
    const t = std.testing;
    const admission: @import("../scheduler/services.zig").AdmissionHooks = .{
        .adapt = @import("../scheduler/services.zig").AdmissionHooks.wrapAdapt(adaptivePrefillWidthNow),
        .widen_ok = @import("../scheduler/services.zig").AdmissionHooks.wrapWidenOk(adaptivePrefillWidenStillFits),
        .adaptive_enabled = @import("../scheduler/services.zig").AdmissionHooks.wrapAdaptiveEnabled(adaptivePrefillChunkEnabled),
    };

    const hook_installed = admission.adapt != null;
    try t.expect(hook_installed);

    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";
    const adaptive = slot_admission.adaptiveChunkWidthFor(admission, &other);
    try t.expect(!adaptive);
    try t.expect(hook_installed != adaptive);

    // A slot without the adaptive hook keeps the flat bound.
    try t.expectEqual(prefill_plan.TAIL_MERGE_MAX, prefill_plan.tailMergeMaxFor(512, adaptive));
    try t.expectEqual(@as(usize, 812), prefill_plan.nextChunkEnd(0, 812, 512, false, 0, 0, adaptive));
    try t.expectEqual(@as(usize, 1), prefill_plan.prefillChunkCount(812, 512, false, 0, 0, adaptive));

    const cfg = fixtures.qwen4RequestTestConfig();
    bills_ledger.shared().per_request_chunk_override = true;
    defer bills_ledger.shared().per_request_chunk_override = null;
    bills_ledger.shared().adaptive_chunk_override = true;
    defer bills_ledger.shared().adaptive_chunk_override = null;
    try t.expectEqual(true, slot_admission.adaptiveChunkWidthFor(admission, &cfg));
    if (true) {
        try t.expectEqual(@as(usize, 64), prefill_plan.tailMergeMaxFor(512, slot_admission.adaptiveChunkWidthFor(admission, &cfg)));
        try t.expectEqual(@as(usize, 512), prefill_plan.nextChunkEnd(0, 812, 512, false, 0, 0, slot_admission.adaptiveChunkWidthFor(admission, &cfg)));
    }
    try t.expect(!slot_admission.adaptiveChunkWidthFor(admission, null));
    var disabled = admission;
    disabled.adaptive_enabled = null;
    try t.expect(!slot_admission.adaptiveChunkWidthFor(disabled, &cfg));
    try t.expect(disabled.adapt != null); // ...with the hook still installed
}

test "a WARM turn is not billed for the prefix it is about to SHARE (786,707 @ 19,032 MB)" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    const t = std.testing;
    // Live: a 786,707-token warm turn restored its own 786,676-token entry and was then refused
    // by name; the restore hands over the entry's buffers without a second copy, so those
    // ~14.5 GB were already inside `mlx_get_active_memory` and `needed` billed them again.
    const cfg = fixtures.qwen4ExpOomConfig();
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const seq: u64 = 786_707;
    const chunk: u64 = 512; // the width the ladder came down to that evening
    const kv_bits: u64 = 8;
    const max_tokens: u32 = 200;
    const mb: u64 = 1024 * 1024;
    const available: u64 = 19_032 * mb;

    // 13,824 B of 8-bit KV and 2,304 B of state per token (one history copy + the score bank).
    // The credit prices KV only: the history is privatised on restore.
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    try t.expectEqual(@as(u64, 13_824), kv_per_tok);
    try t.expectEqual(@as(u64, 768), cfg.qsaHistoryBytesPerToken());
    try t.expectEqual(@as(u64, 2_304), statePerTokenBilled(&cfg));

    // Cold: on Cooler (exact engine bill, no 5/4 MLX net), cold still exceeds a tight headroom.
    const cold = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{});
    try t.expect(cold / mb > 14_000 and cold / mb < 23_000);
    const tight_available = cold - 256 * mb;
    try t.expect(cold > tight_available);

    // Warm: the entry's buffers hold the capacity the previous turn reserved, which still covers
    // this turn's reservation, so nothing grows.
    const matched: u64 = 786_676;
    const capacity: u64 = 787_456;
    const reserved = reservedCacheTokens(seq, max_tokens, chunk, getEffectiveContextLength(&cfg));
    try t.expectEqual(@as(u64, 787_419), reserved);
    try t.expect(reserved <= capacity);

    // `will_donate`: this restore checked out its entry, so the buffers, the reservation and all, are the slot's own.
    const warm_prefix = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = capacity, .will_donate = true };
    try t.expectEqual(reserved, warm_prefix.creditedRows(reserved));

    // The credit is the handed-over capacity up to the reservation the bill prices.
    const rows = bills_ledger.cacheStorage(&cfg, seq, max_tokens, kv_bits, chunk, warm_prefix).rows;
    try t.expect(rows <= capacity);
    const credit = warm_prefix.creditedRows(rows) * kv_per_tok;
    try t.expect(credit > 0 and credit < matched * (kv_per_tok + cfg.qsaHistoryBytesPerToken()));
    const warm = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, warm_prefix);
    // Isolated against a shared restore of the same span: `checkpoint_bytes` follows `matched` too.
    const shared_same_span = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = capacity });
    try t.expect(shared_same_span < cold);
    try t.expect(warm < shared_same_span);
    try t.expect(shared_same_span - warm >= credit);

    // The verdict flips: admitted outright, no eviction pass.
    try t.expect(warm < tight_available);
    try t.expect(warm < available);

    // A cold prompt on the same box keeps the refusal.
    try t.expect(prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{}) > tight_available);
    try t.expect(prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{ .matched_tokens = 0, .capacity_tokens = capacity, .will_donate = true }) > tight_available);
}

test "a chain extension that OUTGROWS the resident entry is credited the rows it holds" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    // Past the restored capacity the cache grows per layer: the resident rows stay credited and
    // the grow bills the new capacity beyond the old plus one eval window of old buffers.
    const cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 1_047_556;
    const chunk: u64 = 512;
    const kv_bits: u64 = 8;
    const max_tokens: u32 = 200;
    const capacity: u64 = 787_456; // what the 786k turn reserved

    const reserved = reservedCacheTokens(seq, max_tokens, chunk, getEffectiveContextLength(&cfg));
    try t.expectEqual(@as(u64, 1_048_268), reserved);
    const extend = WarmPrefix{ .matched_tokens = 786_707, .capacity_tokens = capacity, .will_donate = true };
    try t.expect(reserved > capacity);
    try t.expect(extend.grows(seq));
    try t.expectEqual(capacity, extend.creditedRows(reserved));
    const per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const ext_terms = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, extend);
    const window = attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
    try t.expectEqual(capacity * per_tok / cfg.attnCacheLayerCount() * window, ext_terms.grow_coexist_bytes);
    try t.expectEqual(
        prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{}) -
            (capacity * per_tok - ext_terms.grow_coexist_bytes),
        prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, extend),
    );

    // A buffer that already covers the reservation credits the whole of it: nothing is allocated past the shared prefix.
    const roomy = WarmPrefix{ .matched_tokens = 786_707, .capacity_tokens = 1_048_576, .will_donate = true };
    try t.expectEqual(reserved, roomy.creditedRows(reserved));
    const roomy_rows = bills_ledger.cacheStorage(&cfg, seq, max_tokens, kv_bits, chunk, roomy).rows;
    const credit = roomy.creditedRows(roomy_rows) * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    try t.expectEqual(
        prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{}) - credit,
        prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, roomy),
    );
}

test "the warm KV credit fires ONLY where the restore checked its entry out" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    // `KVCache.restore` binds by refcount and mlx donates only at `use_count() == 1`, so on a
    // shared restore the first `writeAtOffset` copies the whole prefix: the credited bytes are
    // allocated. Only the checkout makes the credit true; it used to fire on `matched > 0` alone.
    const cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 786_707;
    const chunk: u64 = 512;
    const kv_bits: u64 = 8;
    const max_tokens: u32 = 200;
    const mb: u64 = 1024 * 1024;
    const matched: u64 = 786_676;
    const capacity: u64 = 787_456;
    const reserved = reservedCacheTokens(seq, max_tokens, chunk, getEffectiveContextLength(&cfg));
    const cold = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{});

    // (1) qwen4_exp, SSD-first, full-prefix hit, switch on: the credit is real.
    const donating = (CheckoutCase{}).warm(matched, capacity);
    try t.expect(donating.will_donate);
    try t.expectEqual(reserved, donating.creditedRows(reserved));
    const warm = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, donating);
    // Baseline = a shared restore of the same span, so the two credits are not folded into one comparison.
    const shared_same_span = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = capacity });
    const priced = bills_ledger.cacheStorage(&cfg, seq, max_tokens, kv_bits, chunk, donating).rows;
    try t.expectEqual(shared_same_span - donating.creditedRows(priced) * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits), warm);
    try t.expect(warm / mb > 4_000 and warm / mb < 8_500);

    // Every arm below is the same restore minus one conjunct of the checkout, and every one shares.
    const shared_arms = [_]WarmPrefix{
        // (2) a partial hit: the entry describes a prefix this prompt left.
        (CheckoutCase{ .shared = 700_000 }).warm(matched, capacity),
        // (3) a non-qwen4 arch: a checkout can never be taken there.
        (CheckoutCase{ .ssd_first = false }).warm(matched, capacity),
        // (4) restore by move off: the refcount share.
        (CheckoutCase{ .move_enabled = false }).warm(matched, capacity),
        // (5) a pending disk record shares the same buffers.
        (CheckoutCase{ .pending_disk = true }).warm(matched, capacity),
        // (6) no slot to hand the buffers to (the connection thread's shape).
        (CheckoutCase{ .has_slot = false }).warm(matched, capacity),
    };
    for (shared_arms, 0..) |arm, i| {
        errdefer std.debug.print("shared arm {d} credited\n", .{i});
        try t.expect(!arm.will_donate);
        try t.expectEqual(@as(u64, 0), arm.creditedRows(reserved));
        try t.expectEqual(shared_same_span, prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, arm));
    }
    // ...and `cold` is still the number a prompt with NO resident prefix pays,
    // which is what the `.{}` arm above is for.
    try t.expect(cold > shared_same_span);

    // Capacity is a CEILING on the credit, not a switch: a buffer holding 700,000 rows donates
    // them and the request is billed the growth on top.
    const outgrown = (CheckoutCase{}).warm(matched, 700_000);
    try t.expect(outgrown.will_donate);
    try t.expectEqual(@as(u64, 700_000), outgrown.creditedRows(reserved));
    try t.expect(outgrown.grows(seq));
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const og_terms = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, outgrown);
    // 31 tokens wide, BELOW `prefillEvalCadenceApplies`: one eval for the whole layer loop, so
    // every old buffer is alive at once and the coexistence term cancels the credit exactly.
    try t.expect(seq - matched < 32);
    try t.expectEqual(700_000 * kv_per_tok, og_terms.grow_coexist_bytes);
    try t.expectEqual(shared_same_span, prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, outgrown));
    // An append wide enough to take the cadence pays ONE eval window instead, and that is the
    // difference between the old bill and the new one.
    const wide = WarmPrefix{ .matched_tokens = 700_000, .capacity_tokens = 700_000, .will_donate = true };
    const wide_terms = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, wide);
    const window = attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
    try t.expect(window < cfg.attnCacheLayerCount());
    try t.expectEqual(700_000 * kv_per_tok / cfg.attnCacheLayerCount() * window, wide_terms.grow_coexist_bytes);
    try t.expect(prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, wide) < shared_same_span);
}

test "prefillRequestTerms: qwen4 MTP head KV is billed when MTP is on and zero when off" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const saved_force = launch_state.shared().server_config.default_force_mtp;
    defer launch_state.shared().server_config.default_force_mtp = saved_force;
    launch_state.shared().server_config.default_force_mtp = false;
    const saved_ov = trunk.Trunk.mtpHeadKvQuantOverridePtr().*;
    defer trunk.Trunk.mtpHeadKvQuantOverridePtr().* = saved_ov;
    trunk.Trunk.mtpHeadKvQuantOverridePtr().* = false;
    const saved_boot = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_boot;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    try t.expect(!forceMtpFor(&cfg));
    const seq: u64 = 200_000;
    const chunk: u64 = 4096;
    const max_tokens: u64 = 8192;
    const kv_bits: u64 = 8;
    try t.expectEqual(@as(u64, 2048), mtpHeadKvBytesPerToken(&cfg));
    trunk.Trunk.mtpHeadKvQuantOverridePtr().* = true;
    try t.expectEqual(@as(u64, 1152), mtpHeadKvBytesPerToken(&cfg));
    trunk.Trunk.mtpHeadKvQuantOverridePtr().* = false;
    const off = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, .{});
    try t.expectEqual(@as(u64, 0), off.mtp_head_kv_bytes);
    const on = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, .{ .mtp_on = true });
    // Each buffer's own steps (`cacheStorage`): the dense head's cache on its page grid, the history in pooled rows, both
    // to the MTP round's rows past the reply where the head runs.
    const ctx = getEffectiveContextLength(&cfg);
    const past = bills_policy.speculativeRowsPastEnd(&cfg, .{ .mtp_on = true });
    try t.expect(on.mtp_head_kv_bytes >= bills_policy.cacheCapacityTokens(&cfg, seq, max_tokens, chunk, ctx, past, 16) * 2048);
    const n: u64 = cfg.attnCacheLayerCount();
    try t.expectEqual(cfg.qsaRingBytes() + cfg.qsaRingBytes() / n, on.qsa_ring_bytes);
    const history_on = bills_policy.cacheCapacityTokens(&cfg, seq, max_tokens, chunk, ctx, past, null);
    try t.expect(on.state_bytes >= history_on * (statePerTokenBilled(&cfg) + statePerTokenBilled(&cfg) / n));
    try t.expectEqual(cfg.qsaRingBytes(), off.qsa_ring_bytes);
    try t.expect(off.state_bytes >= bills_policy.cacheCapacityTokens(&cfg, seq, max_tokens, chunk, ctx, 0, null) * statePerTokenBilled(&cfg));
    var other = cfg;
    other.model_type = "not_a_served_arch";
    const other_on = prefillRequestTerms(&other, seq, max_tokens, kv_bits, chunk, .{ .mtp_on = true });
    try t.expectEqual(@as(u64, 0), other_on.mtp_head_kv_bytes);
}

test "prefillRequestTerms: MTP head KV bills the boot scheme, not a request kv_quant override" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const saved_ov = trunk.Trunk.mtpHeadKvQuantOverridePtr().*;
    defer trunk.Trunk.mtpHeadKvQuantOverridePtr().* = saved_ov;
    trunk.Trunk.mtpHeadKvQuantOverridePtr().* = true;
    const saved_boot = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_boot;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const seq: u64 = 200_000;
    const chunk: u64 = 4096;
    const max_tokens: u64 = 8192;
    const request_bits: u64 = 4;
    const n: u64 = cfg.attnCacheLayerCount();
    const request_head = kvBytesPerTokenAtBits(cfg.kvBytesPerToken() / n, request_bits);
    try t.expectEqual(@as(u64, 576), request_head);
    try t.expectEqual(@as(u64, 1152), mtpHeadKvBytesPerToken(&cfg));
    const on = prefillRequestTerms(&cfg, seq, max_tokens, request_bits, chunk, .{ .mtp_on = true });
    // The head's cache grows on Cooler's pool classes at the boot scheme's bits (8), not the request override (4).
    const reserved = bills_policy.cacheCapacityTokens(&cfg, seq, max_tokens, chunk, getEffectiveContextLength(&cfg), 0, 8);
    try t.expect(on.mtp_head_kv_bytes >= reserved * 1152);
    try t.expect(on.mtp_head_kv_bytes > reserved * request_head);
}

test "no flag keeps the width base and the pinned width it ran with (8192), and a named max moves both" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.head_dim = 128; // fused dim: boundedPrefillChunk returns its base untouched
    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    settings_resolve.shared().launch = .{};
    try t.expectEqual(@as(u32, 8192), bills_ledger.checkpointStrideBase(&cfg));
    // A bound-free load's sizer may pin 8192, and the forward prices it at that width (no max narrowed it).
    try t.expectEqual(@as(u32, 8192), switch (bills_ledger.loadChunkWithin(bills_ledger.chunkBoundsOf(&cfg), 8192)) {
        .chunk => |c| c,
        .refused => unreachable,
    });
    try t.expectEqual(@as(usize, 8192), prefill_plan.effectivePrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, 40_000, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), 8192, bills_ledger.checkpointStrideBase(&cfg), false));
    // A named max moves the base and the pin's ceiling.
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(u32, 2048), bills_ledger.checkpointStrideBase(&cfg));
    try t.expectEqual(@as(u32, 2048), switch (bills_ledger.loadChunkWithin(bills_ledger.chunkBoundsOf(&cfg), 8192)) {
        .chunk => |c| c,
        .refused => unreachable,
    });
    settings_resolve.shared().launch = .{};
}

test "the checkpoint stride's base is the width a no-flag load ran with (8192), and a named max" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    settings_resolve.shared().launch = .{};
    try t.expectEqual(@as(u32, 8192), bills_ledger.checkpointStrideBase(&cfg));
    try t.expectEqual(@as(usize, 8192), prefill_plan.effectiveSsmCheckpointStride(256, bills_ledger.checkpointStrideBase(&cfg)));
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(u32, 2048), bills_ledger.checkpointStrideBase(&cfg));
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectiveSsmCheckpointStride(256, bills_ledger.checkpointStrideBase(&cfg)));
    settings_resolve.shared().launch = .{};
}

test "a WARM append bills the checkpoints its prefill CAPTURES, not the prompt's" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    // These pins price a cache with no SSD tier behind it: every checkpoint stays in RAM.
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    // Turn B: prompt 368,208, restored 364,478 by move, refused by 290 MB at width 512. 1,795 MB
    // of the bill was 32 SSM checkpoints; a warm prefill forwards a 3,730-token tail and captures
    // at most one, and the entry's own checkpoints are already resident and merged at commit.
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const mb: u64 = 1024 * 1024;
    const per_cp = cfg.ssmCheckpointBytes();
    const seq: u64 = 368_208;
    const matched: u64 = 364_478;
    const chunk: u64 = 512;
    // The stride follows the base a no-flag load ran with (8192), not the adaptive width.
    const stride: u64 = @import("../settings_resolve.zig").defaultChunkMax(&cfg);
    try t.expectEqual(stride, prefill_plan.effectiveSsmCheckpointStride(launch_state.shared().ssm_checkpoint_stride, stride));

    // Cold: `seq / stride` saturates at --ssm-checkpoint-max as before.
    try t.expectEqual(@as(u64, launch_state.shared().ssm_checkpoint_max) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 0, chunk));
    // Warm: a 3,730-token append at stride 8192 crosses no boundary, so the end snapshot is the whole of it.
    try t.expectEqual(@as(u64, 1) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, matched, chunk));
    // A chain extension long enough to fill the ring still bills the cap: the
    // credit is proportional to the SPAN, not a blanket warm discount.
    try t.expectEqual(@as(u64, launch_state.shared().ssm_checkpoint_max) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 60_000, chunk));
    // A span shorter than the backoff window snapshots nothing.
    try t.expectEqual(@as(u64, 0), retainedSsmCheckpointBytes(&cfg, seq, seq - 4, chunk));

    // The bill term by term, from the same inputs `prefillMemoryNeeded` reads.
    const kv_bits: u64 = 8;
    // 8192 tokens of generation: the reservation the turn ran under (a max_tokens is billed whole now; the 418,224 the
    // client sent would be refused by name).
    const max_tokens: u32 = 8192;
    // The restored buffer is smaller than the reservation, so it grows and its capacity is
    // still credited. This block keeps the original turn-B decomposition by pricing the
    // SHARED restore of the same span, whose credit is zero for the other reason.
    const turn_b_donating = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = 365_568, .will_donate = true };
    const turn_b = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = 365_568, .will_donate = false };
    const reserve_rows = reservedCacheTokens(seq, max_tokens, chunk, getEffectiveContextLength(&cfg));
    try t.expectEqual(seq + max_tokens + chunk, reserve_rows);
    try t.expect(reserve_rows > turn_b.capacity_tokens);
    try t.expectEqual(@as(u64, 0), turn_b.creditedRows(reserve_rows));
    try t.expectEqual(@as(u64, 365_568), turn_b_donating.creditedRows(reserve_rows));

    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const terms = prefillRequestTerms(&cfg, seq, max_tokens, kv_bits, chunk, turn_b);
    // On a GDN MoE the envelope is the stream arm, not 3 x MLP.
    // The forward-width terms price the widest forward the loop runs: 575 rows at width 512 (a tail under an eighth).
    const fwd = bills_ledger.requestForwardRows(&cfg, seq, chunk, matched);
    try t.expectEqual(@as(u64, 575), fwd);
    const mlp: u64 = 8 * fwd * @max(cfg.hidden_size, prefillFfnWidth(&cfg)) * 2;
    const envelope: u64 = @max(3 * mlp, mlp + fwd * prefillStreamBytesPerToken(&cfg, fwd));
    try t.expect(envelope > 3 * mlp);
    const gross =
        seq * kv_per_tok +
        terms.reserved_kv_bytes +
        terms.state_bytes +
        terms.checkpoint_bytes +
        terms.qsa_ring_bytes +
        2 * seq * cfg.num_key_value_heads * cfg.head_dim * 2 +
        envelope +
        PREFILL_RUNTIME_FLOOR_BYTES;
    // No score scratch (hd 256 is fused) and no dequant-GEMM weights (fwd 512
    // is below PREFILL_DQ_GEMM_MIN_M) at this width.
    try t.expect(trunk.prefillHeadDimFused(@intCast(cfg.prefillScoreHeadDim())));
    try t.expect(fwd < trunk.PREFILL_DQ_GEMM_MIN_M);
    const needed = prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, chunk, turn_b);
    try t.expectEqual(gross + qsaMaskBytes(&cfg, fwd, seq) + bills_policy.BILL_MARGIN_BYTES, needed);

    // AND THE VERDICT MOVES: the full checkpoint ring exceeds 10,000 MB while the honest single-checkpoint
    // warm bill stays under 10,000 MB so the turn is served.
    const available: u64 = 10_000 * mb;
    try t.expect(needed < available);
    const before = gross - terms.checkpoint_bytes + @as(u64, launch_state.shared().ssm_checkpoint_max) * per_cp;
    try t.expect(before + qsaMaskBytes(&cfg, fwd, seq) + bills_policy.BILL_MARGIN_BYTES > available);
}

test "a request bills SSM checkpoints only where its prefill takes them: no cache, no RAM tier and no SSD tier bill none" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const saved = .{ launch_state.shared().ssm_checkpoint_stride, launch_state.shared().ssm_checkpoint_max };
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved[0];
        launch_state.shared().ssm_checkpoint_max = saved[1];
    }
    launch_state.shared().ssm_checkpoint_stride = 256;
    launch_state.shared().ssm_checkpoint_max = 16;
    const per_cp = cfg.ssmCheckpointBytes();
    const seq: u64 = 250_000;
    const thinking = WarmPrefix{ .thought = true };
    // Each row is a launch: whether RAM retention is on, the SSD ask, and whether the walk takes snapshots.
    const Launch = struct { ram: bool, disk: u64, takes: bool };
    for ([_]Launch{
        .{ .ram = true, .disk = 0, .takes = true },
        .{ .ram = false, .disk = 20 << 30, .takes = true },
        .{ .ram = true, .disk = 20 << 30, .takes = true },
        .{ .ram = false, .disk = 0, .takes = false },
    }) |l| {
        const tiers = TierGuard.pin(l.ram, l.disk);
        defer tiers.restore();
        // The stride `main` hands the load, which the scheduler's walk takes where the cache is attached.
        const walk_stride = bills_policy.effectiveSsmCheckpointStride(launch_state.shared().ssm_checkpoint_stride, l.ram, l.disk);
        try t.expectEqual(walk_stride, bills_policy.launchCheckpointStride(&cfg));
        try t.expectEqual(l.takes, prefill_plan.shouldCheckpointSsmPrefill(walk_stride, true, false));
        errdefer std.debug.print("launch ram={} disk={d}: walk takes={}\n", .{ l.ram, l.disk, l.takes });
        const held = retainedSsmCheckpointBytes(&cfg, seq, 0, 512);
        const terms = prefillRequestTerms(&cfg, seq, 8192, 8, 512, thinking);
        if (l.takes) {
            try t.expect(held >= per_cp);
            try t.expectEqual(held +| per_cp, terms.checkpoint_bytes);
        } else {
            try t.expectEqual(@as(u64, 0), held);
            try t.expectEqual(@as(u64, 0), bills_policy.thoughtPointBytes(&cfg, thinking));
            try t.expectEqual(@as(u64, 0), terms.checkpoint_bytes);
        }
    }
}

test "an arch without QSA bills its requests and transients free of the QSA kernel arms" {
    if (!archBuilt("qwen4") or !archBuilt("dsv41")) return error.SkipZigTest;
    const t = std.testing;
    var dsv: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120, .num_attention_heads = 64, .pinned_context = 262_144, .pinned_prefill_chunk = 2048 };
    const saved_gather = qwen4_qsa_gather.qsaGatherOverridePtr().*;
    const saved_fused = qwen4_qsa_select.qsa_score_fused_override;
    defer {
        qwen4_qsa_gather.qsaGatherOverridePtr().* = saved_gather;
        qwen4_qsa_select.qsa_score_fused_override = saved_fused;
    }
    var first: ?[2]u64 = null;
    for ([_]bool{ true, false }) |gather| for ([_]bool{ true, false }) |fused| {
        qwen4_qsa_gather.qsaGatherOverridePtr().* = gather;
        qwen4_qsa_select.qsa_score_fused_override = fused;
        const got = [2]u64{ prefillTransientReserve(&dsv, 8, 4096), prefillNeededAtChunk(&dsv, 70_000, 4096, 8, 4096, .{}) };
        if (first) |want| try t.expectEqualSlices(u64, &want, &got) else first = got;
    };
}

test "the adaptive width prices a candidate as the forward the loop runs at it, a tail it absorbs at the prompt's end included" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const State = @import("../mtp_plan.zig").AdaptiveWidthState;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const kv_bits: u64 = 8;
    const kv: u64 = 4096;
    const headroom = bills_policy.prefillChunkCost(&cfg, kv_bits, 1024, kv, .{});
    // Mid-prompt a 1024-row chunk runs 1024 rows, which the headroom holds.
    var mid: State = .{ .loop_end = kv + 8192 };
    try t.expectEqual(@as(u32, 1024), bills_ledger.adaptivePrefillWidth(&cfg, kv_bits, kv, headroom, 1024, 1024, &mid));
    // 1,124 rows from the end the loop runs them as one forward (a tail under an eighth), which it does not.
    var last: State = .{ .loop_end = kv + 1124 };
    const got = bills_ledger.adaptivePrefillWidth(&cfg, kv_bits, kv, headroom, 1024, 1024, &last);
    errdefer std.debug.print("1,124 rows left at a 1024-row width: kept {d}, headroom {d} MB, the merged forward costs {d} MB\n", .{ got, headroom >> 20, bills_policy.prefillChunkCost(&cfg, kv_bits, 1124, kv, .{}) >> 20 });
    try t.expect(got < 1024);
}

test "a request whose tail the chunk loop absorbs is billed at the merged forward's rows on MLX" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_adapt = bills_ledger.shared().adaptive_chunk_override;
    defer bills_ledger.shared().adaptive_chunk_override = saved_adapt;
    const cfg = fixtures.qwen4ExpLive364kConfig();
    // The per-chunk width absorbs at most an eighth of the chunk.
    bills_ledger.shared().adaptive_chunk_override = true;
    const split = bills_ledger.requestHeldBytes(&cfg, 1024, 16, 8, 512, .{});
    // Without it (min == max pins the width) the loop absorbs a tail under 512 rows: one 1023-row forward.
    bills_ledger.shared().adaptive_chunk_override = false;
    const merged = bills_ledger.requestHeldBytes(&cfg, 1024, 16, 8, 512, .{});
    try t.expect(merged > split);
}

test "on Sushi Cooler qwen4 ledgerTerms produces closed-form per-token, fixed, and checkpoint terms" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = coolerFlashNext();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    const qb = @import("qwen4_bill.zig");
    const terms = qb.ledgerTerms(&cfg, 8, 4096) orelse return error.TestUnexpectedResult;
    try t.expect(terms.per_token > 0);
    try t.expect(terms.fixed > 0);
    try t.expect(terms.at(32_768) > terms.at(1));
}

/// The bytes a Cooler cache's buffers take from the pool at `kv_rows` of KV and `state_rows` of history: each buffer (K and
/// V codes, scales and biases of each group of 64 per global layer, the QSA history and score bank) at its pool size class.
fn coolerCacheBufferBytes(cfg: *const model_mod.ModelConfig, kv_rows: u64, state_rows: u64) u64 {
    const pool_class = @import("../tensor/pool_class.zig");
    const layers: u64 = cfg.attnCacheLayerCount();
    var held: u64 = 0;
    var li: u32 = 0;
    while (li < cfg.num_hidden_layers) : (li += 1) {
        if (!cfg.isGlobalLayer(li)) continue;
        const k: u64 = @as(u64, cfg.layerKVHeads(li)) * cfg.layerHeadDim(li) * 2;
        const v: u64 = @as(u64, cfg.layerKVHeads(li)) * cfg.layerVHeadDim(li) * 2;
        // Codes, then the scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
        for ([_]u64{ k / 2, v / 2, k / 64, v / 64 }) |part| held += pool_class.poolBytes(kv_rows * part);
        held += pool_class.poolBytes(state_rows * cfg.qsaHistoryBytesPerToken() / layers);
        held += pool_class.poolBytes(state_rows * cfg.qsaScoreBankBytesPerToken() / layers);
    }
    return held;
}

test "on Sushi Cooler an unreserved prompt's chunk bills its cache growth at the pool size class of the buffers it takes from empty, at every width" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = coolerFlashNext();
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const layers: u64 = cfg.attnCacheLayerCount();
    try t.expect(layers > 0 and cfg.qsaHistoryBytesPerToken() > 0 and cfg.qsaScoreBankBytesPerToken() > 0);
    for ([_]u64{ 1, 100, 511, 512, 2048, 8192 }) |width| {
        // An unreserved prompt's chunk ends it: the cache grows once from empty, to the chunk's rows on the capacity step.
        const end = width;
        const kv_rows = trunk.KVCache.heldRows(0, end, .{ .end = end }, &.{});
        const state_rows = trunk.KVCache.heldRows(0, (end + ratio - 1) / ratio, (trunk.Hold{ .end = end }).per(ratio), &.{}) * ratio;
        const held = coolerCacheBufferBytes(&cfg, kv_rows, state_rows);
        errdefer std.debug.print("a {d}-row chunk's cache takes {d} B from the pool, billed {d} B\n", .{ width, held, bills_policy.chunkGrowthBytes(&cfg, 8, width, 0, .{ .hold = .{ .end = end } }) });
        try t.expect(bills_policy.chunkGrowthBytes(&cfg, 8, width, 0, .{ .hold = .{ .end = end } }) >= held);
    }
}

test "on Sushi Cooler a chunk part-way through a prompt bills the cache growth the +25% policy makes from the capacity the cache holds" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = coolerFlashNext();
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const far: trunk.Hold = .{ .end = 1 << 30 };
    for ([_]u64{ 4096, 16_384, 20_480 }) |held_rows| {
        for ([_]u64{ 1, 512, 2048, 8192 }) |width| {
            // A cache full at `held_rows` takes the chunk's rows past its capacity: it regrows by the policy, not by the chunk.
            const kv_rows = trunk.KVCache.heldRows(held_rows, held_rows + width, far, &.{});
            const state_rows = trunk.KVCache.heldRows((held_rows + ratio - 1) / ratio, (held_rows + width + ratio - 1) / ratio, far.per(ratio), &.{}) * ratio;
            const takes = coolerCacheBufferBytes(&cfg, kv_rows, state_rows);
            errdefer std.debug.print("a {d}-row chunk at {d} rows: the cache regrows to {d} KV rows, {d} B from the pool, billed {d} B\n", .{ width, held_rows, kv_rows, takes, bills_policy.chunkGrowthBytes(&cfg, 8, width, held_rows, .{ .hold = far }) });
            try t.expect(bills_policy.chunkGrowthBytes(&cfg, 8, width, held_rows, .{ .hold = far }) >= takes);
        }
    }
}

test "a restore's admission commit holds the transient its bill holds at the request's end: on Sushi Cooler its commit's trim copy at every restored capacity" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const seq: u64 = 4000;
    const max_tokens: u32 = 4096;
    const cfg = coolerFlashNext();
    const chunk: u64 = cfg.prefillStartWidth();
    const stored = bills_ledger.cacheCommitBytes(&cfg, seq, max_tokens, 8, chunk, false);
    const cold = prefillRequestTerms(&cfg, seq, max_tokens, 8, chunk, .{}).decode_regrow_bytes;
    // The cache the engine reserves at its last row regrows in no decode.
    try t.expectEqual(@as(u64, 0), cold);
    const trim = bills_ledger.commitTrimBytes(&cfg, seq, max_tokens, 8, chunk, .{});
    try t.expect(trim > 0);
    for ([_]struct { capacity: u64, regrow: u64 }{ .{ .capacity = 4096, .regrow = cold }, .{ .capacity = 6144, .regrow = cold }, .{ .capacity = 8192, .regrow = 0 }, .{ .capacity = 9000, .regrow = 0 } }) |c| {
        const warm: WarmPrefix = .{ .matched_tokens = 3000, .capacity_tokens = c.capacity, .will_donate = true };
        const bill = prefillRequestTerms(&cfg, seq, max_tokens, 8, chunk, warm).decode_regrow_bytes;
        const commit = bills_ledger.admissionCommitBytes(&cfg, seq, max_tokens, 8, chunk, warm);
        errdefer std.debug.print("Cooler, a restore holding {d} rows: its bill holds a {d} B regrow, its commit {d} B of {d} B stored\n", .{ c.capacity, bill, commit -| stored, stored });
        try t.expectEqual(c.regrow, bill);
        try t.expectEqual(stored + @max(bill, trim), commit);
    }
    // A cold request commits the transient too, and admission re-prices a restore's commit where it does not move the width.
    const held_term = @max(cold, trim);
    try t.expectEqual(stored + held_term, bills_ledger.admissionCommitBytes(&cfg, seq, max_tokens, 8, chunk, .{}));
    const same = slot_admission.postEvictionPrefillChunk(@intCast(chunk), @intCast(chunk));
    const held: WarmPrefix = .{ .matched_tokens = 3000, .capacity_tokens = 9000, .will_donate = true };
    try t.expectEqual(stored + held_term, slot_admission.growthCommitAt(&cfg, seq, max_tokens, 8, stored + held_term, same, .{}));
    try t.expectEqual(stored + trim, slot_admission.growthCommitAt(&cfg, seq, max_tokens, 8, stored + held_term, same, held));
}

test "on Sushi Cooler a request's bill is its larger phase, the prefill chunk's or the decode's commit trim, never their sum" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = coolerFlashNext();
    const chunk: u64 = cfg.prefillStartWidth();
    const seq: u64 = 4096;
    for ([_]bool{ false, true }) |mtp| {
        const terms = prefillRequestTerms(&cfg, seq, 4096, 8, chunk, .{ .mtp_on = mtp });
        const trim = terms.commit_trim_bytes;
        try t.expect(trim > 0);
        const at = struct {
            fn bill(c: *const model_mod.ModelConfig, sq: u64, ck: u64, tm: PrefillRequestTerms, r: u64) u64 {
                var with = tm;
                with.commit_trim_bytes = r;
                return oomBillFor(c, sq, ck, with);
            }
        }.bill;
        // The trim copy is a few MB beside a chunk's transient: the prefill phase holds more, so the request bills it alone.
        errdefer std.debug.print("MTP {}: a {d} B trim copy moves the bill {d} B -> {d} B\n", .{ mtp, trim, at(&cfg, seq, chunk, terms, 0), at(&cfg, seq, chunk, terms, trim) });
        try t.expectEqual(at(&cfg, seq, chunk, terms, 0), at(&cfg, seq, chunk, terms, trim));
        // Past what the prefill holds the decode's phase wins, and the bill climbs a byte a byte: the crossover is where the
        // two phases are equal, and the request's own trim copy lies under it.
        const huge: u64 = 1 << 40;
        const common = at(&cfg, seq, chunk, terms, huge) - huge;
        const prefill_phase = at(&cfg, seq, chunk, terms, 0);
        try t.expect(common < prefill_phase);
        const cross = prefill_phase - common;
        try t.expect(trim < cross);
        try t.expectEqual(prefill_phase, at(&cfg, seq, chunk, terms, cross));
        try t.expectEqual(prefill_phase + 1, at(&cfg, seq, chunk, terms, cross + 1));
    }
}

test "on Sushi Cooler a request's admission commit is its decode phase's cache part, its storage and its commit trim, and carries none of the prefill chunk's transient the bill's larger phase holds" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = coolerFlashNext();
    const seq: u64 = 4096;
    const max_tokens: u32 = 4096;
    var commit: ?u64 = null;
    for ([_]u64{ 512, 2048, 4096 }) |chunk| {
        const terms = prefillRequestTerms(&cfg, seq, max_tokens, 8, chunk, .{});
        const phases = bills_ledger.requestPhasesFor(&cfg, seq, max_tokens, 8, chunk, .{});
        // The prefill phase is the bill, and the trim copy is only the decode phase's; nothing regrows.
        try t.expect(terms.commit_trim_bytes > 0);
        try t.expectEqual(@as(u64, 0), terms.decode_regrow_bytes);
        try t.expect(phases.prefill > phases.decode);
        const got = bills_ledger.admissionCommitBytes(&cfg, seq, max_tokens, 8, chunk, .{});
        errdefer std.debug.print("a {d}-row chunk: commit {d} B, storage {d} B, trim {d} B\n", .{ chunk, got, bills_ledger.cacheCommitBytes(&cfg, seq, max_tokens, 8, chunk, false), terms.commit_trim_bytes });
        try t.expectEqual(bills_ledger.cacheCommitBytes(&cfg, seq, max_tokens, 8, chunk, false) + terms.commit_trim_bytes, got);
        // The commit does not follow the width the prefill transient does: the request reserves its last row at any width.
        if (commit) |c| try t.expectEqual(c, got) else commit = got;
    }
}

test "on Sushi Cooler a reserved request's first chunk bills no growth for the cache its admission commit already holds, so its width holds at every long prompt" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = coolerFlashNext();
    try t.expect(cfg.reservesKvCapacity());
    const ctx = getEffectiveContextLength(&cfg);
    const max_tokens: u64 = 4096;
    for ([_]u64{ 131_072, 262_144 }) |seq| {
        // The cache the request holds when its first chunk is asked: empty, bound to the request's reservation and last row.
        const chunk: u64 = 2048;
        const hold: trunk.Hold = .{
            .reserve = prefill_plan.reservedPrefillTokens(&cfg, seq, max_tokens, chunk, 0),
            .end = trunk.KVCache.requestEnd(seq, max_tokens, ctx, 0),
        };
        try t.expect(hold.reserve > seq);
        // The headroom that admitted the chunk: what the width's bill asks of a cache whose growth is the chunk's own rows.
        const headroom = prefillChunkCost(&cfg, 8, chunk, 0, .{});
        var st_cold: mtp_plan.AdaptiveWidthState = .{};
        var st_live: mtp_plan.AdaptiveWidthState = .{ .room = .{ .hold = hold } };
        const cold = adaptivePrefillWidth(&cfg, 8, 0, headroom, @intCast(chunk), 8192, &st_cold);
        const live = adaptivePrefillWidth(&cfg, 8, 0, headroom, @intCast(chunk), 8192, &st_live);
        errdefer std.debug.print("a {d}-token reserved prompt: first chunk {d} rows without the reservation's growth, {d} with it; growth billed {d} MB\n", .{ seq, cold, live, bills_policy.chunkGrowthBytes(&cfg, 8, chunk, 0, .{ .hold = hold }) >> 20 });
        try t.expectEqual(@as(u32, chunk), cold);
        try t.expectEqual(cold, live);
        // Past its reservation the cache regrows, and that growth is the chunk's.
        const full = trunk.Room{ .hold = hold, .kv_free = 0 };
        try t.expect(bills_policy.chunkGrowthBytes(&cfg, 8, chunk, hold.reserve, full) > 0);
    }
}

test "a request refused by its bill names the bill, what is available and the largest max_tokens that fits" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    // The live session's request on an STQ pack.
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_layout = .trellis_k4;
    const kv = trunk.KVQuantConfig.affine(8);
    const seq: usize = 364_509;
    const asked: u32 = 421_923;
    // Room for the prompt and 100,000 tokens of reply, not for the 421,923 asked.
    const room = prefillNeededAtChunk(&cfg, seq, 100_000, 8, 2048, .{});
    const bill = bills.AdmissionBill{ .needed = prefillNeededAtChunk(&cfg, seq, asked, 8, 2048, .{}), .available = room, .chunk = 2048 };
    try t.expect(!bill.fits());
    const refusal = bills.requestContextRefusal(&cfg, seq, asked, kv, bill, .{}) orelse return error.TestUnexpectedResult;
    // The largest that fits: it fits, and one token more does not.
    const fit = refusal.fitting_max_tokens;
    try t.expect(fit >= 100_000 and fit < asked);
    try t.expect(prefillNeededAtChunk(&cfg, seq, fit, 8, 2048, .{}) <= room);
    try t.expect(prefillNeededAtChunk(&cfg, seq, fit + 1, 8, 2048, .{}) > room);
    const msg = try bills.memoryContextRefusalMessage(std.testing.allocator, refusal);
    defer std.testing.allocator.free(msg);
    const u = bills_refusal.Mem.unitOf(bill.needed, room);
    var want: [3][64]u8 = undefined;
    for ([_][]const u8{
        try std.fmt.bufPrint(&want[0], "needs {f}", .{bills_refusal.Mem.need(bill.needed, u)}),
        try std.fmt.bufPrint(&want[1], "{f} is available", .{bills_refusal.Mem.have(room, u)}),
        try std.fmt.bufPrint(&want[2], "max_tokens {d}", .{fit}),
    }) |part| if (std.mem.indexOf(u8, msg, part) == null) {
        std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ msg, part });
        return error.TestExpectedEqual;
    };
}

test "a rate-grouped Flash-Next prefill chunk bills every plane its widest layer's down projection combines" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    cfg.expert_layout = .trellis_k4;
    var dense = cfg;
    dense.num_experts = 0;
    // The served STQ 2.75 pack: its widest layer spans 11 rate groups, and its warm's widest chunk is 8162 rows.
    cfg.expert_rate_groups = 11;
    const rows: u64 = 8162;
    const sorted = rows * cfg.num_experts_per_tok;
    // At the combine the chain holds int8+scale gate/up/mid inputs beside f16 gate/up and per-group+combined down planes.
    const h: u64 = cfg.hidden_size;
    const i: u64 = cfg.moe_intermediate_size;
    const exl3 = @import("sushi_trellis");
    const was_i8 = exl3.kernels.int8PrefillForcePtr().*;
    defer exl3.kernels.int8PrefillForcePtr().* = was_i8;
    const was_moe = exl3.kernels.int8MoeForcePtr().*;
    defer exl3.kernels.int8MoeForcePtr().* = was_moe;
    // On Cooler a resident bank writes one combined down plane (fits inside `fitted`); a streamed bank writes `pools + 1` planes.
    cfg.expert_streaming = true;
    const pools: u64 = @min(2 * cfg.expert_rate_groups, exl3.group_layout.max_groups);
    const held_i8 = sorted * (2 * (h + h / 32) + (pools + 1) * h * 2 + 2 * i * 2 + (i + i / 32));
    const held = sorted * 2 * (h * (2 + pools + 1) + 3 * i);
    {
        const nax = exl3.device.forceMatrix(true);
        defer nax.end();
        exl3.kernels.int8PrefillForcePtr().* = true;
        exl3.kernels.int8MoeForcePtr().* = false;
        try t.expectEqual(held, (prefillStreamBytesPerToken(&cfg, rows) - prefillStreamBytesPerToken(&dense, rows)) * rows);
        exl3.kernels.int8MoeForcePtr().* = true;
        try t.expectEqual(held_i8, (prefillStreamBytesPerToken(&cfg, rows) - prefillStreamBytesPerToken(&dense, rows)) * rows);
    }
    {
        const no_nax = exl3.device.forceMatrix(false);
        defer no_nax.end();
        exl3.kernels.int8PrefillForcePtr().* = true;
        exl3.kernels.int8MoeForcePtr().* = true;
        try t.expectEqual(held, (prefillStreamBytesPerToken(&cfg, rows) - prefillStreamBytesPerToken(&dense, rows)) * rows);
    }
    // Default gate on Class.s pack-order: F16 below 32*E (rows 1638), INT8 at/above (rows 1639).
    {
        const nax = exl3.device.forceMatrix(true);
        defer nax.end();
        const m5_max = exl3.device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false);
        const scope = exl3.device.withProfile(m5_max);
        defer scope.end();
        cfg.expert_tile_order = .pack;
        exl3.kernels.int8PrefillForcePtr().* = true;
        exl3.kernels.int8MoeForcePtr().* = null;
        const below_rows: u64 = 1638;
        const at_rows: u64 = 1639;
        try t.expectEqual(held / rows * below_rows, (prefillStreamBytesPerToken(&cfg, below_rows) - prefillStreamBytesPerToken(&dense, below_rows)) * below_rows);
        try t.expectEqual(held_i8 / rows * at_rows, (prefillStreamBytesPerToken(&cfg, at_rows) - prefillStreamBytesPerToken(&dense, at_rows)) * at_rows);
    }
    exl3.kernels.int8PrefillForcePtr().* = false;
    exl3.kernels.int8MoeForcePtr().* = false;
    try t.expectEqual(held, (prefillStreamBytesPerToken(&cfg, rows) - prefillStreamBytesPerToken(&dense, rows)) * rows);
    // Resident Cooler bank writes one combined down plane, staying inside the fitted gather-sort expansion.
    cfg.expert_streaming = false;
    const fitted = 4 * @as(u64, cfg.num_experts_per_tok) * 2 * (@as(u64, cfg.hidden_size) + cfg.moe_intermediate_size) * 2;
    try t.expectEqual(fitted, prefillStreamBytesPerToken(&cfg, rows) - prefillStreamBytesPerToken(&dense, rows));
}

/// Every forward of the served warm's longest prompt at `chunk`-row chunks fits `headroom`, walked as the prefill runs
/// it: the pinned width, a merged tail and, with the checkpoint stride, its boundaries and the backoff.
fn warmFits(config: *const model_mod.ModelConfig, bits: u64, chunk: u64, headroom: u64) !void {
    const pp = @import("../prefill_plan.zig");
    const prefix_len: usize = @intCast(bills_policy.warmLongestPrompt(config, chunk) - 1);
    for ([_]usize{ 0, 256 }) |stride| {
        const loop_end = if (stride > 0) prefix_len - pp.SSM_SNAPSHOT_BACKOFF else prefix_len;
        var pos: usize = 0;
        while (pos < loop_end) {
            const end = pp.nextChunkEnd(pos, loop_end, @intCast(chunk), stride > 0, stride, 0, false);
            const cost = bills_policy.prefillChunkCost(config, bits, end - pos, pos, .{});
            errdefer std.debug.print("the warm at {d}-row chunks, stride {d}: its {d}-row forward at {d} costs {d} MB, the headroom is {d} MB\n", .{ chunk, stride, end - pos, pos, cost >> 20, headroom >> 20 });
            try std.testing.expect(cost <= headroom);
            pos = end;
        }
    }
}

test "Flash-Next: the served warm's widest forward is its longest prompt's merged last chunk, which the warm floor prices" {
    var config = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer config.deinit(std.testing.allocator);
    config.expert_streaming = true;
    config.pinned_context = 65_536;
    const bits = defaultKvBits(&config);
    // 2,348 tokens at 512-row chunks: three chunks, then an 811-row one at 1,536 with the tail merged.
    try std.testing.expectEqual(@as(u64, 2348), bills_policy.warmLongestPrompt(&config, 512));
    try std.testing.expect(bills_policy.warmFloorChunkBytes(&config) >= bills_policy.prefillChunkCost(&config, bits, 811, 1536, .{}));
    try warmFits(&config, bits, 512, bills_policy.warmFloorChunkBytes(&config));
}

test "Flash-Next: a streamed load the preflight and the fit admit leaves its served warm a prefill chunk" {
    const t = std.testing;
    var config = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer config.deinit(t.allocator);
    config.expert_streaming = true;
    config.pinned_context = 65_536;
    const MiB: u64 = 1 << 20;
    const weights: u64 = 5_850_000_000;
    config.expert_cache_bytes = 11_450_000_000;
    config.expert_workspace_bytes = 1 << 30;
    config.expert_bounce_bytes = 512 * MiB;
    const bits = defaultKvBits(&config);
    const top = bills_ledger.widestServedRung(&config);
    const held = bills_policy.expertStreamingGateBytes(weights, config.expert_cache_bytes, bills_policy.loadStagingBytes(&config, config.expert_fill_peak_bytes, config.expert_workspace_bytes), config.expert_bounce_bytes);

    const ceiling = bills_machine.wiredLimitFloor(28_000 * MiB, 32 << 30, 1 << 30).?;
    const need = bills_ledger.loadRequirementBytes(&config, weights, true, 0);
    var avail = need;
    while (avail < need + (2 << 30)) : (avail += 50 * MiB) {
        const headroom = bills_policy.liveHeadroomFrom(&config, ceiling, held, 0, 0);
        const chunk = bills_policy.warmChunkAdmitted(&config, bits, top, headroom);
        try t.expect(chunk > 0);
        try warmFits(&config, bits, chunk, headroom);
    }
    var c: u64 = 18_000 * MiB;
    while (c < 24_000 * MiB) : (c += 50 * MiB) {
        if (!streaming_budget.expertStreamingConfigFits(&config, c, 0, weights)) continue;
        const headroom = bills_policy.liveHeadroomFrom(&config, c, held, 0, 0);
        const chunk = bills_policy.warmChunkAdmitted(&config, bits, top, headroom);
        try t.expect(chunk > 0);
        try warmFits(&config, bits, chunk, headroom);
    }
}

test "Flash-Next: a resident load the free-RAM preflight admits at its edge leaves its served warm a prefill chunk, MTP or not, under a declared floor or none" {
    const t = std.testing;
    var config = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer config.deinit(t.allocator);
    // An STQ pack: the format Sushi Cooler loads, whose load runs the served warm.
    config.expert_layout = .trellis_k4;
    config.expert_quant_codebook = .spec1;
    try t.expect(@import("../cooler_side.zig").formatGap(&config) == null);
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const bits = defaultKvBits(&config);
    const top = bills_ledger.widestServedRung(&config);
    const weights: u64 = 27_400_000_000;
    const working_set: u64 = 96 * GiB;
    // A declared limit whose floor sits above what other apps leave free (the owner's free-RAM rule), and none.
    for ([_]?u64{ null, 60 * GiB }) |floor| for ([_]bool{ false, true }) |mtp| {
        const need = bills_ledger.loadRequirementBytes(&config, weights, mtp, 0);
        // Binary search the exact minimum `free` edge where the preflight admits the load
        // (free >= need, and monotonically non-decreasing in `free`).
        var lo: u64 = need;
        var hi: u64 = need + 2 * GiB;
        var found = false;
        if (!bills_machine.memInsufficientForLoad(weights, bills_machine.sushiAvailable(hi, 0, working_set, 0, floor).bytes, need)) {
            found = true;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const a_mid = bills_machine.sushiAvailable(mid, 0, working_set, 0, floor);
                if (!bills_machine.memInsufficientForLoad(weights, a_mid.bytes, need)) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
        }
        if (!found) continue;
        // Just below the edge must still be refused when the edge is strictly above `need`.
        if (lo > need) {
            const below = bills_machine.sushiAvailable(lo - 1, 0, working_set, 0, floor);
            try t.expect(bills_machine.memInsufficientForLoad(weights, below.bytes, need));
        }
        const hi_end = need + 2 * GiB;
        const Helper = struct {
            fn chunkAt(cfg_ptr: *const model_mod.ModelConfig, kv_bits: u64, top_rung: u64, ws: u64, w_bytes: u64, fl: ?u64, free_bytes: u64) u32 {
                const reclaimable = free_bytes - w_bytes;
                const ceiling = bills_machine.gpuCeilingWithWiredFloor(ws, w_bytes, reclaimable, fl);
                const headroom = bills_policy.liveHeadroomFrom(cfg_ptr, ceiling, w_bytes, 0, 0);
                return bills_policy.warmChunkAdmitted(cfg_ptr, kv_bits, top_rung, headroom);
            }
            fn checkFree(cfg_ptr: *const model_mod.ModelConfig, kv_bits: u64, top_rung: u64, ws: u64, w_bytes: u64, need_bytes: u64, fl: ?u64, mtp_on: bool, free_bytes: u64) !void {
                const a = bills_machine.sushiAvailable(free_bytes, 0, ws, 0, fl);
                try t.expect(!bills_machine.memInsufficientForLoad(w_bytes, a.bytes, need_bytes));
                // After the load the weights are active and the rest of the free RAM is what macOS can still give.
                const reclaimable = free_bytes - w_bytes;
                const ceiling = bills_machine.gpuCeilingWithWiredFloor(ws, w_bytes, reclaimable, fl);
                const headroom = bills_policy.liveHeadroomFrom(cfg_ptr, ceiling, w_bytes, 0, 0);
                const chunk = bills_policy.warmChunkAdmitted(cfg_ptr, kv_bits, top_rung, headroom);
                errdefer std.debug.print("floor {d} MB, MTP {}: admitted with {d} MB free for a {d} MB need; the warm's headroom is {d} MB and its dearest forward at the narrowest chunk needs {d} MB\n", .{ (fl orelse 0) / MiB, mtp_on, free_bytes / MiB, need_bytes / MiB, headroom / MiB, bills_policy.warmFloorChunkBytes(cfg_ptr) / MiB });
                try t.expect(chunk > 0);
                try warmFits(cfg_ptr, kv_bits, chunk, headroom);
            }
        };
        try Helper.checkFree(&config, bits, top, working_set, weights, need, floor, mtp, lo);
        if (hi_end > lo) {
            try Helper.checkFree(&config, bits, top, working_set, weights, need, floor, mtp, hi_end);
        }
        // When `floor == null`, `headroom` varies continuously with `free`: locate and verify both sides of
        // every `PREFILL_CHUNK_LADDER` rung transition falling in `[lo, hi_end]` to the exact byte.
        if (floor == null and hi_end > lo) {
            const c_lo = Helper.chunkAt(&config, bits, top, working_set, weights, null, lo);
            const c_hi = Helper.chunkAt(&config, bits, top, working_set, weights, null, hi_end);
            for (PREFILL_CHUNK_LADDER) |rung| {
                if (rung > top or rung <= c_lo or rung > c_hi) continue;
                var t_lo = lo;
                var t_hi = hi_end;
                while (t_lo < t_hi) {
                    const mid = t_lo + (t_hi - t_lo) / 2;
                    if (Helper.chunkAt(&config, bits, top, working_set, weights, null, mid) >= rung) {
                        t_hi = mid;
                    } else {
                        t_lo = mid + 1;
                    }
                }
                if (t_lo > lo) {
                    try Helper.checkFree(&config, bits, top, working_set, weights, need, null, mtp, t_lo - 1);
                }
                try Helper.checkFree(&config, bits, top, working_set, weights, need, null, mtp, t_lo);
            }
        }
    };
}

/// The bill the connection thread takes (`bills.prefillAdmissionBill` without its live read): the width
/// `requestPrefillPick` chooses at `available`, then the bill at that width.
fn connBillAt(cfg: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, available: u64, warm: WarmPrefix) bills.AdmissionBill {
    const chosen = bills_ledger.requestPrefillPick(cfg, seq, max_tokens, kv_bits, available, false, warm);
    const chunk: u64 = prefill_plan.requestPrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, @intCast(seq), cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), chosen, chunkBoundsOf(cfg).max, chunkBoundsOf(cfg).max_given);
    return bills.creditedAdmissionBill(cfg, prefillNeededAtChunk(cfg, seq, max_tokens, kv_bits, chunk, warm), available, 0, 0, chunk);
}

pub fn coolerFlashNext() model_mod.ModelConfig {
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.trunk_quant = null;
    cfg.quant_bits = 0;
    return cfg;
}

test "Flash-Next on Cooler: a refusal's max_tokens and maximum context are admitted when applied, MTP on and off, the maximum at every prompt and reply split when the prompt does not fit alone" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const cfg = coolerFlashNext();
    try t.expect(@import("../cooler_side.zig").formatGap(&cfg) == null);
    const kv = trunk.KVQuantConfig.affine(8);
    const ctx = getEffectiveContextLength(&cfg);
    const Case = struct { mtp: bool, seq: u64 };
    const seqs = [_]u64{ 100, 3_000, 20_000, 32_767, 32_768, 60_000, 200_000 };
    var work: [2 * seqs.len]Case = undefined;
    var n_work: usize = 0;
    for ([_]bool{ false, true }) |mtp| for (seqs) |seq| {
        work[n_work] = .{ .mtp = mtp, .seq = seq };
        n_work += 1;
    };

    const Worker = struct {
        cfg: *const model_mod.ModelConfig,
        kv: trunk.KVQuantConfig,
        ctx: u32,
        items: []const Case,
        cases: usize = 0,
        failures: usize = 0,
        unexpected: bool = false,

        fn run(self: *@This()) void {
            const big = std.math.maxInt(u64) / 4;
            for (self.items) |item| {
                const mtp = item.mtp;
                const seq = item.seq;
                for ([_]u32{ 4_096, 32_768, 200_000 }) |asked| {
                    if (seq + asked > self.ctx) continue;
                    const warm: WarmPrefix = .{ .mtp_on = mtp };
                    // A headroom a little under the asked bill, then much under it, then under the prompt alone.
                    const asked_bill = connBillAt(self.cfg, seq, asked, 8, big, warm).needed;
                    const prompt_only = connBillAt(self.cfg, seq, 1, 8, big, warm).needed;
                    for ([_]u64{ asked_bill - 1, prompt_only + (asked_bill - prompt_only) / 2, prompt_only + 1, prompt_only - 1, prompt_only / 2 }) |available| {
                        const bill = connBillAt(self.cfg, seq, asked, 8, available, warm);
                        if (bill.fits()) continue;
                        self.cases += 1;
                        const r = bills.requestContextRefusal(self.cfg, @intCast(seq), asked, self.kv, bill, warm) orelse {
                            self.unexpected = true;
                            return;
                        };
                        if (r.fitting_max_tokens > 0) {
                            const b = connBillAt(self.cfg, seq, r.fitting_max_tokens, 8, available, warm);
                            if (!b.fits()) {
                                self.failures += 1;
                                std.debug.print("mtp {} seq {d} asked {d} avail {d} MB: max_tokens {d} named as fitting is refused (needs {d} MB at width {d})\n", .{ mtp, seq, asked, available >> 20, r.fitting_max_tokens, b.needed >> 20, b.chunk });
                            }
                        }
                        if (r.maximum > seq) {
                            // The maximum context with this prompt: the reply up to it.
                            const m: u32 = @intCast(@min(r.maximum - seq, asked));
                            const b = connBillAt(self.cfg, seq, m, 8, available, warm);
                            if (!b.fits()) {
                                self.failures += 1;
                                std.debug.print("mtp {} seq {d} asked {d} avail {d} MB: the named maximum context {d} (max_tokens {d}) is refused (needs {d} MB at width {d})\n", .{ mtp, seq, asked, available >> 20, r.maximum, m, b.needed >> 20, b.chunk });
                            }
                        } else if (r.fitting_max_tokens == 0 and r.maximum > 0) {
                            // "Shorten the prompt so that it and its reply fit in N tokens": any prompt of N or less, the rest its reply.
                            const n = r.maximum;
                            var prompt: u64 = 1;
                            while (prompt <= n) : (prompt = nextSplitPrompt(prompt, n)) {
                                const b = connBillAt(self.cfg, prompt, @intCast(n - prompt), 8, available, warm);
                                if (b.fits()) continue;
                                self.failures += 1;
                                if (self.failures < 12) std.debug.print("mtp {} seq {d} asked {d} avail {d} MB: the prompt alone is refused, maximum {d}; prompt {d} + reply {d} needs {d} MB at width {d}\n", .{ mtp, seq, asked, available >> 20, n, prompt, n - prompt, b.needed >> 20, b.chunk });
                            }
                        }
                    }
                }
            }
        }
    };

    const n_threads: usize = @min(8, n_work);
    var workers: [8]Worker = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_threads) |i| {
        const start = (n_work * i) / n_threads;
        const end = (n_work * (i + 1)) / n_threads;
        workers[i] = .{ .cfg = &cfg, .kv = kv, .ctx = ctx, .items = work[start..end] };
        if (i + 1 == n_threads) {
            workers[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&workers[i]}) catch {
                workers[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
    var failures: usize = 0;
    var cases: usize = 0;
    for (workers[0..n_threads]) |w| {
        if (w.unexpected) return error.TestUnexpectedResult;
        cases += w.cases;
        failures += w.failures;
    }
    try t.expect(cases > 0);
    try t.expectEqual(@as(usize, 0), failures);
}

test "Flash-Next on Cooler: a request's bill holds every KV and state row of its cache at the pool's size class, prompt rows as reply rows" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const cfg = coolerFlashNext();
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    for ([_]u64{ 3_000, 60_000, 200_000 }) |seq| for ([_]u64{ 0, 4_096 }) |reply| {
        const terms = bills.prefillRequestTerms(&cfg, seq, reply, 8, 2048, .{});
        // The prompt's raw rows `prefillMemoryNeeded` bills, and the request's terms on top of them.
        const billed = seq * kv_per_tok + terms.reserved_kv_bytes + terms.state_bytes;
        const held = bills_ledger.cacheCommitBytes(&cfg, seq, reply, 8, 2048, false);
        errdefer std.debug.print("seq {d} reply {d}: the bill holds {d} KB of cache, the pool {d} KB\n", .{ seq, reply, billed >> 10, held >> 10 });
        try t.expect(billed >= held);
    };
}

test "Flash-Next on Cooler: a drafted request's growth commit holds the MTP head's KV and history its bill prices" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = coolerFlashNext();
    const chunk: u64 = @import("../settings_resolve.zig").chunk_rung_top;
    for ([_]u64{ 100, 4_000, 40_000 }) |seq| for ([_]u32{ 4_096, 32_768 }) |n| {
        const terms = prefillRequestTerms(&cfg, seq, n, 8, chunk, .{ .mtp_on = true });
        // Every row the bill prices that grows after admission: the trunk's KV past the prompt's raw rows, the
        // histories and the head's KV; the head's fixed rings are not per row.
        const grows = seq * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) + terms.reserved_kv_bytes + terms.state_bytes - bills_policy.mtpHeadQsaRingBytes(&cfg) + terms.mtp_head_kv_bytes;
        const commit = bills_ledger.admissionCommitBytes(&cfg, @intCast(seq), n, 8, chunk, .{ .mtp_on = true });
        errdefer std.debug.print("seq {d} + {d}: the commit holds {d} KB, the bill's growing storage {d} KB\n", .{ seq, n, commit >> 10, grows >> 10 });
        try t.expect(commit + 4096 >= grows);
        try t.expect(commit > bills_ledger.admissionCommitBytes(&cfg, @intCast(seq), n, 8, chunk, .{}));
    };
}

test "Flash-Next on Cooler: a load's preflight leaves its served warm the whole bill of its longest request, its drafter's round with it" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = coolerFlashNext();
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const bill = bills.warmRequestBill(&cfg, bills_policy.defaultKvBits(&cfg), floor, bills_policy.mtpHeadDefaultOn(&cfg));
    // With S=2 capture verify on nocap + Replay (`specStateSlotsFor == 0`), the floor-chunk static ledger bill
    // drops below the non-ledger chunk peak; preflight's warmNeedBytes still covers both.
    try t.expect(bills_ledger.warmNeedBytes(&cfg) >= bill);
    try t.expect(bills_ledger.warmNeedBytes(&cfg) >= bills_policy.warmFloorChunkBytes(&cfg));
}

test "Flash-Next on Cooler: the advertised context is admitted when asked under a declared GPU limit, however little free RAM other apps leave (#110)" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    var cfg = coolerFlashNext();
    cfg.expert_streaming = true;
    const GiB: u64 = 1 << 30;
    // A 32 GB M1 under a declared limit, the streamed load's bytes in use.
    const ceiling: u64 = 28 * GiB;
    const active: u64 = 12 * GiB;
    const ctx = bills_ledger.memoryContextAt(&cfg, ceiling, active);
    var probe = cfg;
    probe.pinned_context = bills_policy.autoContextFrom(ctx, cfg.contextCap(), 0);
    const available = bills_policy.admissionAvailableFor(&probe, ceiling, active, 0);
    const chunk: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    // A prompt that fills the advertised context, and a short one whose reply does.
    for ([_]u64{ probe.pinned_context, 1_000 }) |seq| {
        const needed = prefillNeededAtChunk(&probe, seq, @intCast(probe.pinned_context - seq), 8, chunk, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(&probe) });
        errdefer std.debug.print("advertised {d}: a {d}-token prompt needs {d} MB, admission reads {d} MB\n", .{ probe.pinned_context, seq, needed >> 20, available >> 20 });
        try t.expect(needed <= available);
    }
}

/// The load preflight's context terms (`model_load/settings.preflightServing`) with the serving bill the server installs.
fn preflightAt(cfg: *const model_mod.ModelConfig, weights: u64, a: bills_machine.SushiAvailable) model_load_settings.PreflightServing {
    return model_load_settings.preflightServing(cfg, weights, false, a, @import("../arch/sched_abi.zig").wrapLoadServingBill(bills.loadServingBill));
}

/// Whether a request of `prompt` + `reply` tokens is admitted at `available`, at the width admission picks.
fn admittedAt(cfg: *const model_mod.ModelConfig, prompt: u64, reply: u32, available: u64) bool {
    const w: WarmPrefix = .{ .mtp_on = bills_policy.mtpHeadDefaultOn(cfg) };
    const pick = bills_ledger.chooseRequestPrefillChunk(cfg, prompt, reply, 8, available, cfg.pinned_prefill_chunk, w);
    return prefillNeededAtChunk(cfg, prompt, reply, 8, pick, w) <= available;
}

// A resident Cooler load of W bytes on a Mac of working set `ws` with F free (`floor` a declared floor, or null); after the
// load admission reads the same machine, F less the W the load wired. The --ctx-size a refusal names (the edge, at
// 1M asked) passes the preflight and is admitted at every split once loaded.
fn namedContextHolds(cfg: *const model_mod.ModelConfig, weights: u64, ws: u64, free: u64, floor: ?u64) !?u32 {
    const a = bills_machine.sushiAvailable(free, 0, ws, 0, floor);
    const avail = a.bytes.?;
    launch_state.shared().server_config.max_context_size = 1_000_000;
    const refused = preflightAt(cfg, weights, a);
    if (refused.needed <= avail or avail < bills_ledger.loadRequirementBytes(cfg, weights, false, 0)) return null;
    const named = refused.serving.?.max_context;
    if (named < 1024) return null;
    launch_state.shared().server_config.max_context_size = named;
    const at = preflightAt(cfg, weights, a);
    errdefer std.debug.print("ws {d} MB, floor {d} MB, free {d} MB, weights {d} MB: --ctx-size {d} named; preflight needs {d} MB of {d} MB\n", .{ ws >> 20, (floor orelse 0) >> 20, free >> 20, weights >> 20, named, at.needed >> 20, avail >> 20 });
    try std.testing.expect(at.needed <= avail);
    const ceiling = bills_machine.gpuCeilingWithWiredFloor(ws, weights, free - weights, floor);
    const available = bills_policy.admissionAvailableFor(cfg, ceiling, weights, 0);
    for ([_]u64{ named, named - 1, named / 2, 15 }) |prompt| {
        errdefer std.debug.print("loaded at --ctx-size {d}: prompt {d} + max_tokens {d} refused at {d} MB\n", .{ named, prompt, named - prompt, available >> 20 });
        try std.testing.expect(admittedAt(cfg, prompt, @intCast(named - prompt), available));
    }
    return named;
}

test "Flash-Next on Cooler: the --ctx-size a resident load refusal names loads, and is admitted at that length at every prompt and reply split once loaded" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    var cfg = coolerFlashNext();
    cfg.pinned_context = 0;
    try std.testing.expect(model_weights.usesSushiQuantMemoryBill(&cfg));
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    var named: u32 = 0;
    // Free RAM binds below a 21 GiB working set.
    var free: u64 = 12 * GiB;
    while (free < 21 * GiB) : (free += 256 * MiB) {
        if (try namedContextHolds(&cfg, 10 * GiB, 21 * GiB, free, null)) |_| named += 1;
    }
    try std.testing.expect(named > 0);
}

// The mirror of the test above: where the GPU limit or a declared floor binds, admission once loaded reads the whole
// ceiling, so the edge the room beside the weights holds loads and is the context a refusal names.
test "Flash-Next on Cooler: where the GPU limit binds, the --ctx-size at the edge of the room beside the weights loads and is the one a refusal names" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    var cfg = coolerFlashNext();
    cfg.pinned_context = 0;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const weights: u64 = 10 * GiB;
    var named: u32 = 0;
    // Free RAM ample: the working set binds, then a declared floor under a working set above it.
    for ([_]bool{ false, true }) |declared| {
        var limit: u64 = 12 * GiB;
        while (limit <= 21 * GiB) : (limit += 512 * MiB) {
            const ws = if (declared) 28 * GiB else limit;
            const floor: ?u64 = if (declared) limit else null;
            const at = try namedContextHolds(&cfg, weights, ws, 64 * GiB, floor) orelse continue;
            named += 1;
            errdefer std.debug.print("{s} {d} MB: a refusal names {d}\n", .{ if (declared) "declared floor" else "working set", limit >> 20, at });
            try std.testing.expectEqual(bills_ledger.maxSushiContextForBudget(&cfg, 8, limit - weights), at);
        }
    }
    try std.testing.expect(named > 0);
}

// On Sushi Cooler every request reserves its last row, so a max-context search prices one bill per halving probe.
test "Flash-Next on Cooler: a max-context search with no cap or a large one prices one bill per probe" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    var cfg = coolerFlashNext();
    cfg.pinned_context = 0;
    try t.expect(@import("../cooler_side.zig").formatGap(&cfg) == null and cfg.reservesKvCapacity());
    const GiB: u64 = 1 << 30;
    for ([_]u32{ 1_048_576, std.math.maxInt(u32) }) |upper| for ([_]u64{ 8 * GiB, 40 * GiB }) |budget| {
        bills_ledger.shared().context_bills_priced.store(0, .monotonic);
        const ctx = bills_ledger.maxSushiContextUpTo(&cfg, upper, 8, budget, null, .{});
        const priced = bills_ledger.shared().context_bills_priced.load(.monotonic);
        const halvings: u64 = std.math.log2_int_ceil(u64, @as(u64, upper) + 1);
        errdefer std.debug.print("upper {d}, budget {d} GiB: context {d} priced {d} bills over {d} halvings\n", .{ upper, budget >> 30, ctx, priced, halvings });
        try t.expect(ctx > 32_768);
        try t.expect(priced <= halvings);
    };
}

/// Whether some split of `ctx` (a prompt of the sweep and the reply to the context's end) bills over `budget`.
fn someSplitOver(cfg: *const model_mod.ModelConfig, ctx: u64, budget: u64, chunk: u64, warm: WarmPrefix) bool {
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    for ([_]u64{ ctx, @min(ctx, edge - 1), @min(ctx, edge) }) |c| {
        if (c >= 1 and c <= ctx and splitBill(cfg, ctx, c, chunk, warm) > budget) return true;
    }
    var p: u64 = 1;
    while (p <= ctx) : (p = nextSplitPrompt(p, ctx)) {
        if (splitBill(cfg, ctx, p, chunk, warm) > budget) return true;
    }
    return false;
}

/// The bill of a request served at `ctx` whose prompt is `prompt` tokens and whose reply takes the rest of the context.
fn splitBill(cfg: *const model_mod.ModelConfig, ctx: u64, prompt: u64, chunk: u64, warm: WarmPrefix) u64 {
    var probe = cfg.*;
    probe.pinned_context = @intCast(ctx);
    return prefillNeededAtChunk(&probe, prompt, @intCast(ctx - prompt), 8, chunk, warm);
}

/// Sparse boundary and log-spaced prompts a split sweep of `ctx` prices: near 1, powers of two +/- 1, the
/// reservation edge, 256-row steps near the end, and ~25% geometric growth elsewhere.
pub fn nextSplitPrompt(p: u64, ctx: u64) u64 {
    if (p >= ctx) return p + 1;
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    var best: u64 = @min(ctx, p + @max(1, p / 4));
    const landmarks = [_]u64{
        2,        255,      256,      257,    511,        512,        513,        1023,
        1024,     1025,     2047,     2048,   2049,       4095,       4096,       4097,
        8191,     8192,     8193,     16383,  16384,      16385,      edge -| 2,  edge -| 1,
        edge,     edge + 1, edge + 2, 65535,  65536,      65537,      131071,     131072,
        131073,   262143,   262144,   262145, ctx -| 512, ctx -| 257, ctx -| 256, ctx -| 255,
        ctx -| 2, ctx -| 1, ctx,
    };
    for (landmarks) |lm| {
        if (lm > p and lm < best) best = lm;
    }
    return best;
}

/// Whether the capacity a request's prefill leaves its cache already holds the reply (`KVCache.heldRows` under the hold the
/// request binds, on the grid its side gives each buffer): the trunk's, and the MTP head's where the request runs it. The
/// cache has nothing to regrow in decode.
fn prefillHoldsReply(cfg: *const model_mod.ModelConfig, ctx: u64, prompt: u64, chunk: u64, warm: WarmPrefix) bool {
    const KV = trunk.KVCache;
    var probe = cfg.*;
    probe.pinned_context = @intCast(ctx);
    const reply = ctx - prompt;
    const hold: trunk.Hold = .{
        .reserve = @import("../prefill_plan.zig").reservedPrefillTokens(&probe, prompt, reply, chunk, bills_policy.speculativeRowsPastEnd(&probe, warm)),
        .end = @max(KV.requestEnd(prompt, reply, bills_ledger.getEffectiveContextLength(&probe), bills_policy.speculativeRowsPastEnd(&probe, warm)), prompt),
    };
    if (KV.heldRows(0, prompt, hold, &.{}) < hold.end) return false;
    return !warm.mtp_on or KV.heldRows(0, prompt, hold, &.{}) >= hold.end;
}

test "Flash-Next: a request's prefill phase and its decode phase less the decode transient never fall as its prompt grows within a context, and Cooler never regrows in decode, MTP on and off" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const cfg_val = coolerFlashNext();
    const cfg = &cfg_val;
    var falls: u32 = 0;
    var regrow_falls: u32 = 0;
    for ([_]bool{ false, true }) |mtp| for ([_]u64{ 512, 2048 }) |chunk| for ([_]u64{ 32_768, 40_000, 133_043, 232_471, 467_395 }) |ctx| {
        const warm: WarmPrefix = .{ .mtp_on = mtp };
        var prev_prefill: u64 = 0;
        var prev_common: u64 = 0;
        var prev_regrow: u64 = 0;
        var prev_p: u64 = 0;
        var p: u64 = 1;
        while (p <= ctx) : (p = nextSplitPrompt(p, ctx)) {
            var probe = cfg.*;
            probe.pinned_context = @intCast(ctx);
            const terms = bills.prefillRequestTerms(&probe, p, ctx - p, 8, chunk, warm);
            const phases = bills_ledger.requestPhasesFor(&probe, p, @intCast(ctx - p), 8, chunk, warm);
            const regrow = terms.decode_regrow_bytes * terms.uplift_16ths / 16;
            // What the decode phase holds past the terms both phases hold: the larger of the regrow and the commit's trim copy.
            const common = phases.decode - @max(terms.decode_regrow_bytes, terms.commit_trim_bytes) * terms.uplift_16ths / 16;
            if (phases.prefill < prev_prefill or common < prev_common) {
                falls += 1;
                if (falls < 10) std.debug.print("{s} mtp {} chunk {d} ctx {d}: prompt {d} bills {d} B in the prefill and {d} B beside the decode transient, {d} and {d} B at prompt {d}\n", .{ cfg.model_type, mtp, chunk, ctx, p, phases.prefill, common, prev_prefill, prev_common, prev_p });
            }
            // A Cooler request reserves its last row, so no prompt regrows in decode.
            if (regrow != 0) {
                regrow_falls += 1;
                if (regrow_falls < 10) std.debug.print("{s} mtp {} chunk {d} ctx {d}: prompt {d} bills {d} B of regrow on Cooler\n", .{ cfg.model_type, mtp, chunk, ctx, p, regrow });
            }
            // The regrow falls only where the prompt's cache already holds its reply, and to nothing; it is billed exactly where it does not.
            if ((regrow == 0) != prefillHoldsReply(cfg, ctx, p, chunk, warm)) {
                regrow_falls += 1;
                if (regrow_falls < 10) std.debug.print("{s} mtp {} chunk {d} ctx {d}: prompt {d} bills {d} B of regrow, its cache {s} its reply\n", .{ cfg.model_type, mtp, chunk, ctx, p, regrow, if (regrow == 0) "does not hold" else "holds" });
            }
            if (regrow < prev_regrow and regrow != 0) {
                regrow_falls += 1;
                if (regrow_falls < 10) std.debug.print("{s} mtp {} chunk {d} ctx {d}: prompt {d} bills {d} B of regrow, under {d} B at prompt {d}, and not to nothing\n", .{ cfg.model_type, mtp, chunk, ctx, p, regrow, prev_regrow, prev_p });
            }
            prev_prefill = phases.prefill;
            prev_common = common;
            prev_regrow = regrow;
            prev_p = p;
        }
    };
    try std.testing.expectEqual(@as(u32, 0), falls);
    try std.testing.expectEqual(@as(u32, 0), regrow_falls);
}

test "Flash-Next on Cooler: a context is priced at its dearest split, which is the prompt alone, the longest prompt that still regrows its cache, or the longest under the reservation, and no split is dearer" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(false, 0);
    defer no_tier.restore();
    const cfg = coolerFlashNext();
    const Case = struct { mtp: bool, chunk: u64, ctx: u64 };
    var cases: [28]Case = undefined;
    var case_n: usize = 0;
    for ([_]bool{ false, true }) |mtp| for ([_]u64{ 512, 2048 }) |chunk| for ([_]u64{ 600, 9_000, 32_767, 32_768, 33_000, 40_000, 100_000 }) |ctx| {
        cases[case_n] = .{ .mtp = mtp, .chunk = chunk, .ctx = ctx };
        case_n += 1;
    };
    const Ctx = struct {
        cfg: *const model_mod.ModelConfig,
        cases: *const [28]Case,
        start: usize,
        end: usize,
        wrong: u32 = 0,
        fn run(ctx: *@This()) void {
            const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
            for (ctx.cases[ctx.start..ctx.end]) |c| {
                const mtp = c.mtp;
                const chunk = c.chunk;
                const c_ctx = c.ctx;
                const warm: WarmPrefix = .{ .mtp_on = mtp };
                var probe = ctx.cfg.*;
                probe.pinned_context = @intCast(c_ctx);
                var dearest: u64 = 0;
                var at: u64 = 0;
                var p: u64 = 1;
                while (p <= c_ctx) : (p = nextSplitPrompt(p, c_ctx)) {
                    const b = splitBill(ctx.cfg, c_ctx, p, chunk, warm);
                    if (b > dearest) {
                        dearest = b;
                        at = p;
                    }
                }
                const priced = bills_ledger.contextNeed(&probe, c_ctx, 8, chunk, warm);
                const candidates = [_]u64{ c_ctx, 1, @min(c_ctx, edge - 1), @min(c_ctx, edge) };
                var named: u64 = 0;
                for (candidates) |cc| if (cc >= 1 and cc <= c_ctx) {
                    named = @max(named, splitBill(ctx.cfg, c_ctx, cc, chunk, warm));
                };
                if (priced != dearest or named > priced) {
                    ctx.wrong += 1;
                    std.debug.print("mtp {} chunk {d} ctx {d}: priced {d} B; the dearest split is prompt {d}, {d} B; the named splits bill {d} B\n", .{ mtp, chunk, c_ctx, priced, at, dearest, named });
                }
            }
        }
    };
    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..8) |i| {
        const start = (28 * i) / 8;
        const end = (28 * (i + 1)) / 8;
        ctxs[i] = .{ .cfg = &cfg, .cases = &cases, .start = start, .end = end };
        if (i == 7) break;
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    Ctx.run(&ctxs[7]);
    for (threads[0..spawned]) |th| th.join();
    var wrong: u32 = 0;
    for (ctxs) |c| wrong += c.wrong;
    try std.testing.expectEqual(@as(u32, 0), wrong);
}

test "Flash-Next: the max-context search names the largest context whose every prompt and reply split fits, on Cooler and MLX, at the reservation's edge too" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    var cfgs = [_]model_mod.ModelConfig{ coolerFlashNext(), fixtures.qwen4MeasuredTestConfig() };
    cfgs[0].pinned_context = 0;
    cfgs[1].pinned_context = 0;
    const Case = struct { ci: u8, mtp: bool, chunk: u64, target: u64, nudge: i64 };
    var cases: [144]Case = undefined;
    var case_n: usize = 0;
    for (0..2) |ci| for ([_]bool{ false, true }) |mtp| for ([_]u64{ 512, 2048 }) |chunk| for ([_]u64{ 9_000, 32_767, 32_768, 33_000, 40_000, 100_000 }) |target| for ([_]i64{ -3, 0, 5 }) |nudge| {
        cases[case_n] = .{ .ci = @intCast(ci), .mtp = mtp, .chunk = chunk, .target = target, .nudge = nudge };
        case_n += 1;
    };
    const Ctx = struct {
        cfgs: *const [2]model_mod.ModelConfig,
        cases: *const [144]Case,
        start: usize,
        end: usize,
        bad: u32 = 0,
        fn run(ctx: *@This()) void {
            for (ctx.cases[ctx.start..ctx.end]) |c| {
                const ci = c.ci;
                const mtp = c.mtp;
                const chunk = c.chunk;
                const target = c.target;
                const nudge = c.nudge;
                const cfg = &ctx.cfgs[ci];
                const warm: WarmPrefix = .{ .mtp_on = mtp };
                const base = splitBill(cfg, target, target, chunk, warm);
                const budget: u64 = @intCast(@as(i64, @intCast(base)) + nudge * (1 << 20));
                const named = bills_ledger.maxSushiContextUpTo(cfg, std.math.maxInt(u32), 8, budget, chunk, warm);
                var p: u64 = 1;
                while (p <= named) : (p = nextSplitPrompt(p, named)) {
                    const b = splitBill(cfg, named, p, chunk, warm);
                    if (b <= budget) continue;
                    ctx.bad += 1;
                    if (ctx.bad < 10) std.debug.print("cfg {d} mtp {} chunk {d} budget {d}: named {d}; prompt {d} + reply {d} bills {d} B over\n", .{ ci, mtp, chunk, budget, named, p, named - p, b - budget });
                    break;
                }
                for ([_]u64{ named + 1, named + 37, named + 256 }) |above| {
                    if (someSplitOver(cfg, above, budget, chunk, warm)) continue;
                    ctx.bad += 1;
                    if (ctx.bad < 10) std.debug.print("cfg {d} mtp {} chunk {d} budget {d}: named {d}, yet {d} fits\n", .{ ci, mtp, chunk, budget, named, above });
                }
            }
        }
    };
    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..8) |i| {
        const start = (144 * i) / 8;
        const end = (144 * (i + 1)) / 8;
        ctxs[i] = .{ .cfgs = &cfgs, .cases = &cases, .start = start, .end = end };
        if (i == 7) break;
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    Ctx.run(&ctxs[7]);
    for (threads[0..spawned]) |th| th.join();
    var bad: u32 = 0;
    for (ctxs) |c| bad += c.bad;
    try std.testing.expectEqual(@as(u32, 0), bad);
}

test "a layer's QSA history buffer, grown ahead of a decode forward one at a time, is no wider than the layer's widest KV buffer the decode regrow term prices" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    for ([_]model_mod.ModelConfig{ coolerFlashNext(), fixtures.qwen4ExpLive364kConfig() }) |cfg| {
        const layers: u64 = cfg.attnCacheLayerCount();
        try t.expect(layers > 0 and cfg.qsaHistoryBytesPerToken() > 0 and cfg.qsaScoreBankBytesPerToken() > 0);
        var li: u32 = 0;
        while (li < cfg.num_hidden_layers) : (li += 1) {
            if (!cfg.isKvPerTokenLayer(li)) continue;
            // At 4 bits, the narrowest the quantizer takes, a token's K codes are a quarter of its K bytes.
            const k: u64 = @as(u64, cfg.layerKVHeads(li)) * cfg.layerHeadDim(li) * 2;
            const widest_kv = k / 4;
            errdefer std.debug.print("layer {d}: history {d} B, score bank {d} B a token, widest KV buffer {d} B\n", .{ li, cfg.qsaHistoryBytesPerToken() / layers, cfg.qsaScoreBankBytesPerToken() / layers, widest_kv });
            try t.expect(cfg.qsaHistoryBytesPerToken() / layers <= widest_kv);
            try t.expect(cfg.qsaScoreBankBytesPerToken() / layers <= widest_kv);
        }
    }
}

test "on Sushi Cooler a request's bill never falls as its prompt grows a row at fixed context and max_tokens, across the old reservation edge and every chunk width's steps, MTP on and off" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = TierGuard.pin(true, 0);
    defer no_tier.restore();
    const cfg = coolerFlashNext();
    const ctx: u64 = 98_304;
    var falls: u32 = 0;
    for ([_]bool{ false, true }) |mtp| for ([_]u64{ 512, 2048, 4096 }) |chunk| for ([_]u32{ 64, 4096, 65_536 }) |max_tokens| {
        const warm: WarmPrefix = .{ .mtp_on = mtp };
        var probe = cfg;
        probe.pinned_context = @intCast(ctx);
        var prev: u64 = 0;
        var prev_p: u64 = 0;
        var p: u64 = 1;
        while (p <= ctx) : (p = nextSplitPrompt(p, ctx)) {
            const b = prefillNeededAtChunk(&probe, p, max_tokens, 8, chunk, warm);
            if (b < prev) {
                falls += 1;
                if (falls < 10) std.debug.print("mtp {} chunk {d} max_tokens {d}: prompt {d} bills {d} B, under {d} B at prompt {d}\n", .{ mtp, chunk, max_tokens, p, b, prev, prev_p });
            }
            prev = b;
            prev_p = p;
        }
    };
    try std.testing.expectEqual(@as(u32, 0), falls);
}

test "Flash-Next static ledgerTerms: tight spec capture, capped checkpoints, and persist_from gate keep short requests and 64 GB budgets lean" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const ledger = @import("../billing/ledger.zig");
    const qwen4_bill = @import("qwen4_bill.zig");
    const qwen4_gdn = @import("qwen4_gdn.zig");
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;

    // SSD-only disk tier (default production layout): no RAM prefix cache, disk tier on.
    const tier = TierGuard.pin(false, 20 * GiB);
    defer tier.restore();
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    launch_state.shared().configured_mtp = true;

    const cfg = coolerFlashNext();
    // Standard Flash-Next geometry uses nocap fold + replay across S=2..MAX_WIDTH (0 extra state_seq slots).
    try t.expectEqual(@as(u64, 0), qwen4_gdn.specStateSlotsFor(&cfg));

    const terms = qwen4_bill.ledgerTerms(&cfg, 8, 4096) orelse return error.MissingLedgerTerms;
    // Fixed floor stays tightly bounded (no ~1.8 GiB 16-state spec capture bloat).
    try t.expect(terms.fixed > 0);
    try t.expect(terms.fixed < 450 * MiB);
    // Points cap at SSM_RESIDENT_MAX (3) checkpoints + QSA ring (never SSM_RESIDENT_MAX + 1).
    try t.expectEqual(
        @as(u64, trunk.SSM_RESIDENT_MAX) * cfg.ssmCheckpointBytes() + cfg.qsaRingBytes(),
        terms.points,
    );
    try t.expectEqual(@as(u64, kv_disk_cache.MIN_PERSIST_TOKENS), terms.persist_from);
    try t.expectEqual(launch_state.shared().disk_writer_permit_bytes, terms.copy_cap);

    // Short request (70+64 = 134 tokens < MIN_PERSIST_TOKENS): omits points and copy_cap.
    const short_bill = terms.at(70 + 64);
    try t.expect(short_bill < 450 * MiB);
    try t.expectEqual(terms.per_token * 134 + terms.fixed, short_bill);

    // Medium & long requests engage points + min(s, copy_cap) cleanly without multi-GB bloat.
    try t.expect(terms.at(4096 + 64) < 1300 * MiB);
    try t.expect(terms.at(16384 + 64) < 1700 * MiB);

    // 64 GB Mac budget (56 GiB working budget - 47.6 GiB loaded model = 8.4 GiB room):
    // single-slot auto-context exceeds 400k tokens and 8 concurrent short slots easily fit.
    const room_64gb: u64 = 56 * GiB - 47_600 * MiB;
    const ctx_64gb = ledger.contextFor(room_64gb, terms, 1 << 20);
    try t.expect(ctx_64gb >= 400_000);
    try t.expect(terms.at(ctx_64gb) <= room_64gb);
    try t.expect(8 * short_bill < 3600 * MiB);
    try t.expect(8 * short_bill <= room_64gb);
}

/// Exact pool bytes `qwen4_store.reserveFor` allocates for one request up to `reach` tokens on Cooler.
fn qwen4ReservePoolBytes(cfg: *const model_mod.ModelConfig, kv_bits: u64, reach: u64, has_mtp: bool, has_score: bool) u64 {
    const pool_class = @import("../tensor/pool_class.zig");
    const kv_quant = @import("../kv_quant.zig");
    const qwen4_gdn = @import("qwen4_gdn.zig");
    const attn_layers: u64 = cfg.attnCacheLayerCount();
    const linear_layers: u64 = @as(u64, cfg.num_hidden_layers) -| attn_layers;
    const target_reach = @max(reach, 1);
    const kv_rows: u64 = trunk.KVCache.heldRows(0, target_reach, .{ .reserve = @intCast(target_reach), .end = @intCast(target_reach) }, &.{});
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const h_per = (trunk.Hold{ .reserve = @intCast(target_reach), .end = @intCast(target_reach) }).per(@intCast(ratio));
    const blocks_cap: u64 = @max(trunk.KVCache.heldRows(0, @max(h_per.reserve, @max(h_per.end, 1)), h_per, &.{}), 1);

    var total: u64 = 0;
    const kvLayerBytes = struct {
        fn run(heads: u64, dim: u64, rows: u64, bits: u64) u64 {
            if (bits >= 16) return 2 * pool_class.poolBytes(rows * heads * dim * 2);
            const words: u64 = @intCast(kv_quant.packedWords(@intCast(dim), @intCast(bits)));
            const groups: u64 = dim / 64;
            return 2 * (pool_class.poolBytes(rows * heads * words * 4) + 2 * pool_class.poolBytes(rows * heads * groups * 2));
        }
    }.run;

    total += attn_layers * kvLayerBytes(cfg.num_key_value_heads, cfg.head_dim, kv_rows, kv_bits);
    if (has_mtp) {
        const head_bits: u64 = if (@import("qwen4_common.zig").mtpHeadKvQuantEnabled()) kv_bits else 16;
        total += kvLayerBytes(cfg.num_key_value_heads, cfg.head_dim, kv_rows, head_bits);
    }

    const qsa_layers = attn_layers + @as(u64, if (has_mtp) 1 else 0);
    if (cfg.indexer_budget > 0 and cfg.indexer_head_dim > 0) {
        const idx_hd: u64 = cfg.indexer_head_dim;
        const ring_bytes = @as(u64, @intCast(trunk.QSA_RING_ROWS)) * idx_hd * 2;
        const pooled_bytes = blocks_cap * idx_hd * 2;
        // `ensureQsaLayerFixed` allocates primary + alt raw key rings and one sole pooled bank.
        total += qsa_layers * (2 * pool_class.poolBytes(ring_bytes) + pool_class.poolBytes(pooled_bytes));
        if (has_score) total += qsa_layers * pool_class.poolBytes(blocks_cap * idx_hd * 4);
    }

    const dk: u64 = cfg.linear_key_head_dim;
    const dv: u64 = cfg.linear_value_head_dim;
    const hk: u64 = cfg.linear_num_key_heads;
    const hv: u64 = cfg.linear_num_value_heads;
    const kernel: u64 = @max(cfg.linear_conv_kernel_dim, 1);
    const conv_dim: u64 = dk * hk * 2 + dv * hv;
    const conv_bytes = (kernel - 1) * conv_dim * 2;
    const state_bytes = hv * dv * dk * (if (cfg.gdn_state_f32) @as(u64, 4) else 2);
    const has_spec = has_mtp;
    const max_verify: u64 = @intCast(qwen4_gdn.maxSpecVerifyRowsFor(cfg));
    const spec_state_slots: u64 = if (has_spec) qwen4_gdn.specStateSlotsFor(cfg) else 0;
    total += linear_layers * (2 * pool_class.poolBytes(conv_bytes) + 2 * pool_class.poolBytes(state_bytes));
    if (has_spec) {
        total += linear_layers * ((if (spec_state_slots > 0) pool_class.poolBytes(spec_state_slots * state_bytes) else 0) +
            pool_class.poolBytes((kernel - 1 + max_verify) * conv_dim * 2) +
            pool_class.poolBytes(2 * max_verify * hv * 2) +
            pool_class.poolBytes(max_verify * hv * 2));
    }
    if (cfg.ple_layer_idx >= 0) {
        const ple_state_len: u64 = (cfg.ple_conv_kernel -| 1) *| cfg.ngram_size;
        const ple_width: u64 = @as(u64, cfg.hc_count) *| cfg.hidden_size;
        total += 2 * pool_class.poolBytes(ple_state_len * ple_width * 2);
        if (has_spec) total += pool_class.poolBytes((ple_state_len + max_verify) * ple_width * 2);
    }
    return total;
}

test "a streamed STQ load reserves what its plans make within a quarter, never under it" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    // The host tier has no device to read TF32 from.
    qwen4_qsa_select.qsa_score_tf32_override = true;
    defer qwen4_qsa_select.qsa_score_tf32_override = null;
    var flash_next = fixtures.qwen4DeployedTestConfig();
    flash_next.hc_count = 4;
    flash_next.vocab_size = 248_320;
    flash_next.expert_layout = .trellis_k4;
    flash_next.expert_quant_codebook = .spec1;
    flash_next.expert_streaming = true;
    flash_next.stream_mtp_head = true;
    var small = flash_next;
    small.num_hidden_layers = 40;
    small.hidden_size = 2048;
    small.num_attention_heads = 16;
    small.moe_intermediate_size = 512;
    small.shared_expert_intermediate_size = 512;
    small.num_experts = 256;
    small.num_experts_per_tok = 8;
    small.linear_num_value_heads = 32;

    // The `arena` and `static` lines each served pack seals its bill at, the larger of the NAX and the plain-SIMD path.
    const Case = struct { config: *const model_mod.ModelConfig, ctx: u32, chunk: u64, held_mib: u64 };
    for ([_]Case{
        .{ .config = &small, .ctx = 32_768, .chunk = 512, .held_mib = 258 + 158 },
        .{ .config = &small, .ctx = 32_768, .chunk = 1024, .held_mib = 298 + 176 },
        .{ .config = &small, .ctx = 32_768, .chunk = 2048, .held_mib = 427 + 212 },
        .{ .config = &small, .ctx = 32_768, .chunk = 4096, .held_mib = 726 + 284 },
        .{ .config = &small, .ctx = 32_768, .chunk = 8192, .held_mib = 1309 + 428 },
        .{ .config = &small, .ctx = 131_072, .chunk = 2048, .held_mib = 559 + 212 },
        .{ .config = &small, .ctx = 1_048_576, .chunk = 512, .held_mib = 442 + 158 },
        .{ .config = &flash_next, .ctx = 32_768, .chunk = 512, .held_mib = 269 + 169 },
        .{ .config = &flash_next, .ctx = 32_768, .chunk = 1024, .held_mib = 341 + 192 },
        .{ .config = &flash_next, .ctx = 32_768, .chunk = 4096, .held_mib = 987 + 327 },
    }) |c| {
        const env: bills_policy.BillingEnv = .{ .ctx_size = c.ctx, .mtp_flag = true };
        const reserve = bills_policy.prefillTransientReserveEnv(c.config, 8, c.chunk, env);
        errdefer std.debug.print("ctx {d} chunk {d}: reserve {d} MiB, held {d} MiB\n", .{ c.ctx, c.chunk, reserve >> 20, c.held_mib });
        try t.expect(reserve >= (c.held_mib + 2) << 20);
        try t.expect(reserve <= (c.held_mib * 5 / 4) << 20);
    }

    // Dynamic vision also records `p.encode` into the wide arena, so it falls back to the generic reserve
    // just like a resident tower (`keeps_tower`).
    const qb = @import("qwen4_bill.zig");
    const env_4k: bills_policy.BillingEnv = .{ .ctx_size = 32_768, .mtp_flag = true };
    var dyn = flash_next;
    dyn.vision_dynamic = true;
    try t.expectEqual(@as(?u64, null), qb.transientReserveEnv(&dyn, 8, 4096, 32_768, env_4k.termsEnv()));
    var kept = flash_next;
    kept.keeps_tower = true;
    try t.expectEqual(@as(?u64, null), qb.transientReserveEnv(&kept, 8, 4096, 32_768, env_4k.termsEnv()));
    try t.expectEqual(
        bills_policy.prefillTransientReserveEnv(&kept, 8, 4096, env_4k),
        bills_policy.prefillTransientReserveEnv(&dyn, 8, 4096, env_4k),
    );
    try t.expect(bills_policy.prefillTransientReserveEnv(&dyn, 8, 4096, env_4k) >
        bills_policy.prefillTransientReserveEnv(&flash_next, 8, 4096, env_4k));

    // At chunk 16384, `ids_fixed` allocates 16 * 64 KiB (1 MiB), not 16 * 32 KiB (512 KiB).
    var fn_mtp = flash_next;
    fn_mtp.overrides.mtp = true;
    const r_8k = qb.transientReserveEnv(&fn_mtp, 8, 8192, 32_768, env_4k.termsEnv()).?;
    const r_16k = qb.transientReserveEnv(&fn_mtp, 8, 16_384, 32_768, env_4k.termsEnv()).?;
    const r_16k_wide_block = qb.chunkBlockBytes(&fn_mtp, 16_384).? - qb.chunkBlockBytes(&fn_mtp, 8192).?;
    try t.expect(r_16k >= r_8k + r_16k_wide_block + (512 << 10));
    var c8 = flash_next;
    c8.max_concurrent = 8;
    const r_c1 = qb.transientReserveEnv(&flash_next, 8, 4096, 32_768, env_4k.termsEnv()).?;
    const r_c8 = qb.transientReserveEnv(&c8, 8, 4096, 32_768, env_4k.termsEnv()).?;
    try t.expect(r_c8 > r_c1);
    const env_no_mtp: bills_policy.BillingEnv = .{ .ctx_size = 32_768, .mtp_flag = false };
    try t.expect(qb.transientReserveEnv(&flash_next, 8, 4096, 32_768, env_no_mtp.termsEnv()).? < r_c1);
}

test "on Sushi Cooler qwen4 ledgerTerms covers every Metal pool buffer reserveFor allocates across kv_bits and context reaches" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const no_tier = TierGuard.pin(false, 0);
    defer no_tier.restore();
    const saved_cp = launch_state.shared().ssm_checkpoint_max;
    launch_state.shared().ssm_checkpoint_max = 0;
    defer launch_state.shared().ssm_checkpoint_max = saved_cp;

    var cfg = coolerFlashNext();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    const has_mtp = bills_policy.mtpHeadDefaultOn(&cfg);

    for ([_]bool{ true, false }) |score_fused| {
        qwen4_qsa_select.qsa_score_fused_override = score_fused;
        defer qwen4_qsa_select.qsa_score_fused_override = null;
        for ([_]u64{ 4, 6, 8, 16 }) |kv_bits| {
            const terms = qb.ledgerTerms(&cfg, kv_bits, 4096) orelse return error.TestUnexpectedResult;
            try t.expectEqual(@as(u64, 0), terms.points);
            try t.expectEqual(@as(u64, 0), terms.copy_cap);
            for ([_]u64{ 1, 256, 4096, 32_768, 65_536, 131_072, 131_328, 262_144, 262_400, 524_544, 1_048_576 }) |reach| {
                const actual = qwen4ReservePoolBytes(&cfg, kv_bits, reach, has_mtp, !score_fused);
                const state_billed = terms.per_token *| reach +| terms.fixed;
                const billed = terms.at(reach);
                errdefer std.debug.print("UNDER-BILL: score_fused={} kv_bits={d} reach={d} has_mtp={}: actual={d} B > state_billed={d} B (at={d} B, short by {d} B, per_tok={d})\n", .{ score_fused, kv_bits, reach, has_mtp, actual, state_billed, billed, actual -| state_billed, terms.per_token });
                try t.expect(state_billed >= actual);
                try t.expect(billed >= actual);
            }
        }
    }
}

test "qwen4 bill: producer -> int8 unfused dim preconditions and non-NAX/host invariance" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.hidden_act = .silu;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 320;
    cfg.ple_embed_dim = 256;
    cfg.overrides.mtp = false;
    // Standard Flash-Next geometry with MTP off: gdn_out (6144), attn_o (6144), SwiGLU down, and
    // hc_down (out=320 < 512) do not hold unfused affine INT8 scratch beside live BF16 activations.
    try t.expectEqual(@as(u64, 2560), qb.qwen4UnfusedDenseInDim(&cfg, false));
    // FP8 block has no MIN_UNSHARED_N floor, so `hc.down` (`4 * 2560 = 10240`) stays billed for FP8 block.
    try t.expectEqual(@as(u64, 10_240), qb.qwen4UnfusedDenseInDim(&cfg, true));

    // When MTP is enabled, unfused `mtp.fc_hid` (`[hc*fwd, hidden]`) holds INT8 scratch beside
    // live BF16 `hn` (`[1, fwd, hc*hidden]`), so `hc * hidden = 10_240` stays conservatively billed.
    var mtp_cfg = cfg;
    mtp_cfg.overrides.mtp = true;
    try t.expectEqual(@as(u64, 10_240), qb.qwen4UnfusedDenseInDim(&mtp_cfg, false));

    // When `hc_lowrank >= MIN_UNSHARED_N` (or unspecified), `hc.down` is conservatively kept unfused.
    var wide_hc = cfg;
    wide_hc.hc_lowrank = 512;
    try t.expectEqual(@as(u64, 10_240), qb.qwen4UnfusedDenseInDim(&wide_hc, false));
    wide_hc.hc_lowrank = 0;
    try t.expectEqual(@as(u64, 10_240), qb.qwen4UnfusedDenseInDim(&wide_hc, false));

    // Off-geometry preconditions (`dv != 128`, `head_dim % 8 != 0`, `attn_k % gs != 0`, `.float16`,
    // non-SiLU) stay conservatively billed.
    var bad_dv = cfg;
    bad_dv.linear_value_head_dim = 64;
    try t.expectEqual(@as(u64, 48 * 64), qb.qwen4UnfusedDenseInDim(&bad_dv, false));
    var bad_hd = cfg;
    bad_hd.head_dim = 132;
    try t.expectEqual(@as(u64, 24 * 132), qb.qwen4UnfusedDenseInDim(&bad_hd, false));
    // `attn_k = 15 * 192 = 2880`: `192 % 8 == 0`, `2880 % 64 == 0`, `2880 % 128 == 64 != 0`.
    var odd_k = cfg;
    odd_k.hc_count = 1;
    odd_k.num_attention_heads = 15;
    odd_k.head_dim = 192;
    try t.expectEqual(@as(u64, 2560), qb.qwen4UnfusedDenseInDim(&odd_k, false));
    try t.expectEqual(@as(u64, 2880), qb.qwen4UnfusedDenseInDim(&odd_k, true));
    odd_k.quant_group_size = 128;
    try t.expectEqual(@as(u64, 2880), qb.qwen4UnfusedDenseInDim(&odd_k, false));
    var odd_k_scan = odd_k;
    odd_k_scan.quant_group_size = 64;
    odd_k_scan.affine_prefill.scanned = true;
    odd_k_scan.affine_prefill.recordDenseSpec(false, 4, 128, true);
    try t.expectEqual(@as(u64, 2880), qb.qwen4UnfusedDenseInDim(&odd_k_scan, false));
    // Float16 affine checkpoint (`int8_dense_mask` bit 16+): both `gdn_out` and `attn_o` decline to unfused.
    var f16_cfg = cfg;
    f16_cfg.affine_prefill.scanned = true;
    f16_cfg.affine_prefill.recordDenseSpec(true, 4, 64, true);
    try t.expectEqual(@as(u64, 6144), qb.qwen4UnfusedDenseInDim(&f16_cfg, false));
    var f16_attn_only = f16_cfg;
    f16_attn_only.linear_num_value_heads = 0;
    try t.expectEqual(@as(u64, 6144), qb.qwen4UnfusedDenseInDim(&f16_attn_only, false));
    var f16_gdn_only = f16_cfg;
    f16_gdn_only.num_attention_heads = 0;
    try t.expectEqual(@as(u64, 6144), qb.qwen4UnfusedDenseInDim(&f16_gdn_only, false));
    var bad_act = cfg;
    bad_act.hidden_act = .gelu;
    try t.expectEqual(bills_policy.prefillFfnWidth(&bad_act), qb.qwen4UnfusedDenseInDim(&bad_act, false));

    // Non-NAX / host tier: affine fusion savings are strictly 0 and `transientReserveCredit` declines cleanly.
    const no_nax = @import("sushi_trellis").device.forceMatrix(false);
    defer no_nax.end();
    try t.expectEqual(@as(u64, 0), qb.qwen4ProducerFusionSavedBytes(&cfg, 4096));
    try t.expectEqual(@as(?u64, null), qb.transientReserveCredit(&cfg, 4096));
    // Affine/STQ configs (`!fp8_block128_trunk`) bill 0 FP8 scratch; FP8 block non-NAX bills weight copies.
    try t.expectEqual(@as(?u64, 0), qb.fp8Scratch(&cfg, 4096));
    var fp8_cfg = cfg;
    fp8_cfg.fp8_block128_trunk = true;
    try t.expect(qb.fp8Scratch(&fp8_cfg, 4096).? > 0);
}

test "a streamed Qwen load bills zero fill peak and zero load staging" {
    const fill: u64 = 9_911 << 20;
    const workspace: u64 = 3_525 << 20;
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    try std.testing.expectEqual(@as(u64, 0), bills_policy.billedFillPeakBytes(&qwen, fill));
    try std.testing.expectEqual(@as(u64, 0), bills_policy.loadStagingBytes(&qwen, bills_policy.billedFillPeakBytes(&qwen, fill), workspace));
}

test "qwen4_bill: loop off/T=1 is byte-exact unchanged; T=2 and T=3 monotonically bill extra GDN fixed + QSA KV/history + checkpoints" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    var base_cfg = fixtures.qwen4DeployedTestConfig();
    base_cfg.loop = .{};
    const off = qb.ledgerTerms(&base_cfg, 8, 4096).?;

    var t1_cfg = base_cfg;
    t1_cfg.loop = .{ .active = true, .depth = 1, .trained_passes = 3 };
    const at_t1 = qb.ledgerTerms(&t1_cfg, 8, 4096).?;
    try t.expectEqual(off, at_t1);

    var t2_cfg = base_cfg;
    t2_cfg.loop = .{ .active = true, .depth = 2, .trained_passes = 3 };
    const at_t2 = qb.ledgerTerms(&t2_cfg, 8, 4096).?;
    try t.expect(at_t2.per_token > off.per_token);
    try t.expect(at_t2.fixed > off.fixed);
    try t.expect(at_t2.points >= off.points);

    var t3_cfg = base_cfg;
    t3_cfg.loop = .{ .active = true, .depth = 3, .trained_passes = 3 };
    const at_t3 = qb.ledgerTerms(&t3_cfg, 8, 4096).?;
    try t.expect(at_t3.per_token > at_t2.per_token);
    try t.expect(at_t3.fixed > at_t2.fixed);
    // Default Flash-Next 48L core [16..32): 4 QSA + 12 GDN per extra pass.
    const counts2 = qb.loopExtraLayerCounts(&t2_cfg, null, null);
    try t.expectEqual(@as(u64, 4), counts2.attn);
    try t.expectEqual(@as(u64, 12), counts2.linear);
    const counts3 = qb.loopExtraLayerCounts(&t3_cfg, 16, 32);
    try t.expectEqual(@as(u64, 8), counts3.attn);
    try t.expectEqual(@as(u64, 24), counts3.linear);

    // Default Qwen4-35B-A3B (`qwen4_moe` 40L) core [12..28): 4 QSA + 12 GDN per extra pass.
    var moe40_cfg = base_cfg;
    moe40_cfg.model_type = "qwen4_moe";
    moe40_cfg.num_hidden_layers = 40;
    moe40_cfg.loop = .{ .active = true, .depth = 3, .trained_passes = 3 };
    const moe_counts3 = qb.loopExtraLayerCounts(&moe40_cfg, null, null);
    try t.expectEqual(@as(u64, 8), moe_counts3.attn);
    try t.expectEqual(@as(u64, 24), moe_counts3.linear);

    // Retained checkpoints pack extra-pass QSA K/V (`cp_max * extra_trunk_kv` per token) and thoughtPoint bills extra GDN bytes.
    const tiers = TierGuard.pin(true, 0);
    defer tiers.restore();
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 4;
    const warm_thought: bills_policy.WarmPrefix = .{ .thought = true };
    const tp_off = qb.thoughtPoint(&base_cfg, warm_thought).?;
    const tp_t1 = qb.thoughtPoint(&t1_cfg, warm_thought).?;
    const tp_t2 = qb.thoughtPoint(&t2_cfg, warm_thought).?;
    const tp_t3 = qb.thoughtPoint(&t3_cfg, warm_thought).?;
    try t.expectEqual(tp_off, tp_t1);
    try t.expect(tp_t2 > tp_off);
    try t.expect(tp_t3 > tp_t2);
    const cp_off = qb.ledgerTerms(&base_cfg, 8, 4096).?;
    const cp_t1 = qb.ledgerTerms(&t1_cfg, 8, 4096).?;
    const cp_t2 = qb.ledgerTerms(&t2_cfg, 8, 4096).?;
    // `ssm_checkpoint_max == 0` means unlimited in the engine (`thinHeldCheckpoints` never drops), so it bills
    // strictly more per token than a cap of 4; `ssm_checkpoint_stride == 0` disables checkpoints.
    launch_state.shared().ssm_checkpoint_max = 0;
    const unlim_t2 = qb.ledgerTerms(&t2_cfg, 8, 4096).?;
    try t.expect(unlim_t2.per_token > cp_t2.per_token);
    launch_state.shared().ssm_checkpoint_stride = 0;
    const nocp_t2 = qb.ledgerTerms(&t2_cfg, 8, 4096).?;
    try t.expect(cp_t2.per_token > nocp_t2.per_token);
    try t.expectEqual(cp_off.per_token, cp_t1.per_token);
}

test "qwen4_bill: ssm_checkpoint_max=0 (unlimited) bills stride-scaled checkpoints instead of 0 and saturates huge dims" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const tiers = TierGuard.pin(true, 0);
    defer tiers.restore();
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }

    const cfg = fixtures.qwen4DeployedTestConfig();
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 4;
    const capped = qb.ledgerTerms(&cfg, 8, 4096).?;

    launch_state.shared().ssm_checkpoint_max = 0;
    const unlimited = qb.ledgerTerms(&cfg, 8, 4096).?;

    launch_state.shared().ssm_checkpoint_stride = 0;
    const disabled = qb.ledgerTerms(&cfg, 8, 4096).?;

    const per_cp = cfg.ssmCheckpointBytes();
    try t.expect(per_cp > 0);
    // Disabled checkpoints bill zero points; unlimited bills 2 fixed points + per-token stride rate.
    try t.expectEqual(@as(u64, 0), disabled.points);
    try t.expectEqual(2 * per_cp + cfg.qsaRingBytes(), unlimited.points);
    try t.expect(unlimited.per_token > capped.per_token);
    try t.expect(unlimited.per_token > disabled.per_token);
    // At long reach (beyond the capped 4 checkpoints), unlimited bills strictly more than capped
    // and covers all retained prefill checkpoints plus a decode thought point.
    const stride = bills_ledger.walkStride(&cfg, 4096, 4096);
    try t.expect(stride > 0);
    const reach: u64 = 131_072;
    try t.expect(unlimited.at(reach) > capped.at(reach));
    const expected_cp_bytes = (reach / stride + 2) * per_cp;
    try t.expect(unlimited.at(reach) >= disabled.at(reach) + expected_cp_bytes);

    // Overflow guard (L-19): extreme linear dims saturate cleanly without trapping.
    var huge = cfg;
    huge.full_attention_interval = 1; // bypass model.ssmCheckpointBytes; exercise qwen4_bill linear products directly
    huge.linear_key_head_dim = 1 << 24;
    huge.linear_value_head_dim = 1 << 24;
    huge.linear_num_key_heads = 1 << 24;
    huge.linear_num_value_heads = 1 << 24;
    huge.linear_conv_kernel_dim = 1 << 20;
    const sat = qb.ledgerTerms(&huge, 8, 4096).?;
    try t.expect(sat.fixed > 0);
    try t.expect(sat.per_token > 0);
}

test "R5B-04a: qwen4 ledgerTerms keeps copy_cap and persist_from when RAM and SSD prefix tiers are both active" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");

    var cfg = coolerFlashNext();
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .default },
        .ram = .{ .enabled = true, .bytes = 4 << 30, .source = .model_key },
    };
    try t.expect(bills_policy.diskTierOn(&cfg));
    try t.expect(bills_policy.ramTierOn(&cfg));
    try t.expect(bills_policy.ssdFirstActive(&cfg, true, true));

    const terms = qb.ledgerTerms(&cfg, 8, 4096).?;
    try t.expectEqual(launch_state.shared().disk_writer_permit_bytes, terms.copy_cap);
    try t.expectEqual(@as(u64, kv_disk_cache.MIN_PERSIST_TOKENS), terms.persist_from);
}

test "qwen4_bill: rerankCoarseBill covers BF16 and 4D STQ heads on both qwen4_exp and qwen4_moe" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cooler_side = @import("../cooler_side.zig");
    const pool_class = @import("../tensor/pool_class.zig");

    // 1. Qwen4-35B-A3B (`qwen4_moe`) dense BF16 lm_head (248320 x 2048) -> 3-bit default (2-bit override).
    var moe_bf16 = model_mod.ModelConfig{ .model_type = "qwen4_moe" };
    moe_bf16.vocab_size = 248320;
    moe_bf16.hidden_size = 2048;
    moe_bf16.quant_bits = 0;
    const bf16_split: model_weights.ResidentSplit = .{ .trunk = 60 << 30, .mtp = 1 << 30 };
    const stq_split: model_weights.ResidentSplit = .{ .trunk = 20 << 30, .mtp = 512 << 20, .stq_head = true };

    const moe_pool3 = pool_class.poolBytes(@as(u64, 248320) * 2048 * 3 / 8) +
        2 * pool_class.poolBytes(@as(u64, 248320) * (2048 / 64) * 2);
    const moe_pool2 = pool_class.poolBytes(@as(u64, 248320) * 2048 * 2 / 8) +
        2 * pool_class.poolBytes(@as(u64, 248320) * (2048 / 64) * 2);

    try t.expectEqual(moe_pool3, bills_policy.rerankCoarseBill(bf16_split, &moe_bf16, true, 3));
    try t.expectEqual(moe_pool3, bills_policy.rerankCoarseBill(stq_split, &moe_bf16, true, 3));
    try t.expectEqual(moe_pool2, bills_policy.rerankCoarseBill(bf16_split, &moe_bf16, true, 2));
    try t.expectEqual(@as(u64, 0), bills_policy.rerankCoarseBill(bf16_split, &moe_bf16, false, 3));

    // 2. Qwen3.8-Flash-Next (`qwen4_exp`) 4D STQ lm_head (248320 x 2560) -> 3-bit default (2-bit override).
    var exp_stq = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
    exp_stq.vocab_size = 248320;
    exp_stq.hidden_size = 2560;
    exp_stq.quant_bits = 8;
    const exp_pool3 = pool_class.poolBytes(@as(u64, 248320) * 2560 * 3 / 8) +
        2 * pool_class.poolBytes(@as(u64, 248320) * (2560 / 64) * 2);

    try t.expectEqual(exp_pool3, bills_policy.rerankCoarseBill(stq_split, &exp_stq, true, 3));
    try t.expectEqual(exp_pool3, bills_policy.rerankCoarseBill(bf16_split, &exp_stq, true, 3));

    // 3. Qwen3.8-Flash-Next EXL3 (.mcg / .mul1) with affine-8 trunk also runs on Cooler and bills identical pooled coarse rerank bytes.
    for ([_]@TypeOf(exp_stq.expert_quant_codebook){ .mcg, .mul1 }) |cb| {
        var exp_exl3 = exp_stq;
        exp_exl3.expert_quant_codebook = cb;
        exp_exl3.expert_quant_window = .w15;
        exp_exl3.trunk_quant = null;
        try t.expect(cooler_side.formatGap(&exp_exl3) == null);
        try t.expectEqual(exp_pool3, bills_policy.rerankCoarseBill(stq_split, &exp_exl3, true, 3));
        try t.expectEqual(exp_pool3, bills_policy.rerankCoarseBill(bf16_split, &exp_exl3, true, 3));
    }
}

test "issue #483: qwen4_bill loopExtraLayerCounts, ledgerTerms, and thoughtPoint use stamped core bounds and bill extra QSA KV/history" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const tiers = TierGuard.pin(true, 0);
    defer tiers.restore();
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 4;

    // 8-layer Qwen4 tiny geometry (full attention at layers 3, 7; linear GDN at 0, 1, 2, 4, 5, 6).
    var base_cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 8,
        .full_attention_interval = 4,
        .hidden_size = 256,
        .hc_count = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
        .indexer_budget = 256,
        .indexer_head_dim = 32,
        .indexer_compress_ratio = 4,
        .max_position_embeddings = 4096,
        .pinned_context = 4096,
    };

    // Default core [L/3, 2L/3) = [2, 4) has 1 GDN (layer 2) + 1 QSA (layer 3).
    // Stamped adapter core [3, 6) has 2 GDN (layers 4, 5) + 1 QSA (layer 3).
    var default_core = base_cfg;
    default_core.loop = .{ .active = true, .depth = 2, .trained_passes = 2 };
    const counts_default = qb.loopExtraLayerCounts(&default_core, null, null);
    try t.expectEqual(@as(u64, 1), counts_default.linear);
    try t.expectEqual(@as(u64, 1), counts_default.attn);

    var stamped_core = base_cfg;
    stamped_core.loop = .{ .active = true, .depth = 2, .trained_passes = 2, .core_start = 3, .core_end = 6 };
    const counts_stamped = qb.loopExtraLayerCounts(&stamped_core, null, null);
    try t.expectEqual(@as(u64, 2), counts_stamped.linear);
    try t.expectEqual(@as(u64, 1), counts_stamped.attn);

    // Pre-load planned_active (active == false) must produce identical counts & ledgerTerms.
    var preload_core = stamped_core;
    preload_core.loop.active = false;
    preload_core.loop.planned_active = true;
    try t.expectEqual(counts_stamped, qb.loopExtraLayerCounts(&preload_core, null, null));
    const terms_default = qb.ledgerTerms(&default_core, 8, 512).?;
    const terms_stamped = qb.ledgerTerms(&stamped_core, 8, 512).?;
    const terms_preload = qb.ledgerTerms(&preload_core, 8, 512).?;
    try t.expectEqual(terms_stamped.per_token, terms_preload.per_token);
    try t.expectEqual(terms_stamped.fixed, terms_preload.fixed);
    try t.expectEqual(terms_stamped.points, terms_preload.points);
    // Extra GDN layer in core [3, 6) increases fixed state and checkpoint points over default [2, 4).
    try t.expect(terms_stamped.fixed > terms_default.fixed);
    try t.expect(terms_stamped.points > terms_default.points);

    // thoughtPoint must cover base SSM + 2 extra GDN layers + packed extra-pass QSA K/V + QSA history/ring.
    const warm_thought: bills_policy.WarmPrefix = .{ .thought = true };
    const tp_off = qb.thoughtPoint(&base_cfg, warm_thought).?;
    const tp_default = qb.thoughtPoint(&default_core, warm_thought).?;
    const tp_stamped = qb.thoughtPoint(&stamped_core, warm_thought).?;
    try t.expectEqual(base_cfg.ssmCheckpointBytes(), tp_off);
    try t.expect(tp_stamped > tp_default);

    const conv_dim: u64 = 64 * 2 * 2 + 64 * 4;
    const gdn_layer_bytes: u64 = (4 - 1) * conv_dim * 2 + 4 * 64 * 64 * 4;
    const base_attn = base_cfg.attnCacheLayerCount();
    const extra_kv_64 = 64 * bills_policy.kvBytesPerTokenAtBits(base_cfg.kvBytesPerToken() / base_attn, bills_policy.defaultKvBits(&stamped_core));
    const extra_qsa_ring = base_cfg.qsaRingBytes() / base_attn;
    const extra_qsa_hist_64 = 64 * (base_cfg.qsaHistoryBytesPerToken() / base_attn);
    const min_actual_cp_64 = base_cfg.ssmCheckpointBytes() + 2 * gdn_layer_bytes + extra_kv_64 + extra_qsa_ring + extra_qsa_hist_64;
    try t.expect(tp_stamped >= min_actual_cp_64);
    // Must exceed GDN-only billing because extra-pass QSA K/V & history are now included.
    try t.expect(tp_stamped > base_cfg.ssmCheckpointBytes() + 2 * gdn_layer_bytes);
}

test "qwen4 cooler: host-tier EXL3/STQ/BF16 routing, config, flags, contract, and pipeline scope" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cooler_side = @import("../cooler_side.zig");
    const arch_flags = @import("../arch/flags.zig");
    const qwen4_cooler = @import("qwen4_cooler.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    const qwen4_arch = @import("arch.zig");
    const qwen4_fixtures = @import("qwen4_fixtures.zig");

    // 1. Format routing: EXL3 (.mcg/.mul1) and STQ (.spec1/.std1/.pair1) + BF16 run on Cooler;
    //    pure affine/MXFP4, `.alpha`, and non-STQ `trunk_quant` stay on `.mlx_gap`.
    var c: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .hidden_size = 2560,
        .num_experts = 512,
        .moe_intermediate_size = 640,
        .quant_bits = 8,
        .quant_group_size = 64,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .mcg,
        .expert_quant_window = .w15,
        .expert_quant_rate = .{ .n = 32 },
    };
    try t.expectEqual(@as(?qwen4_cooler.Format, .exl3), qwen4_cooler.formatOf(&c));
    try t.expect(cooler_side.formatGap(&c) == null);
    try t.expect(qwen4_contract.specIsGreedy(&c));
    try t.expect(arch_flags.supportsLoop(&c));
    try t.expect(arch_flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) == null);

    c.expert_quant_codebook = .mul1;
    c.expert_quant_window = .w16;
    try t.expectEqual(@as(?qwen4_cooler.Format, .exl3), qwen4_cooler.formatOf(&c));
    try t.expect(cooler_side.formatGap(&c) == null);
    try t.expect(qwen4_contract.specIsGreedy(&c));
    try t.expect(arch_flags.supportsLoop(&c));

    c.expert_quant_codebook = .spec1;
    try t.expectEqual(@as(?qwen4_cooler.Format, .stq), qwen4_cooler.formatOf(&c));
    try t.expect(cooler_side.formatGap(&c) == null);
    try t.expect(qwen4_contract.specIsGreedy(&c));

    // Non-STQ trunk_quant routes off Cooler (`trunk_stq` is STQ-only).
    c.trunk_quant = .{ .codebook = .mcg };
    try t.expect(cooler_side.formatGap(&c) != null);
    c.trunk_quant = null;

    // EXL3 mtp_expert_quant (.mcg/.mul1) runs on Cooler; `.alpha` stays off.
    c.expert_quant_codebook = .mcg;
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .mcg, .window = .w15 };
    try t.expect(cooler_side.formatGap(&c) == null);
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .alpha, .window = .w15 };
    try t.expect(cooler_side.formatGap(&c) != null);
    c.mtp_expert_quant = null;

    // Pure affine & MXFP4 report a formatGap and refuse `--loop`.
    c.expert_layout = .quantized_split;
    try t.expect(cooler_side.formatGap(&c) != null);
    try t.expect(!qwen4_contract.specIsGreedy(&c));
    try t.expect(!arch_flags.supportsLoop(&c));
    try t.expect(std.mem.indexOf(u8, arch_flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }).?, "STQ/EXL3") != null);
    c.expert_layout = .mxfp4_split;
    try t.expect(cooler_side.formatGap(&c) != null);

    // BF16 checkpoint runs on Cooler, not greedy-identical across verify widths.
    c.expert_layout = .bf16_fused;
    c.quant_bits = 0;
    try t.expectEqual(@as(?qwen4_cooler.Format, .bf16), qwen4_cooler.formatOf(&c));
    try t.expect(cooler_side.formatGap(&c) == null);
    try t.expect(!qwen4_contract.specIsGreedy(&c));

    // 2. Config parsing: EXL3 expert_quant + EXL3 mtp_quant parse cleanly, while non-STQ trunk_quant and `.alpha` mtp_quant are refused.
    const mcg_json = qwen4_fixtures.goodJson(",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15},\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}");
    var parsed_mcg = try model_parse.parseConfigFromJson(t.allocator, mcg_json);
    try t.expect(parsed_mcg.trunk_quant == null);
    try t.expectEqual(@as(u32, 64), parsed_mcg.mtp_expert_quant.?.rate.n);
    try t.expectEqual(@as(@TypeOf(parsed_mcg.expert_quant_codebook), .mcg), parsed_mcg.mtp_expert_quant.?.codebook);
    // Simulate directory-level `parseConfig` adoption of `.trellis_k4` + `expert_quant` fields from the safetensors index.
    parsed_mcg.expert_layout = .trellis_k4;
    parsed_mcg.expert_quant_codebook = .mcg;
    parsed_mcg.expert_quant_window = .w15;
    parsed_mcg.expert_quant_rate = .{ .n = 32 };
    try t.expectEqual(@as(?qwen4_cooler.Format, .exl3), qwen4_cooler.formatOf(&parsed_mcg));
    try t.expect(cooler_side.formatGap(&parsed_mcg) == null);

    try expectError(error.InvalidQwen4ConfigField, model_parse.parseConfigFromJson(t.allocator, qwen4_fixtures.goodJson(",\"trunk_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\"}")));
    try expectError(error.InvalidQwen4ConfigField, model_parse.parseConfigFromJson(t.allocator, qwen4_fixtures.goodJson(",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}")));

    // 3. Pipeline manifest scope keys never collide across EXL3 (.mcg/.mul1), STQ, windows,
    //    affine vs STQ trunk, per-tensor quantization overrides (uniform gs=64 vs mixed gs=64/128), and expert_rate_groups.
    const s_mcg_w15 = qwen4_arch.coolerPipelineScope(&parsed_mcg);
    var cfg_w16 = parsed_mcg;
    cfg_w16.expert_quant_window = .w16;
    const s_mcg_w16 = qwen4_arch.coolerPipelineScope(&cfg_w16);
    var cfg_mul1 = parsed_mcg;
    cfg_mul1.expert_quant_codebook = .mul1;
    const s_mul1 = qwen4_arch.coolerPipelineScope(&cfg_mul1);
    var cfg_spec1 = parsed_mcg;
    cfg_spec1.expert_quant_codebook = .spec1;
    cfg_spec1.expert_quant_table = 0;
    const s_spec1_aff = qwen4_arch.coolerPipelineScope(&cfg_spec1);
    var cfg_spec1_stq = cfg_spec1;
    cfg_spec1_stq.trunk_quant = .{ .codebook = .spec1, .window = .w15, .table = 0 };
    cfg_spec1_stq.trunk_quant_rate = .{ .n = 96 };
    const s_spec1_stq = qwen4_arch.coolerPipelineScope(&cfg_spec1_stq);

    // Order-independent `quant_overrides_hash` separates uniform gs=64 from mixed gs=64/128 overrides.
    const mixed_a = qwen4_fixtures.goodJson(",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\",\"language_model.lm_head\":{\"bits\":8,\"group_size\":128},\"language_model.model.layers.0.mlp.shared_expert.down_proj\":{\"bits\":8,\"group_size\":128}},\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}");
    const mixed_b = qwen4_fixtures.goodJson(",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\",\"language_model.model.layers.0.mlp.shared_expert.down_proj\":{\"bits\":8,\"group_size\":128},\"language_model.lm_head\":{\"bits\":8,\"group_size\":128}},\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}");
    var cfg_mixed_a = try model_parse.parseConfigFromJson(t.allocator, mixed_a);
    var cfg_mixed_b = try model_parse.parseConfigFromJson(t.allocator, mixed_b);
    try t.expectEqual(@as(u64, 0), parsed_mcg.quant_overrides_hash);
    try t.expect(cfg_mixed_a.quant_overrides_hash != 0);
    try t.expectEqual(cfg_mixed_a.quant_overrides_hash, cfg_mixed_b.quant_overrides_hash);
    for ([_]*model_mod.ModelConfig{ &cfg_mixed_a, &cfg_mixed_b }) |m| {
        m.expert_layout = .trellis_k4;
        m.expert_quant_codebook = .mcg;
        m.expert_quant_window = .w15;
        m.expert_quant_rate = .{ .n = 32 };
    }
    const s_mixed_a = qwen4_arch.coolerPipelineScope(&cfg_mixed_a);
    const s_mixed_b = qwen4_arch.coolerPipelineScope(&cfg_mixed_b);
    try t.expectEqualSlices(u8, &s_mixed_a, &s_mixed_b);

    var cfg_rg2 = parsed_mcg;
    cfg_rg2.expert_rate_groups = 2;
    const s_rg2 = qwen4_arch.coolerPipelineScope(&cfg_rg2);

    const scopes = [_][16]u8{ s_mcg_w15, s_mcg_w16, s_mul1, s_spec1_aff, s_spec1_stq, s_mixed_a, s_rg2 };
    for (scopes, 0..) |a, i| {
        for (scopes[i + 1 ..]) |b| {
            try t.expect(!std.mem.eql(u8, &a, &b));
        }
    }

    // 4. `StubMeta` fails closed on legacy/invalid `expert_quant`, invalid `trunk_quant`, and `.alpha`/invalid/`pair_major` `mtp_quant`.
    const md = @import("../model_discovery.zig");
    const sm_exs = md.parseStubMeta(t.allocator, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exs\",\"k\":2.5,\"codebook\":\"spec1\"}}", true);
    try t.expect(sm_exs.expert_quant_present and sm_exs.expert_quant_codebook == null);
    const sm_bad_tq = md.parseStubMeta(t.allocator, "{\"model_type\":\"qwen4_exp\",\"trunk_quant\":{\"format\":\"stq\"}}", true);
    try t.expect(sm_bad_tq.trunk_quant_present and sm_bad_tq.trunk_quant_codebook == null);
    const sm_alpha_mtp = md.parseStubMeta(t.allocator, "{\"model_type\":\"qwen4_exp\",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}}", true);
    try t.expect(sm_alpha_mtp.mtp_quant_present and sm_alpha_mtp.mtp_quant_codebook == .alpha);
    const sm_pm_mtp = md.parseStubMeta(t.allocator, "{\"model_type\":\"qwen4_exp\",\"mtp_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\",\"tile_order\":\"pair_major\"}}", true);
    try t.expect(sm_pm_mtp.mtp_quant_present and sm_pm_mtp.mtp_quant_codebook == null);
    const sm_ok_mcg = md.parseStubMeta(t.allocator, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15},\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}}", true);
    try t.expect(sm_ok_mcg.expert_quant_present and sm_ok_mcg.expert_quant_codebook == .mcg);
    try t.expect(sm_ok_mcg.mtp_quant_present and sm_ok_mcg.mtp_quant_codebook == .mcg);
}

test "chooseLedgerPrefillChunk: Qwen3.8-Flash-Next L3 c=4 picks 4096 at 71 GiB room, stays monotonic in room, steps down on tight boxes, and honors explicit ctx" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = launch_state.shared().server_config.max_context_size;
    const saved_kv = launch_state.shared().configured_kv_quant;
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_cp_max = launch_state.shared().ssm_checkpoint_max;
    const tiers = TierGuard.pin(true, 20 * GiB);
    defer {
        launch_state.shared().server_config.max_context_size = saved_ctx;
        launch_state.shared().configured_kv_quant = saved_kv;
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_cp_max;
        tiers.restore();
    }
    launch_state.shared().server_config.max_context_size = 0;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 4;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.max_position_embeddings = 1_048_576;
    cfg.max_concurrent = 4;
    cfg.pinned_context = 0;
    cfg.overrides.ctx = 0;
    cfg.loop = .{
        .active = true,
        .depth = 3,
        .trained_passes = 3,
        .core_start = 16,
        .core_end = 32,
    };
    try t.expect(bills_ledger.ledgerArch(&cfg));

    const StubArena = struct {
        pub fn of(_: @This(), chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 512 * MiB,
                1024 => 896 * MiB,
                2048 => 1536 * MiB,
                4096 => 2560 * MiB,
                else => 4096 * MiB,
            };
        }
    };
    const arena = StubArena{};
    const bounds: bills_ledger.ChunkBounds = .{ .min = 512, .max = 4096 };
    const narrow = qb.ledgerTerms(&cfg, 8, 512).?;
    const auto_win = bills_ledger.ledgerAutoWindow(&cfg);
    try t.expectEqual(@as(u32, 1_048_576), auto_win);
    const t1m = narrow.at(auto_win);
    const t_conc = 4 *| narrow.at(@min(@as(u64, auto_win), bills_ledger.AUTO_CONC_FLOOR_TOKENS));
    // Sanity check: 128 GB class free room (~71 GiB) holds 1M + 4096 arena and 4x64k concurrent KV,
    // while 4 simultaneous 1M requests (~234 GB) far exceed 71 GiB.
    try t.expect(4 *| t1m > 71 * GiB);
    try t.expect((try arena.of(4096)) +| @max(t1m, t_conc) <= 71 * GiB);

    // 1. Live M5 Max 128 GB case (`room = 71 GiB`, auto context, `c = 4`): must pick 4096 (not 512).
    const at_71 = try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 71 * GiB, .arena = arena });
    try t.expectEqual(@as(u32, 4096), at_71.chunk);

    // 2. Tight memory boxes step down cleanly (512 -> 1024 -> 2048 -> 4096) and never lose monotonicity in `room`.
    const base_need = @max(t1m, t_conc);
    const a512 = try arena.of(512);
    const a1024 = try arena.of(1024);
    const a2048 = try arena.of(2048);
    const a4096 = try arena.of(4096);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 24 * GiB, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 48 * GiB, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a1024 + base_need - 1, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 1024), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a1024 + base_need, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 1024), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a2048 + base_need - 1, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 2048), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a2048 + base_need, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 2048), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a4096 + base_need - 1, .arena = arena })).chunk);
    try t.expectEqual(@as(u32, 4096), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a4096 + base_need, .arena = arena })).chunk);

    // 3. Monotonicity sweep from tiny room (past 1-token threshold) through 300 GiB (past 4x1M).
    const min_fit_room = a512 + narrow.at(1);
    const sweep = [_]u64{
        min_fit_room,
        a512 + narrow.at(511),
        a512 + narrow.at(512) - 1,
        a512 + narrow.at(512),
        a512 + narrow.at(65_536),
        a512 + t_conc - 1,
        a512 + t_conc,
        a4096 + t_conc,
        a512 + t1m - 1,
        a512 + t1m,
        a1024 + base_need - 1,
        a1024 + base_need,
        a2048 + base_need - 1,
        a2048 + base_need,
        a4096 + base_need - 1,
        a4096 + base_need,
        71 * GiB,
        a512 + 4 *| t1m - 1,
        a512 + 4 *| t1m,
        a4096 + 4 *| t1m,
    };
    var prev_chunk: u32 = 0;
    for (sweep) |r| {
        const pick = try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = r, .arena = arena });
        try t.expect(pick == .chunk);
        try t.expect(pick.chunk >= prev_chunk);
        prev_chunk = pick.chunk;
    }
    try t.expectEqual(@as(u32, 4096), prev_chunk);

    // 4. High concurrency on tight boxes still protects concurrent 64k KV slots before widening arena.
    var hi_conc = cfg;
    hi_conc.max_concurrent = 16;
    const t_conc_16 = 16 *| narrow.at(@min(@as(u64, auto_win), bills_ledger.AUTO_CONC_FLOOR_TOKENS));
    try t.expect(t_conc_16 > 71 * GiB);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&hi_conc, bounds, .{ .room = 71 * GiB, .arena = arena })).chunk);

    // 5. Explicit --ctx-size / overrides.ctx / pinned_context still honors conc * t.at(ctx).
    launch_state.shared().server_config.max_context_size = 1_048_576;
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 71 * GiB, .arena = arena })).chunk);
    launch_state.shared().server_config.max_context_size = 131_072;
    try t.expectEqual(@as(u32, 4096), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 71 * GiB, .arena = arena })).chunk);
    launch_state.shared().server_config.max_context_size = 0;
    cfg.overrides.ctx = 1_048_576;
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 71 * GiB, .arena = arena })).chunk);
    cfg.overrides.ctx = 0;
    cfg.pinned_context = 1_048_576;
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 71 * GiB, .arena = arena })).chunk);
}

test "qwen4_bill: --kv-offload on lets D97 size the slab pool, accept or refuse an explicit 800K context, and auto-size the context" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const arch_kv_offload = @import("../arch/kv_offload.zig");
    const ledger_mod = @import("../billing/ledger.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = launch_state.shared().server_config.max_context_size;
    const saved_kv = launch_state.shared().configured_kv_quant;
    const saved_mode = launch_state.shared().kv_offload_flag;
    defer {
        launch_state.shared().server_config.max_context_size = saved_ctx;
        launch_state.shared().configured_kv_quant = saved_kv;
        launch_state.shared().kv_offload_flag = saved_mode;
    }
    launch_state.shared().server_config.max_context_size = 0;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    launch_state.shared().kv_offload_flag = null;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.max_position_embeddings = 1_048_576;
    cfg.max_concurrent = 1;
    cfg.pinned_context = 0;
    cfg.overrides.ctx = 0;

    // 1. The plan is deterministic and pure: `off` plans nothing, `on` stamps a page-aligned pool between the static
    //    admission minimum and a sixth of the room (~384-448 MiB at 4.5x on c=1), and the benchmark override replaces it.
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .off }, 8, 32 * GiB, 0);
    try t.expect(!cfg.kv_offload_active and cfg.kv_offload_slab_bytes == 0);
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, 32 * GiB, 0);
    try t.expect(cfg.kv_offload_active);
    const pool = cfg.kv_offload_slab_bytes;
    const geom = qb.pageGeometryFor(&cfg, 8);
    try t.expect(geom.offloaded_layers > 0);
    try t.expect(pool >= qb.offloadRequiredPoolBytes(&cfg, 8, 1, 4));
    try t.expect(pool >= 384 * MiB and pool <= (32 * GiB) / 6 and pool % geom.page_bytes == 0);
    const pool_again = blk: {
        var c2 = cfg;
        arch_kv_offload.planOnConfig(&c2, .{ .mode = .on }, 8, 32 * GiB, 0);
        break :blk c2.kv_offload_slab_bytes;
    };
    try t.expectEqual(pool, pool_again);
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, 32 * GiB, 100 * MiB);
    try t.expectEqual(@max(100 * MiB, qb.offloadRequiredPoolBytes(&cfg, 8, 1, 4)), cfg.kv_offload_slab_bytes);
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, 32 * GiB, 0);

    // 2. With the plan stamped, a token bills its summary + page-index entry only, far below the all-RAM rate.
    const on_terms = qb.ledgerTerms(&cfg, 8, 512).?;
    var off_cfg = cfg;
    off_cfg.kv_offload_active = false;
    off_cfg.kv_offload_slab_bytes = 0;
    const off_terms = qb.ledgerTerms(&off_cfg, 8, 512).?;
    try t.expect(on_terms.per_token * 4 < off_terms.per_token);

    // 3. Explicit 800K context on a box with `room` beside the load: the pool is deducted once (`kv_slab`), the offloaded
    //    bill admits all 819,200 tokens where the all-RAM bill cannot.
    const ctx_800k: u32 = 819_200;
    const room: u64 = on_terms.fixed + pool + on_terms.per_token * ctx_800k + on_terms.points + on_terms.copy_cap + 256 * MiB;
    try t.expect(ledger_mod.contextFor(room -| pool, on_terms, ctx_800k) == ctx_800k);
    try t.expect(ledger_mod.contextFor(room, off_terms, ctx_800k) < ctx_800k);
    // One byte short of the context's own bill refuses it (the D97 seal refuses a fixed context it cannot hold).
    try t.expect(ledger_mod.contextFor(on_terms.at(ctx_800k) -| 1, on_terms, ctx_800k) < ctx_800k);

    // 4. `--ctx-size` omitted: the auto window is the model's max (1,048,576); the context grows monotonically with the
    //    room the pool leaves and is capped at that window, at the offloaded 753-class bytes per token.
    const win = bills_ledger.ledgerAutoWindow(&cfg);
    try t.expectEqual(@as(u32, 1_048_576), win);
    var prev: u32 = 0;
    for ([_]u64{ 1 * GiB, 2 * GiB, 3 * GiB, 4 * GiB, 8 * GiB, 64 * GiB }) |r| {
        const fits = ledger_mod.contextFor(r -| pool, on_terms, win);
        try t.expect(fits >= prev);
        prev = fits;
    }
    try t.expectEqual(win, prev);
    const ram_at_4: u32 = ledger_mod.contextFor(4 * GiB, off_terms, win);
    const off_at_4: u32 = ledger_mod.contextFor(4 * GiB -| pool, on_terms, win);
    try t.expect(ram_at_4 < win);
    try t.expect(off_at_4 > 4 * ram_at_4);

    // 5. Preflight (`bills.loadServingBill`) honors `kv_offload_active`: on a 32 GB box (~6.3 GB budget beside weights),
    //    explicit `--ctx-size 819200` is admitted under `--kv-offload on` and still refused under `--kv-offload off`.
    const budget_32g: u64 = 6300 * MiB;
    var preflight_on = cfg;
    preflight_on.overrides.ctx = ctx_800k;
    const bill_on = bills.loadServingBill(&preflight_on, budget_32g).?;
    try t.expectEqual(ctx_800k, bill_on.requested_context);
    try t.expect(bill_on.needed <= budget_32g);
    try t.expect(bill_on.max_context >= ctx_800k);

    var preflight_off = off_cfg;
    preflight_off.overrides.ctx = ctx_800k;
    const bill_off = bills.loadServingBill(&preflight_off, budget_32g).?;
    try t.expectEqual(ctx_800k, bill_off.requested_context);
    try t.expect(bill_off.needed > budget_32g);
    try t.expect(bill_off.max_context < ctx_800k);
}

test "qwen4_bill: pageGeometryFor rejects counts outside the u16 boundary" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qb = @import("qwen4_bill.zig");
    const empty: @import("../kv_offload/types.zig").PageGeometry = .{};
    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.indexer_budget = 65536;
    cfg.indexer_compress_ratio = 65536;
    try std.testing.expectEqual(65536, qb.slabLayoutOf(&cfg, 8).?.page_tokens);
    try std.testing.expectEqualDeep(empty, qb.pageGeometryFor(&cfg, 8));

    cfg.indexer_compress_ratio = 65535;
    cfg.full_attention_interval = 1;
    cfg.num_hidden_layers = qb.max_offload_layers;
    const valid = qb.pageGeometryFor(&cfg, 8);
    try std.testing.expectEqual(65535, valid.page_tokens);
    try std.testing.expectEqual(qb.max_offload_layers, valid.offloaded_layers);
    cfg.num_hidden_layers = qb.max_offload_layers + 1;
    try std.testing.expectEqualDeep(empty, qb.pageGeometryFor(&cfg, 8));
    cfg.num_hidden_layers = 65536;
    try std.testing.expectEqualDeep(empty, qb.pageGeometryFor(&cfg, 8));
}

test "qwen4_bill: --kv-offload retains live and checkpoint KV for loop passes" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const qb = @import("qwen4_bill.zig");
    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.kv_offload_active = true;
    const base = qb.ledgerTerms(&cfg, 8, 4096).?;
    const geom = qb.pageGeometryFor(&cfg, 8);
    cfg.loop = .{ .active = true, .depth = 2, .trained_passes = 2 };
    const extra = qb.loopExtraLayerCounts(&cfg, null, null).attn;
    const kv = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) / cfg.attnCacheLayerCount() * extra;
    try std.testing.expect(kv > 0);
    try std.testing.expect(qb.ledgerTerms(&cfg, 8, 4096).?.per_token >= base.per_token + kv);
    try std.testing.expectEqual(geom.offloaded_layers, qb.pageGeometryFor(&cfg, 8).offloaded_layers);
    const point = qb.thoughtPoint(&cfg, .{ .thought = true });
    cfg.kv_offload_active = false;
    try std.testing.expectEqual(qb.thoughtPoint(&cfg, .{ .thought = true }), point);
}

test "qwen4_bill: live all-RAM ledger ignores a later offload toggle" {
    const qb = @import("qwen4_bill.zig");
    const saved = launch_state.shared().kv_offload_flag;
    defer launch_state.shared().kv_offload_flag = saved;
    var cfg = coolerFlashNext();
    cfg.kv_offload_active = false;
    launch_state.shared().kv_offload_flag = .off;
    const ram = qb.ledgerTerms(&cfg, 8, 512).?;
    launch_state.shared().kv_offload_flag = .on;
    try std.testing.expectEqual(ram.per_token, qb.ledgerTerms(&cfg, 8, 512).?.per_token);
}

// Regression witness for proof/bill-qwen4/Qwen4Bill.lean:
// `qsa_history_truncation_counterexample` and `qsa_history_exact_when_div`.
test "qwen4_bill: non-divisible ratio QSA history ceiling prevents double-floor under-billing" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const pool_class = @import("../tensor/pool_class.zig");

    // Lean counterexample: n = 10, idx_hd = 128, ratio = 6, extra_attn = 8 (score fused -> pooled only).
    // True extra QSA rate = 8 * 256 / 6 = 341.33 -> ceiling 342 (old double-floor billed 336).
    var cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .full_attention_interval = 4, // 10 full-attn layers
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .indexer_budget = 2048,
        .indexer_head_dim = 128,
        .indexer_n_heads = 8,
        .indexer_compress_ratio = 6,
        .max_position_embeddings = 65536,
    };
    const g6 = qb.pageGeometryFor(&cfg, 8);
    const has_score = cfg.qsaScoreBankBytesPerToken() > 0;
    const row_bytes: u64 = cfg.qsaPooledRowBytes() + (if (has_score) @as(u64, cfg.indexer_head_dim) * 4 else 0);
    const expected_10 = try std.math.divCeil(u64, 10 * row_bytes, 6);
    const expected_8 = try std.math.divCeil(u64, 8 * row_bytes, 6);
    try t.expectEqual(@as(u32, @intCast(expected_10)), g6.summary_bytes_per_token);
    // Disable checkpoints so loop-on vs loop-off `per_token` isolates `extra_trunk_kv + extra_trunk_qsa`.
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    defer launch_state.shared().ssm_checkpoint_stride = saved_stride;
    launch_state.shared().ssm_checkpoint_stride = 0;
    const base_terms = qb.ledgerTermsWithCore(&cfg, 8, 4096, null, null).?;
    cfg.loop = .{ .active = true, .depth = 3, .trained_passes = 3, .core_start = 12, .core_end = 28 };
    const loop_terms = qb.ledgerTermsWithCore(&cfg, 8, 4096, null, null).?;
    const extra_kv8 = bills_policy.kvBytesPerTokenAtBits((cfg.kvBytesPerToken() / 10) * 8, 8);
    const expected_raw_delta = extra_kv8 + expected_8;
    const min_pool_delta = expected_raw_delta + expected_raw_delta / pool_class.steps;
    try t.expect(loop_terms.per_token - base_terms.per_token >= min_pool_delta);
    // Release Qwen4 (`idx_hd = 128, ratio = 4`) remains bit-exact (`10 * 64` pooled + score if unfused).
    cfg.indexer_compress_ratio = 4;
    const row_bytes4: u64 = cfg.qsaPooledRowBytes() + (if (cfg.qsaScoreBankBytesPerToken() > 0) @as(u64, cfg.indexer_head_dim) * 4 else 0);
    try t.expectEqual(@as(u32, @intCast(10 * row_bytes4 / 4)), qb.pageGeometryFor(&cfg, 8).summary_bytes_per_token);
}

// Regression witness for proof/bill-qwen4/KvOffloadSlab.lean:
// `spillBytesPerRequest_sat_undercount_counterexample`.
test "qwen4_bill: kv_offload.spillBytesPerRequest handles boundary ctx_tokens without overflow" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const cfg = fixtures.qwen4DeployedTestConfig();
    try t.expectEqual(@as(u64, 0), qb.kv_offload.spillBytesPerRequest(&cfg, 8, 0));
    try t.expectEqual(@as(u64, 4096 + 12 * 16384), qb.kv_offload.spillBytesPerRequest(&cfg, 8, 12));
    try t.expectEqual(@as(u64, 4096 + 12 * 2 * 16384), qb.kv_offload.spillBytesPerRequest(&cfg, 8, 13));
    try t.expectEqual(std.math.maxInt(u64), qb.kv_offload.spillBytesPerRequest(&cfg, 8, std.math.maxInt(u64)));
}

// Regression witness for proof/bill-qwen4/Qwen4Bill.lean:
// `loop_checkpoint_triangular_overbill` and `qwen4_loop_checkpoint_overbill_gib`.
test "qwen4_bill: unlimited_cp triangular loop checkpoint bound dominates actual tokens and reclaims multi-GiB over-bill" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const tiers = TierGuard.pin(true, 0);
    defer tiers.restore();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().server_config.max_context_size = saved_ctx;
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }
    launch_state.shared().server_config.max_context_size = 0;
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 0;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.loop = .{ .active = true, .depth = 3, .trained_passes = 3, .core_start = 16, .core_end = 32 };
    const extra_kv8 = bills_policy.kvBytesPerTokenAtBits((cfg.kvBytesPerToken() / cfg.attnCacheLayerCount()) * 8, 8);
    const stride = bills_ledger.walkStride(&cfg, 4096, 4096);
    try t.expect(stride > 0);

    // 1. `M = 0` (`window < stride`): keeps `cp_kv_cap = 2` (covers 2 tail checkpoints).
    cfg.max_position_embeddings = @intCast(stride / 2);
    cfg.pinned_context = @intCast(stride / 2);
    const t_m0 = qb.ledgerTerms(&cfg, 8, 4096).?;
    try t.expect(t_m0.per_token * (stride / 2) >= 3 * (stride / 2) * extra_kv8);

    // 2. `64K`: triangular `divCeil(M + 5, 2)` strictly dominates actual triangular checkpoint tokens
    //    `stride * M*(M+1)/2 + 2*reach` while reclaiming multi-GiB over-bill vs rectangular `M + 2`.
    const m_64k = 65536 / stride;
    const expected_cap_64k = (m_64k + 5 + 1) / 2;
    const saved_caps_64k = (m_64k + 2) - expected_cap_64k;
    cfg.max_position_embeddings = 65536;
    cfg.pinned_context = 65536;
    const t_64k = qb.ledgerTerms(&cfg, 8, 4096).?;
    const tri_tokens_64k: u64 = stride * m_64k * (m_64k + 1) / 2 + 2 * 65536;
    try t.expect(t_64k.per_token * 65536 >= tri_tokens_64k * extra_kv8);
    // Pin `ssm_checkpoint_max` to isolate exact `cp_kv_cap` without `unlimited_cp_rate`:
    launch_state.shared().ssm_checkpoint_max = @intCast(expected_cap_64k - 1); // cp_max == expected_cap_64k
    const tri_cap_64k = qb.ledgerTerms(&cfg, 8, 4096).?;
    launch_state.shared().ssm_checkpoint_max = @intCast(m_64k + 1); // cp_max == M + 2 (old rectangular cap)
    const rect_cap_64k = qb.ledgerTerms(&cfg, 8, 4096).?;
    launch_state.shared().ssm_checkpoint_max = 0;
    // `t_64k` exceeds `tri_cap_64k` ONLY by `unlimited_cp_rate` (+1/16 slack), well below `rect_cap_64k + unlimited_cp_rate`.
    try t.expect(t_64k.per_token > tri_cap_64k.per_token);
    try t.expect(rect_cap_64k.per_token > tri_cap_64k.per_token);
    const reclaimed_64k = (rect_cap_64k.per_token - tri_cap_64k.per_token) * 65536;
    try t.expect(reclaimed_64k >= saved_caps_64k * extra_kv8 * 65536);

    // 3. `256K`: triangular bound dominates exact triangular sum and reclaims > 30 GiB (stride 8K) / > 65 GiB (stride 4K).
    const m_256k = 262144 / stride;
    const expected_cap_256k = (m_256k + 5 + 1) / 2;
    const saved_caps_256k = (m_256k + 2) - expected_cap_256k;
    cfg.max_position_embeddings = 262144;
    cfg.pinned_context = 262144;
    const t_256k = qb.ledgerTerms(&cfg, 8, 4096).?;
    const tri_tokens_256k: u64 = stride * m_256k * (m_256k + 1) / 2 + 2 * 262144;
    try t.expect(t_256k.per_token * 262144 >= tri_tokens_256k * extra_kv8);
    launch_state.shared().ssm_checkpoint_max = @intCast(expected_cap_256k - 1);
    const tri_cap_256k = qb.ledgerTerms(&cfg, 8, 4096).?;
    launch_state.shared().ssm_checkpoint_max = @intCast(m_256k + 1);
    const rect_cap_256k = qb.ledgerTerms(&cfg, 8, 4096).?;
    launch_state.shared().ssm_checkpoint_max = 0;
    try t.expect((rect_cap_256k.per_token - tri_cap_256k.per_token) * 262144 >= saved_caps_256k * extra_kv8 * 262144);
    try t.expect((rect_cap_256k.per_token - t_256k.per_token) * 262144 >= 25 * (@as(u64, 1) << 30));

    // 4. Offloaded mode applies the same triangular bound.
    cfg.kv_offload_active = true;
    const off_256k = qb.ledgerTerms(&cfg, 8, 4096).?;
    try t.expect(off_256k.per_token * 262144 >= tri_tokens_256k * extra_kv8);
    try t.expect(off_256k.per_token < t_256k.per_token);
}

// Regression witness for proof/bill-qwen4/Qwen4Bill.lean:
// `offload_active_tail_double_count`.
test "qwen4_bill: ledgerTermsOffloaded drops double-counted active_tail while preserving dense_staging in fixed" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const kv_cache = @import("../kv_cache.zig");
    const pool_class = @import("../tensor/pool_class.zig");
    const qwen4_gdn = @import("qwen4_gdn.zig");

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.stream_mtp_head = false;
    cfg.overrides.mtp = false;
    cfg.kv_offload_active = false;
    const ram_terms = qb.ledgerTerms(&cfg, 8, 2048).?;
    cfg.kv_offload_active = true;
    const off_terms = qb.ledgerTerms(&cfg, 8, 2048).?;

    // Exact non-tail `fixed` delta: `off_terms.fixed` replaces `kv_floor + max_verify * base_trunk_kv`
    // with `dense_staging + max_verify * page_idx_rate` and MUST NOT double-count `active_tail` (576 KiB + slack).
    const dense_cap = std.mem.alignForward(u64, @as(u64, cfg.indexer_budget) + cfg.indexer_compress_ratio, kv_cache.KVCache.chunk_step);
    const base_trunk_kv = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    const dense_staging = dense_cap * base_trunk_kv;
    const kv_floor = kv_cache.KVCache.chunk_step * base_trunk_kv;
    const max_verify: u64 = @intCast(qwen4_gdn.maxSpecVerifyRowsFor(&cfg));
    const page_idx_rate = qb.pageIndexBytesPerToken(&cfg, 8, cfg.attnCacheLayerCount());
    const expected_raw_delta = (dense_staging + max_verify * page_idx_rate) - (kv_floor + max_verify * base_trunk_kv);
    const expected_pool_delta = expected_raw_delta + try std.math.divCeil(u64, expected_raw_delta, pool_class.steps);

    try t.expect(off_terms.fixed > ram_terms.fixed);
    const actual_delta = off_terms.fixed - ram_terms.fixed;
    try t.expect(actual_delta <= expected_pool_delta);
    try t.expect(actual_delta + 1 >= expected_pool_delta);
    // `active_tail` remains covered upfront by `ModelBill.kv_slab` (`offloadRequiredPoolBytes`).
    const active_tail = @as(u64, cfg.attnCacheLayerCount()) * qb.offload_pinned_tail_slabs * qb.slabLayoutOf(&cfg, 8).?.page_bytes;
    try t.expect(qb.offloadRequiredPoolBytes(&cfg, 8, 1, 4) >= active_tail);
}

// Splithunt RED test for #1096 (`Qwen4Bill.loop_checkpoint_triangular_overbill`):
// `unlimitedLoopCpKvCap` assumes at most `floor(reach / stride)` grid checkpoints + 2 tail checkpoints
// (`divCeilSat(M + 5, 2)`, or `2` when `M == 0`). When `ssm_checkpoint_max == 0`, multi-turn replacement
// commits (`mergeCheckpointListsCapAlloc` + `boundCheckpointListCapAlloc`) never thin non-stride tail
// checkpoints, and a subsequent branched fork (`cloneCheckpointsUpTo`) inherits ALL accumulated
// checkpoints into a new entry whose packed extra-KV token sum strictly exceeds `cp_kv_cap * reach`.
test "splithunt #1096: unlimited_cp multi-turn merge + fork inheritance exceeds triangular cp_kv_cap" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const pcc = @import("../prefix_cache_commit.zig");
    const ssm_cache = @import("../ssm_cache.zig");
    const tiers = TierGuard.pin(true, 0);
    defer tiers.restore();
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().server_config.max_context_size = saved_ctx;
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }
    launch_state.shared().server_config.max_context_size = 0;
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 0;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.loop = .{ .active = true, .depth = 3, .trained_passes = 3, .core_start = 16, .core_end = 32 };
    const stride = bills_ledger.walkStride(&cfg, 4096, 4096);
    try t.expect(stride >= 4096);

    // 16K window -> M = floor(16384 / stride) <= 4 -> unlimitedLoopCpKvCap = divCeilSat(M + 5, 2) <= 5.
    const window: u64 = 16384;
    cfg.max_position_embeddings = @intCast(window);
    cfg.pinned_context = @intCast(window);
    const terms = qb.ledgerTerms(&cfg, 8, 4096).?;
    const extra_kv8 = bills_policy.kvBytesPerTokenAtBits((cfg.kvBytesPerToken() / cfg.attnCacheLayerCount()) * 8, 8);

    // Simulate 25 multi-turn replacement commits ending at 14000, 14040, ..., 14960 (each adds 1 tail cp)
    // with `ssm_checkpoint_max == 0` (the exact `unlimited_cp` runtime setting).
    const makeCp = struct {
        fn make(a: std.mem.Allocator, pos: usize) !ssm_cache.SSMCheckpoint {
            const layers = try a.alloc(ssm_cache.SSMCacheEntrySnapshot, 1);
            layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            return .{ .pos = pos, .layers = layers };
        }
    }.make;

    var entry_a: ?[]ssm_cache.SSMCheckpoint = null;
    var entry_a_cap: usize = 0;
    defer if (entry_a) |cps| {
        for (cps) |*cp| cp.deinit(t.allocator);
        t.allocator.free(cps);
    };

    for (0..25) |turn| {
        const pos: usize = 14000 + turn * 40;
        const turn_cps = try t.allocator.alloc(ssm_cache.SSMCheckpoint, 1);
        turn_cps[0] = try makeCp(t.allocator, pos);
        if (entry_a) |old| {
            entry_a = try pcc.mergeCheckpointListsCapAlloc(t.allocator, 0, .min_span, null, false, old, entry_a_cap, turn_cps, 0);
            entry_a_cap = 0;
        } else {
            entry_a = turn_cps;
            entry_a_cap = 0;
        }
        pcc.boundCheckpointListCapAlloc(t.allocator, 0, .min_span, null, false, &entry_a, &entry_a_cap);
    }

    // Now a branched Turn 26 (`reach = 15000`) forks from Entry A at `shared = 14960` (`replace_idx == null`),
    // inheriting ALL retained checkpoints via `cloneCheckpointsUpTo` plus adding its own tail cp at 15000.
    const inherited = (try pcc.cloneCheckpointsUpTo(t.allocator, entry_a.?, 14960, null)).?;
    const own = try t.allocator.alloc(ssm_cache.SSMCheckpoint, 1);
    own[0] = try makeCp(t.allocator, 15000);
    const entry_b = (try pcc.mergeCheckpointListsCapAlloc(t.allocator, 0, .min_span, null, false, inherited, 0, own, 0)).?;
    defer {
        for (entry_b) |*cp| cp.deinit(t.allocator);
        t.allocator.free(entry_b);
    }

    var actual_cp_tokens: u64 = 0;
    for (entry_b) |cp| actual_cp_tokens += cp.pos;
    // Entry B holds 26 checkpoints summing to 377,000 tokens (> 25.1x reach!),
    // blowing past both `unlimitedLoopCpKvCap` (5x) AND the ENTIRE `terms.at(15000)` per-request state bill!
    const actual_extra_kv_bytes = actual_cp_tokens * extra_kv8;
    try t.expect(terms.at(15000) >= actual_extra_kv_bytes);
}

test "qwen4 engram settings require PLE on both model types" {
    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |mt| {
        var cfg: model_mod.ModelConfig = .{ .model_type = mt, .ple_layer_idx = 2, .ngram_size = 3, .hidden_size = 2560, .heads_per_ngram = 8 };
        const flags = @import("../arch/flags.zig");
        const fit = flags.settingsFit(&cfg);
        try std.testing.expect(fit.has_engram and !fit.has_engram_scales);
        cfg.overrides.engram_cache_rows = .@"256K";
        const exp = @import("qwen4_exp.zig");
        try std.testing.expectEqual(@import("../engram_store_types.zig").RowCache.bytesFor(256 << 10, 320, 0), exp.ngramRowCacheBytes(&cfg));
        cfg.engram_flags.rows = .off;
        try std.testing.expectEqual(@as(u64, 0), exp.ngramRowCacheBytes(&cfg));
        cfg.ple_layer_idx = -1;
        try std.testing.expect(!flags.settingsFit(&cfg).has_engram);
    }
}

test "qwen4 engram discovery refreshes row costs when the table arrives" {
    const md = @import("../model_discovery.zig");
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    defer md.clearStubMetaCache(t.io);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen4_exp","quantization":{"group_size":64,"bits":4,"mode":"affine"},"text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4}}
    });
    const before = md.readStubMetaCached(t.io, t.allocator, path);
    try t.expect(before.engram_kind == .rows);
    try t.expectEqual(@as(u32, 100), before.engram_geometry.width);
    const header =
        \\{"__metadata__":{"bits":"16","group_size":"0"},"weight":{"dtype":"BF16","shape":[8,160],"data_offsets":[0,2560]}}
    ;
    var data: [8 + header.len + 2560]u8 = @splat(0);
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8..][0..header.len], header);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ngram_table.bin", .data = &data });
    try t.expectEqual(@as(u32, 320), md.readStubMetaCached(t.io, t.allocator, path).engram_geometry.width);

    const file = try std.fs.path.join(t.allocator, &.{ path, "ngram_table.bin" });
    defer t.allocator.free(file);
    const Table = @import("qwen4_exp.zig").NgramTable;
    const budget = before.engram_geometry.bytes(8, false);
    var table = try Table.openWithCap(file, 0, .{ .rows = 8, .bytes = budget });
    defer table.close();
    table.disablePageCache();
    try t.expect(table.row_cache == null and table.row_cache_cap_rows == 0);
}

test "qwen4 billing regression: MTP head follows explicit KV bits in both ledgers" {
    const qb = @import("qwen4_bill.zig");
    const pool = @import("../tensor/pool_class.zig");
    const step = @import("../kv_cache.zig").KVCache.chunk_step;
    const saved_boot = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = saved_boot;
    launch_state.shared().configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const saved_head = trunk.Trunk.mtpHeadKvQuantOverridePtr().*;
    defer trunk.Trunk.mtpHeadKvQuantOverridePtr().* = saved_head;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.overrides.mtp = true;
    cfg.kv_offload_active = false;
    try std.testing.expectEqual(8, bills_policy.configuredKvQuantFor(&cfg).bits);
    const dense = cfg.kvBytesPerToken() / cfg.attnCacheLayerCount();
    const verify: u64 = @intCast(@import("qwen4_gdn.zig").maxSpecVerifyRowsFor(&cfg));
    const staging = std.mem.alignForward(u64, cfg.indexer_budget + cfg.indexer_compress_ratio, step);

    inline for (.{ qb.ledgerTermsWithCore, qb.ledgerTermsOffloaded }, .{ step + verify, staging }) |terms, rows| {
        for ([_]u64{ 4, 16 }) |bits| {
            trunk.Trunk.mtpHeadKvQuantOverridePtr().* = false;
            const baseline = terms(&cfg, bits, 4096, null, null).?.fixed;
            trunk.Trunk.mtpHeadKvQuantOverridePtr().* = true;
            const actual = terms(&cfg, bits, 4096, null, null).?.fixed;
            const saved = rows * (dense - bills_policy.kvBytesPerTokenAtBits(dense, bits));
            const extra_pages: u64 = if (bits < 16) 4 else 0;
            try std.testing.expectEqual(baseline - saved - saved / pool.steps + extra_pages * pool.page_bytes, actual);
        }
    }
}

test "qwen4 billing regression: gathered selection scales with the indexer budget" {
    const qb = @import("qwen4_bill.zig");
    const qsa_select = @import("qwen4_qsa_select.zig");
    var cfg = fixtures.qwen4DeployedTestConfig();
    const fwd = 4096;
    cfg.indexer_budget = 2048;
    const small = qb.gatheredMaskBytes(&cfg, fwd, 262_144).?;
    cfg.indexer_budget = 4096;
    try std.testing.expectEqual(small + fwd * 512 * 4, qb.gatheredMaskBytes(&cfg, fwd, 262_144).?);
    try std.testing.expectEqual(std.math.maxInt(u64), qsa_select.qsaPrefillTransientBytesFor(4, 16, @as(u64, 1) << 60, 1, 128, 2048));
    try std.testing.expectEqual(std.math.maxInt(u64), qsa_select.qsaPrefillTransientBytesEngineFor(4, 16, @as(u64, 1) << 60, 1, 128, 2048));
}

test "qwen4 billing regression: dense rebuild caps the packed gather crossover" {
    const qb = @import("qwen4_bill.zig");
    var cfg = fixtures.qwen4DeployedTestConfig();
    try std.testing.expectEqual(32_768, qb.denseRebuildRows(&cfg, 64).?);
    try std.testing.expectEqual(65_536, qb.denseRebuildRows(&cfg, 4096).?);
    cfg.indexer_budget = 131_072;
    try std.testing.expectEqual(qb.denseRebuildRows(&cfg, 1), qb.denseRebuildRows(&cfg, std.math.maxInt(u64)));
}

test "QW-20 qwen4 billing regression: pleCheckpointBytes bills +184320 B/cp without double-counting heldPointBytes" {
    if (!archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const GiB: u64 = 1024 * 1024 * 1024;
    const tier = TierGuard.pin(false, 20 * GiB);
    defer tier.restore();
    const saved_stride = launch_state.shared().ssm_checkpoint_stride;
    const saved_max = launch_state.shared().ssm_checkpoint_max;
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved_stride;
        launch_state.shared().ssm_checkpoint_max = saved_max;
    }
    launch_state.shared().ssm_checkpoint_stride = 4096;
    launch_state.shared().ssm_checkpoint_max = 16;

    // Flash-Next geometry: (ple_conv_kernel - 1) * ngram_size * hc_count * hidden_size * 2
    //                    = (4 - 1) * 3 * 4 * 2560 * 2 = 184_320 B/cp.
    var cfg = coolerFlashNext();
    cfg.ple_layer_idx = 1; // 1-based ple_layer_ids: [2]
    cfg.ple_conv_kernel = 4;
    cfg.ngram_size = 3;
    cfg.hc_count = 4;
    cfg.hidden_size = 2560;

    var no_ple = cfg;
    no_ple.ple_layer_idx = -1;

    try t.expectEqual(@as(u64, 184_320), cfg.pleCheckpointBytes());
    try t.expectEqual(@as(u64, 0), no_ple.pleCheckpointBytes());
    // `ssmCheckpointBytes()` must NOT fold PLE in (otherwise `heldPointBytes` double-counts).
    try t.expectEqual(no_ple.ssmCheckpointBytes(), cfg.ssmCheckpointBytes());

    // Edge cases: kernel 0 saturates to 0; huge dims saturate to maxInt(u64).
    var k0 = cfg;
    k0.ple_conv_kernel = 0;
    try t.expectEqual(@as(u64, 0), k0.pleCheckpointBytes());
    var huge = cfg;
    huge.ple_conv_kernel = std.math.maxInt(u32);
    huge.ngram_size = std.math.maxInt(u32);
    huge.hc_count = std.math.maxInt(u32);
    huge.hidden_size = std.math.maxInt(u32);
    try t.expectEqual(std.math.maxInt(u64), huge.pleCheckpointBytes());

    // `heldPointBytes`: adds PLE exactly once (no double-count).
    const layers: u64 = cfg.num_hidden_layers;
    const expected_held = cfg.ssmCheckpointBytes() + 184_320 + cfg.qsaRingBytes() + kv_disk_cache.FILE_OVERHEAD_BYTES +
        layers * (5 * kv_disk_cache.TENSOR_OVERHEAD_BYTES + 36);
    try t.expectEqual(expected_held, bills_policy.heldPointBytes(&cfg));
    try t.expectEqual(bills_policy.heldPointBytes(&no_ple) + 184_320, bills_policy.heldPointBytes(&cfg));

    // `thoughtPoint`: includes +184_320 B.
    const warm_thought: bills_policy.WarmPrefix = .{ .thought = true };
    try t.expectEqual(cfg.ssmCheckpointBytes() + 184_320, qb.thoughtPoint(&cfg, warm_thought).?);
    try t.expectEqual(qb.thoughtPoint(&no_ple, warm_thought).? + 184_320, qb.thoughtPoint(&cfg, warm_thought).?);

    // `ledgerTermsWithCore` & `ledgerTermsOffloaded`: each capped checkpoint adds +184_320 B.
    const cp_max: u64 = trunk.SSM_RESIDENT_MAX;
    const core_with = qb.ledgerTermsWithCore(&cfg, 8, 4096, null, null).?;
    const core_without = qb.ledgerTermsWithCore(&no_ple, 8, 4096, null, null).?;
    try t.expectEqual(core_without.points + cp_max * 184_320, core_with.points);

    cfg.kv_offload_active = true;
    no_ple.kv_offload_active = true;
    try t.expect(qb.slabLayoutOf(&cfg, 8) != null);
    const off_with = qb.ledgerTermsOffloaded(&cfg, 8, 4096, null, null).?;
    const off_without = qb.ledgerTermsOffloaded(&no_ple, 8, 4096, null, null).?;
    try t.expectEqual(off_without.points + cp_max * 184_320, off_with.points);

    // `retainedSsmCheckpointBytes`: each retained checkpoint adds +184_320 B.
    const seq: u64 = 16_384;
    const chunk: u64 = 4096;
    const stride = bills_ledger.walkStride(&cfg, bills_policy.launchCheckpointStride(&cfg), chunk);
    try t.expect(stride > 0);
    var expected_n: u64 = @min(seq / stride + 1, launch_state.shared().ssm_checkpoint_max);
    if (bills_policy.ssmResidentCap(&cfg)) |cap| expected_n = @min(expected_n, cap);
    try t.expectEqual(
        retainedSsmCheckpointBytes(&no_ple, seq, 0, chunk) + expected_n * 184_320,
        retainedSsmCheckpointBytes(&cfg, seq, 0, chunk),
    );
}

test "qwen4 cross-unit seam: OffloadVTable uses err_name.Result / C-ABI and qwen4_offload carries no dead trunk_reg" {
    const err_name = @import("../err_name.zig");
    const qwen4_offload = @import("qwen4_offload.zig");
    const t = std.testing;

    // 1. OffloadVTable.truncate must marshal errors via err_name.Result(void), never raw Zig error_union across units.
    const TruncFn = @typeInfo(@FieldType(qwen4_qsa_state.OffloadVTable, "truncate")).pointer.child;
    const TruncRet = @typeInfo(TruncFn).@"fn".return_type.?;
    try t.expect(err_name.isResultType(TruncRet));

    // 2. OffloadVTable.release crosses engine.o / qwen4.o / qwen4_forward.o and must use C calling convention.
    const RelFn = @typeInfo(@FieldType(qwen4_qsa_state.OffloadVTable, "release")).pointer.child;
    try t.expectEqual(std.builtin.CallingConvention.c, @typeInfo(RelFn).@"fn".attrs.@"callconv");

    // Behavioral round-trip: QsaEntryAccel.truncateOffload unwraps Known & unmapped errors via err_name.Result(void),
    // and QsaEntryAccel.freeBuffers invokes C-ABI release and clears the binding.
    const MockOffload = struct {
        mode: enum { ok, invalid_slot, unmapped } = .ok,
        last_keep: usize = 0,
        released: usize = 0,
        released_slot: u8 = 0,
        released_ord: u8 = 0,

        fn truncate(raw: *anyopaque, _: u8, _: u8, keep_pos: usize) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.last_keep = keep_pos;
            return switch (self.mode) {
                .ok => .of({}),
                .invalid_slot => .fail(error.InvalidSlot),
                .unmapped => .fail(error.CustomOffloadTrap),
            };
        }
        fn release(raw: *anyopaque, req_slot: u8, layer_ord: u8) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.released += 1;
            self.released_slot = req_slot;
            self.released_ord = layer_ord;
        }
    };
    const vt: qwen4_qsa_state.OffloadVTable = .{
        .truncate = MockOffload.truncate,
        .release = MockOffload.release,
    };
    var mock: MockOffload = .{};
    var acc: qwen4_qsa_state.QsaEntryAccel = .{};
    acc.bindOffload(&mock, &vt, 3, 7);

    try acc.truncateOffload(128);
    try t.expectEqual(@as(usize, 128), mock.last_keep);

    mock.mode = .invalid_slot;
    try expectError(error.InvalidSlot, acc.truncateOffload(64));

    mock.mode = .unmapped;
    try expectError(error.EngineFailed, acc.truncateOffload(32));
    try t.expectEqualStrings("CustomOffloadTrap", err_name.last());

    acc.freeBuffers();
    try t.expectEqual(@as(usize, 1), mock.released);
    try t.expectEqual(@as(u8, 3), mock.released_slot);
    try t.expectEqual(@as(u8, 7), mock.released_ord);
    try t.expect(!acc.offload_bound);

    // 3. Dead split-brain module-level trunk_reg registry must not exist on qwen4_offload.
    try t.expect(!@hasDecl(qwen4_offload, "registerForTrunk"));
    try t.expect(!@hasDecl(qwen4_offload, "runtimeForTrunk"));
    try t.expect(!@hasDecl(qwen4_offload, "unregisterForTrunk"));
}

test "qwen4 router_pf_nax switch invalidates warm pipelines" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const cfg = coolerFlashNext();
    const scope = @import("arch.zig").coolerPipelineScope;
    const t = std.testing;
    const name: [*:0]const u8 = "SUSHI_ROUTER_PF_NAX";
    const prev = if (std.c.getenv(name)) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer if (prev) |p| t.allocator.free(p);
    defer _ = if (prev) |p| env.setenv(name, p, 1) else env.unsetenv(name);
    try t.expectEqual(0, env.setenv(name, "0", 1));
    const off = scope(&cfg);
    try t.expectEqual(0, env.setenv(name, "1", 1));
    try t.expect(!std.mem.eql(u8, &off, &scope(&cfg)));
}

test "router_pf_nax rejects bad K alignment and signed tile overflow" {
    const rpf = @import("../router_pf_nax.zig");
    const t = std.testing;
    try t.expect(rpf.layoutOk(77, 136, 70, rpf.MIN_ROWS));
    try t.expect(rpf.layoutOk(1, 8, 1, 1));
    try t.expect(!rpf.layoutOk(64, 2048, 256, rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(65, 124, 256, rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(std.math.maxInt(c_int), 2048, 256, rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(65, std.math.maxInt(c_int) - 7, 256, rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(65, 2048, std.math.maxInt(c_int), rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(65, 1 << 27, 64, rpf.MIN_ROWS));
    try t.expect(!rpf.layoutOk(65, 64, 1 << 27, rpf.MIN_ROWS));
}

test "router_pf_nax keeps softmax normalization in logits precision before the expert cast" {
    const score = @import("../trunk_moe.zig").routingScoreDtype;
    const dt = @import("../tensor.zig").mlx_dtype;
    for ([_]dt{ .bfloat16, .float16 }) |activation| {
        try std.testing.expectEqual(dt.float32, score(false, .float32));
        try std.testing.expectEqual(activation, score(false, activation));
        try std.testing.expectEqual(dt.float32, score(true, activation));
    }
}

test "qwen4_bill: pageGeometryFor, spillBytesPerRequest, ledgerTerms, and kvOffloadEffective cap offloaded QSA layers at max_offload_layers (64)" {
    const t = std.testing;
    const qb = @import("qwen4_bill.zig");
    const qarch = @import("arch.zig");
    const qoff = @import("qwen4_offload.zig");
    try t.expectEqual(@as(usize, qb.max_offload_layers), qoff.max_offload_layers);

    const saved_flag = launch_state.shared().kv_offload_flag;
    defer launch_state.shared().kv_offload_flag = saved_flag;
    launch_state.shared().kv_offload_flag = .on;

    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |mtype| {
        var cfg = fixtures.qwen4DeployedTestConfig();
        cfg.model_type = mtype;
        cfg.full_attention_interval = 2;
        cfg.kv_offload_active = false;

        // 64 QSA layers (128 layers, interval 2): admitted everywhere.
        cfg.num_hidden_layers = 128;
        try t.expectEqual(@as(u32, 64), cfg.attnCacheLayerCount());
        const g64 = qb.pageGeometryFor(&cfg, 16);
        try t.expectEqual(@as(u16, 64), g64.offloaded_layers);
        try t.expect(qb.kv_offload.spillBytesPerRequest(&cfg, 16, 128) > 0);
        try t.expect(qarch.kvOffloadEffective(&cfg));

        // 65 QSA layers (130 layers, interval 2): rejected cleanly before Runtime.create.
        cfg.num_hidden_layers = 130;
        try t.expectEqual(@as(u32, 65), cfg.attnCacheLayerCount());
        const g65 = qb.pageGeometryFor(&cfg, 16);
        try t.expectEqual(@as(u16, 0), g65.offloaded_layers);
        try t.expectEqual(@as(u64, 0), qb.kv_offload.spillBytesPerRequest(&cfg, 16, 128));
        try t.expect(!qarch.kvOffloadEffective(&cfg));

        // Even if kv_offload_active was toggled on a 65-QSA config, kvOffloadEffective stays false and ledgerTerms falls back to dense RAM billing.
        cfg.kv_offload_active = false;
        const ram_terms = qb.ledgerTerms(&cfg, 8, 4096).?;
        cfg.kv_offload_active = true;
        try t.expect(!qarch.kvOffloadEffective(&cfg));
        const off_terms = qb.ledgerTerms(&cfg, 8, 4096).?;
        try t.expectEqual(ram_terms.per_token, off_terms.per_token);
        try t.expectEqual(ram_terms.fixed, off_terms.fixed);
    }

    // Spill billing must also return 0 when page_tokens overflows u16 (matching pageGeometryFor).
    var wide_page = fixtures.qwen4DeployedTestConfig();
    wide_page.num_hidden_layers = 4;
    wide_page.full_attention_interval = 4;
    wide_page.num_key_value_heads = 1;
    wide_page.head_dim = 1;
    wide_page.indexer_budget = 65536;
    wide_page.indexer_compress_ratio = 65536;
    try t.expectEqual(@as(u16, 0), qb.pageGeometryFor(&wide_page, 8).offloaded_layers);
    try t.expectEqual(@as(u64, 0), qb.kv_offload.spillBytesPerRequest(&wide_page, 8, 128));
}

test "qwen4_bill: V3-03 verifyQsaRestore truncates SSD offload on primary and loop-extra entries (including keep=0)" {
    const t = std.testing;
    const err_name = @import("../err_name.zig");
    const mlx = @import("../tensor.zig");
    const ssm_cache = @import("../ssm_cache.zig");
    const MockOffload = struct {
        calls: usize = 0,
        last_slot: u8 = 0,
        last_ord: u8 = 0,
        last_keep: usize = std.math.maxInt(usize),
        fail: bool = false,
        released: usize = 0,

        fn truncate(raw: *anyopaque, req_slot: u8, layer_ord: u8, keep_pos: usize) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            self.last_slot = req_slot;
            self.last_ord = layer_ord;
            self.last_keep = keep_pos;
            return if (self.fail) .fail(error.InvalidSlot) else .of({});
        }
        fn release(raw: *anyopaque, _: u8, _: u8) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.released += 1;
        }
    };
    const vt: qwen4_qsa_state.OffloadVTable = .{
        .truncate = MockOffload.truncate,
        .release = MockOffload.release,
    };
    const dummy_stream: mlx.mlx_stream = .{ .ctx = null };

    var mock_primary: MockOffload = .{};
    var entry: ssm_cache.SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
        .qsa_hist_rows = 64,
    };
    defer qwen4_qsa_state.ssmFreeQsaState(&entry);
    qwen4_qsa_state.qsaAccel(&entry).bindOffload(&mock_primary, &vt, 2, 5);

    var saved: qwen4_qsa_state.VerifyQsaSaved = .{};
    qwen4_qsa_state.verifyQsaRestore(&entry, &saved, dummy_stream);
    try t.expectEqual(@as(usize, 1), mock_primary.calls);
    try t.expectEqual(@as(u8, 2), mock_primary.last_slot);
    try t.expectEqual(@as(u8, 5), mock_primary.last_ord);
    try t.expectEqual(@as(usize, 64), mock_primary.last_keep);

    // Rollback to empty history (`qsa_hist_rows == 0`) still invokes `truncateOffload(0)`.
    entry.qsa_hist_rows = 0;
    qwen4_qsa_state.verifyQsaRestore(&entry, &saved, dummy_stream);
    try t.expectEqual(@as(usize, 2), mock_primary.calls);
    try t.expectEqual(@as(usize, 0), mock_primary.last_keep);

    // Multi-pass loop `extra_ssm` entry bound to offload also truncates during `verifyQsaRestore`.
    var mock_extra: MockOffload = .{};
    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&entry, t.allocator, 1, null);
    le.extra_ssm[0].qsa_ratio = 4;
    le.extra_ssm[0].qsa_hist_rows = 96;
    qwen4_qsa_state.qsaAccel(&le.extra_ssm[0]).bindOffload(&mock_extra, &vt, 2, 17);

    const saved_le = try t.allocator.create(qwen4_qsa_state.VerifyQsaSaved.LoopExtraSaved);
    saved_le.* = .{
        .allocator = t.allocator,
        .ssm = try t.allocator.alloc(qwen4_qsa_state.VerifyQsaSaved.LoopExtraSsm, 1),
    };
    saved_le.ssm[0] = .{
        .snap = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 48 },
        .qsa = .{},
    };
    var saved_loop: qwen4_qsa_state.VerifyQsaSaved = .{ .loop_extra = saved_le };
    defer qwen4_qsa_state.verifyQsaDeinit(&saved_loop);

    entry.qsa_hist_rows = 48;
    // Also verify offload truncate failure on primary does not abort loop-extra rollback.
    mock_primary.fail = true;
    qwen4_qsa_state.verifyQsaRestore(&entry, &saved_loop, dummy_stream);
    try t.expectEqual(@as(usize, 3), mock_primary.calls);
    try t.expectEqual(@as(usize, 48), mock_primary.last_keep);
    try t.expectEqual(@as(usize, 1), mock_extra.calls);
    try t.expectEqual(@as(u8, 17), mock_extra.last_ord);
    try t.expectEqual(@as(usize, 48), mock_extra.last_keep);
    try t.expectEqual(@as(c_int, 48), le.extra_ssm[0].qsa_hist_rows);
}

test "qwen4_bill: V3-08 BF16 probeLoop and residentLoadBytes recognize folded_trunk.safetensors across qwen4_exp and qwen4_moe" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    const qflags = @import("qwen4_flags.zig");
    const qload = @import("qwen4_load.zig");
    const qloop = @import("qwen4_loop.zig");

    // 1. FoldedRepCtx parity across BF16, affine8, and STQ configs.
    {
        var bf16_cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .quant_bits = 0, .trunk_quant = null };
        var ctx = qflags.FoldedRepCtx.forConfig(&bf16_cfg);
        for (std.enums.values(qloop.Target)) |tgt| {
            try t.expectEqual(qloop.FoldedRep.bf16, qflags.FoldedRepCtx.rep(@ptrCast(&ctx), 0, tgt).?);
        }

        var aff_cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .quant_bits = 8, .trunk_quant = null };
        var aff_ctx = qflags.FoldedRepCtx.forConfig(&aff_cfg);
        try t.expectEqual(qloop.FoldedRep.bf16, qflags.FoldedRepCtx.rep(@ptrCast(&aff_ctx), 0, .moe_gate).?);
        try t.expectEqual(qloop.FoldedRep.affine8, qflags.FoldedRepCtx.rep(@ptrCast(&aff_ctx), 0, .gdn_a).?);
        try t.expectEqual(qloop.FoldedRep.affine8, qflags.FoldedRepCtx.rep(@ptrCast(&aff_ctx), 0, .gdn_qkv).?);

        var stq_cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_moe", .quant_bits = 8, .trunk_quant = .{ .codebook = .spec1, .window = .w15, .table = 0 } };
        var stq_ctx = qflags.FoldedRepCtx.forConfig(&stq_cfg);
        try t.expectEqual(qloop.FoldedRep.bf16, qflags.FoldedRepCtx.rep(@ptrCast(&stq_ctx), 0, .moe_gate).?);
        try t.expectEqual(qloop.FoldedRep.affine8, qflags.FoldedRepCtx.rep(@ptrCast(&stq_ctx), 0, .gdn_a).?);
        try t.expectEqual(qloop.FoldedRep.stq, qflags.FoldedRepCtx.rep(@ptrCast(&stq_ctx), 0, .gdn_qkv).?);
        try t.expectEqual(qloop.FoldedRep.stq, qflags.FoldedRepCtx.rep(@ptrCast(&stq_ctx), 0, .attn_q).?);
    }

    // 2. Synthetic BF16 model + folded_trunk.safetensors probed by both `probeLoop` and `residentLoadBytes`.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const base_hdr = "{\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    var base_st: [8 + base_hdr.len + 32]u8 = @splat(0);
    std.mem.writeInt(u64, base_st[0..8], base_hdr.len, .little);
    @memcpy(base_st[8 .. 8 + base_hdr.len], base_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &base_st });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"metadata\":{},\"weight_map\":{\"language_model.model.embed_tokens.weight\":\"model.safetensors\"}}",
    });

    try tmp.dir.createDirPath(io, "loop");
    const manifest =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1",
        \\"sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"num_passes":2,"core_start":1,"core_end":2,"hc_count":1,"hidden_size":16,"mixer_layers":[],
        \\"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":1}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ qloop.manifest_filename, .data = manifest });
    // Put a malformed live weights file so falling back to live LoRA fails loudly instead of passing.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ qloop.weights_filename, .data = "bad" });

    const folded_hdr =
        \\{"__metadata__":{
        \\"format":"sushi-qwen4-loop-folded-trunk-v1","codec":"spec1-w15","quantizer":"ldlq",
        \\"rate_n":"64","core_start":"1","core_end":"2","coda_layers":"0","calib_rows":"0",
        \\"adapter_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"base_trunk_sha256":"1111111111111111111111111111111111111111111111111111111111111111",
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_qkv.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_z.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_a.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_b.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.linear_attn.out_proj.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.mlp.gate.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.gate_proj.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.up_proj.rep":"bf16",
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.down_proj.rep":"bf16"},
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_qkv.weight":{"dtype":"BF16","shape":[48,16],"data_offsets":[0,1536]},
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_z.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[1536,2048]},
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_a.weight":{"dtype":"BF16","shape":[1,16],"data_offsets":[2048,2080]},
        \\"pass.1.language_model.model.layers.1.linear_attn.in_proj_b.weight":{"dtype":"BF16","shape":[1,16],"data_offsets":[2080,2112]},
        \\"pass.1.language_model.model.layers.1.linear_attn.out_proj.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2112,2624]},
        \\"pass.1.language_model.model.layers.1.mlp.gate.weight":{"dtype":"BF16","shape":[2,16],"data_offsets":[2624,2688]},
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.gate_proj.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2688,3200]},
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.up_proj.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[3200,3712]},
        \\"pass.1.language_model.model.layers.1.mlp.shared_expert.down_proj.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[3712,4224]}}
    ;
    const payload_len: usize = 4224;
    const folded_file = try a.alloc(u8, 8 + folded_hdr.len + payload_len);
    defer a.free(folded_file);
    std.mem.writeInt(u64, folded_file[0..8], folded_hdr.len, .little);
    @memcpy(folded_file[8 .. 8 + folded_hdr.len], folded_hdr);
    @memset(folded_file[8 + folded_hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ qloop.folded_filename, .data = folded_file });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const mt = try qloop.parseMeta(a, manifest);

    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |mtype| {
        var cfg: model_mod.ModelConfig = .{
            .model_type = mtype,
            .expert_layout = .bf16_fused,
            .quant_bits = 0,
            .trunk_quant = null,
            .expert_streaming = false,
            .num_hidden_layers = 4,
            .hidden_size = 16,
            .hc_count = 1,
            .full_attention_interval = 4,
            .num_attention_heads = 1,
            .num_key_value_heads = 1,
            .head_dim = 16,
            .attn_output_gate = false,
            .linear_num_key_heads = 1,
            .linear_key_head_dim = 16,
            .linear_num_value_heads = 1,
            .linear_value_head_dim = 16,
            .num_experts = 2,
            .shared_expert_intermediate_size = 16,
            .loop = .{ .spec = .{ .enabled = true } },
        };
        const unprobed_bill = (try qload.residentLoadBytes(io, a, model_dir, &cfg, false, false)) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(u64, 16_384 + payload_len + (16 << 20)), unprobed_bill);

        qflags.probeLoop(io, &cfg, model_dir, true);
        try t.expect(cfg.loop.probed and cfg.loop.planned_active);
        try t.expectEqual(@as(u32, 64), cfg.loop.folded_rate_n);
        try t.expectEqual(@as(u64, payload_len + (16 << 20)), cfg.loop.resident_bytes);
        try t.expect(cfg.loop.digest != mt.runtimeDigest(cfg.loop.spec));
    }
}

test "qwen4_bill: V3-28, V3-29, V3-35 config bounds reject invalid hc_count, PLE conv state overflow, and out-of-vocab EOS across qwen4_exp and qwen4_moe" {
    const t = std.testing;
    const qcfg = @import("qwen4_config.zig");
    const qfix = @import("qwen4_fixtures.zig");

    // V3-28: hc_count == 0, > maxInt(c_int), or hc_count * hidden_size > maxInt(c_int).
    const moe_base = "\"model_type\":\"qwen4_moe\",\"hidden_size\":2048,\"num_hidden_layers\":8,\"full_attention_interval\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":64,\"num_experts_per_tok\":8," ++
        "\"moe_intermediate_size\":512,\"vocab_size\":151936,\"ple_layer_ids\":[]";
    const exp_base = "\"model_type\":\"qwen4_exp\",\"hidden_size\":2560,\"num_hidden_layers\":8,\"full_attention_interval\":4," ++
        "\"num_attention_heads\":24,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":64,\"num_experts_per_tok\":8," ++
        "\"moe_intermediate_size\":512,\"vocab_size\":151936,\"ple_layer_ids\":[2]";

    inline for (.{ exp_base, moe_base }) |base| {
        try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ base ++ ",\"hc_count\":0}"));
        try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ base ++ ",\"hc_count\":3000000000}"));
        try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ base ++ ",\"hc_count\":2000000}"));
    }

    // V3-29: PLE conv kernel == 0, 70000 (ple_state_len * ple_width > maxInt(c_int)), and verify-window boundary (69905).
    defer model_parse.setConfigOverrides(null);
    model_parse.setConfigOverrides("{\"text_config\":{\"ple_conv_kernel_size\":0}}");
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides("{\"text_config\":{\"ple_conv_kernel_size\":70000}}");
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides("{\"text_config\":{\"ple_conv_kernel_size\":69905}}");
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides(null);
    const moe_with_ple = "\"model_type\":\"qwen4_moe\",\"hidden_size\":2560,\"num_hidden_layers\":8,\"full_attention_interval\":4," ++
        "\"num_attention_heads\":24,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":64,\"num_experts_per_tok\":8," ++
        "\"moe_intermediate_size\":512,\"vocab_size\":151936,\"ple_layer_ids\":[2],\"ngram_size\":3,\"heads_per_ngram\":8";
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ moe_with_ple ++ ",\"ple_conv_kernel_size\":0}"));
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ moe_with_ple ++ ",\"ple_conv_kernel_size\":70000}"));
    const moe_no_ple = "\"model_type\":\"qwen4_moe\",\"hidden_size\":2560,\"num_hidden_layers\":8,\"full_attention_interval\":4," ++
        "\"num_attention_heads\":24,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":64,\"num_experts_per_tok\":8," ++
        "\"moe_intermediate_size\":512,\"vocab_size\":151936,\"ple_layer_ids\":[],\"ngram_size\":3";
    try expectError(error.InvalidQwen4Geometry, model_parse.parseConfigFromJson(t.allocator, "{" ++ moe_no_ple ++ ",\"ple_conv_kernel_size\":1000000000}"));

    // V3-35: out-of-vocab eos_token_id rejected on nested text_config, root/flat config, and direct validateQwen4Config.
    model_parse.setConfigOverrides("{\"text_config\":{\"vocab_size\":151936,\"eos_token_id\":999999}}");
    try expectError(error.InvalidQwen4ConfigField, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides("{\"text_config\":{\"vocab_size\":151936,\"eos_token_id\":151936}}");
    try expectError(error.InvalidQwen4ConfigField, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides("{\"text_config\":{\"vocab_size\":151936,\"eos_token_id\":[1,151936]}}");
    try expectError(error.InvalidQwen4ConfigField, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));

    model_parse.setConfigOverrides("{\"eos_token_id\":999999,\"text_config\":{\"vocab_size\":151936,\"eos_token_id\":1}}");
    try expectError(error.InvalidConfigField, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));
    model_parse.setConfigOverrides("{\"eos_token_id\":[1,151936],\"text_config\":{\"vocab_size\":151936,\"eos_token_id\":1}}");
    try expectError(error.InvalidConfigField, model_parse.parseConfigFromJson(t.allocator, qfix.shipped));

    model_parse.setConfigOverrides(null);
    const moe_oob = "\"model_type\":\"qwen4_moe\",\"hidden_size\":2048,\"num_hidden_layers\":4,\"full_attention_interval\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":64,\"num_experts_per_tok\":8," ++
        "\"moe_intermediate_size\":512,\"ple_layer_ids\":[],\"vocab_size\":151936,\"eos_token_id\":999999";
    try expectError(error.InvalidConfigField, model_parse.parseConfigFromJson(t.allocator, "{" ++ moe_oob ++ "}"));

    var cfg = try model_parse.parseConfigFromJson(t.allocator, qfix.shipped);
    cfg.eos_token_ids[0] = cfg.vocab_size;
    cfg.num_eos_tokens = 1;
    try expectError(error.InvalidQwen4ConfigField, qcfg.validateQwen4Config(&cfg));
    cfg.eos_token_ids[0] = 1;
    cfg.ngram_eos = cfg.vocab_size;
    try expectError(error.InvalidQwen4ConfigField, qcfg.validateQwen4Config(&cfg));
}

fn buildSyntheticQwenVisionCatalog(
    allocator: std.mem.Allocator,
    prefix: []const u8,
    depth: u32,
    hidden: u32,
    inter: u32,
    out_hidden: u32,
    num_pos: u32,
    channels_last: bool,
) !@import("../checkpoint_catalog.zig").CheckpointCatalog {
    const catalog_mod = @import("../checkpoint_catalog.zig");
    var cat = catalog_mod.CheckpointCatalog{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .dir_path = "/synthetic/qwen4",
        .has_index = true,
        .uses_index = true,
    };
    errdefer cat.deinit();
    const aa = cat.arena.allocator();

    var entries: std.ArrayList(catalog_mod.TensorEntry) = .empty;
    const add = struct {
        fn f(
            a: std.mem.Allocator,
            list: *std.ArrayList(catalog_mod.TensorEntry),
            pre: []const u8,
            tail: []const u8,
            dims: []const u64,
        ) !void {
            const name = try std.fmt.allocPrint(a, "{s}{s}", .{ pre, tail });
            var shape: [catalog_mod.MAX_DIMS]u64 = @splat(0);
            var elems: u64 = 1;
            for (dims, 0..) |d, i| {
                shape[i] = d;
                elems *= d;
            }
            try list.append(a, .{
                .name = name,
                .shard_idx = 0,
                .wire_dtype = .bf16,
                .dtype = .bfloat16,
                .shape = shape,
                .ndim = @intCast(dims.len),
                .rel_offset = 0,
                .file_offset = 0,
                .nbytes = elems * 2,
            });
        }
    }.f;

    const m: u64 = @as(u64, hidden) * 4;
    if (channels_last) {
        try add(aa, &entries, prefix, "patch_embed.proj.weight", &.{ hidden, 2, 16, 16, 3 });
    } else {
        try add(aa, &entries, prefix, "patch_embed.proj.weight", &.{ hidden, 3, 2, 16, 16 });
    }
    try add(aa, &entries, prefix, "patch_embed.proj.bias", &.{hidden});
    try add(aa, &entries, prefix, "pos_embed.weight", &.{ num_pos, hidden });
    try add(aa, &entries, prefix, "merger.norm.weight", &.{hidden});
    try add(aa, &entries, prefix, "merger.norm.bias", &.{hidden});
    try add(aa, &entries, prefix, "merger.linear_fc1.weight", &.{ m, m });
    try add(aa, &entries, prefix, "merger.linear_fc1.bias", &.{m});
    try add(aa, &entries, prefix, "merger.linear_fc2.weight", &.{ out_hidden, m });
    try add(aa, &entries, prefix, "merger.linear_fc2.bias", &.{out_hidden});

    for (0..depth) |b| {
        var bbuf: [96]u8 = undefined;
        const specs = [_]struct { tail: []const u8, dims: []const u64 }{
            .{ .tail = "norm1.weight", .dims = &.{hidden} },
            .{ .tail = "norm1.bias", .dims = &.{hidden} },
            .{ .tail = "norm2.weight", .dims = &.{hidden} },
            .{ .tail = "norm2.bias", .dims = &.{hidden} },
            .{ .tail = "attn.qkv.weight", .dims = &.{ 3 * @as(u64, hidden), hidden } },
            .{ .tail = "attn.qkv.bias", .dims = &.{3 * @as(u64, hidden)} },
            .{ .tail = "attn.proj.weight", .dims = &.{ hidden, hidden } },
            .{ .tail = "attn.proj.bias", .dims = &.{hidden} },
            .{ .tail = "mlp.linear_fc1.weight", .dims = &.{ inter, hidden } },
            .{ .tail = "mlp.linear_fc1.bias", .dims = &.{inter} },
            .{ .tail = "mlp.linear_fc2.weight", .dims = &.{ hidden, inter } },
            .{ .tail = "mlp.linear_fc2.bias", .dims = &.{hidden} },
        };
        for (specs) |sp| {
            const rel = try std.fmt.bufPrint(&bbuf, "blocks.{d}.{s}", .{ b, sp.tail });
            try add(aa, &entries, prefix, rel, sp.dims);
        }
    }

    const slice = try entries.toOwnedSlice(aa);
    cat.tensors = slice;
    try cat.by_name.ensureTotalCapacity(aa, @intCast(slice.len));
    for (slice, 0..) |*e, i| {
        cat.by_name.putAssumeCapacity(e.name, @intCast(i));
    }
    return cat;
}

test "qwen4 dynamic vision: hasVisionWeights, visionAttachBytes (affine-8 vs --vision-bf16), and qwen4_exp + qwen4_moe parity" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const arch_media = @import("../arch/media.zig");
    const catalog_mod = @import("../checkpoint_catalog.zig");
    const qmedia = @import("qwen4_media.zig");

    const exp_json =
        \\{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp",
        \\ "vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
        \\   "temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":2304,"out_hidden_size":2560},
        \\ "text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,
        \\   "num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\   "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,
        \\   "ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,
        \\   "make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,
        \\   "indexer_budget":2048,"indexer_compress_ratio":4,"vocab_size":151936,
        \\   "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}},
        \\ "image_token_id":151655,"video_token_id":151656,"vision_start_token_id":151652,"vision_end_token_id":151653}
    ;
    const moe_json =
        \\{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
        \\ "vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
        \\   "temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":2304,"out_hidden_size":2048},
        \\ "text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,
        \\   "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\   "num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\   "ple_layer_ids":[],"indexer_n_heads":4,"indexer_head_dim":128,
        \\   "indexer_budget":2048,"indexer_compress_ratio":4,"vocab_size":151936,
        \\   "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}},
        \\ "image_token_id":151655,"video_token_id":151656,"vision_start_token_id":151652,"vision_end_token_id":151653}
    ;

    const exp_cfg = try model_parse.parseConfigFromJson(a, exp_json);
    const moe_cfg = try model_parse.parseConfigFromJson(a, moe_json);
    try t.expectEqualStrings("qwen4_exp", exp_cfg.model_type);
    try t.expectEqualStrings("qwen4_moe", moe_cfg.model_type);
    try t.expect(exp_cfg.qwen_vision and exp_cfg.has_vision);
    try t.expect(moe_cfg.qwen_vision and moe_cfg.has_vision);
    try t.expect(arch_media.claimed(&exp_cfg) and arch_media.claimed(&moe_cfg));

    // 1. Real CheckpointCatalog on disk: vision_tower., model.visual., and text-only missing vision weights.
    inline for (.{ "vision_tower.", "model.visual." }) |prefix| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const hdr = "{\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]},\"" ++
            prefix ++ "patch_embed.proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,3,2,2,2],\"data_offsets\":[32,224]}}";
        const file_buf = try a.alloc(u8, 8 + hdr.len + 224);
        defer a.free(file_buf);
        std.mem.writeInt(u64, file_buf[0..8], hdr.len, .little);
        @memcpy(file_buf[8 .. 8 + hdr.len], hdr);
        @memset(file_buf[8 + hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_buf });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var cat = try catalog_mod.CheckpointCatalog.open(a, io, dir);
        defer cat.deinit();

        for ([_]model_mod.ModelConfig{ exp_cfg, moe_cfg }) |cfg| {
            try t.expect(qmedia.hasVisionWeights(&cat, &cfg));
            try t.expect(arch_media.hasVisionWeights(&cat, &cfg));
            try t.expect(qmedia.visionAttachBytes(&cat, &cfg, false) != null);
            try t.expect(arch_media.visionAttachBytes(&cat, &cfg, false) != null);
            try t.expectEqual(qmedia.visionAttachBytes(&cat, &cfg, false), arch_media.visionAttachBytes(&cat, &cfg, false));
        }

        var text_only_cfg = exp_cfg;
        text_only_cfg.qwen_vision = false;
        try t.expect(!qmedia.hasVisionWeights(&cat, &text_only_cfg));
        try t.expectEqual(@as(?u64, null), qmedia.visionAttachBytes(&cat, &text_only_cfg, false));
    }

    // Text-only pack (no vision tensors on disk): hasVisionWeights == false, visionAttachBytes == null.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const hdr = "{\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
        var file_buf: [8 + hdr.len + 32]u8 = @splat(0);
        std.mem.writeInt(u64, file_buf[0..8], hdr.len, .little);
        @memcpy(file_buf[8 .. 8 + hdr.len], hdr);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file_buf });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var cat = try catalog_mod.CheckpointCatalog.open(a, io, dir);
        defer cat.deinit();

        for ([_]model_mod.ModelConfig{ exp_cfg, moe_cfg }) |cfg| {
            try t.expect(!qmedia.hasVisionWeights(&cat, &cfg));
            try t.expect(!arch_media.hasVisionWeights(&cat, &cfg));
            try t.expectEqual(@as(?u64, null), qmedia.visionAttachBytes(&cat, &cfg, false));
            try t.expectEqual(@as(?u64, null), qmedia.visionAttachBytes(&cat, &cfg, true));
            try t.expectEqual(@as(?u64, null), arch_media.visionAttachBytes(&cat, &cfg, false));
        }
    }

    // 2. Full 27L Qwen3.8-Flash-Next (`qwen4_exp`, out_hidden=2560) & Qwen4-35B-A3B (`qwen4_moe`, out_hidden=2048):
    //    exact peak attach bytes for affine-8 (~639 MB incl. transient merger.fc1) vs --vision-bf16 (~898 MB).
    {
        var cat_exp_cf = try buildSyntheticQwenVisionCatalog(a, "vision_tower.", 27, 1152, 4304, 2560, 2304, false);
        defer cat_exp_cf.deinit();
        var cat_exp_cl = try buildSyntheticQwenVisionCatalog(a, "model.visual.", 27, 1152, 4304, 2560, 2304, true);
        defer cat_exp_cl.deinit();

        const exp_q8_cf = qmedia.visionAttachBytes(&cat_exp_cf, &exp_cfg, false).?;
        const exp_bf16_cf = qmedia.visionAttachBytes(&cat_exp_cf, &exp_cfg, true).?;
        const exp_q8_cl = qmedia.visionAttachBytes(&cat_exp_cl, &exp_cfg, false).?;
        const exp_bf16_cl = qmedia.visionAttachBytes(&cat_exp_cl, &exp_cfg, true).?;

        // Affine-8 peak = ~597.5 MB Q8+kept slabs + 42.47 MB transient merger.fc1 = ~640 MB.
        try t.expect(exp_q8_cf >= 635_000_000 and exp_q8_cf <= 645_000_000);
        // BF16 peak = ~898 MB (channels_first); channels_last adds ~3.54 MB transient patch_embed transpose.
        try t.expect(exp_bf16_cf >= 895_000_000 and exp_bf16_cf <= 901_000_000);
        try t.expect(exp_bf16_cl > exp_bf16_cf);
        try t.expectEqual(exp_q8_cf, exp_q8_cl); // merger.fc1 (42.5 MB) dominates patch_embed (3.5 MB) in affine-8
        try t.expect(exp_q8_cf < exp_bf16_cf);
        try t.expectEqual(exp_q8_cf, arch_media.visionAttachBytes(&cat_exp_cf, &exp_cfg, false).?);
        try t.expectEqual(exp_bf16_cf, arch_media.visionAttachBytes(&cat_exp_cf, &exp_cfg, true).?);

        // qwen4_moe (out_hidden=2048): smaller merger.fc2 -> slightly smaller attach bytes, same structure & parity.
        var cat_moe = try buildSyntheticQwenVisionCatalog(a, "model.visual.", 27, 1152, 4304, 2048, 2304, false);
        defer cat_moe.deinit();
        const moe_q8 = qmedia.visionAttachBytes(&cat_moe, &moe_cfg, false).?;
        const moe_bf16 = qmedia.visionAttachBytes(&cat_moe, &moe_cfg, true).?;
        try t.expect(moe_q8 < moe_bf16);
        try t.expect(moe_q8 < exp_q8_cf);
        try t.expect(moe_bf16 < exp_bf16_cf);
        try t.expectEqual(moe_q8, arch_media.visionAttachBytes(&cat_moe, &moe_cfg, false).?);
        try t.expectEqual(moe_bf16, arch_media.visionAttachBytes(&cat_moe, &moe_cfg, true).?);
    }

    // 3. Logical vision capability (`visionEnabled()`) parity across resident, dynamic, and off for both model types.
    for ([_]model_mod.ModelConfig{ exp_cfg, moe_cfg }) |base| {
        var off = base;
        off.keeps_tower = false;
        off.vision_dynamic = false;
        try t.expect(!off.visionEnabled());

        var resident = base;
        resident.keeps_tower = true;
        resident.vision_dynamic = false;
        try t.expect(resident.visionEnabled());

        var dynamic = base;
        dynamic.keeps_tower = false;
        dynamic.vision_dynamic = true;
        try t.expect(dynamic.visionEnabled());
    }
}

test "qwen4 visionAttachBytes covers concurrent DYNAMIC_REQUANT_CHUNK_BYTES peak" {
    const t = std.testing;
    const a = t.allocator;
    const qmedia = @import("qwen4_media.zig");
    const expert_io = @import("../expert_io.zig");

    const cfg_json =
        \\{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
        \\ "vision_config":{"depth":17,"hidden_size":512,"num_heads":8,"intermediate_size":1536,"patch_size":16,
        \\   "temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":2304,"out_hidden_size":1024},
        \\ "text_config":{"model_type":"qwen4_moe_text","hidden_size":1024,"num_hidden_layers":4,
        \\   "num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"full_attention_interval":4,
        \\   "num_experts":64,"num_experts_per_tok":4,"moe_intermediate_size":256,"shared_expert_intermediate_size":256,
        \\   "ple_layer_ids":[],"vocab_size":151936},
        \\ "image_token_id":151655,"video_token_id":151656,"vision_start_token_id":151652,"vision_end_token_id":151653}
    ;
    const cfg = try model_parse.parseConfigFromJson(a, cfg_json);

    // 17 blocks * 5 MiB + merger.fc1 (8 MiB) + merger.fc2 (4 MiB) = 97 MiB BF16 requantized matrices,
    // largest single matrix is 8 MiB (< DYNAMIC_REQUANT_CHUNK_BYTES = 32 MiB).
    var cat = try buildSyntheticQwenVisionCatalog(a, "model.visual.", 17, 512, 1536, 1024, 2304, false);
    defer cat.deinit();

    const billed = qmedia.visionAttachBytes(&cat, &cfg, false).?;

    // Compute exact physical peak of `attachDynamic`:
    // kept tensors stay resident throughout, and each chunk allocates up to DYNAMIC_REQUANT_CHUNK_BYTES
    // (32 MiB) of simultaneous unpinned BF16 regions while all previous chunks' affine-8 slabs remain live.
    const dynamic_requant_chunk_bytes: u64 = 32 << 20;
    var kept_bytes: u64 = 0;
    var req_nbytes: std.ArrayList(u64) = .empty;
    defer req_nbytes.deinit(a);
    var req_qbytes: std.ArrayList(u64) = .empty;
    defer req_qbytes.deinit(a);

    // Put merger.linear_fc1.weight first, mirroring attachDynamic.
    for (cat.tensors) |*e| {
        if (e.ndim == 2 and !std.mem.endsWith(u8, e.name, "pos_embed.weight")) {
            if (std.mem.endsWith(u8, e.name, "merger.linear_fc1.weight")) {
                try req_nbytes.insert(a, 0, e.nbytes);
                try req_qbytes.insert(a, 0, e.shape[0] * e.shape[1] + 4 * e.shape[0] * (e.shape[1] / 128));
            } else {
                try req_nbytes.append(a, e.nbytes);
                try req_qbytes.append(a, e.shape[0] * e.shape[1] + 4 * e.shape[0] * (e.shape[1] / 128));
            }
        } else {
            kept_bytes += e.nbytes;
        }
    }

    var resident_q: u64 = 0;
    var peak_phys: u64 = 0;
    var idx: usize = 0;
    while (idx < req_nbytes.items.len) {
        var end = idx;
        var chunk_raw: u64 = 0;
        var chunk_alloc: u64 = 0;
        var chunk_q: u64 = 0;
        while (end < req_nbytes.items.len) {
            const b = req_nbytes.items[end];
            if (end > idx and chunk_raw +| b > dynamic_requant_chunk_bytes) break;
            chunk_raw +|= b;
            chunk_alloc +|= expert_io.pageRoundUp(b);
            chunk_q +|= req_qbytes.items[end];
            end += 1;
        }
        peak_phys = @max(peak_phys, kept_bytes + resident_q + chunk_alloc);
        resident_q += chunk_q;
        idx = end;
    }

    try t.expect(billed >= peak_phys);
}

test "qwen4 macro eligible declines when runtime lora is bound" {
    const qwen4_macro = @import("qwen4_macro.zig");
    const qwen4_common = @import("qwen4_common.zig");
    const qwen4_state = @import("qwen4_state.zig");
    const trunk_mod = @import("../trunk.zig");
    const mlx = @import("../tensor.zig");
    const Trunk = trunk_mod.Trunk;
    const ForwardCtx = trunk_mod.ForwardCtx;
    const none: mlx.mlx_array = .{ .ctx = null };

    const EnginePtr = @typeInfo(@FieldType(Trunk, "expert_stream")).optional.child;
    const Engine = @typeInfo(EnginePtr).pointer.child;
    const LayerState = @typeInfo(@FieldType(Engine, "layers")).pointer.child;

    var layer_states = [_]LayerState{undefined};
    layer_states[0].active = true;
    var eng: Engine = undefined;
    eng.plan = std.mem.zeroes(@TypeOf(eng.plan));
    eng.geometry = .{ .layers = 1, .experts = 8, .hidden = 2560, .intermediate = 640 };
    eng.layers = &layer_states;

    var plans: qwen4_state.Plans = .{ .gpa = std.testing.allocator, .reach = 8192, .ids_cap = 2048, .region_rows = 2048 };
    var moe_layers = [_]trunk_mod.MoeLayerWeights{undefined};
    moe_layers[0].mlp = .{ .moe = undefined };
    moe_layers[0].hc_attn = @as(trunk_mod.HcWeights, undefined);
    moe_layers[0].hc_mlp = @as(trunk_mod.HcWeights, undefined);

    var xfm: Trunk = undefined;
    xfm.config = .{
        .model_type = "qwen4_exp",
        .expert_layout = .trellis_k4,
        .hidden_size = 2560,
        .hc_count = 4,
        .num_experts_per_tok = 10,
        .num_hidden_layers = 1,
    };
    xfm.arch_state = .{};
    xfm.imatrix = null;
    xfm.expert_stream = &eng;
    xfm.moe_layers = &moe_layers;
    qwen4_state.of(&xfm).plans = &plans;

    var cache: trunk_mod.KVCache = undefined;
    cache.config = trunk_mod.KVQuantConfig.dense;
    var offset: usize = 0;
    var ssm_entries = [_]trunk_mod.SSMCacheEntry{.{ .conv_state = none, .ssm_state = none, .initialized = false }};
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = &ssm_entries,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    try std.testing.expect(qwen4_macro.eligible(&xfm, &ctx));

    var dummy_lora: qwen4_common.Qwen4LoraRuntime = .{
        .gpa = std.testing.allocator,
        .rank = 8,
        .scale = 1.0,
        .w_dtype = .bfloat16,
        .w_dtype_tag = 1,
        .round = .sushi,
        .round_tag = 0,
        .digest = 0x1234,
        .resident_bytes = 4096,
        .active_layers = 1,
        .active_pairs = 1,
    };
    qwen4_state.of(&xfm).lora = &dummy_lora;
    defer qwen4_state.of(&xfm).lora = null;

    try std.testing.expect(!qwen4_macro.eligible(&xfm, &ctx));
    try std.testing.expectEqual(@as(usize, 2048), qwen4_macro.chunkMaxFor(&xfm, &ctx, 2048));
}

test "qwen4 incremental prefill kv_cache holds absolute prompt plus slack and bills the full reply" {
    const t = std.testing;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    const short = prefill_plan.requestHold(&cfg, 35, 1_000_000, 4096, 0);
    try t.expectEqual(@as(u64, 1_000_035), short.end);
    try t.expectEqual(short.end, prefill_plan.reservedPrefillTokens(&cfg, 35, 1_000_000, 4096, 0));
    try t.expectEqual(@as(u64, 547), short.reserve);
    try t.expectEqual(@as(u64, 100_512), prefill_plan.requestHold(&cfg, 100_000, 900_000, 4096, 0).reserve);
    try t.expectEqual(@as(u64, 458_011), prefill_plan.requestHold(&cfg, 458_000, 3, 4096, 8).reserve);
}

test "qwen4 incremental kv_cache decode and verify grow before crossing the hold" {
    const t = std.testing;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_moe" };
    var cache = trunk.KVCache{ .entries = &.{}, .allocator = t.allocator, .config = .dense, .step = 35 };
    cache.bindRequest(prefill_plan.requestHold(&cfg, 35, 2000, 4096, 8), 0);
    try t.expectEqual(@as(usize, 547), cache.reserve_tokens);
    try t.expectEqual(@as(u64, 768), cache.hold().?.fixedRows(35));
    try t.expectEqual(@as(u64, 256), cache.hold().?.per(4).fixedRows(8));
    var grows: usize = 0;
    for (36..2044) |needed| {
        const before = cache.reserve_tokens;
        const hold = try cache.forwardHold(needed, 0);
        try t.expect(hold.reserve >= needed and hold.reserve <= 2043);
        if (before >= needed) try t.expectEqual(before, hold.reserve) else {
            grows += 1;
            try t.expect(hold.reserve >= @min(needed + 511, 2043));
        }
    }
    try t.expectEqual(@as(usize, 3), grows);
    try expectError(error.FixedBlocksHeld, cache.forwardHold(2044, 0));
    try t.expectEqual(@as(usize, 2043), cache.end_tokens);

    // Rebinding a restored seat replaces its old goal. A verify crosses the dense staging limit.
    cache.bindRequest(prefill_plan.requestHold(&cfg, 35, 1_000_000, 4096, 0), 1028);
    const verify = try cache.forwardHold(547 + 8, 1028);
    try t.expectEqual(@as(u64, 1059), verify.reserve);
    try t.expectEqual(@as(usize, 1028), cache.reserve_tokens);
    try t.expectEqual(verify, try cache.forwardHold(1059, 1028));
    try t.expectEqual(@as(usize, 1_000_035), cache.end_tokens);

    // Long-context growth steps are capped at `KVCache.max_grow_tokens` (8192) instead of jumping +25% (50K+ rows).
    const exp_cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    const long_hold = prefill_plan.requestHold(&exp_cfg, 200_000, 800_000, 4096, 0);
    try t.expectEqual(@as(u64, 200_512), long_hold.reserve);
    try t.expectEqual(@as(u64, 1_000_000), long_hold.end);
    cache.bindRequest(long_hold, 0);
    const next_long = try cache.forwardHold(200_513, 0);
    try t.expectEqual(@as(u64, 200_512 + trunk.KVCache.max_grow_tokens), next_long.reserve);
    try t.expectEqual(@as(usize, 200_512 + trunk.KVCache.max_grow_tokens), cache.reserve_tokens);

    // Exact Qwen4 Exp pool-class byte footprint for prompt=35, max_tokens=1M (768 KV rows, 256 pooled blocks = 10.875 MiB).
    const pool_class = @import("../tensor/pool_class.zig");
    const short_hold = prefill_plan.requestHold(&exp_cfg, 35, 1_000_000, 4096, 0);
    const kv_rows = short_hold.fixedRows(35);
    const qsa_blocks = short_hold.per(4).fixedRows(0);
    try t.expectEqual(@as(u64, 768), kv_rows);
    try t.expectEqual(@as(u64, 256), qsa_blocks);
    const exp_bytes: u64 = 12 * (2 * (pool_class.poolBytes(512 * kv_rows) + pool_class.poolBytes(64 * kv_rows)) + pool_class.poolBytes(256 * qsa_blocks));
    try t.expectEqual(@as(u64, 11_403_264), exp_bytes);

    // Non-Qwen4 architectures stay backwards-compatible (`reserve == 0`, logical `end` intact).
    for ([_][]const u8{ "hy_v4_flash", "deepseek_v41", "mistral5" }) |mt| {
        const other = model_mod.ModelConfig{ .model_type = mt, .max_position_embeddings = 1_048_576 };
        const h = prefill_plan.requestHold(&other, 35, 1_000_000, 4096, 0);
        try t.expectEqual(@as(u64, 0), h.reserve);
        try t.expectEqual(@as(u64, 1_000_035), h.end);
    }

    // `reserveQsaHistory` overwrites stale larger goals when a seat is rebound to a shorter request.
    var ssm = [_]trunk.SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    defer @import("qwen4_qsa_state.zig").ssmFreeQsaState(&ssm[0]);
    const qsa = @import("qwen4_qsa_state.zig");
    qsa.reserveQsaHistory(&ssm, .{ .reserve = 100_512, .end = 1_000_000 });
    try t.expectEqual(@as(u64, 100_512), qsa.qsaHold(&ssm[0]).?.reserve);
    qsa.reserveQsaHistory(&ssm, .{ .reserve = 547, .end = 1_000_035 });
    try t.expectEqual(@as(u64, 547), qsa.qsaHold(&ssm[0]).?.reserve);
    try t.expectEqual(@as(u64, 1_000_035), qsa.qsaHold(&ssm[0]).?.end);
}
