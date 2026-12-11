//! Flash-Next as the scheduler sees it: what batches, which rounds group, the head it commits beside the KV.
const std = @import("std");
const qwen4_config = @import("qwen4_config.zig");
const arch_handle = @import("../arch/handle.zig");
const sched_policy = @import("../sched_policy.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const log = @import("../log.zig");
const trunk_mod = @import("../trunk.zig");
const scheduler = @import("../scheduler.zig");
const sched = @import("../arch/sched.zig");
const qsa_state = @import("qwen4_qsa_state.zig");
const prefill_rows = @import("../prefill_rows.zig");

/// The tier's held restore points are written where the process's copy is about to go (handover, unload, idle,
/// shutdown).
pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const d = if (hc.disk) |*dd| dd else return;
    if (d.held.items.len == 0) return;
    d.flushHeld(why, arch_handle.stream(entry.handle orelse return));
}

/// A finished request may leave restore points held in RAM: the idle flush is armed.
pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, _: []const u32) void {
    if (loopCdSkipsPrefixCache(slot)) return;
    if (hc.disk) |*d| if (d.hold_stride != 0) sch.live_unflushed.store(true, .release);
}

const Slot = scheduler.Slot;
const Scheduler = scheduler.Scheduler;
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const ModelConfig = model.ModelConfig;

pub fn facts(config: *const ModelConfig) sched.Facts {
    return .{
        .long_ctx = config.longCtxGated(),
        .caps_ssm_checkpoints = true,
        .thought_point = .with_mtp,
    };
}

/// A Cooler load joins up to `hwJoinedRowsMax()` decode rows (32 on M5 NAX, 16 on SIMD), each its solo request's tokens.
pub fn coolerRows(config: *const ModelConfig) sched.CoolerRows {
    if (!qwen4_config.supportsBatchedRows(config)) return .{ .rows = 1, .why = "this Flash-Next pack has no joined decode rows" };
    return .{ .rows = sched.hwJoinedRowsMax() };
}

pub fn batches(config: *const ModelConfig) bool {
    return qwen4_config.supportsBatchedGdnDecode(config);
}

pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *@import("../generate.zig").Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const p = xfm.arch_state.qwen4.plans orelse return false;
    return @import("../arch/handle.zig").sampleJoinedRows(xfm, &p.sample, 0, gens, rows, params, out);
}

/// Joined decode row ceiling: 32 on Sushi Cooler (M5 NAX), 16 on SIMD and legacy MLX.
pub fn rowCap(config: *const ModelConfig) ?usize {
    if (!qwen4_config.supportsBatchedRows(config)) return null;
    const hw = sched.hwJoinedRowsMax();
    return if (@import("../cooler_side.zig").onEngine(config)) hw else @min(hw, @as(usize, @intCast(@import("qwen4_common.zig").MLX_JOINED_MAX_ROWS)));
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return qwen4_forward.supportsBatchedGdnDecode(xfm);
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const p = xfm.arch_state.qwen4.plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    const narrow_max: usize = @intCast(@import("qwen4_plan_exec.zig").narrowMaxRows(xfm));
    if (slot.legacy_gen) |*g| {
        if (g.mtp_hist_stash) |stash| if (1 + stash.n > narrow_max) return false;
        if (g.dflash != null and slot.enable_drafter and g.dflash_block_size > narrow_max) return false;
    }
    return true;
}

/// A GDN slot without recurrent state yet cannot merge.
pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    return !qwen4_forward.supportsBatchedGdnDecode(xfm) or qwen4_forward.batchedGdnReady(xfm, &.{ctx});
}

pub fn padsBatch(config: *const ModelConfig) bool {
    return !qwen4_config.supportsBatchedRows(config);
}

/// What a queued prefill reads as, for the batched short-prompt group (`prefill_rows.groupOrder`): a text-only
/// prompt of this pack that forwards nothing of its own.
pub fn prefillRowsFact(slot: *const Slot) prefill_rows.Fact {
    const cfg = slot.model.config orelse return .{ .model = @intFromPtr(slot.model) };
    const tail = slot.full_prompt.len;
    const eligible = qwen4_config.supportsBatchedRows(cfg) and
        slot.vision_embeddings.* == null and slot.deferred_media == null and
        slot.ctx.arch_ctx.qwen4.mrope_pos == null and slot.top_logprobs == null and
        slot.dflash == null and !(slot.enable_drafter and slot.drafter != null) and
        tail <= prefill_rows.GROUP_MAX_TAIL;
    return .{ .model = @intFromPtr(slot.model), .eligible = eligible, .tail = tail };
}

/// The group a burst of queued prefills admits together: the eligible slots of the first eligible one's model, in
/// arrival order, when there are at least `GROUP_MIN_ROWS` of them. Both `qwen4_moe` (H=2048/R=256/gqa=8) and
/// `qwen4_exp` (H=2560/R=320/gqa=12) read this same answer: the group forwards joined rows, which both packs serve.
pub fn prefillRowsGroup(slots: []const *Slot, order: []usize) usize {
    var rows: [prefill_rows.GROUP_MAX_ROWS * 2]prefill_rows.Fact = undefined;
    const n = @min(slots.len, rows.len);
    for (slots[0..n], 0..) |slot, i| rows[i] = prefillRowsFact(slot);
    const group = prefill_rows.groupOrder(rows[0..n], order);
    return prefill_rows.fillGroup(group);
}

pub fn plannerObservesPlainRows(xfm: *const Trunk) bool {
    return xfm.arch_state.qwen4.model != null;
}

const arm_padded: u8 = 0;
const arm_rows: u8 = 1;

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (!(qwen4_forward.supportsBatchedGdnDecode(xfm) and qwen4_forward.batchedGdnReady(xfm, ctxs))) return null;
    // A per-row tick moves each slot's `moe_seq_offset` itself; the padded batch leaves it to the scheduler.
    const rows = qwen4_forward.supportsBatchedQwen4Rows(xfm);
    if (!rows) if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) return null;
    return .{ .arm = if (rows) arm_rows else arm_padded, .moe_positions = true, .advances_offset = !rows };
}

pub fn batchedForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    arm: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    _ = sch;
    for (batch.*, ctxs) |sl, ctx| ctx.enable_thinking = sl.enable_thinking;
    var local_hidden: ?[]mlx.mlx_array = null;
    const hr_ptr: ?*?[]mlx.mlx_array = if (hidden_rows != null) &local_hidden else null;
    const raw_logits = try rowsForward(xfm, next_tokens, ctxs, rope_offsets, arm, hr_ptr);
    if (allocator.ptr == xfm.allocator.ptr) {
        if (hidden_rows) |hr| hr.* = local_hidden;
        return raw_logits;
    }
    errdefer {
        for (raw_logits) |a| _ = mlx.mlx_array_free(a);
        xfm.allocator.free(raw_logits);
        if (local_hidden) |lh| {
            for (lh) |a| _ = mlx.mlx_array_free(a);
            xfm.allocator.free(lh);
        }
    }
    const out_logits = try allocator.dupe(mlx.mlx_array, raw_logits);
    errdefer allocator.free(out_logits);
    const out_hidden: ?[]mlx.mlx_array = if (local_hidden) |lh| try allocator.dupe(mlx.mlx_array, lh) else null;
    xfm.allocator.free(raw_logits);
    if (local_hidden) |lh| xfm.allocator.free(lh);
    if (hidden_rows) |hr| hr.* = out_hidden;
    return out_logits;
}

pub fn rowsForward(xfm: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, arm: sched.BatchArm, hidden_rows: ?*?[]mlx.mlx_array) ![]mlx.mlx_array {
    if (arm.arm == arm_rows) return qwen4_forward.forwardQwen4DecodeRows(xfm, next_tokens, ctxs, hidden_rows);
    return qwen4_forward.forwardMoeBatchedDecode(xfm, next_tokens, ctxs, rope_offsets, hidden_rows);
}

/// A head the model owns (never a per-request one) cannot ride a grouped verify.
pub fn mtpGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    if (!slot.enable_mtp or gen.mtp == null or gen.mtp_cache == null or !gen.has_last_hidden) return false;
    if (gen.mtp.?.moduleOwned()) return false;
    if (gen.spec_disabled_runtime or gen.mtp_serial_left > 0 or gen.mtp_serial_exit != .none) return false;
    if (gen.ctx.ssm_entries == null) return false;
    if (slot.sampling.constraint != null) return false;
    const t = arch_handle.trunk(slot.model.handle orelse return false);
    if (!qwen4_forward.supportsBatchedGdnDecode(t)) return false;
    return sched_policy.specTickMode(slot.enable_mtp, true, slot.enable_drafter, gen.dflash != null) == .mtp;
}

pub fn tickClass(slot: *const Slot) sched.TickClass {
    return if (mtpGroupable(slot)) .mtp_group else .none;
}

/// The newest checkpoint takes the slot's live QSA indexer history as its own rows (`commitQsaHistoryToLatest`: a view
/// of the slot's buffer only where it holds no more). A failure commits the entry history-less, which a QSA arch treats as a miss.
pub fn handoffHistory(slot: *Slot, cps: []trunk_mod.SSMCheckpoint) void {
    if (qsa_state.checkpointHasQsaPooled(&cps[cps.len - 1])) return;
    const ents = slot.ssm_entries orelse return;
    const xf = arch_handle.trunk(slot.model.handle orelse return);
    qsa_state.commitQsaHistoryToLatest(cps, ents, xf.s) catch |err| {
        log.warn("[hot-cache] QSA history handoff failed: {s} — committing without it\n", .{mlx.settledErrorName(err)});
    };
}

/// The in-checkpoint head commits its QSA half beside the KV. Its row count IS its cache's step; a snapshot whose
/// step disagrees is refused.
/// `own_rows`: the entry stays in RAM, so the head's history is cut to its rows first, as its KV is.
pub fn mtpHeadCommit(head: *Trunk, own_rows: bool) ?sched.HeadParts {
    const hm = &head.arch_state.qwen4.mtp.?;
    if (hm.cache.step != hm.seq_offset) {
        log.warn("[hot-cache] mtp head step gap (cache.step={d}, history={d} rows) — head history not committed\n", .{ hm.cache.step, hm.seq_offset });
        return null;
    }
    if (own_rows) qwen4_mtp.qwen4MtpShrinkToRows(head) catch |err| {
        log.warn("[hot-cache] cutting the mtp head's QSA history to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return null;
    };
    return .{ .entry = &hm.entry, .pos_base = hm.pos_base, .marks = qwen4_mtp.qwen4MtpMarks(head) };
}

pub fn resetForRetry(slot: *const Slot, xfm: *Trunk) void {
    qwen4_mtp.qwen4MtpResetOwned(xfm, slot.enable_mtp);
}

/// True when LoopCD-Hidden is armed (`cd_omega > 0`) and this request disables thinking, so its
/// post-core coda states differ from thinking turns and must neither restore from nor poison the
/// `cd_omega` prefix cache.
fn loopCdSkipsPrefixCache(slot: *const Slot) bool {
    const cfg: *const ModelConfig = if (slot.model.config) |c|
        c
    else if (slot.model.handle) |h|
        &arch_handle.trunk(h).config
    else
        return false;
    const lc = cfg.loop;
    return lc.active and lc.cd_omega > 0.0 and !slot.enable_thinking;
}

/// Stamps per-request `enable_thinking` onto `slot.ctx` before prefill/serial decode so LoopCD-Hidden
/// honors `loop_spec.cdApplies`, skips prefix-cache lookup when a non-thinking request runs under
/// `cd_omega > 0`, and otherwise takes the standard hybrid prefix restore path.
pub fn restoreTarget(slot: *Slot, _: *Trunk) ?sched.RestoreTarget {
    slot.ctx.enable_thinking = slot.enable_thinking;
    if (slot.legacy_gen) |*g| g.ctx.enable_thinking = slot.enable_thinking;
    if (loopCdSkipsPrefixCache(slot) and slot.exec_phase == .prefilling) {
        slot.exec_phase.prefilling.skip_prefix_cache = true;
    }
    return null;
}

/// Prevents non-thinking requests under `cd_omega > 0` from writing non-CD checkpoints to SSD.
pub fn writeThrough(
    _: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *Slot,
    _: *?u64,
    _: []const u32,
    _: @import("../prefix_cache.zig").MediaStamp,
    _: []trunk_mod.SSMCheckpoint,
    _: bool,
    _: mlx.mlx_stream,
) bool {
    return loopCdSkipsPrefixCache(slot);
}

/// Prevents non-thinking requests under `cd_omega > 0` from committing non-CD states into RAM/SSD.
pub fn commitOwn(
    hc: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *Slot,
    gen: ?*@import("../generate.zig").Generator,
    _: []const u32,
    cps: ?[]trunk_mod.SSMCheckpoint,
    _: usize,
) bool {
    if (!loopCdSkipsPrefixCache(slot)) return false;
    _ = hc.takeCommitMeta();
    if (cps) |list| {
        const alloc = if (gen) |g| (g.ssm_checkpoint_alloc orelse hc.allocator) else hc.allocator;
        for (list) |*cp| cp.deinit(alloc);
        alloc.free(list);
    }
    return true;
}

/// Resident BF16 checkpoints carry SSD-only PLE shards (including mixed shards) that must not inflate the
/// cold-load registry gate; bill exact resident weights matching `qwen4_load.residentLoadBytes`.
pub fn coldLoadBill(load: sched.ColdLoad) !?u64 {
    if (load.config.expert_streaming or load.config.quant_bits != 0 or load.config.expert_layout != .bf16_fused) return null;
    return @import("../model_load/streaming.zig").residentColdLoadBillBytes(
        load.io,
        load.allocator,
        load.config,
        load.path,
        load.load_vision,
        load.mtp_on,
        load.no_drafter,
        load.drafter_dir,
        load.load_serving_bill,
    ) catch |err| switch (err) {
        error.InvalidSafetensorsIndex, error.NoWeightFiles, error.FileNotFound => null,
        else => err,
    };
}

test "qwen4_sched: Cooler joins up to 32 rows on NAX (16 on SIMD) while legacy MLX stays capped at 16" {
    const exl3 = @import("sushi_exl3");
    const cooler_side = @import("../cooler_side.zig");
    var cooler_cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .full_attention_interval = 4,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
    };
    cooler_side.forTest(&cooler_cfg, true);
    var mlx_cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .full_attention_interval = 4,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
    };
    cooler_side.forTest(&mlx_cfg, false);
    {
        const scope = exl3.device.forceMatrix(true);
        defer scope.end();
        try std.testing.expectEqual(@as(usize, 32), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(?usize, 32), rowCap(&cooler_cfg));
        try std.testing.expectEqual(@as(usize, 32), coolerRows(&cooler_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&mlx_cfg));
    }
    {
        const scope = exl3.device.forceMatrix(false);
        defer scope.end();
        try std.testing.expectEqual(@as(usize, 16), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&cooler_cfg));
        try std.testing.expectEqual(@as(usize, 16), coolerRows(&cooler_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&mlx_cfg));
    }
}

test "qwen4_sched: non-thinking requests under LoopCD (cd_omega > 0) skip prefix cache lookup, writeThrough, and commitOwn" {
    const test_support = @import("../test_support.zig");
    var xfm = test_support.testTrunk("qwen4_exp");
    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    cfg.loop.active = true;
    cfg.loop.depth = 2;
    cfg.loop.cd_omega = 0.25;

    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    var slot = sched.testSlot(&xfm, &lm, cfg);
    slot.enable_thinking = false;
    try std.testing.expect(loopCdSkipsPrefixCache(&slot));

    var hc = @import("../prefix_cache.zig").HotPrefixCache.initWithMem(std.testing.allocator, 0, 0);
    defer hc.deinit();
    var eid: ?u64 = null;
    try std.testing.expect(writeThrough(&hc, &slot, &eid, &.{}, .{}, &.{}, true, .{ .ctx = null }));
    hc.commit_restored = .{ .id = 1, .rows = 4 };
    const empty_cps = try std.testing.allocator.alloc(trunk_mod.SSMCheckpoint, 0);
    try std.testing.expect(commitOwn(&hc, &slot, null, &.{}, empty_cps, 0));
    try std.testing.expect(hc.commit_restored == null);

    // Thinking requests and cd_omega == 0 requests continue to use the prefix cache normally.
    slot.enable_thinking = true;
    try std.testing.expect(!loopCdSkipsPrefixCache(&slot));
    try std.testing.expect(!writeThrough(&hc, &slot, &eid, &.{}, .{}, &.{}, true, .{ .ctx = null }));
    try std.testing.expect(!commitOwn(&hc, &slot, null, &.{}, null, 0));

    slot.enable_thinking = false;
    xfm.config.loop.cd_omega = 0.0;
    try std.testing.expect(!loopCdSkipsPrefixCache(&slot));
}

test "qwen4_moe and qwen4_exp admit one burst group of the same rows (H=2048/gqa=8 and H=2560/gqa=12)" {
    const test_support = @import("../test_support.zig");
    var xfm = test_support.testTrunk("qwen4_exp");
    var moe = ModelConfig{ .model_type = "qwen4_moe", .hidden_size = 2048, .moe_intermediate_size = 256, .num_attention_heads = 64, .num_key_value_heads = 8 };
    var exp = ModelConfig{ .model_type = "qwen4_exp", .hidden_size = 2560, .moe_intermediate_size = 320, .num_attention_heads = 96, .num_key_value_heads = 12 };
    for ([_]*ModelConfig{ &moe, &exp }) |cfg| {
        var lm: @import("../model_registry.zig").LoadedModel = undefined;
        var slots: [4]*Slot = undefined;
        for (&slots, 0..) |*s, i| {
            s.* = sched.testSlot(&xfm, &lm, cfg.*);
            lm.config = cfg;
            s.full_prompt = &.{ 1, 2, 3, 4 };
            s.request_id = i + 1;
        }
        var order: [8]usize = undefined;
        // Three short prompts of one pack are a group: they admit together, in arrival order.
        try std.testing.expectEqual(@as(usize, 3), prefillRowsGroup(slots[0..3], &order));
        try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, order[0..3]);
        // A pair stays serial: its first row decodes while the second prefills.
        try std.testing.expectEqual(@as(usize, 0), prefillRowsGroup(slots[0..2], &order));
        // A prompt past one chunk is not a burst row.
        slots[1].full_prompt = &.{};
        try std.testing.expectEqual(@as(usize, 0), prefillRowsGroup(slots[0..2], &order));
        // Eight rows is one group, the row count the x8 worst TTFT is about.
        slots[1].full_prompt = &.{ 1, 2, 3, 4 };
        try std.testing.expectEqual(@as(usize, 3), prefillRowsGroup(&slots, &order));
    }
}

test "qwen4 prefill rows: a streamed pack, a media prompt and a logprob request stay out of the burst group" {
    const test_support = @import("../test_support.zig");
    var xfm = test_support.testTrunk("qwen4_exp");
    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    var slots: [3]*Slot = undefined;
    for (&slots, 0..) |*s, i| {
        s.* = sched.testSlot(&xfm, &lm, cfg);
        lm.config = &cfg;
        s.full_prompt = &.{ 1, 2 };
        s.request_id = i + 1;
    }
    var order: [8]usize = undefined;
    try std.testing.expectEqual(@as(usize, 3), prefillRowsGroup(&slots, &order));
    // A streamed pack keeps the padded batch: no joined prefill rows.
    cfg.expert_streaming = true;
    try std.testing.expectEqual(@as(usize, 0), prefillRowsGroup(&slots, &order));
    cfg.expert_streaming = false;
    // A media prompt and a logprob request each leave two rows, and a pair stays serial.
    slots[2].deferred_media = @ptrFromInt(8);
    try std.testing.expectEqual(@as(usize, 0), prefillRowsGroup(&slots, &order));
    slots[2].deferred_media = null;
    slots[0].top_logprobs = 5;
    try std.testing.expectEqual(@as(usize, 0), prefillRowsGroup(&slots, &order));
}
