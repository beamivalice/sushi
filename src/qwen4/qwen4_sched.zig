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
const sched = @import("../arch/sched_types.zig");
const qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_state = @import("qwen4_state.zig");

/// The tier's held restore points are written where the process's copy is about to go (handover, unload, idle,
/// shutdown).
pub fn flushResident(entry: sched.LoadedView, why: []const u8) void {
    const hc = entry.prefix_cache orelse return;
    const d = if (hc.disk) |*dd| dd else return;
    if (d.held.items.len == 0) return;
    const xfm = entry.trunk orelse return;
    d.flushHeld(why, xfm.s);
}

/// A finished request may leave restore points held in RAM: the idle flush is armed.
pub fn publishLive(sch: sched.PublishCtx, slot: *sched.SlotView, hc: *@import("../prefix_cache.zig").HotPrefixCache, _: []const u32) void {
    if (loopCdSkipsPrefixCache(slot)) return;
    if (hc.disk) |*d| if (d.hold_stride != 0) sch.live_unflushed.store(true, .release);
}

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

/// A Cooler load joins up to `hwJoinedRowsMax()` decode rows (64 on M5 NAX, 16 on SIMD), each its solo request's tokens.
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
    const p = qwen4_state.ofConst(xfm).plans orelse return false;
    return @import("../arch/handle.zig").sampleJoinedRows(xfm, &p.sample, 0, gens, rows, params, out);
}

/// Joined decode row ceiling: 64 on Sushi Cooler (M5 NAX), 16 on SIMD and legacy MLX.
pub fn rowCap(config: *const ModelConfig) ?usize {
    if (!qwen4_config.supportsBatchedRows(config)) return null;
    const hw = sched.hwJoinedRowsMax();
    return if (@import("../cooler_side.zig").onEngine(config)) hw else @min(hw, @as(usize, @intCast(@import("qwen4_common.zig").MLX_JOINED_MAX_ROWS)));
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return qwen4_forward.supportsBatchedGdnDecode(xfm);
}

pub fn allowsHostedNarrow(slot: *const sched.SlotConstView) bool {
    const xfm = slot.model.trunk orelse return false;
    if (!arch_handle.onEngine(arch_handle.handleOf(xfm), slot.model.config)) return true;
    const p = qwen4_state.ofConst(xfm).plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    const narrow_max: usize = @intCast(@import("qwen4_plan_exec.zig").narrowMaxRows(xfm));
    if (slot.decodeStateConst()) |g| {
        if (g.mtp_hist_stash) |stash| if (1 + stash.n > narrow_max) return false;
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

pub fn plannerObservesPlainRows(xfm: *const Trunk) bool {
    return qwen4_state.ofConst(xfm).model != null;
}

/// Whether `slot`'s queued prompt may join a packed multi-prompt prefill group (`PrefillJob.step` arrival +
/// `qwen4_forward.forwardQwen4PrefillRows`). Both `qwen4_moe` (H=2048/R=256/gqa=8) and `qwen4_exp`
/// (H=2560/R=320/gqa=12) take this same path — the joint forward is geometry-free over `cfg`, and eligibility
/// reads only config/trunk facts, never per-arch dimensions.
///
/// Eligible: a text-only, unstarted, uncancelled prompt on a resident-expert qwen4 trunk with no LoopCD runtime,
/// whose uncached suffix fits one joint chunk plus a tail. Native MTP consumes the same suffix captures
/// after prefix reuse. Refused: vision/media/M-RoPE, DFlash, per-token logprobs, in-flight restores, streamed experts
/// (their per-row fill engines cannot ride the joined stream), and any prompt past `PACKED_GROUP_MAX_TAIL`.
pub fn packedPrefillEligible(slot: *const sched.SlotConstView) bool {
    const cfg = slot.model.config orelse return false;
    if (!qwen4_config.supportsBatchedRows(cfg)) return false;
    const xfm = slot.model.trunk orelse return false;
    if (xfm.expert_stream != null) return false;
    if (qwen4_state.ofConst(xfm).kv_offload != null) {
        const qwen4_attn = @import("qwen4_attn.zig");
        // Short prompts stay purely on dense KV (no offload slab ownership or split-CB flush),
        // so packed multi-prompt prefill works identically to `--kv-offload off`.
        if (slot.full_prompt.len > qwen4_attn.offloadDeferTokens(cfg, false)) return false;
        if (slot.ssm_entries) |es| {
            for (es) |*e| if (qsa_state.qsaAccelConst(e).offload_bound) return false;
        }
    }
    if (qwen4_state.ofConst(xfm).loop) |lp| if (lp.isActive()) return false;
    if (slot.cancelled.load(.acquire)) return false;
    if (slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null) return false;
    if (slot.media_chain.len != 0) return false;
    if (slot.mrope_pos != null) return false;
    if (slot.top_logprobs != null) return false;
    const suffix = slot.full_prompt.len -| slot.cached_tokens;
    if (suffix == 0 or suffix > @import("../prefill_job.zig").PACKED_GROUP_MAX_TAIL) return false;
    if (slot.enable_mtp and slot.has_mtp) {
        if (qwen4_state.ofConst(xfm).plans) |p| {
            if (!p.has_mtp) return false;
            // Both forwards finish before the first take. A wide chunk and wide tail need separate owners.
            if (suffix > @import("../mtp.zig").MAX_DEPTH + 1 and
                (p.wide_hidden_all_fixed[0] == null or p.wide_hidden_all_fixed[1] == null)) return false;
        }
    }
    if (slot.prefill_driver_started) return false;
    return true;
}

/// Maximum total tokens one packed prefill group may pack on `xfm`: bounded by Cooler's pre-billed wide arena
/// (`region_rows` / `wide_rows_cap`) and `ids_cap` so a packed batch never overflows the wide arena or fixed rings.
pub fn packedMaxTokens(xfm: *const Trunk) usize {
    const prefill_job = @import("../prefill_job.zig");
    if (qwen4_state.ofConst(xfm).plans) |p| {
        const wide_cap: usize = @max(p.region_rows, @as(usize, @intCast(@max(p.wide_rows_cap, 0))));
        const ids_cap: usize = @intCast(@max(p.ids_cap, 1));
        // A non-drafting peer can also force the entire span onto the wide path.
        if (p.has_mtp and (p.wide_hidden_all_fixed[0] == null or p.wide_hidden_all_fixed[1] == null))
            return @min(ids_cap, @import("../mtp.zig").MAX_DEPTH + 1);
        if (p.has_mtp and wide_cap == 0) return @min(ids_cap, 64); // makePassFixed's wide hidden capacity
        if (wide_cap > 0) return @min(wide_cap, ids_cap);
        return @min(prefill_job.PACKED_GROUP_MAX_TAIL * 4, ids_cap);
    }
    return prefill_job.PACKED_GROUP_MAX_TAIL * 4;
}

pub fn forwardPrefillRows(
    xfm: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rows: []const *@import("../model_handle.zig").PrefilledRow,
) !void {
    return qwen4_forward.forwardQwen4PrefillRows(xfm, token_rows, ctxs, rows);
}

const arm_padded: u8 = 0;
const arm_rows: u8 = 1;

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (!(qwen4_forward.supportsBatchedGdnDecode(xfm) and qwen4_forward.batchedGdnReady(xfm, ctxs))) return null;
    // A per-row tick moves each slot's `moe_seq_offset` itself; the padded batch leaves it to the scheduler.
    const rows = qwen4_forward.supportsBatchedQwen4Rows(xfm);
    if (!rows) if (qwen4_state.ofConst(xfm).loop) |lp| if (lp.isActive()) return null;
    return .{ .arm = if (rows) arm_rows else arm_padded, .moe_positions = true, .advances_offset = !rows };
}

pub fn batchedForward(
    sch: sched.BatchCtx,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*sched.SlotView,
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
pub fn mtpGroupable(slot: *const sched.SlotConstView) bool {
    const gen = slot.decodeStateConst() orelse return false;
    if (!slot.enable_mtp or gen.mtp == null or gen.mtp_cache == null or !gen.has_last_hidden) return false;
    if (gen.mtp.?.moduleOwned()) return false;
    if (gen.spec_disabled_runtime or gen.mtp_serial_left > 0 or gen.mtp_serial_exit != .none) return false;
    if (gen.ctx.ssm_entries == null) return false;
    if (slot.sampling.constraint != null) return false;
    const t = slot.model.trunk orelse return false;
    if (!qwen4_forward.supportsBatchedGdnDecode(t)) return false;
    return sched_policy.specTickMode(slot.enable_mtp, true) == .mtp;
}

pub fn tickClass(slot: *const sched.SlotConstView) sched.TickClass {
    return if (mtpGroupable(slot)) .mtp_group else .none;
}

/// The newest checkpoint takes the slot's live QSA indexer history as its own rows (`commitQsaHistoryToLatest`: a view
/// of the slot's buffer only where it holds no more). A failure commits the entry history-less, which a QSA arch treats as a miss.
pub fn handoffHistory(slot: *sched.SlotView, cps: []trunk_mod.SSMCheckpoint) void {
    if (qsa_state.checkpointHasQsaPooled(&cps[cps.len - 1])) return;
    const ents = slot.ssm_entries orelse return;
    const xf = slot.model.trunk orelse return;
    qsa_state.commitQsaHistoryToLatest(cps, ents, xf.s) catch |err| {
        log.warn("[hot-cache] QSA history handoff failed: {s} — committing without it\n", .{mlx.settledErrorName(err)});
    };
}

/// The in-checkpoint head commits its QSA half beside the KV. Its row count IS its cache's step; a snapshot whose
/// step disagrees is refused.
/// `own_rows`: the entry stays in RAM, so the head's history is cut to its rows first, as its KV is.
pub fn mtpHeadCommit(head: *Trunk, own_rows: bool) ?sched.HeadParts {
    const hm = &qwen4_state.of(head).mtp.?;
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

pub fn resetForRetry(slot: *const sched.SlotConstView, xfm: *Trunk) void {
    qwen4_mtp.qwen4MtpResetOwned(xfm, slot.enable_mtp);
}

/// True when LoopCD-Hidden is armed (`cd_omega > 0`) and this request disables thinking, so its
/// post-core coda states differ from thinking turns and must neither restore from nor poison the
/// `cd_omega` prefix cache.
fn loopCdSkipsPrefixCache(slot: *const sched.SlotView) bool {
    const cfg: *const ModelConfig = if (slot.model.config) |c|
        c
    else if (slot.model.trunk) |t|
        &t.config
    else
        return false;
    const lc = cfg.loop;
    return lc.active and lc.cd_omega > 0.0 and !slot.enable_thinking;
}

/// Stamps per-request `enable_thinking` onto `slot.ctx` before prefill/serial decode so LoopCD-Hidden
/// honors `loop_spec.cdApplies`, skips prefix-cache lookup when a non-thinking request runs under
/// `cd_omega > 0`, and otherwise takes the standard hybrid prefix restore path.
pub fn restoreTarget(slot: *sched.SlotView, _: *Trunk) ?sched.RestoreTarget {
    slot.ctx.enable_thinking = slot.enable_thinking;
    if (slot.decodeState()) |g| g.ctx.enable_thinking = slot.enable_thinking;
    if (loopCdSkipsPrefixCache(slot)) {
        if (slot.skip_prefix_cache) |skip| skip.* = true;
    }
    return null;
}

/// Prevents non-thinking requests under `cd_omega > 0` from writing non-CD checkpoints to SSD.
pub fn writeThrough(
    _: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *sched.SlotView,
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
    slot: *sched.SlotView,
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
        load.load_serving_bill,
    ) catch |err| switch (err) {
        error.InvalidSafetensorsIndex, error.NoWeightFiles, error.FileNotFound => null,
        else => err,
    };
}

test "qwen4_sched: Cooler joins up to 64 rows on NAX (16 on SIMD) while legacy MLX stays capped at 16" {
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
        try std.testing.expectEqual(@as(usize, 64), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(?usize, 64), rowCap(&cooler_cfg));
        try std.testing.expectEqual(@as(usize, 64), coolerRows(&cooler_cfg).rows);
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

const TestSlotBox = struct {
    xfm: Trunk = undefined,
    cache: trunk_mod.KVCache = undefined,
    moe_seq_offset: usize = 0,
    request: ?sched.NativeRequest = null,
    ctx: ForwardCtx = undefined,
    legacy_gen: ?@import("../generate.zig").Generator = null,
    error_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = .init(false),
    skip_prefix_cache: bool = false,

    fn init(cfg: ModelConfig) TestSlotBox {
        const arch_meta = @import("../arch/meta.zig");
        var box: TestSlotBox = .{};
        box.xfm.arch = arch_meta.ofModelType(cfg.model_type) orelse std.meta.tags(arch_meta.Tag)[0];
        box.xfm.config = cfg;
        box.xfm.arch_state = .{};
        return box;
    }

    fn view(self: *TestSlotBox) sched.SlotView {
        self.ctx = .{
            .cache = &self.cache,
            .moe_seq_offset = &self.moe_seq_offset,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
        };
        return .{
            .raw = @ptrCast(self),
            .model = .{
                .config = &self.xfm.config,
                .trunk = &self.xfm,
            },
            .cache = &self.cache,
            .moe_seq_offset = &self.moe_seq_offset,
            .request = &self.request,
            .ctx = &self.ctx,
            .legacy_gen = &self.legacy_gen,
            .skip_prefix_cache = &self.skip_prefix_cache,
            .error_code = &self.error_code,
            .cancelled = &self.cancelled,
        };
    }
};

test "qwen4_sched: non-thinking requests under LoopCD (cd_omega > 0) skip prefix cache lookup, writeThrough, and commitOwn" {
    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    cfg.loop.active = true;
    cfg.loop.depth = 2;
    cfg.loop.cd_omega = 0.25;

    var box = TestSlotBox.init(cfg);
    var slot = box.view();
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
    box.xfm.config.loop.cd_omega = 0.0;
    try std.testing.expect(!loopCdSkipsPrefixCache(&slot));
}
