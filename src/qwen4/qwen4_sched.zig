//! Flash-Next as the scheduler sees it: what batches, which rounds group, the head it commits beside the KV.
const std = @import("std");
const qwen4_config = @import("qwen4_config.zig");
const arch_handle = @import("../arch/handle.zig");
const sched_policy = @import("../sched_policy.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const log = @import("../log.zig");
const trunk_mod = @import("../trunk.zig");
const scheduler = @import("../scheduler.zig");
const sched = @import("../arch/sched.zig");
const qsa_state = @import("qwen4_qsa_state.zig");

/// The tier's held restore points are written where the process's copy is about to go (handover, unload, idle,
/// shutdown).
pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const d = if (hc.disk) |*dd| dd else return;
    if (d.held.items.len == 0) return;
    d.flushHeld(why, arch_handle.stream(entry.handle orelse return));
}

/// A finished request may leave restore points held in RAM: the idle flush is armed.
pub fn publishLive(sch: *Scheduler, _: *Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, _: []const u32) void {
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

/// A Cooler load joins as many decode rows as on MLX (`rowCap`), each its solo request's tokens.
pub fn coolerRows(config: *const ModelConfig) sched.CoolerRows {
    const rows = rowCap(config) orelse return .{ .rows = 1, .why = "this Flash-Next pack has no joined decode rows" };
    return .{ .rows = rows };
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
    if (!p.sample.planned) return false;
    std.debug.assert(gens.len == rows.len and rows.len == params.len and out.len == rows.len);
    const chunk_max = @import("qwen4_sample_plan.zig").token_slots / 2;
    var base: usize = 0;
    while (base < rows.len) {
        const count = @min(chunk_max, rows.len - base);
        var kept: [chunk_max]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (kept[0..made]) |k| {
            _ = mlx.mlx_array_free(k);
        };
        for (0..count) |j| {
            const i = base + j;
            const gen = gens[i];
            const step = gen.stepFor(rows[i]);
            const run = try @import("../arch/cooler.zig").beginSample(xfm, step.mix());
            const lazy = @import("../sampler.zig").sampleStep(std.heap.page_allocator, step, xfm.outStream()) catch |e| {
                run.fail();
                return e;
            };
            kept[j] = try run.token(lazy);
            made = j + 1;
        }
        const vec = mlx.mlx_vector_array_new_data(&kept, made);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        for (0..count) |j| {
            const i = base + j;
            var token: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&token, kept[j]));
            out[i] = token;
            params[i].draw +%= 1;
        }
        base += count;
    }
    return true;
}

fn joinedRowsMax() usize {
    return @intCast(@import("sushi_exl3").project_rows.rowsMax(.{ .exact = true, .wide = true }));
}

pub fn rowCap(config: *const ModelConfig) ?usize {
    return if (qwen4_config.supportsBatchedRows(config)) joinedRowsMax() else null;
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
    const verify_max: usize = @min(@import("../mtp.zig").MAX_DEPTH + 1, 17);
    if (slot.legacy_gen) |*g| {
        if (g.mtp_hist_stash) |stash| if (1 + stash.n > verify_max) return false;
        if (g.dflash != null and slot.enable_drafter and g.dflash_block_size > verify_max) return false;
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
    return xfm.arch_state.qwen4.model != null;
}

const arm_padded: u8 = 0;
const arm_rows: u8 = 1;

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (!(qwen4_forward.supportsBatchedGdnDecode(xfm) and qwen4_forward.batchedGdnReady(xfm, ctxs))) return null;
    // A per-row tick moves each slot's `moe_seq_offset` itself; the padded batch leaves it to the scheduler.
    const rows = qwen4_forward.supportsBatchedQwen4Rows(xfm);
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
    _ = .{ sch, batch };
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
    if (own_rows) qwen4_forward.qwen4MtpShrinkToRows(head) catch |err| {
        log.warn("[hot-cache] cutting the mtp head's QSA history to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return null;
    };
    return .{ .entry = &hm.entry, .pos_base = hm.pos_base, .marks = qwen4_forward.qwen4MtpMarks(head) };
}

pub fn resetForRetry(slot: *const Slot, xfm: *Trunk) void {
    qwen4_forward.qwen4MtpResetOwned(xfm, slot.enable_mtp);
}
