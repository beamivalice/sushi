//! Flash-Next prefix-cache parts: the QSA-history section of an SSD record, the GDN/QSA accelerators on an SSM
//! entry, and the adoption of a committed MTP head. Reached through `arch/prefix.zig`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const restore_dump = @import("../restore_dump.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const pc = @import("../prefix_cache.zig");
const log = @import("../log.zig");
const qwen4_exp = @import("qwen4_exp.zig");
const qsa_state = @import("qwen4_qsa_state.zig");

/// Each turn's prompt-end GDN state is the restore point the next turn takes and nothing else does: held in RAM, not
/// written, while the conversation goes on (docs/engine-prefix-cache.md#held-points).
pub const holds_off_grid_points = true;

/// The `qsa.safetensors` section of a hybrid record.
pub const disk = @import("qwen4_disk_qsa.zig");

/// What an SSM entry carries beside the GDN pair: the PLE token window, the QSA key history and its accelerators.
pub const aux = struct {
    comptime {
        std.debug.assert(qwen4_exp.MAX_NGRAM_SIZE == trunk_mod.PLE_PREV_MAX);
    }
    pub const QSA_RING_ROWS = qsa_state.QSA_RING_ROWS;
    pub const QSA_MAX_COMPRESS_RATIO = qsa_state.QSA_MAX_COMPRESS_RATIO;
    pub const QSA_HEAD_MARKS_MAX = qsa_state.QSA_HEAD_MARKS_MAX;
    pub const QsaHeadMark = qsa_state.QsaHeadMark;
    pub const QsaHeadMarkSet = qsa_state.QsaHeadMarkSet;
    pub const ssm_hooks: ?*const trunk_mod.ssm_cache.AuxHooks = &qsa_state.ssm_hooks;
    pub const VerifyQsaSaved = qsa_state.VerifyQsaSaved;
    pub const verifyQsaCapture = qsa_state.verifyQsaCapture;
    pub const verifyQsaRestore = qsa_state.verifyQsaRestore;
    pub const verifyQsaDeinit = qsa_state.verifyQsaDeinit;
    pub const clearQsaReservation = qsa_state.clearQsaReservation;
    pub const keptPooledBlocks = qsa_state.keptPooledBlocks;
    pub const truncatePooled = qsa_state.truncatePooled;
    pub const seedCapBuf = qsa_state.seedCapBuf;
    pub const capBufAppend = qsa_state.capBufAppend;
    pub const qsaHistoryRows = qsa_state.qsaHistoryRows;
    pub const qsaRawKeyBytes = qsa_state.qsaRawKeyBytes;
    pub const ssmAuxIsQsaHistory = qsa_state.ssmAuxIsQsaHistory;
    pub const ssmFreeQsaState = qsa_state.ssmFreeQsaState;
    pub const qsaKeyAppendPlan = qsa_state.qsaKeyAppendPlan;
    pub const qsaPooledCapacity = qsa_state.qsaPooledCapacity;
    pub const qsaLeftoverAt = qsa_state.qsaLeftoverAt;
    pub const qsaResliceToKeep = qsa_state.qsaResliceToKeep;
    pub const applyQsaHistoryAt = qsa_state.applyQsaHistoryAt;
    pub const attachQsaHistoryToLatest = qsa_state.attachQsaHistoryToLatest;
    pub const checkpointHasQsaPooled = qsa_state.checkpointHasQsaPooled;
    pub const checkpointListHasQsaPooled = qsa_state.checkpointListHasQsaPooled;
    pub const checkpointQsaCoversPos = qsa_state.checkpointQsaCoversPos;
    pub const entriesHaveQsaHistory = qsa_state.entriesHaveQsaHistory;
    pub const handoffQsaHistoryToLatest = qsa_state.handoffQsaHistoryToLatest;
    pub const lendQsaHistoryToLatest = qsa_state.lendQsaHistoryToLatest;
    pub const commitQsaHistoryToLatest = qsa_state.commitQsaHistoryToLatest;
    pub const keepOnlyLatestQsaHistory = qsa_state.keepOnlyLatestQsaHistory;
    pub const dropQsaHistory = qsa_state.dropQsaHistory;
    pub const qsaRestoreSatisfiesForward = qsa_state.qsaRestoreSatisfiesForward;
    pub const reserveQsaHistoryWithHead = qsa_state.reserveQsaHistoryWithHead;
    pub const growQsaHistoryAhead = qsa_state.growQsaHistoryAhead;
    pub const sliceQsaHistoryOntoCheckpoint = qsa_state.sliceQsaHistoryOntoCheckpoint;
    pub const snapshotHasQsaHistory = qsa_state.snapshotHasQsaHistory;
    pub const snapshotHasLoopExtraKv = qsa_state.snapshotHasLoopExtraKv;
};

/// The in-checkpoint MTP head's snapshot (KV and QSA aux together) adopted into the model's own head. Null leaves
/// the head blind, which costs acceptance and never a token.
pub fn adoptSpecHead(xfm: *trunk_mod.Trunk, plan: pc.SpecAdopt, snap: *const pc.DflashSnap, base_pos: *usize) ?usize {
    const want = switch (plan) {
        .head => |w| w,
        .decline_head_no_history => {
            log.info("  [qwen4] MTP head restore declined (snapshot carries no QSA history) — head starts blind\n", .{});
            return null;
        },
        .skip, .kv_only => return null,
    };
    const had_error = mlx.errorPending();
    qwen4_mtp.qwen4MtpAdopt(xfm, &snap.snapshot, &snap.head_aux.?, snap.head_marks.slice(), snap.head_pos_base, want) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("  [qwen4] MTP head restore declined ({s}) — head starts blind\n", .{@errorName(err)});
        return null;
    };
    base_pos.* = snap.base_pos;
    log.info("  [qwen4] MTP head restored ({d} tokens from base {d})\n", .{ want, snap.base_pos });
    return snap.base_pos;
}

/// The restored head state a restore tape digests: its QSA aux half, its position bookkeeping and its marks.
pub fn headDigest(xfm: *trunk_mod.Trunk, h: *std.crypto.hash.sha2.Sha256, s: mlx.mlx_stream) !void {
    const m = &(xfm.arch_state.qwen4.mtp orelse return);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, @intCast(m.seq_offset))));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, m.pos_base)));
    try restore_dump.feedSsmEntry(h, &m.entry, s);
    for (m.qsa_marks.slice()) |mark| {
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, mark.pos)));
        try restore_dump.feedArray(h, mark.rows, s);
    }
}

pub fn bindRows(xfm: *trunk_mod.Trunk, ctx: *const trunk_mod.ForwardCtx, end: usize) !void {
    if (xfm.arch_state.qwen4.plans == null and xfm.arch_state.qwen4.recorded == null) return;
    try @import("qwen4_store.zig").reserveFor(xfm, ctx.cache, ctx.ssm_entries, end, null);
}

/// Captures a checkpoint including extra-pass GDN + QSA KV/history states when loop is active (`T >= 2`);
/// returns null when loop is off (`T = 1`) so the stock capture path stays 100% untouched.
pub fn captureCheckpoint(
    allocator: std.mem.Allocator,
    xfm: *trunk_mod.Trunk,
    ctx: *const trunk_mod.ForwardCtx,
    pos: usize,
    _: bool,
) !?trunk_mod.SSMCheckpoint {
    const lp = xfm.arch_state.qwen4.loop orelse return null;
    if (!lp.isActive()) return null;
    const entries = ctx.ssm_entries orelse return null;
    var cp = try trunk_mod.captureSsmCheckpoint(allocator, entries, pos, xfm.s);
    errdefer cp.deinit(allocator);
    try qsa_state.attachLoopExtraToCheckpoint(&cp, entries, xfm.s);
    return cp;
}

/// Identifies an active loop configuration for SSD prefix-cache namespace isolation so `T = 1`,
/// `T = 2`, `T = 3`, and distinct adapters never collide on disk.
pub const LoopKey = struct {
    depth: u32,
    digest: u64,
};

/// The SSD namespace of a load whose state depends on expert-cache picks (`--expert-pick-tolerance`,
/// `--expert-cache-bias`) or an active loop adapter (`LoopKey{ depth, digest }`): returns null when
/// none of those are active so stock `T = 1` keeps its exact namespace tag.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *trunk_mod.Trunk) !?[]u8 {
    _ = model_dir;
    const loop_key: ?LoopKey = if (xfm.arch_state.qwen4.loop) |lp|
        (if (lp.isActive()) LoopKey{ .depth = lp.depth, .digest = lp.digest } else null)
    else
        null;
    const pick_tolerance: f32 = if (xfm.expert_stream != null) @import("../expert_plan.zig").pick_tolerance else 0;
    const cache_bias: f32 = if (xfm.expert_stream) |e| e.cache_bias else 0;
    const tag = config.cacheLayoutNamespace() orelse "";
    const layout = try layoutKey(allocator, tag, pick_tolerance, cache_bias, loop_key);
    const model = xfm.arch_state.qwen4.model orelse return layout;
    const vectors = if (model.control_vectors) |*v| v else return layout;
    defer if (layout) |key| allocator.free(key);
    const hex = std.fmt.bytesToHex(vectors.digest, .lower);
    return try std.fmt.allocPrint(allocator, "{s}-control-vector-{s}", .{ layout orelse tag, &hex });
}

pub fn layoutKey(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32, cache_bias: f32, loop_key: ?LoopKey) !?[]u8 {
    if (!(pick_tolerance > 0) and !(cache_bias > 0) and loop_key == null) return null;
    var key = std.ArrayList(u8).empty;
    errdefer key.deinit(allocator);
    try key.appendSlice(allocator, tag);
    if (pick_tolerance > 0) try key.print(allocator, "-pick{x:0>8}", .{@as(u32, @bitCast(pick_tolerance))});
    if (cache_bias > 0) try key.print(allocator, "-cbias{x:0>8}", .{@as(u32, @bitCast(cache_bias))});
    // v2 isolates segmented extra-pass QSA K/V in `qsa.safetensors` + stripped `s<pos>` points
    // from pre-PR-657 caches whose `qsa.safetensors` lacked `.xk`/`.xv` tensors.
    if (loop_key) |lk| try key.print(allocator, "-loop-v2-t{d}-{x:0>16}", .{ lk.depth, lk.digest });
    return try key.toOwnedSlice(allocator);
}
