//! Flash-Next prefix-cache parts: the QSA-history section of an SSD record, the GDN/QSA accelerators on an SSM
//! entry, and the adoption of a committed MTP head. Reached through `arch/prefix.zig`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const restore_dump = @import("../restore_dump_client.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_mtp = @import("qwen4_forward_call.zig");
const qwen4_attn = @import("qwen4_attn_call.zig");
const pc = @import("../prefix_cache_client.zig");
const log = @import("../log.zig");
const qwen4_exp = @import("qwen4_exp.zig");
const qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_offload = @import("qwen4_offload.zig");
const qwen4_state = @import("qwen4_state.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const model_mod = @import("../model.zig");

/// Each turn's prompt-end GDN state is the restore point the next turn takes and nothing else does: held in RAM, not
/// written, while the conversation goes on (docs/engine-prefix-cache.md#held-points).
pub const holds_off_grid_points = true;

/// The `qsa.safetensors` section of a hybrid record (hosted in `qwen4_attn.o`).
pub const disk = qwen4_attn.disk;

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
    pub const ssm_hooks: ?*const trunk_mod.ssm_cache.AuxHooks = &qwen4_attn.ssm_hooks;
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
    pub const qsaResliceToKeep = qwen4_attn.qsaResliceToKeep;
    pub const applyQsaHistoryAt = qwen4_attn.applyQsaHistoryAt;
    pub const attachQsaHistoryToLatest = qwen4_attn.attachQsaHistoryToLatest;
    pub const checkpointHasQsaPooled = qsa_state.checkpointHasQsaPooled;
    pub const checkpointListHasQsaPooled = qsa_state.checkpointListHasQsaPooled;
    pub const checkpointQsaCoversPos = qsa_state.checkpointQsaCoversPos;
    pub const entriesHaveQsaHistory = qsa_state.entriesHaveQsaHistory;
    pub const handoffQsaHistoryToLatest = qwen4_attn.handoffQsaHistoryToLatest;
    pub const lendQsaHistoryToLatest = qwen4_attn.lendQsaHistoryToLatest;
    pub const commitQsaHistoryToLatest = qwen4_attn.commitQsaHistoryToLatest;
    pub const keepOnlyLatestQsaHistory = qwen4_attn.keepOnlyLatestQsaHistory;
    pub const dropQsaHistory = qwen4_attn.dropQsaHistory;
    pub const qsaRestoreSatisfiesForward = qsa_state.qsaRestoreSatisfiesForward;
    pub const reserveQsaHistoryWithHead = qsa_state.reserveQsaHistoryWithHead;
    pub const growQsaHistoryAhead = qwen4_attn.growQsaHistoryAhead;
    pub const sliceQsaHistoryOntoCheckpoint = qwen4_attn.sliceQsaHistoryOntoCheckpoint;
    pub const snapshotHasQsaHistory = qsa_state.snapshotHasQsaHistory;
    pub const snapshotHasLoopExtraKv = qsa_state.snapshotHasLoopExtraKv;
    pub const slicedLoopExtraKvBytes = qsa_state.slicedLoopExtraKvBytes;
};

/// The in-checkpoint MTP head's snapshot (KV and QSA aux together) adopted into the model's own head. Null leaves
/// the head blind, which costs acceptance and never a token.
pub fn adoptSpecHead(xfm: *trunk_mod.Trunk, plan: pc.SpecAdopt, snap: *const pc.SpecSnap, base_pos: *usize) ?usize {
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
    const m = &(qwen4_state.of(xfm).mtp orelse return);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, @intCast(m.seq_offset))));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, m.pos_base)));
    try restore_dump.feedSsmEntry(h, &m.entry, s);
    for (m.qsa_marks.slice()) |mark| {
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(i64, mark.pos)));
        try restore_dump.feedArray(h, mark.rows, s);
    }
}

pub fn bindRows(xfm: *trunk_mod.Trunk, ctx: *const trunk_mod.ForwardCtx, end: usize) !void {
    const qs = qwen4_state.ofConst(xfm);
    if (qs.plans == null and qs.recorded == null) return;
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
    const lp = qwen4_state.ofConst(xfm).loop orelse return null;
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

/// Marks `DiskTier` as `points_hold_state` + `kvp_required` when SSD KV-offload is active so
/// dense `c*.safetensors` stubs are skipped and QSA KV rides per-entry `e<id>.kvp` + `.kvi` sidecars.
pub fn setDiskGrownSpec(_: std.mem.Allocator, config: *const model_mod.ModelConfig, tier: *kv_disk_cache.DiskTier) !void {
    if (config.kv_offload_active) {
        tier.points_hold_state = true;
        tier.kvp_required = true;
    }
}

const offload_ssm_vtable: qsa_state.OffloadVTable = .{
    .truncate = qwen4_offload.Runtime.truncateCallback,
    .release = qwen4_offload.Runtime.releaseCallback,
};

/// Snapshots the active Qwen4 offload slot's pages into `<tier.root>/kvp/e<entry_id>.kvp` + `.kvi`
/// and registers the sidecar with `DiskTier.adoptSealedKvp`.
pub fn commitKvOffloadSidecar(
    xfm: *trunk_mod.Trunk,
    cache: *trunk_mod.KVCache,
    _: ?*const trunk_mod.KVCache,
    mtp_pos: usize,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    limit_pos: usize,
    s: mlx.mlx_stream,
) void {
    const rt = qwen4_state.ofConst(xfm).kv_offload orelse return;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = tier.kvpDirPath(&dir_buf) catch return;
    const wrote = rt.snapshotSlotToKvp(
        @intFromPtr(cache),
        kvp_dir,
        entry_id,
        limit_pos,
        if (rt.mtp_layer_ord != null and mtp_pos > 0) mtp_pos else null,
        s,
    ) catch |err| {
        log.warn("  [qwen4-offload] prefix .kvp snapshot e{d} failed: {s}\n", .{ entry_id, @errorName(err) });
        return;
    };
    if (!wrote) return;
    tier.adoptSealedKvp(entry_id, null, 0, 0) catch |err| {
        log.warn("  [qwen4-offload] prefix .kvp adopt e{d} failed: {s}\n", .{ entry_id, @errorName(err) });
        tier.dropUnadoptedKvp(entry_id);
    };
}

pub fn sidecarMtpTokens(cfg: *const model_mod.ModelConfig, restored: usize, mtp: usize, required: bool) ?usize {
    return sidecarMtpTokensWithBacking(cfg, restored, mtp, required, false);
}

pub fn sidecarMtpTokensWithBacking(
    cfg: *const model_mod.ModelConfig,
    restored: usize,
    mtp: usize,
    required: bool,
    mtp_dense_backed: bool,
) ?usize {
    const threshold = @as(usize, cfg.indexer_budget) + @max(cfg.indexer_compress_ratio, 1);
    if (restored < threshold) return null;
    if (mtp > 0 and mtp < threshold) {
        // Dense-backed short MTP heads (e.g. multi-turn Turn 2 restored from `spec.safetensors`
        // below the QSA threshold) stay dense until they grow past `threshold` (when
        // `qwen4OffloadMigrateDenseToSlab` migrates them); only reject an unbacked MTP cache.
        if (mtp_dense_backed) return 0;
        return if (required) null else 0;
    }
    return mtp;
}

fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) callconv(.c) void {
    const tier: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(ctx.?));
    tier.unpinKvpEntry(entry_id);
}

/// Restores `<tier.root>/kvp/e<entry_id>.kvp` into a freshly bound Qwen4 offload slot (staying in
/// Zero-Event Direct LUT mode when resident pool fits, else zero-copy Two-FD SSD paging) and stamps
/// per-layer `KVCache` offsets + `SSMCacheEntry` offload rollback/teardown bindings.
pub fn restoreKvOffloadSidecar(
    xfm: *trunk_mod.Trunk,
    cache: *trunk_mod.KVCache,
    ssm_entries: ?[]trunk_mod.SSMCacheEntry,
    mtp_cache: ?*trunk_mod.KVCache,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    restored_tokens: usize,
    mtp_tokens: usize,
    s: mlx.mlx_stream,
) !bool {
    const qs = qwen4_state.of(xfm);
    const rt = qs.kv_offload orelse return false;
    const mtp_dense_backed: bool = if (mtp_cache) |mk| blk: {
        const li = xfm.config.num_hidden_layers;
        break :blk li < mk.entries.len and mk.entries[li].initialized and mk.entries[li].offset >= mtp_tokens;
    } else false;
    const eff_mtp_tokens = sidecarMtpTokensWithBacking(&xfm.config, restored_tokens, mtp_tokens, tier.kvp_required, mtp_dense_backed) orelse return false;
    if (eff_mtp_tokens > 0 and (mtp_cache == null or rt.mtp_layer_ord == null)) return false;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try tier.kvpDirPath(&dir_buf);
    const mtp_key = if (eff_mtp_tokens > 0) qs.mtpCacheKey(mtp_cache) else 0;
    try tier.pinKvpEntry(entry_id);
    errdefer tier.unpinKvpEntry(entry_id);
    const req_slot = try rt.restoreSlotFromKvp(
        @intFromPtr(cache),
        mtp_key,
        kvp_dir,
        entry_id,
        restored_tokens,
        eff_mtp_tokens,
        s,
    );
    rt.setKvpPin(req_slot, .{ .ctx = tier, .entry_id = entry_id, .unpin_fn = unpinKvp });
    const cfg = &xfm.config;
    cache.step = restored_tokens;
    for (0..@min(@as(usize, cfg.num_hidden_layers), cache.entries.len)) |l| {
        if (qwen4_offload.trunkQsaOrdinal(cfg, @intCast(l))) |ord| {
            cache.entries[l].offset = restored_tokens;
            if (ssm_entries) |es| if (l < es.len) {
                qsa_state.qsaAccel(&es[l]).bindOffload(@ptrCast(rt), &offload_ssm_vtable, req_slot, ord);
                rt.markLayerBound(req_slot, ord);
            };
        }
    }
    if (eff_mtp_tokens > 0) {
        const mk = mtp_cache.?;
        const m_ord = rt.mtp_layer_ord.?;
        if (cfg.num_hidden_layers < mk.entries.len) mk.entries[cfg.num_hidden_layers].offset = eff_mtp_tokens;
        mk.step = eff_mtp_tokens;
        if (qs.mtp) |*m| {
            if (mk == &m.cache) {
                qsa_state.qsaAccel(&m.entry).bindOffload(@ptrCast(rt), &offload_ssm_vtable, req_slot, m_ord);
                rt.markLayerBound(req_slot, m_ord);
            }
        }
    }
    return true;
}

/// The SSD namespace of a load whose state depends on expert-cache picks (`--expert-pick-tolerance`,
/// `--expert-cache-bias`), an active loop adapter (`LoopKey{ depth, digest }`), or SSD KV-offload:
/// returns null when none of those are active so stock `T = 1` keeps its exact namespace tag.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *trunk_mod.Trunk) !?[]u8 {
    _ = model_dir;
    const qs = qwen4_state.ofConst(xfm);
    const loop_key: ?LoopKey = if (qs.loop) |lp|
        (if (lp.isActive()) LoopKey{ .depth = lp.depth, .digest = lp.digest } else null)
    else
        null;
    const pick_tolerance: f32 = if (xfm.expert_stream != null) @import("../expert_plan_types.zig").shared().pick_tolerance else 0;
    const env_bias_hash: ?u64 = if (xfm.expert_stream) |e| blk: {
        if (e.bias_ctrl.isEnvLocked()) {
            const prof = e.bias_ctrl.per_layer orelse e.cache_bias_per_layer;
            if (prof) |pl| {
                if (@import("../model.zig").ModelConfig.envBiasProfileHash(pl)) |h| break :blk h;
            }
        }
        break :blk null;
    } else null;
    const cache_bias: BiasLayoutKey = if (env_bias_hash != null)
        .off
    else if (xfm.expert_stream) |e| blk: {
        const eff = @max(e.cache_bias, e.bias_ctrl.target_delta);
        if (eff > 0.0) {
            const cfg_key = config.expertCacheBiasKey();
            break :blk if (cfg_key != .off) cfg_key else .{ .raw = @bitCast(eff) };
        }
        break :blk .off;
    } else .off;
    const kv_offload_on = qs.kv_offload != null or config.kv_offload_active;
    const lora_digest: ?u64 = if (qs.lora) |lr| lr.digest else null;
    return layoutKeyFullWithLora(allocator, config.cacheLayoutNamespace() orelse "", pick_tolerance, cache_bias, env_bias_hash, loop_key, lora_digest, kv_offload_on);
}

const BiasLayoutKey = @import("../expert_bias/preset.zig").BiasLayoutKey;

pub fn layoutKey(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32, cache_bias: f32, loop_key: ?LoopKey) !?[]u8 {
    const bias_key: BiasLayoutKey = if (std.math.isFinite(cache_bias) and cache_bias > 0.0) .{ .raw = @bitCast(cache_bias) } else .off;
    return layoutKeyWithOffload(allocator, tag, pick_tolerance, bias_key, loop_key, false);
}

pub fn layoutKeyWithOffload(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32, cache_bias: BiasLayoutKey, loop_key: ?LoopKey, kv_offload_on: bool) !?[]u8 {
    return layoutKeyFull(allocator, tag, pick_tolerance, cache_bias, null, loop_key, kv_offload_on);
}

fn layoutKeyFull(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32, cache_bias: BiasLayoutKey, env_bias_hash: ?u64, loop_key: ?LoopKey, kv_offload_on: bool) !?[]u8 {
    return layoutKeyFullWithLora(allocator, tag, pick_tolerance, cache_bias, env_bias_hash, loop_key, null, kv_offload_on);
}

fn layoutKeyFullWithLora(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32, cache_bias: BiasLayoutKey, env_bias_hash: ?u64, loop_key: ?LoopKey, lora_digest: ?u64, kv_offload_on: bool) !?[]u8 {
    if (!(pick_tolerance > 0) and cache_bias == .off and env_bias_hash == null and loop_key == null and lora_digest == null and !kv_offload_on) return null;
    var key = std.ArrayList(u8).empty;
    errdefer key.deinit(allocator);
    try key.appendSlice(allocator, tag);
    if (pick_tolerance > 0) try key.print(allocator, "-pick{x:0>8}", .{@as(u32, @bitCast(pick_tolerance))});
    if (env_bias_hash) |eh| {
        try key.print(allocator, "-cbias3-env{x:0>16}", .{eh});
    } else {
        var bias_buf: [48]u8 = undefined;
        const bias_suffix = try cache_bias.formatSuffix(&bias_buf);
        if (bias_suffix.len > 0) try key.appendSlice(allocator, bias_suffix);
    }
    // v2 isolates segmented extra-pass QSA K/V in `qsa.safetensors` + stripped `s<pos>` points
    // from pre-PR-657 caches whose `qsa.safetensors` lacked `.xk`/`.xv` tensors.
    if (loop_key) |lk| try key.print(allocator, "-loop-v2-t{d}-{x:0>16}", .{ lk.depth, lk.digest });
    if (lora_digest) |ld| try key.print(allocator, "-lora-v1-{x:0>16}", .{ld});
    // v2 isolates trunk-only `.kvp` sidecars (RAM-only local MTP) from pre-change `kvoff1`
    // sidecars whose `.kvp` files carried an extra MTP layer.
    if (kv_offload_on) try key.appendSlice(allocator, "-kvoff2");
    return try key.toOwnedSlice(allocator);
}

test "qwen4_prefix: layoutKeyWithOffload isolates trunk-only kvoff2 sidecars and -cbias3- bias modes" {
    const t = std.testing;
    const off_key = (try layoutKeyWithOffload(t.allocator, "q4", 0, .off, null, true)).?;
    defer t.allocator.free(off_key);
    try t.expectEqualStrings("q4-kvoff2", off_key);
    try t.expectEqual(@as(?[]u8, null), try layoutKeyWithOffload(t.allocator, "q4", 0, .off, null, false));
    try t.expectEqual(@as(?[]u8, null), try layoutKey(t.allocator, "q4", 0, -0.0, null));

    const k_raw = (try layoutKeyWithOffload(t.allocator, "q4", 0, .{ .raw = @bitCast(@as(f32, 0.70)) }, null, false)).?;
    defer t.allocator.free(k_raw);
    const k_vlow = (try layoutKeyWithOffload(t.allocator, "q4", 0, .{ .preset = .{ .preset = .verylow, .bits = @bitCast(@as(f32, 0.20)) } }, null, false)).?;
    defer t.allocator.free(k_vlow);
    const k_med = (try layoutKeyWithOffload(t.allocator, "q4", 0, .{ .preset = .{ .preset = .medium, .bits = @bitCast(@as(f32, 0.70)) } }, null, false)).?;
    defer t.allocator.free(k_med);
    const k_auto = (try layoutKeyWithOffload(t.allocator, "q4", 0, .{ .auto = @bitCast(@as(f32, 0.70)) }, null, false)).?;
    defer t.allocator.free(k_auto);
    const h_env1 = @import("../model.zig").ModelConfig.envBiasProfileHash(&.{ 0.70, 1.20 }).?;
    const h_env2 = @import("../model.zig").ModelConfig.envBiasProfileHash(&.{ 0.70, 0.20 }).?;
    const k_env1 = (try layoutKeyFull(t.allocator, "q4", 0, .off, h_env1, null, false)).?;
    defer t.allocator.free(k_env1);
    const k_env2 = (try layoutKeyFull(t.allocator, "q4", 0, .off, h_env2, null, false)).?;
    defer t.allocator.free(k_env2);
    try t.expect(std.mem.startsWith(u8, k_raw, "q4-cbias3-r"));
    try t.expect(std.mem.startsWith(u8, k_vlow, "q4-cbias3-p1-"));
    try t.expect(std.mem.startsWith(u8, k_med, "q4-cbias3-p3-"));
    try t.expect(std.mem.startsWith(u8, k_auto, "q4-cbias3-a"));
    try t.expect(std.mem.startsWith(u8, k_env1, "q4-cbias3-env"));
    const all = [_][]const u8{ k_raw, k_vlow, k_med, k_auto, k_env1, k_env2 };
    for (all, 0..) |x, i| for (all[i + 1 ..]) |y| try t.expect(!std.mem.eql(u8, x, y));
}
