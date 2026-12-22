//! Runtime-dispatched prefix auxiliary & SSD sidecar hooks (`aux`, `disk`, `LeanPoints`,
//! `checkpointsRequired`) split out of `src/arch/prefix.zig` so `trunk.zig`, `trunk_ops.zig`,
//! `model_handle.zig`, `kv_disk_cache.zig`, and `prefix_cache*.zig` never import `arch/prefix.zig`
//! (which depends on `prefix_cache.zig` and `kv_disk_cache.zig`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const model = @import("../model.zig");
const ssm_cache = @import("../ssm_cache.zig");
const trunk_types = @import("../trunk_types.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const prefix_aux = @import("prefix_aux_types.zig");
const vtable = @import("vtable.zig");

pub const QSA_RING_ROWS = prefix_aux.QSA_RING_ROWS;
pub const QSA_MAX_COMPRESS_RATIO = prefix_aux.QSA_MAX_COMPRESS_RATIO;
pub const QSA_HEAD_MARKS_MAX = prefix_aux.QSA_HEAD_MARKS_MAX;
pub const QsaHeadMark = prefix_aux.QsaHeadMark;
pub const QsaHeadMarkSet = prefix_aux.QsaHeadMarkSet;
pub const VerifyQsaSaved = handles.VerifyQsaSavedBox;

pub const LeanPoints = *const fn ([]trunk_types.SSMCheckpoint) void;

pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    const tag = meta.ofModelType(config.model_type) orelse return false;
    const vt = vtable.getOpt(tag) orelse return false;
    if (vt.billing.checkpoints_required) |f| return f(config);
    return false;
}

/// Alias so callers using `prefix_arch.aux.*` work uniformly whether importing `arch/prefix.zig` or `arch/prefix_aux.zig`.
pub const aux = @This();

pub fn ssmHooks() ?*const ssm_cache.AuxHooks {
    return if (vtable.prefixAux()) |a| a.ssm_hooks else null;
}

pub fn verifyQsaCapture(allocator: std.mem.Allocator, e: *const ssm_cache.SSMCacheEntry, snap: *ssm_cache.SSMCacheEntrySnapshot, s: mlx.mlx_stream) !VerifyQsaSaved {
    if (vtable.prefixAux()) |a| return a.verify_qsa_capture(allocator, e, snap, s).unwrap();
    return .{};
}

pub fn verifyQsaRestore(e: *ssm_cache.SSMCacheEntry, saved: *VerifyQsaSaved, s: mlx.mlx_stream) void {
    if (vtable.prefixAux()) |a| a.verify_qsa_restore(e, saved, s);
}

pub fn verifyQsaDeinit(saved: *VerifyQsaSaved) void {
    if (vtable.prefixAux()) |a| a.verify_qsa_deinit(saved);
}

pub fn clearQsaReservation(e: *ssm_cache.SSMCacheEntry) void {
    if (vtable.prefixAux()) |a| a.clear_qsa_reservation(e);
}

pub fn keptPooledBlocks(keep_rows: c_int, ratio: c_int) c_int {
    if (vtable.prefixAux()) |a| return a.kept_pooled_blocks(keep_rows, ratio);
    return @divTrunc(keep_rows, ratio);
}

pub fn truncatePooled(arr: *mlx.mlx_array, keep_blocks: c_int, ratio: c_int, s: mlx.mlx_stream, owned: bool) !void {
    if (vtable.prefixAux()) |a| try a.truncate_pooled(arr, keep_blocks, ratio, s, owned).unwrap();
}

pub fn seedCapBuf(s: mlx.mlx_stream, arr: mlx.mlx_array, cap: usize, dim: usize) !mlx_pages.InPlace {
    if (vtable.prefixAux()) |a| return a.seed_cap_buf(s, arr, cap, dim).unwrap();
    return .none;
}

pub fn capBufAppend(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, arr: *mlx.mlx_array, rows: *c_int, add: mlx.mlx_array, dim: usize, hold: trunk_types.Hold, block: usize) !void {
    if (vtable.prefixAux()) |a| try a.cap_buf_append(s, buf, arr, rows, add, dim, hold, block).unwrap();
}

pub fn qsaHistoryRows(e: *const ssm_cache.SSMCacheEntry) c_int {
    if (vtable.prefixAux()) |a| return a.qsa_history_rows(e);
    return 0;
}

pub fn qsaRawKeyBytes(e: *const ssm_cache.SSMCacheEntry) u64 {
    if (vtable.prefixAux()) |a| return a.qsa_raw_key_bytes(e);
    return 0;
}

pub fn ssmAuxIsQsaHistory(e: *const ssm_cache.SSMCacheEntry) bool {
    if (vtable.prefixAux()) |a| return a.ssm_aux_is_qsa_history(e);
    return false;
}

pub fn ssmFreeQsaState(e: *ssm_cache.SSMCacheEntry) void {
    if (vtable.prefixAux()) |a| a.ssm_free_qsa_state(e);
}

pub fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, hold: trunk_types.Hold, block: usize) vtable.QsaKeyAppendPlan {
    if (vtable.prefixAux()) |a| return a.qsa_key_append_plan(rows, cap, add, hold, block);
    return .{ .new_cap = @max(cap, rows + add), .write_at = rows, .new_rows = rows + add };
}

pub fn qsaPooledCapacity(entries: ?[]const ssm_cache.SSMCacheEntry) usize {
    if (vtable.prefixAux()) |a| return a.qsa_pooled_capacity(entries);
    return 0;
}

pub fn qsaLeftoverAt(arr: mlx.mlx_array, total: c_int, ratio: c_int, pos: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (vtable.prefixAux()) |a| return a.qsa_leftover_at(arr, total, ratio, pos, s).unwrap();
    return .{ .ctx = null };
}

pub fn qsaResliceToKeep(e: *ssm_cache.SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) !bool {
    if (vtable.prefixAux()) |a| return a.qsa_reslice_to_keep(e, keep, s).unwrap();
    return false;
}

pub fn applyQsaHistoryAt(entries: []ssm_cache.SSMCacheEntry, cp: *const ssm_cache.SSMCheckpoint, pos: usize, s: mlx.mlx_stream, strict: bool) !void {
    if (vtable.prefixAux()) |a| try a.apply_qsa_history_at(entries, cp, pos, s, strict).unwrap();
}

pub fn attachQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.attach_qsa_history_to_latest(cps, entries, s).unwrap();
}

pub fn handoffQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.handoff_qsa_history_to_latest(cps, entries, s).unwrap();
}

pub fn lendQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.lend_qsa_history_to_latest(cps, entries, s).unwrap();
}

pub fn commitQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.commit_qsa_history_to_latest(cps, entries, s).unwrap();
}

pub fn sliceQsaHistoryOntoCheckpoint(dst: *ssm_cache.SSMCheckpoint, src: *const ssm_cache.SSMCheckpoint, pos: usize, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.slice_qsa_history_onto_checkpoint(dst, src, pos, s).unwrap();
}

pub fn keepOnlyLatestQsaHistory(cps: []ssm_cache.SSMCheckpoint) void {
    if (vtable.prefixAux()) |a| a.keep_only_latest_qsa_history(cps);
}

pub fn dropQsaHistory(cp: *ssm_cache.SSMCheckpoint) void {
    if (vtable.prefixAux()) |a| a.drop_qsa_history(cp);
}

pub fn reserveQsaHistoryWithHead(entries: ?[]ssm_cache.SSMCacheEntry, head: ?*ssm_cache.SSMCacheEntry, hold: trunk_types.Hold) void {
    if (vtable.prefixAux()) |a| a.reserve_qsa_history_with_head(entries, head, hold);
}

pub fn growQsaHistoryAhead(entries: ?[]ssm_cache.SSMCacheEntry, rows: usize, s: mlx.mlx_stream) !void {
    if (vtable.prefixAux()) |a| try a.grow_qsa_history_ahead(entries, rows, s).unwrap();
}

pub fn checkpointHasQsaPooled(cp: *const ssm_cache.SSMCheckpoint) bool {
    if (vtable.prefixAux()) |a| return a.checkpoint_has_qsa_pooled(cp);
    return false;
}

pub fn checkpointListHasQsaPooled(cps: []const ssm_cache.SSMCheckpoint) bool {
    if (vtable.prefixAux()) |a| return a.checkpoint_list_has_qsa_pooled(cps);
    return false;
}

pub fn checkpointQsaCoversPos(a_cp: *const ssm_cache.SSMCheckpoint, b_cp: *const ssm_cache.SSMCheckpoint, pos: usize) bool {
    if (vtable.prefixAux()) |a| return a.checkpoint_qsa_covers_pos(a_cp, b_cp, pos);
    return true;
}

pub fn entriesHaveQsaHistory(entries: []const ssm_cache.SSMCacheEntry) bool {
    if (vtable.prefixAux()) |a| return a.entries_have_qsa_history(entries);
    return false;
}

pub fn qsaRestoreSatisfiesForward(entries: []const ssm_cache.SSMCacheEntry, pos: usize) bool {
    if (vtable.prefixAux()) |a| return a.qsa_restore_satisfies_forward(entries, pos);
    return true;
}

pub fn snapshotHasQsaHistory(snap: *const ssm_cache.SSMCacheEntrySnapshot) bool {
    if (vtable.prefixAux()) |a| return a.snapshot_has_qsa_history(snap);
    return false;
}

pub fn snapshotHasLoopExtraKv(snap: *const ssm_cache.SSMCacheEntrySnapshot) bool {
    if (vtable.prefixAux()) |a| return a.snapshot_has_loop_extra_kv(snap);
    return false;
}

pub fn slicedLoopExtraKvBytes(snap: *const ssm_cache.SSMCacheEntrySnapshot, pos: usize, limit: usize) u64 {
    if (vtable.prefixAux()) |a| return a.sliced_loop_extra_kv_bytes(snap, pos, limit);
    return 0;
}

/// Runtime-dispatched QSA-history section of an SSD record (takes any `*DiskTier` exposing `.toOpaque()`).
pub const disk = struct {
    pub fn qsaHistoryRowsOf(cp: *const trunk_types.SSMCheckpoint) c_int {
        if (vtable.prefixDisk()) |d| return d.qsa_history_rows_of(cp);
        return 0;
    }

    pub fn newestQsaCheckpoint(cps: []const trunk_types.SSMCheckpoint) ?*const trunk_types.SSMCheckpoint {
        if (vtable.prefixDisk()) |d| return d.newest_qsa_checkpoint(cps);
        return null;
    }

    pub fn writeQsaHistoryFile(tier: anytype, path: []const u8, cp: *const trunk_types.SSMCheckpoint, s: mlx.mlx_stream) !u64 {
        if (vtable.prefixDisk()) |d| return d.write_qsa_history_file(tier.toOpaque(), path, cp, s).unwrap();
        return 0;
    }

    pub fn loadQsaHistoryFile(tier: anytype, id: u64, pos: usize) !trunk_types.SSMCheckpoint {
        if (vtable.prefixDisk()) |d| return d.load_qsa_history_file(tier.toOpaque(), id, pos).unwrap();
        return error.DiskCacheNoCheckpoint;
    }

    pub fn persistQsaHistory(
        tier: anytype,
        path: []const u8,
        cps: ?[]const trunk_types.SSMCheckpoint,
        inherited: bool,
        inherited_rows: u32,
        held_bytes: u64,
        held_has_pooled: bool,
        kv_bits: u32,
        s: mlx.mlx_stream,
        seg_prev: kv_disk_types.SegPrev,
    ) !kv_disk_types.QsaHistoryResult {
        if (vtable.prefixDisk()) |d| return d.persist_qsa_history(tier.toOpaque(), path, cps, inherited, inherited_rows, held_bytes, held_has_pooled, kv_bits, s, seg_prev).unwrap();
        return .{ .inherited = inherited, .rows = inherited_rows, .bytes = if (inherited) 0 else held_bytes, .has_pooled = held_has_pooled };
    }

    pub fn linkInheritedQsa(tier: anytype, donor: kv_disk_types.ChunkDonor, entry_id: u64) bool {
        if (vtable.prefixDisk()) |d| return d.link_inherited_qsa(tier.toOpaque(), donor, entry_id);
        return false;
    }
};
