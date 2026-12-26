//! Lightweight runtime prefix-cache dispatch table (`PrefixAuxVTable`, `PrefixDiskVTable`,
//! `PrefixHooks`) backed by `arch/vtable_cell.zig` (owned by `shared_cells.o`).
//!
//! Mirror of `arch/chat_vtable.zig`: allows `kv_disk_*`, `prefix_cache*`, and `kv_cache_io.o`
//! to dispatch QSA auxiliary hooks, QSA SSD sidecars, and the 10 arch prefix-state hooks
//! without ever importing `arch/vtable.zig`, `arch/prefix_aux.zig`, `model.zig`, or `trunk.zig`.
const std = @import("std");
const err_name = @import("../err_name.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_split = @import("../unit_split.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const vtable_cell = @import("vtable_cell.zig");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const kv_cache = @import("../kv_cache.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const ssm_cache = @import("../ssm_cache.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const pc_abi = @import("../prefix_cache_abi.zig");

pub const Tag = meta.Tag;
pub const TrunkOpaque = handles.TrunkOpaque;
pub const KVCache = kv_cache.KVCache;
pub const Hold = kv_cache.Hold;
pub const SSMCheckpoint = ssm_cache.SSMCheckpoint;
pub const VerifyQsaSaved = handles.VerifyQsaSavedBox;

pub const LiveRecord = struct {
    tokens: []const u32,
    has_tools: bool,
    quant: kv_quant_config.KVQuantConfig = .dense,
    vision_key: u64 = 0,
    media_start: ?usize = null,
    ready: bool = true,
};

/// Where a hybrid restore puts its recurrent state: the slot's SSM entries, or the state an arch owns.
pub const Recurrent = union(enum) {
    none,
    ssm: []ssm_cache.SSMCacheEntry,
    arch: handles.PrefixState,

    pub fn hybrid(self: Recurrent) bool {
        return self != .none;
    }
    pub fn ssmEntries(self: Recurrent) ?[]ssm_cache.SSMCacheEntry {
        return if (self == .ssm) self.ssm else null;
    }
};

pub const QsaKeyAppendPlan = struct {
    new_cap: usize,
    write_at: usize,
    new_rows: usize,
};

pub const PrefixAuxVTable = struct {
    ssm_hooks: ?*const ssm_cache.AuxHooks = null,
    verify_qsa_capture: *const fn (std.mem.Allocator, *const ssm_cache.SSMCacheEntry, *ssm_cache.SSMCacheEntrySnapshot, mlx.mlx_stream) err_name.Result(handles.VerifyQsaSavedBox),
    verify_qsa_restore: *const fn (*ssm_cache.SSMCacheEntry, *handles.VerifyQsaSavedBox, mlx.mlx_stream) void,
    verify_qsa_deinit: *const fn (*handles.VerifyQsaSavedBox) void,
    clear_qsa_reservation: *const fn (*ssm_cache.SSMCacheEntry) void,
    kept_pooled_blocks: *const fn (c_int, c_int) c_int,
    truncate_pooled: *const fn (*mlx.mlx_array, c_int, c_int, mlx.mlx_stream, bool) err_name.Result(void),
    seed_cap_buf: *const fn (mlx.mlx_stream, mlx.mlx_array, usize, usize) err_name.Result(mlx_pages.InPlace),
    cap_buf_append: *const fn (mlx.mlx_stream, *mlx_pages.InPlace, *mlx.mlx_array, *c_int, mlx.mlx_array, usize, Hold, usize) err_name.Result(void),
    qsa_history_rows: *const fn (*const ssm_cache.SSMCacheEntry) c_int,
    qsa_raw_key_bytes: *const fn (*const ssm_cache.SSMCacheEntry) u64,
    ssm_aux_is_qsa_history: *const fn (*const ssm_cache.SSMCacheEntry) bool,
    ssm_free_qsa_state: *const fn (*ssm_cache.SSMCacheEntry) void,
    qsa_key_append_plan: *const fn (usize, usize, usize, Hold, usize) QsaKeyAppendPlan,
    qsa_pooled_capacity: *const fn (?[]const ssm_cache.SSMCacheEntry) usize,
    qsa_leftover_at: *const fn (mlx.mlx_array, c_int, c_int, c_int, mlx.mlx_stream) err_name.Result(mlx.mlx_array),
    qsa_reslice_to_keep: *const fn (*ssm_cache.SSMCacheEntry, c_int, mlx.mlx_stream) err_name.Result(bool),
    apply_qsa_history_at: *const fn ([]ssm_cache.SSMCacheEntry, *const ssm_cache.SSMCheckpoint, usize, mlx.mlx_stream, bool) err_name.Result(void),
    attach_qsa_history_to_latest: *const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void),
    handoff_qsa_history_to_latest: *const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void),
    lend_qsa_history_to_latest: *const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void),
    commit_qsa_history_to_latest: *const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void),
    slice_qsa_history_onto_checkpoint: *const fn (*ssm_cache.SSMCheckpoint, *const ssm_cache.SSMCheckpoint, usize, mlx.mlx_stream) err_name.Result(void),
    keep_only_latest_qsa_history: *const fn ([]ssm_cache.SSMCheckpoint) void,
    drop_qsa_history: *const fn (*ssm_cache.SSMCheckpoint) void,
    reserve_qsa_history_with_head: *const fn (?[]ssm_cache.SSMCacheEntry, ?*ssm_cache.SSMCacheEntry, Hold) void,
    grow_qsa_history_ahead: *const fn (?[]ssm_cache.SSMCacheEntry, usize, mlx.mlx_stream) err_name.Result(void),
    checkpoint_has_qsa_pooled: *const fn (*const ssm_cache.SSMCheckpoint) bool,
    checkpoint_list_has_qsa_pooled: *const fn ([]const ssm_cache.SSMCheckpoint) bool,
    checkpoint_qsa_covers_pos: *const fn (*const ssm_cache.SSMCheckpoint, *const ssm_cache.SSMCheckpoint, usize) bool,
    entries_have_qsa_history: *const fn ([]const ssm_cache.SSMCacheEntry) bool,
    qsa_restore_satisfies_forward: *const fn ([]const ssm_cache.SSMCacheEntry, usize) bool,
    snapshot_has_qsa_history: *const fn (*const ssm_cache.SSMCacheEntrySnapshot) bool,
    snapshot_has_loop_extra_kv: *const fn (*const ssm_cache.SSMCacheEntrySnapshot) bool,
    sliced_loop_extra_kv_bytes: *const fn (*const ssm_cache.SSMCacheEntrySnapshot, usize, usize) u64,
};

pub const PrefixDiskVTable = struct {
    qsa_history_rows_of: *const fn (*const SSMCheckpoint) c_int,
    newest_qsa_checkpoint: *const fn ([]const SSMCheckpoint) ?*const SSMCheckpoint,
    write_qsa_history_file: *const fn (*kv_disk_types.DiskTierOpaque, []const u8, *const SSMCheckpoint, mlx.mlx_stream) err_name.Result(u64),
    load_qsa_history_file: *const fn (*kv_disk_types.DiskTierOpaque, u64, usize) err_name.Result(SSMCheckpoint),
    persist_qsa_history: *const fn (*kv_disk_types.DiskTierOpaque, []const u8, ?[]const SSMCheckpoint, bool, u32, u64, bool, u32, mlx.mlx_stream, kv_disk_types.SegPrev) err_name.Result(kv_disk_types.QsaHistoryResult),
    link_inherited_qsa: *const fn (*kv_disk_types.DiskTierOpaque, kv_disk_types.ChunkDonor, u64) bool,
};

/// The 10 prefix-state hooks invoked by `prefix_cache_index.zig` plus optional `aux` / `disk` vtables.
pub const PrefixEntry = struct {
    tag: Tag,
    adopt_spec_head: ?*const fn (*TrunkOpaque, pc_abi.SpecAdopt, *const pc_abi.SpecSnapOpaque, *usize) ?usize = null,
    reset: ?*const fn (*handles.PrefixStateOpaque) void = null,
    live_variant: ?*const fn (*handles.PrefixStateOpaque) bool = null,
    check_lent: ?*const fn (*handles.PrefixStateOpaque) err_name.Result(void) = null,
    handover: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, mlx.mlx_stream) void = null,
    rollback_live: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, *KVCache, *usize, mlx.mlx_stream, []const u32, bool, kv_disk_types.MediaLimits, ?pc_abi.RamMatch) ?pc_abi.LookupResult = null,
    plan_disk_restore: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, *handles.PrefixStateOpaque, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits) ?pc_abi.LookupResult = null,
    restore_disk: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, *handles.PrefixStateOpaque, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits, mlx.mlx_stream) ?pc_abi.LookupResult = null,
    restore_entry: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, *pc_abi.EntryOpaque, usize, []const u32) err_name.Result(usize) = null,
    live_record: ?*const fn (*const anyopaque, usize) ?LiveRecord = null,
    aux: ?*const PrefixAuxVTable = null,
    disk: ?*const PrefixDiskVTable = null,
};

comptime {
    if (@import("build_options").test_seams or !unit_split.units_enabled or shared_cell.isUnitOwner(.kv_cache_io)) {
        err_name.assertNoRawErrors(PrefixAuxVTable);
        err_name.assertNoRawErrors(PrefixDiskVTable);
        err_name.assertNoRawErrors(PrefixEntry);
    }
}

extern fn sushi_arch_register_prefix_all() callconv(.c) void;

pub fn registerAll(entries: []const *const PrefixEntry) void {
    const tbl = vtable_cell.prefix_table_cell.get();
    while (true) {
        const cur = tbl.init_state.load(.acquire);
        if (cur == 2) return;
        if (cur == 0) {
            if (tbl.init_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                tbl.entries = @splat(null);
                tbl.aux = null;
                tbl.disk = null;
                for (entries) |pe| {
                    tbl.entries[@backingInt(pe.tag)] = @ptrCast(pe);
                    if (tbl.aux == null and pe.aux != null) tbl.aux = @ptrCast(pe.aux.?);
                    if (tbl.disk == null and pe.disk != null) tbl.disk = @ptrCast(pe.disk.?);
                }
                tbl.init_state.store(2, .release);
                return;
            }
        }
        std.atomic.spinLoopHint();
    }
}

pub inline fn ensureRegistered() void {
    const tbl = vtable_cell.prefix_table_cell.get();
    if (tbl.init_state.load(.acquire) == 2) return;
    ensureRegisteredSlow(tbl);
}

fn ensureRegisteredSlow(tbl: *vtable_cell.PrefixTableRaw) void {
    while (true) {
        const cur = tbl.init_state.load(.acquire);
        if (cur == 2) return;
        if (cur == 0) {
            const raw = vtable_cell.prefix_raw_cell.get();
            if (raw.state.load(.acquire) != 2) {
                sushi_arch_register_prefix_all();
                if (tbl.init_state.load(.acquire) == 2) return;
            }
            if (raw.state.load(.acquire) == 2) {
                var buf: [meta.enabled.len]*const PrefixEntry = undefined;
                const n = @min(raw.len, buf.len);
                for (0..n) |i| buf[i] = @ptrCast(@alignCast(raw.ptrs[i]));
                registerAll(buf[0..n]);
                return;
            }
            return;
        }
        std.atomic.spinLoopHint();
    }
}

pub fn get(tag: Tag) *const PrefixEntry {
    ensureRegistered();
    const ptr = vtable_cell.prefix_table_cell.get().entries[@backingInt(tag)] orelse @panic("unregistered arch prefix vtable");
    return @ptrCast(@alignCast(ptr));
}

pub fn getOpt(tag: Tag) ?*const PrefixEntry {
    ensureRegistered();
    const ptr = vtable_cell.prefix_table_cell.get().entries[@backingInt(tag)] orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub fn prefixAux() ?*const PrefixAuxVTable {
    ensureRegistered();
    const ptr = vtable_cell.prefix_table_cell.get().aux orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub fn prefixDisk() ?*const PrefixDiskVTable {
    ensureRegistered();
    const ptr = vtable_cell.prefix_table_cell.get().disk orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub const LeanPoints = *const fn ([]SSMCheckpoint) void;

/// Alias matching `arch/prefix_aux.zig` so `kv_cache_io` files use `prefix_vtable.aux.*` and `.disk.*`.
pub const aux = struct {
    pub fn ssmHooks() ?*const ssm_cache.AuxHooks {
        return if (prefixAux()) |a| a.ssm_hooks else null;
    }
    pub fn verifyQsaCapture(allocator: std.mem.Allocator, e: *const ssm_cache.SSMCacheEntry, snap: *ssm_cache.SSMCacheEntrySnapshot, s: mlx.mlx_stream) !VerifyQsaSaved {
        if (prefixAux()) |a| return a.verify_qsa_capture(allocator, e, snap, s).unwrap();
        return .{};
    }
    pub fn verifyQsaRestore(e: *ssm_cache.SSMCacheEntry, saved: *VerifyQsaSaved, s: mlx.mlx_stream) void {
        if (prefixAux()) |a| a.verify_qsa_restore(e, saved, s);
    }
    pub fn verifyQsaDeinit(saved: *VerifyQsaSaved) void {
        if (prefixAux()) |a| a.verify_qsa_deinit(saved);
    }
    pub fn clearQsaReservation(e: *ssm_cache.SSMCacheEntry) void {
        if (prefixAux()) |a| a.clear_qsa_reservation(e);
    }
    pub fn keptPooledBlocks(keep_rows: c_int, ratio: c_int) c_int {
        if (prefixAux()) |a| return a.kept_pooled_blocks(keep_rows, ratio);
        return @divTrunc(keep_rows, ratio);
    }
    pub fn truncatePooled(arr: *mlx.mlx_array, keep_blocks: c_int, ratio: c_int, s: mlx.mlx_stream, owned: bool) !void {
        if (prefixAux()) |a| try a.truncate_pooled(arr, keep_blocks, ratio, s, owned).unwrap();
    }
    pub fn seedCapBuf(s: mlx.mlx_stream, arr: mlx.mlx_array, cap: usize, dim: usize) !mlx_pages.InPlace {
        if (prefixAux()) |a| return a.seed_cap_buf(s, arr, cap, dim).unwrap();
        return .none;
    }
    pub fn capBufAppend(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, arr: *mlx.mlx_array, rows: *c_int, add: mlx.mlx_array, dim: usize, hold: Hold, block: usize) !void {
        if (prefixAux()) |a| try a.cap_buf_append(s, buf, arr, rows, add, dim, hold, block).unwrap();
    }
    pub fn qsaHistoryRows(e: *const ssm_cache.SSMCacheEntry) c_int {
        if (prefixAux()) |a| return a.qsa_history_rows(e);
        return 0;
    }
    pub fn qsaRawKeyBytes(e: *const ssm_cache.SSMCacheEntry) u64 {
        if (prefixAux()) |a| return a.qsa_raw_key_bytes(e);
        return 0;
    }
    pub fn ssmAuxIsQsaHistory(e: *const ssm_cache.SSMCacheEntry) bool {
        if (prefixAux()) |a| return a.ssm_aux_is_qsa_history(e);
        return false;
    }
    pub fn ssmFreeQsaState(e: *ssm_cache.SSMCacheEntry) void {
        if (prefixAux()) |a| a.ssm_free_qsa_state(e);
    }
    pub fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, hold: Hold, block: usize) QsaKeyAppendPlan {
        if (prefixAux()) |a| return a.qsa_key_append_plan(rows, cap, add, hold, block);
        return .{ .new_cap = @max(cap, rows + add), .write_at = rows, .new_rows = rows + add };
    }
    pub fn qsaPooledCapacity(entries: ?[]const ssm_cache.SSMCacheEntry) usize {
        if (prefixAux()) |a| return a.qsa_pooled_capacity(entries);
        return 0;
    }
    pub fn qsaLeftoverAt(arr: mlx.mlx_array, total: c_int, ratio: c_int, pos: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
        if (prefixAux()) |a| return a.qsa_leftover_at(arr, total, ratio, pos, s).unwrap();
        return .{ .ctx = null };
    }
    pub fn qsaResliceToKeep(e: *ssm_cache.SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) !bool {
        if (prefixAux()) |a| return a.qsa_reslice_to_keep(e, keep, s).unwrap();
        return false;
    }
    pub fn applyQsaHistoryAt(entries: []ssm_cache.SSMCacheEntry, cp: *const ssm_cache.SSMCheckpoint, pos: usize, s: mlx.mlx_stream, strict: bool) !void {
        if (prefixAux()) |a| try a.apply_qsa_history_at(entries, cp, pos, s, strict).unwrap();
    }
    pub fn attachQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.attach_qsa_history_to_latest(cps, entries, s).unwrap();
    }
    pub fn handoffQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.handoff_qsa_history_to_latest(cps, entries, s).unwrap();
    }
    pub fn lendQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.lend_qsa_history_to_latest(cps, entries, s).unwrap();
    }
    pub fn commitQsaHistoryToLatest(cps: []ssm_cache.SSMCheckpoint, entries: []const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.commit_qsa_history_to_latest(cps, entries, s).unwrap();
    }
    pub fn sliceQsaHistoryOntoCheckpoint(dst: *ssm_cache.SSMCheckpoint, src: *const ssm_cache.SSMCheckpoint, pos: usize, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.slice_qsa_history_onto_checkpoint(dst, src, pos, s).unwrap();
    }
    pub fn keepOnlyLatestQsaHistory(cps: []ssm_cache.SSMCheckpoint) void {
        if (prefixAux()) |a| a.keep_only_latest_qsa_history(cps);
    }
    pub fn dropQsaHistory(cp: *ssm_cache.SSMCheckpoint) void {
        if (prefixAux()) |a| a.drop_qsa_history(cp);
    }
    pub fn reserveQsaHistoryWithHead(entries: ?[]ssm_cache.SSMCacheEntry, head: ?*ssm_cache.SSMCacheEntry, hold: Hold) void {
        if (prefixAux()) |a| a.reserve_qsa_history_with_head(entries, head, hold);
    }
    pub fn growQsaHistoryAhead(entries: ?[]ssm_cache.SSMCacheEntry, rows: usize, s: mlx.mlx_stream) !void {
        if (prefixAux()) |a| try a.grow_qsa_history_ahead(entries, rows, s).unwrap();
    }
    pub fn checkpointHasQsaPooled(cp: *const ssm_cache.SSMCheckpoint) bool {
        if (prefixAux()) |a| return a.checkpoint_has_qsa_pooled(cp);
        return false;
    }
    pub fn checkpointListHasQsaPooled(cps: []const ssm_cache.SSMCheckpoint) bool {
        if (prefixAux()) |a| return a.checkpoint_list_has_qsa_pooled(cps);
        return false;
    }
    pub fn checkpointQsaCoversPos(a_cp: *const ssm_cache.SSMCheckpoint, b_cp: *const ssm_cache.SSMCheckpoint, pos: usize) bool {
        if (prefixAux()) |a| return a.checkpoint_qsa_covers_pos(a_cp, b_cp, pos);
        return true;
    }
    pub fn entriesHaveQsaHistory(entries: []const ssm_cache.SSMCacheEntry) bool {
        if (prefixAux()) |a| return a.entries_have_qsa_history(entries);
        return false;
    }
    pub fn qsaRestoreSatisfiesForward(entries: []const ssm_cache.SSMCacheEntry, pos: usize) bool {
        if (prefixAux()) |a| return a.qsa_restore_satisfies_forward(entries, pos);
        return true;
    }
    pub fn snapshotHasQsaHistory(snap: *const ssm_cache.SSMCacheEntrySnapshot) bool {
        if (prefixAux()) |a| return a.snapshot_has_qsa_history(snap);
        return false;
    }
    pub fn snapshotHasLoopExtraKv(snap: *const ssm_cache.SSMCacheEntrySnapshot) bool {
        if (prefixAux()) |a| return a.snapshot_has_loop_extra_kv(snap);
        return false;
    }
    pub fn slicedLoopExtraKvBytes(snap: *const ssm_cache.SSMCacheEntrySnapshot, pos: usize, limit: usize) u64 {
        if (prefixAux()) |a| return a.sliced_loop_extra_kv_bytes(snap, pos, limit);
        return 0;
    }
};

pub const disk = struct {
    pub fn qsaHistoryRowsOf(cp: *const SSMCheckpoint) c_int {
        if (prefixDisk()) |d| return d.qsa_history_rows_of(cp);
        return 0;
    }
    pub fn newestQsaCheckpoint(cps: []const SSMCheckpoint) ?*const SSMCheckpoint {
        if (prefixDisk()) |d| return d.newest_qsa_checkpoint(cps);
        return null;
    }
    pub fn writeQsaHistoryFile(tier: anytype, path: []const u8, cp: *const SSMCheckpoint, s: mlx.mlx_stream) !u64 {
        if (prefixDisk()) |d| return d.write_qsa_history_file(tier.toOpaque(), path, cp, s).unwrap();
        return 0;
    }
    pub fn loadQsaHistoryFile(tier: anytype, id: u64, pos: usize) !SSMCheckpoint {
        if (prefixDisk()) |d| return d.load_qsa_history_file(tier.toOpaque(), id, pos).unwrap();
        return error.DiskCacheNoCheckpoint;
    }
    pub fn persistQsaHistory(
        tier: anytype,
        path: []const u8,
        cps: ?[]const SSMCheckpoint,
        inherited: bool,
        inherited_rows: u32,
        held_bytes: u64,
        held_has_pooled: bool,
        kv_bits: u32,
        s: mlx.mlx_stream,
        seg_prev: kv_disk_types.SegPrev,
    ) !kv_disk_types.QsaHistoryResult {
        if (prefixDisk()) |d| return d.persist_qsa_history(tier.toOpaque(), path, cps, inherited, inherited_rows, held_bytes, held_has_pooled, kv_bits, s, seg_prev).unwrap();
        return .{ .inherited = inherited, .rows = inherited_rows, .bytes = if (inherited) 0 else held_bytes, .has_pooled = held_has_pooled };
    }
    pub fn linkInheritedQsa(tier: anytype, donor: kv_disk_types.ChunkDonor, entry_id: u64) bool {
        if (prefixDisk()) |d| return d.link_inherited_qsa(tier.toOpaque(), donor, entry_id);
        return false;
    }
};
