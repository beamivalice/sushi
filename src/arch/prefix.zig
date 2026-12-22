//! Prefix-cache dispatch over the arch seam via `arch/vtable.zig` (zero `registry.zig`).
//! `State` and `CacheState` are type-erased handles (`handles.PrefixState`, `handles.PrefixCacheState`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const model = @import("../model.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const prefix_aux = @import("prefix_aux_types.zig");
const traits_mod = @import("traits.zig");
const vtable = @import("vtable.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("handle.zig");

pub const Tag = meta.Tag;

pub fn has(comptime name: []const u8) bool {
    return @hasField(Tag, name);
}

/// Type-erased restore target of an arch whose state is not SSM entries.
pub const State = handles.PrefixState;

/// A lookup target holding the arch's state. Accepts either `Tag`/enum literal or comptime arch name string.
pub fn recurrent(comptime tag_or_name: anytype, state: anytype) pc.Recurrent {
    const tag: Tag = switch (@typeInfo(@TypeOf(tag_or_name))) {
        .@"enum", .enum_literal => @as(Tag, tag_or_name),
        else => blk: {
            if (comptime !has(tag_or_name)) unreachable;
            break :blk @field(Tag, tag_or_name);
        },
    };
    return .{ .arch = State.of(tag, state) };
}

/// Type-erased per-`HotPrefixCache` arch state (lazily allocated per owning arch).
pub const CacheState = handles.PrefixCacheState;

pub const LiveRecord = traits_mod.LiveRecord;

/// The `i`th live record on `cs`; null past the last.
pub fn liveRecord(cs: *const CacheState, i: usize) ?LiveRecord {
    const tag = cs.tag orelse return null;
    const ptr = cs.ptr orelse return null;
    const f = vtable.get(tag).prefix.live_record orelse return null;
    return f(ptr, i);
}

pub fn deinitCacheState(cs: *CacheState, allocator: std.mem.Allocator) void {
    cs.deinit(allocator);
}

pub fn reset(s: State) void {
    vtable.get(s.tag).prefix.reset.?(s.ptr);
}

pub fn stateDigest(s: State, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !void {
    if (vtable.get(s.tag).prefix.state_digest) |f| try f(s.ptr, h, st).unwrap();
}

pub fn headDigest(xfm: *trunk.Trunk, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !bool {
    const f = vtable.get(xfm.arch).prefix.head_digest orelse return false;
    try f(xfm, h, st).unwrap();
    return true;
}

pub fn liveVariant(s: State) bool {
    if (vtable.get(s.tag).prefix.live_variant) |f| return f(s.ptr);
    return false;
}

pub fn checkLent(s: State) !void {
    if (vtable.get(s.tag).prefix.check_lent) |f| try f(s.ptr).unwrap();
}

pub fn handover(hc: *pc.HotPrefixCache, s: State, st: mlx.mlx_stream) void {
    if (vtable.get(s.tag).prefix.handover) |f| f(hc, s.ptr, st);
}

pub fn rollbackLive(
    hc: *pc.HotPrefixCache,
    s: State,
    target_cache: *trunk.KVCache,
    target_moe_seq_offset: *usize,
    st: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    const f = vtable.get(s.tag).prefix.rollback_live orelse return null;
    return f(hc, s.ptr, target_cache, target_moe_seq_offset, st, prompt_ids, has_tools, media_limits, ram_match);
}

pub fn restoreDisk(
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    s: State,
    target_cache: *trunk.KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    st: mlx.mlx_stream,
    stepped: bool,
) ?pc.LookupResult {
    const pv = vtable.get(s.tag).prefix;
    if (pv.plan_disk_restore) |f| {
        if (stepped) return f(hc, d, s.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
    }
    return pv.restore_disk.?(hc, d, s.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits, st);
}

pub fn restoreEntry(hc: *pc.HotPrefixCache, s: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return vtable.get(s.tag).prefix.restore_entry.?(hc, s.ptr, e, restore_cap, prompt_ids).unwrap();
}

pub fn ownsState(config: *const model.ModelConfig) bool {
    const tag = meta.ofModelType(config.model_type) orelse return false;
    const vt = vtable.getOpt(tag) orelse return false;
    return vt.prefix.owns_state;
}

pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    const tag = meta.ofModelType(config.model_type) orelse return false;
    const vt = vtable.getOpt(tag) orelse return false;
    if (vt.billing.checkpoints_required) |f| return f(config);
    return false;
}

pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    if (vtable.get(xfm.arch).prefix.restore_point_model) |f| return f(xfm);
    return false;
}

pub const RamBacking = traits_mod.RamBacking;

pub fn ramBacking(xfm: *trunk.Trunk) RamBacking {
    if (vtable.get(xfm.arch).prefix.ram_backing) |f| return f(xfm);
    return .snapshots;
}

pub fn parkedSeatBytes(xfm: *trunk.Trunk, seat_idx: usize) ?u64 {
    if (vtable.get(xfm.arch).prefix.parked_seat_bytes) |f| return f(xfm, seat_idx);
    return null;
}

pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?trunk.SSMCheckpoint {
    if (vtable.get(xfm.arch).prefix.capture_checkpoint) |f| return try f(allocator, xfm, ctx, pos, to_ssd).unwrap();
    return null;
}

pub fn rowCaps(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, into: *@FieldType(trunk.Room, "rows")) !void {
    if (vtable.get(xfm.arch).prefix.row_caps) |f| try f(xfm, ctx, into).unwrap();
}

pub fn bindRows(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, end: usize) !void {
    if (vtable.get(xfm.arch).prefix.bind_rows) |f| try f(xfm, ctx, end).unwrap();
}

pub fn checkpointMax(config: *const model.ModelConfig, global: u32) u32 {
    const tag = meta.ofModelType(config.model_type) orelse return global;
    const vt = vtable.getOpt(tag) orelse return global;
    if (vt.prefix.checkpoint_max) |f| return f(global);
    return global;
}

/// Checkpoints one RAM entry keeps across commits: the arch's entry cap, else `checkpointMax`.
pub fn entryCheckpointMax(config: *const model.ModelConfig, global: u32) u32 {
    const tag = meta.ofModelType(config.model_type) orelse return global;
    const vt = vtable.getOpt(tag) orelse return global;
    if (vt.prefix.entry_checkpoint_max) |f| return f(global);
    return checkpointMax(config, global);
}

pub const LeanPoints = *const fn ([]trunk.SSMCheckpoint) void;

/// How the arch shares an entry's growing rows between its checkpoints, null when each holds its own.
pub fn leanPoints(config: *const model.ModelConfig) ?LeanPoints {
    const tag = meta.ofModelType(config.model_type) orelse return null;
    const vt = vtable.getOpt(tag) orelse return null;
    return vt.prefix.lean_points;
}

/// The most restore points one SSD entry keeps, when the arch states a cap.
pub fn diskCheckpointCap(config: *const model.ModelConfig) ?u32 {
    const tag = meta.ofModelType(config.model_type) orelse return null;
    const vt = vtable.getOpt(tag) orelse return null;
    return vt.prefix.disk_checkpoint_cap;
}

pub fn arraysOn(_: *const model.ModelConfig) ?mlx.mlx_stream {
    return mlx.engine.stream();
}

pub fn holdsOffGridPoints(config: *const model.ModelConfig) bool {
    const tag = meta.ofModelType(config.model_type) orelse return false;
    const vt = vtable.getOpt(tag) orelse return false;
    return vt.billing.holds_off_grid_points;
}

pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, tier: *kv_disk_cache.DiskTier) !void {
    const tag = @import("config.zig").tagOf(config) orelse return;
    if (vtable.get(tag).prefix.set_disk_grown_spec) |f| try f(allocator, config, tier).unwrap();
}

pub fn commitKvOffloadSidecar(
    handle: arch_state.Handle,
    cache: *trunk.KVCache,
    mtp_cache: ?*const trunk.KVCache,
    mtp_pos: usize,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    limit_pos: usize,
    s: mlx.mlx_stream,
) void {
    const xfm = arch_state.trunk(handle);
    const tag = meta.ofModelType(xfm.config.model_type) orelse return;
    const vt = vtable.getOpt(tag) orelse return;
    if (vt.prefix.commit_kv_offload_sidecar) |f| {
        f(xfm, cache, mtp_cache, mtp_pos, tier, entry_id, limit_pos, s);
    }
}

pub fn restoreKvOffloadSidecar(
    handle: arch_state.Handle,
    cache: *trunk.KVCache,
    ssm_entries: ?[]trunk.SSMCacheEntry,
    mtp_cache: ?*trunk.KVCache,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    restored_tokens: usize,
    mtp_tokens: usize,
    s: mlx.mlx_stream,
) !bool {
    const xfm = arch_state.trunk(handle);
    const tag = @import("config.zig").tagOf(&xfm.config) orelse return false;
    if (vtable.get(tag).prefix.restore_kv_offload_sidecar) |f| {
        return try f(xfm, cache, ssm_entries, mtp_cache, tier, entry_id, restored_tokens, mtp_tokens, s).unwrap();
    }
    return false;
}

pub const Traits = struct {
    disk_cp_thin: trunk.ThinPolicy,
    ram_cp_thin: trunk.ThinPolicy,
    disk_ssm_max_per_entry: u32,
    qsa_history_required: bool,
    holds_off_grid_points: bool,
};

pub fn traits(config: *const model.ModelConfig, ram_enabled: bool) Traits {
    const arch_config = @import("config.zig");
    const state_beside_kv = arch_config.fact(config, "state_beside_kv");
    const long_ctx = config.longCtxGated();
    return .{
        .disk_cp_thin = if (long_ctx or !ram_enabled or state_beside_kv) .min_span_recency else .oldest,
        .ram_cp_thin = if (long_ctx or state_beside_kv) .min_span_recency else .min_span,
        .disk_ssm_max_per_entry = if (diskCheckpointCap(config)) |cap|
            cap
        else if (arch_config.fact(config, "kda_state") or long_ctx or !ram_enabled)
            kv_disk_cache.SSM_DISK_MAX_PER_ENTRY
        else
            kv_disk_cache.SSM_DISK_MAX_PER_ENTRY_LEGACY,
        .qsa_history_required = config.indexer_budget != 0 and !arch_config.fact(config, "latent_kv"),
        .holds_off_grid_points = holdsOffGridPoints(config),
    };
}

/// Kept as a no-op entry point for tests (`validateContracts` in `vtable_builder.zig` verifies all contracts at comptime).
pub fn assertContracts() void {}

pub fn prefillRequest(ctx: *const trunk.ForwardCtx) ?arch_state.RequestRef {
    const request = arch_state.requestOf(ctx) orelse return null;
    return if (vtable.get(request.arch()).prefix.capture_request != null) request else null;
}

pub fn captureRequest(allocator: std.mem.Allocator, request: arch_state.RequestRef, pos: usize, s: mlx.mlx_stream) !trunk.SSMCheckpoint {
    const f = vtable.get(request.arch()).prefix.capture_request orelse unreachable;
    return f(allocator, request.ptr, pos, s).unwrap();
}

pub fn restorableCheckpoint(request: ?arch_state.RequestRef, pos: usize) bool {
    const r = request orelse return true;
    if (vtable.get(r.arch()).prefix.restorable_at) |f| return f(pos);
    return true;
}

/// The absolute-position grid a request's prefill chunks on, when the request's arch overrides the launch stride.
pub fn requestCheckpointStride(request: arch_state.RequestRef) ?usize {
    if (vtable.get(request.arch()).prefix.request_checkpoint_stride) |f| return f();
    return null;
}

/// The grid its checkpoints are kept on, when the request's arch overrides the chunk stride.
pub fn requestCaptureStride(request: arch_state.RequestRef) ?usize {
    if (vtable.get(request.arch()).prefix.request_capture_stride) |f| return f();
    return null;
}

/// Tail tokens the chunk loop holds back for the final checkpoint, for a prompt of `prompt_len` starting at `offset`,
/// as the request's own arch counts them.
pub fn requestCaptureBackoff(request: arch_state.RequestRef, cap: u32, offset: usize, prompt_len: usize) usize {
    if (vtable.get(request.arch()).prefix.request_capture_backoff) |f| return f(cap, offset, prompt_len);
    @panic("no arch keeps a slot request");
}

/// The end of the next prefill chunk, when the request's arch overrides the default chunk grid walk.
pub fn requestChunkEnd(request: arch_state.RequestRef, pos: usize, prefix_len: usize, default_chunk: usize, grid: usize, offset: usize, adaptive_width: bool) ?usize {
    if (vtable.get(request.arch()).prefix.request_chunk_end) |f| return f(pos, prefix_len, default_chunk, grid, offset, adaptive_width);
    return null;
}

pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    if (vtable.get(xfm.arch).prefix.disk_layout_key) |f| return f(allocator, config, model_dir, xfm).unwrap();
    return null;
}

pub fn adoptSpecHead(xfm: *trunk.Trunk, plan: pc.SpecAdopt, snap: *const pc.SpecSnap, base_pos: *usize) ?usize {
    if (vtable.get(xfm.arch).prefix.adopt_spec_head) |f| return f(xfm, plan, snap, base_pos);
    return null;
}

/// Runtime-dispatched SSM entry accelerators (QSA history buffers, GDN replay).
pub const aux = struct {
    pub const QSA_RING_ROWS = prefix_aux.QSA_RING_ROWS;
    pub const QSA_MAX_COMPRESS_RATIO = prefix_aux.QSA_MAX_COMPRESS_RATIO;
    pub const QSA_HEAD_MARKS_MAX = prefix_aux.QSA_HEAD_MARKS_MAX;
    pub const QsaHeadMark = prefix_aux.QsaHeadMark;
    pub const QsaHeadMarkSet = prefix_aux.QsaHeadMarkSet;
    pub const VerifyQsaSaved = handles.VerifyQsaSavedBox;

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

    pub fn capBufAppend(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, arr: *mlx.mlx_array, rows: *c_int, add: mlx.mlx_array, dim: usize, hold: trunk.Hold, block: usize) !void {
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

    pub fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, hold: trunk.Hold, block: usize) vtable.QsaKeyAppendPlan {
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

    pub fn reserveQsaHistoryWithHead(entries: ?[]ssm_cache.SSMCacheEntry, head: ?*ssm_cache.SSMCacheEntry, hold: trunk.Hold) void {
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
};

/// Runtime-dispatched QSA-history section of an SSD record.
pub const disk = struct {
    const DiskTier = kv_disk_cache.DiskTier;

    pub fn qsaHistoryRowsOf(cp: *const trunk.SSMCheckpoint) c_int {
        if (vtable.prefixDisk()) |d| return d.qsa_history_rows_of(cp);
        return 0;
    }

    pub fn newestQsaCheckpoint(cps: []const trunk.SSMCheckpoint) ?*const trunk.SSMCheckpoint {
        if (vtable.prefixDisk()) |d| return d.newest_qsa_checkpoint(cps);
        return null;
    }

    pub fn writeQsaHistoryFile(tier: *DiskTier, path: []const u8, cp: *const trunk.SSMCheckpoint, s: mlx.mlx_stream) !u64 {
        if (vtable.prefixDisk()) |d| return d.write_qsa_history_file(tier, path, cp, s).unwrap();
        return 0;
    }

    pub fn loadQsaHistoryFile(tier: *DiskTier, id: u64, pos: usize) !trunk.SSMCheckpoint {
        if (vtable.prefixDisk()) |d| return d.load_qsa_history_file(tier, id, pos).unwrap();
        return error.DiskCacheNoCheckpoint;
    }

    pub fn persistQsaHistory(
        tier: *DiskTier,
        path: []const u8,
        cps: ?[]const trunk.SSMCheckpoint,
        inherited: bool,
        inherited_rows: u32,
        held_bytes: u64,
        held_has_pooled: bool,
        kv_bits: u32,
        s: mlx.mlx_stream,
        seg_prev: DiskTier.SegPrev,
    ) !DiskTier.QsaHistoryResult {
        if (vtable.prefixDisk()) |d| return d.persist_qsa_history(tier, path, cps, inherited, inherited_rows, held_bytes, held_has_pooled, kv_bits, s, seg_prev).unwrap();
        return .{ .inherited = inherited, .rows = inherited_rows, .bytes = if (inherited) 0 else held_bytes, .has_pooled = held_has_pooled };
    }

    pub fn linkInheritedQsa(tier: *DiskTier, donor: DiskTier.ChunkDonor, entry_id: u64) bool {
        if (vtable.prefixDisk()) |d| return d.link_inherited_qsa(tier, donor, entry_id);
        return false;
    }
};

test "every enabled arch has a valid prefix contract in vtable" {
    for (vtable.all()) |vt| {
        const pref = vt.prefix;
        if (pref.owns_state) {
            try std.testing.expect(pref.reset != null and pref.restore_disk != null and pref.restore_entry != null);
        }
    }
}

test "only an arch whose request state is a checkpoint requires checkpoints" {
    const rows = [_]struct { model_type: []const u8, want: bool }{
        .{ .model_type = "deepseek_v41", .want = true },
        .{ .model_type = "qwen4_exp", .want = false },
        .{ .model_type = "mistral", .want = false },
    };
    for (rows) |r| {
        if (meta.ofModelType(r.model_type) == null and model.isServedArch(r.model_type)) continue;
        var config = model.ModelConfig{ .model_type = r.model_type };
        try std.testing.expectEqual(r.want, checkpointsRequired(&config));
    }
}
