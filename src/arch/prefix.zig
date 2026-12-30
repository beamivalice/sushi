//! Prefix-cache dispatch over the arch seam via `arch/vtable.zig` (zero `registry.zig`).
//! `State` and `CacheState` are type-erased handles (`handles.PrefixState`, `handles.PrefixCacheState`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const prefix_aux_mod = @import("prefix_aux.zig");
const traits_mod = @import("traits.zig");
const vtable = @import("vtable.zig");
const pc = @import("../prefix_cache_client.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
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
    vtable.get(s.tag).prefix.state.?.reset(s.ptr);
}

pub fn stateDigest(s: State, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !void {
    if (vtable.get(s.tag).prefix.state) |ops| try ops.state_digest(s.ptr, h, st).unwrap();
}

pub fn headDigest(xfm: *trunk.Trunk, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !bool {
    const f = vtable.get(xfm.arch).prefix.head_digest orelse return false;
    try f(xfm.toOpaque(), h, st).unwrap();
    return true;
}

pub fn liveVariant(s: State) bool {
    if (vtable.get(s.tag).prefix.state) |ops| if (ops.live_variant) |f| return f(s.ptr);
    return false;
}

pub fn checkLent(s: State) !void {
    if (vtable.get(s.tag).prefix.state) |ops| if (ops.check_lent) |f| try f(s.ptr).unwrap();
}

pub fn handover(hc: *pc.HotPrefixCache, s: State, st: mlx.mlx_stream) void {
    if (vtable.get(s.tag).prefix.state) |ops| if (ops.handover) |f| f(hc.toOpaque(), s.ptr, st);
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
    const ops = vtable.get(s.tag).prefix.state orelse return null;
    const f = ops.rollback_live orelse return null;
    return f(hc.toOpaque(), s.ptr, target_cache, target_moe_seq_offset, st, prompt_ids, has_tools, media_limits, ram_match);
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
    const ops = vtable.get(s.tag).prefix.state.?;
    if (ops.plan_disk_restore) |f| {
        if (stepped) return f(hc.toOpaque(), d.toOpaque(), s.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
    }
    return ops.restore_disk(hc.toOpaque(), d.toOpaque(), s.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits, st);
}

pub fn restoreEntry(hc: *pc.HotPrefixCache, s: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return vtable.get(s.tag).prefix.state.?.restore_entry(hc.toOpaque(), s.ptr, e.toOpaque(), restore_cap, prompt_ids).unwrap();
}

pub fn ownsState(config: *const model.ModelConfig) bool {
    const tag = meta.ofModelType(config.model_type) orelse return false;
    const vt = vtable.getOpt(tag) orelse return false;
    return vt.prefix.ownsState();
}

pub fn ssdFirstActive(config: *const model.ModelConfig, has_disk: bool, ram_enabled: bool) bool {
    return pc.ssdFirstActive(config.ssdFirstCapable(), config.kv_offload_active, has_disk, ram_enabled);
}

pub fn shouldUse(config: *const model.ModelConfig, enable_ssm_checkpoints: bool) bool {
    return pc.HotPrefixCache.shouldUse(checkpointsRequired(config), config.full_attention_interval > 0, enable_ssm_checkpoints);
}

pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    return prefix_aux_mod.checkpointsRequired(config);
}

pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    if (vtable.get(xfm.arch).prefix.restore_point_model) |f| return f(xfm.toOpaque());
    return false;
}

pub const RamBacking = traits_mod.RamBacking;

pub fn ramBacking(xfm: *trunk.Trunk) RamBacking {
    if (vtable.get(xfm.arch).prefix.ram_backing) |f| return f(xfm.toOpaque());
    return .snapshots;
}

pub fn parkedSeatBytes(xfm: *trunk.Trunk, seat_idx: usize) ?u64 {
    if (vtable.get(xfm.arch).prefix.parked_seat_bytes) |f| return f(xfm.toOpaque(), seat_idx);
    return null;
}

pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?trunk.SSMCheckpoint {
    if (vtable.get(xfm.arch).prefix.capture_checkpoint) |f| return try f(allocator, xfm.toOpaque(), ctx, pos, to_ssd).unwrap();
    return null;
}

/// True when `borrowCheckpoint` can return a usable view or snapshot for `cp`.
pub fn canBorrowCheckpoint(xfm: *const trunk.Trunk, cp: *const trunk.SSMCheckpoint) bool {
    if (!cp.isReleased() and (!cp.lean or cp.tp_snap_id != 0)) return true;
    return vtable.get(xfm.arch).prefix.borrow_checkpoint != null;
}

/// The caller drops the point before the source request can advance again.
pub fn borrowCheckpoint(a: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, cp: *const trunk.SSMCheckpoint) !?trunk.SSMCheckpoint {
    if (cp.lean or cp.isReleased()) {
        const lend = vtable.get(xfm.arch).prefix.borrow_checkpoint orelse return null;
        return try lend(a, xfm.toOpaque(), ctx, cp).unwrap();
    }
    var points = [_]trunk.SSMCheckpoint{try trunk.shareSsmCheckpoint(a, cp)};
    errdefer points[0].deinit(a);
    if (ctx.ssm_entries) |entries| try aux.attachQsaHistoryToLatest(&points, entries, xfm.s);
    return points[0];
}

pub fn rowCaps(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, into: *@FieldType(trunk.Room, "rows")) !void {
    if (vtable.get(xfm.arch).prefix.row_caps) |f| try f(xfm.toOpaque(), ctx, into).unwrap();
}

pub fn bindRows(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, end: usize) !void {
    if (vtable.get(xfm.arch).prefix.bind_rows) |f| try f(xfm.toOpaque(), ctx, end).unwrap();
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

pub const LeanPoints = prefix_aux_mod.LeanPoints;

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
    if (vtable.get(tag).prefix.set_disk_grown_spec) |f| try f(allocator, config, tier.toOpaque()).unwrap();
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
        f(xfm.toOpaque(), cache, mtp_cache, mtp_pos, tier.toOpaque(), entry_id, limit_pos, s);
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
        return try f(xfm.toOpaque(), cache, ssm_entries, mtp_cache, tier.toOpaque(), entry_id, restored_tokens, mtp_tokens, s).unwrap();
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
    if (vtable.get(xfm.arch).prefix.disk_layout_key) |f| return f(allocator, config, model_dir, xfm.toOpaque()).unwrap();
    return null;
}

pub fn adoptSpecHead(xfm: *trunk.Trunk, plan: pc.SpecAdopt, snap: *const pc.SpecSnap, base_pos: *usize) ?usize {
    if (vtable.get(xfm.arch).prefix.adopt_spec_head) |f| return f(xfm.toOpaque(), plan, snap.toOpaqueConst(), base_pos);
    return null;
}

/// Runtime-dispatched SSM entry accelerators (QSA history buffers, GDN replay).
pub const aux = prefix_aux_mod;

/// Runtime-dispatched QSA-history section of an SSD record.
pub const disk = prefix_aux_mod.disk;

test "every enabled arch has a valid prefix contract in vtable" {
    for (vtable.all()) |vt| {
        const pref = vt.prefix;
        const pe = vtable.prefixEntryOf(vt);
        try std.testing.expectEqual(pref.ownsState(), pe.reset != null);
        try std.testing.expectEqual(pref.ownsState(), pe.restore_disk != null);
        try std.testing.expectEqual(pref.ownsState(), pe.restore_entry != null);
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
