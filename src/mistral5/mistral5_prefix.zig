//! Detached checkpoints. GDP needs full state, attention only the committed row prefixes.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const vt = @import("../safetensors.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache_client.zig");
const disk = @import("../kv_disk_client.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const m5_tp = @import("mistral5_tp.zig");
const types = @import("mistral5_types.zig");
const native = @import("mistral5_state.zig");
const tp = @import("../tp_types.zig");
const Allocator = std.mem.Allocator;
const Checkpoint = trunk.SSMCheckpoint;
const Hash = std.crypto.hash.sha2.Sha256;
pub const State = *native.Request;

pub fn checkpointsRequired(_: *const @import("../model.zig").ModelConfig) bool {
    return true;
}
pub const checkpoint_stride: usize = 4096;

pub fn requestCheckpointStride() usize {
    return checkpoint_stride;
}

pub fn requestCaptureStride() usize {
    return checkpoint_stride;
}

pub fn requestCaptureBackoff(_: u32, _: usize, _: usize) usize {
    return 0;
}

pub fn requestChunkEnd(pos: usize, prefix_len: usize, default_chunk: usize, grid: usize, offset: usize, _: bool) usize {
    const step = @min(prefix_len - pos, @max(default_chunk, 1));
    if (grid == 0) return pos + step;
    const next_grid = ((pos + offset) / grid + 1) * grid - offset;
    return @min(pos + step, next_grid);
}

/// Scopes `engine.budgetWide` to a single live GPU allocation or wide forward at the live headroom
/// and always lifts it on exit (`defer`), so `bindRows`, `captureCheckpoint`, and `forwardPrefillRows`
/// neither stack new allocations on top of an earlier wide chunk's in-flight `pool_free` nor leak a stale cap.
pub const ScopedLiveCap = struct {
    slot: *api.engine.BudgetSlot,
    armed: bool = false,

    pub fn enter(xfm: *trunk.Trunk, s: api.Stream, arm: bool) !ScopedLiveCap {
        const live = api.streamIsGpu(s) and !api.core_mod.dryOn();
        var self: ScopedLiveCap = .{ .slot = &xfm.cooler_budget, .armed = arm and live and !xfm.cooler_budget.wide };
        errdefer self.end();
        if (self.armed) {
            const room = @import("../billing/policy.zig").headroomNow(&xfm.config, 0).bound();
            try api.engine.budgetWide(self.slot, room);
        } else if (!arm and live and self.slot.wide) {
            api.engine.liftWide(self.slot, std.math.maxInt(u64)) catch {};
        }
        return self;
    }

    pub fn end(self: ScopedLiveCap) void {
        if (!self.armed) return;
        api.engine.liftWide(self.slot, std.math.maxInt(u64)) catch {};
    }
};

/// Reserves the request's rows before its first chunk is priced: the live headroom then holds them.
pub fn bindRows(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, end: usize) !void {
    if (end == 0) return;
    const m = try fwd_call.of(xfm);
    const r = fwd_call.modelRequest(m, ctx);
    const s = fwd_call.modelStream(m);
    const scope = api.enter(s);
    defer scope.end();
    if (ctx.cache.step == 0) {
        if (r.cache.pos != 0 or r.verify != null or r.hidden.ctx != null) r.reset() else r.cache.reset();
    }
    if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
    try fwd_call.modelEnsureOffload(m, r);
    const target = types.reserveGoal(ctx.cache.step, 0, r.limit, end);
    const will_reserve = target > r.cache.capacity or r.cache.offload_kv != (r.offload_rt != null);
    const cap = try ScopedLiveCap.enter(xfm, s, will_reserve);
    defer cap.end();
    try r.reserve(target);
    r.end_tokens = end;
}

/// Grows `r` to its stepped goal for `needed` rows under a live headroom cap only when growth
/// or an offload-layout transition is actually needed.
pub fn reserveForStep(xfm: *trunk.Trunk, m: *fwd_call.ModelOpaque, r: *native.Request, needed: usize) !void {
    try fwd_call.modelEnsureOffload(m, r);
    const target = r.reserveGoal(needed, r.end_tokens);
    const will_reserve = target > r.cache.capacity or r.cache.offload_kv != (r.offload_rt != null);
    if (!will_reserve) return;
    const cap = try ScopedLiveCap.enter(xfm, fwd_call.modelStream(m), true);
    defer cap.end();
    try r.reserve(target);
}

/// Reports the request's reserved attention-row capacity in `into[0]` so `chunkGrowthBytes`
/// sees rows `bindRows` already reserved.
pub fn rowCaps(_: *trunk.Trunk, ctx: *const trunk.ForwardCtx, into: *@FieldType(trunk.Room, "rows")) !void {
    const r = native.requestOf(ctx) orelse return;
    into[0] = @intCast(@min(r.cache.capacity, std.math.maxInt(u32)));
}

// A detached point includes all historical rows. A prefill keeps one plus the incoming replacement.
pub fn checkpointMax(_: u32) u32 {
    return 1;
}

/// Points one RAM entry keeps: the newest with the rows, the older ones lean (`leanPoints`).
pub const entry_checkpoint_cap: u32 = @import("mistral5_bill.zig").entry_checkpoint_cap;

pub fn entryCheckpointMax(global: u32) u32 {
    return @import("../arch/prefix_controller.zig").checkpointMaxCap(entry_checkpoint_cap, global);
}

fn holdsRows(cp: *const Checkpoint) bool {
    return !cp.lean and !cp.isReleased() and cp.layers.len > 0;
}

/// Drops a checkpoint's growing DSA KV/index rows, keeping its fixed GDP state and MTP handover.
/// Returns true if `cp` transitioned from full to lean.
pub fn leanCheckpoint(cp: *Checkpoint) bool {
    if (!holdsRows(cp)) return false;
    for (cp.layers) |*l| {
        if (l.ssm_state.ctx == null or api.dtype(l.ssm_state) != .uint8) continue;
        for ([_]*api.Arr{ &l.conv_state, &l.ssm_state }) |arr| {
            if (arr.ctx != null) api.free(arr.*);
            arr.* = api.none;
        }
        l.initialized = false;
    }
    cp.lean = true;
    return true;
}

fn cpSnapId(cp: *const Checkpoint) tp.EpochedSnapId {
    return .{
        .epoch = tp.TpSessionEpoch.fromRaw(cp.tp_snap_epoch),
        .id = cp.tp_snap_id,
    };
}

/// A point's rows are a prefix of every later point's on the same tokens, so an entry holds them once: every
/// point below the newest row holder drops its attention rows and keeps the fixed GDP state and handover.
pub fn leanPoints(cps: []Checkpoint) void {
    var i = cps.len;
    while (i > 0 and !holdsRows(&cps[i - 1])) i -= 1;
    for (cps[0..i -| 1]) |*cp| {
        if (!leanCheckpoint(cp)) continue;
        const snap = cpSnapId(cp);
        if (snap.isValid()) m5_tp.onSnapLean(snap);
    }
}

pub const disk_checkpoint_cap: u32 = @import("../arch/prefix_controller.zig").default_disk_checkpoint_cap;

pub fn setDiskGrownSpec(allocator: Allocator, config: *const @import("../model.zig").ModelConfig, d: *disk.DiskTier) !void {
    d.points_hold_state = true;
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return;
    const bill = @import("mistral5_bill.zig");
    const mtp_on = config.stream_mtp_head and c.mtp != null;
    const offloaded_layers = bill.pageGeometryFor(c, mtp_on).offloaded_layers;
    d.kvp_required = config.kv_offload_active and offloaded_layers > 0;
    try setRowSpan(allocator, c, d, @intCast(checkpoint_stride));
}

pub fn setRowSpan(allocator: Allocator, c: *const @import("mistral5_config.zig").Config, d: *disk.DiskTier, span: u32) !void {
    const gdp_n: usize = c.num_gdp_blocks;
    const dsa_n: usize = c.num_dsa_blocks;
    const divs = try allocator.alloc(u32, gdp_n + dsa_n);
    defer allocator.free(divs);
    @memset(divs[0..gdp_n], 0);
    @memset(divs[gdp_n..], 1);
    // Only trunk rows fill every span. MTP trails by one row, so its index stays in each point.
    const bill = @import("mistral5_bill.zig");
    const row_bytes = if (d.kvp_required) bill.indexBytesPerToken(c, false) else bill.kvBytesPerToken(c);
    try d.setGrownSpec(span, divs, row_bytes);
}

pub const checkpointReserve = @import("mistral5_bill.zig").checkpointReserve;

pub fn restorePointModel(_: *trunk.Trunk) bool {
    return true;
}
pub fn reset(r: State) void {
    r.reset();
}

fn count(r: State) usize {
    return @as(usize, r.spec.gdp_count) + r.spec.dsa_count + @as(usize, @intFromBool(r.mtp_enabled));
}

fn committed(pos: usize, i: usize, dsa_count: usize) usize {
    return if (i == dsa_count) pos -| 1 else pos;
}

fn captureRows(a: api.Arr, n: usize) !api.Arr {
    const view = try types.rows(a, 0, n);
    defer api.free(view);
    return api.copyOwned(view);
}

fn takeOrCopyRows(src: *api.Arr, n: usize, donate: bool) !api.Arr {
    const actual: usize = @intCast(api.getShape(src.*)[0]);
    if (donate and n == actual) {
        const owned = src.*;
        src.* = api.none;
        return owned;
    }
    const copied = try captureRows(src.*, n);
    if (donate) {
        api.free(src.*);
        src.* = api.none;
    }
    return copied;
}

/// Captures only fixed GDP state + MTP handover hidden (`cp.lean = true` when DSA layers exist),
/// avoiding duplicating `r.cache`'s append-only DSA rows while the request stays live.
pub fn captureLeanRequest(a: Allocator, r: State, pos: usize) !Checkpoint {
    if (pos == 0 or r.cache.pos != pos or r.verify != null) return error.Mistral5CachePositionMismatch;
    if (r.mtp_enabled and r.hidden.ctx == null) return error.Mistral5CheckpointMismatch;
    const gdp_n: usize = r.spec.gdp_count;
    var cp: Checkpoint = .{
        .pos = pos,
        .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, count(r)),
        .lean = r.spec.dsa_count > 0 or r.mtp_enabled,
    };
    @memset(cp.layers, .{ .conv_state = api.none, .ssm_state = api.none, .initialized = false });
    errdefer cp.deinit(a);
    for (r.cache.gdpConst(), cp.layers[0..gdp_n]) |g, *l| {
        if (g.cold) return error.Mistral5ColdLayer;
        l.conv_state = try api.copyOwned(g.hist);
        l.ssm_state = try api.copyOwned(g.state);
        l.initialized = true;
    }
    if (r.mtp_enabled) cp.layers[0].aux_state = try api.retain(r.hidden);
    return cp;
}

/// Attaches DSA KV + index rows from `r.cache` onto a lean checkpoint `cp` (`cp.pos <= r.cache.pos`).
/// When `donate` is true (end-of-request commit), moves full-capacity layers with zero copy or copies
/// and immediately frees each source layer in `r.cache`, then clears `r.cache` buffers so peak memory
/// never spikes to `2x` and `r.cache.residentBytes()` drops to 0.
pub fn attachRowsFromRequest(a: Allocator, r: State, cp: *Checkpoint, include_offloaded_kv: bool, donate: bool) !void {
    if (!cp.lean) return;
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    if (cp.pos == 0 or cp.pos > r.cache.pos or cp.layers.len != count(r) or r.cache.capacity == 0 or
        r.cache.layerCount() != cp.layers.len - gdp_n or r.cache.offload_kv != (r.offload_rt != null))
        return error.Mistral5CachePositionMismatch;
    errdefer {
        for (cp.layers[gdp_n..]) |*l| {
            if (l.conv_state.ctx != null) api.free(l.conv_state);
            if (l.ssm_state.ctx != null) api.free(l.ssm_state);
            l.conv_state = api.none;
            l.ssm_state = api.none;
            l.initialized = false;
        }
        cp.lean = true;
        if (donate) r.cache.releaseBuffersKeepPos();
    }
    for (cp.layers[gdp_n..], 0..) |*l, i| {
        const n = committed(cp.pos, i, dsa_n);
        if (n == 0) continue;
        if (r.offload_rt) |rt| {
            if (include_offloaded_kv) {
                const slot = r.offload_slot orelse return error.InvalidSlot;
                const width: usize = @intCast(r.cache.kvWidth(i));
                const host_buf = try a.alloc(u8, n * width);
                defer a.free(host_buf);
                try fwd_call.offloadReadRowsHost(rt, slot, @intCast(i), n, host_buf);
                l.conv_state = try api.newData(host_buf.ptr, &.{ @intCast(n), @intCast(width) }, .uint8);
            } else {
                l.conv_state = api.none;
            }
        } else {
            l.conv_state = try takeOrCopyRows(&r.cache.dsaSlice()[i].kv, n, donate);
        }
        l.ssm_state = try takeOrCopyRows(&r.cache.dsaSlice()[i].index, n, donate);
        l.initialized = true;
    }
    cp.lean = false;
    if (donate) r.cache.releaseBuffersKeepPos();
}

/// Materializes/donates DSA rows from `r.cache` onto lean checkpoint `cp` right before prefix commit.
pub fn attachRowsForCommit(a: Allocator, xfm: *trunk.Trunk, r: State, cp: *Checkpoint, to_ssd: bool) !void {
    if (!cp.lean) return;
    const m = try fwd_call.of(xfm);
    const s = fwd_call.modelStream(m);
    const scope = api.enter(s);
    defer scope.end();
    const cap = try ScopedLiveCap.enter(xfm, s, true);
    defer cap.end();
    const omit_offloaded_kv = r.offload_rt != null and omitOffloadedKv(&xfm.config, to_ssd);
    try attachRowsFromRequest(a, r, cp, !omit_offloaded_kv, true);
}

/// Temporarily lends zero-copy row views from `r.cache` onto lean checkpoint `cp` for SSD write-through.
/// Caller MUST pair a `true` return with `dropLentRows(cp)` before the next forward mutates `r.cache`.
pub fn lendRowsForWriteThrough(r: State, cp: *Checkpoint) !bool {
    if (!cp.lean) return false;
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    if (cp.pos == 0 or cp.pos > r.cache.pos or cp.layers.len != count(r) or r.cache.capacity == 0 or
        r.cache.layerCount() != cp.layers.len - gdp_n or r.cache.offload_kv != (r.offload_rt != null))
        return error.Mistral5CachePositionMismatch;
    errdefer dropLentRows(cp);
    for (cp.layers[gdp_n..], 0..) |*l, i| {
        const n = committed(cp.pos, i, dsa_n);
        if (n == 0) continue;
        if (r.offload_rt == null) {
            l.conv_state = try types.rows(r.cache.dsaConst()[i].kv, 0, n);
        } else {
            l.conv_state = api.none;
        }
        l.ssm_state = try types.rows(r.cache.dsaConst()[i].index, 0, n);
        l.initialized = true;
    }
    cp.lean = false;
    return true;
}

/// Releases row views lent by `lendRowsForWriteThrough` and restores `cp.lean = true` unless already released.
pub fn dropLentRows(cp: *Checkpoint) void {
    if (cp.isReleased() or cp.layers.len == 0) return;
    for (cp.layers) |*l| {
        const is_u8_conv = l.conv_state.ctx != null and api.dtype(l.conv_state) == .uint8;
        const is_u8_ssm = l.ssm_state.ctx != null and api.dtype(l.ssm_state) == .uint8;
        if (!is_u8_conv and !is_u8_ssm) continue;
        for ([_]*api.Arr{ &l.conv_state, &l.ssm_state }) |arr| {
            if (arr.ctx != null) api.free(arr.*);
            arr.* = api.none;
        }
        l.initialized = false;
    }
    cp.lean = true;
}

pub fn borrowCheckpoint(a: Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, cp: *const Checkpoint) !?Checkpoint {
    if (!cp.lean or cp.isReleased() or cp.tp_snap_id != 0) return null;
    const m = try fwd_call.of(xfm);
    const r = fwd_call.modelRequest(m, ctx);
    if (r.offload_rt != null) return null;
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    var point = try trunk.shareSsmCheckpoint(a, cp);
    errdefer point.deinit(a);
    _ = try lendRowsForWriteThrough(r, &point);
    return point;
}

pub fn captureRequest(a: Allocator, r: State, pos: usize, s: api.Stream) !Checkpoint {
    return captureRequestWithKv(a, r, pos, s, true);
}

/// Captures a checkpoint for SSD persistence under `--kv-offload on`, omitting offloaded KV
/// (which rides the `.kvp` sidecar instead of copying full KV back into RAM).
pub fn captureRequestForDisk(a: Allocator, r: State, pos: usize, s: api.Stream) !Checkpoint {
    return captureRequestWithKv(a, r, pos, s, r.offload_rt == null);
}

pub fn captureRequestWithKv(a: Allocator, r: State, pos: usize, _: api.Stream, include_offloaded_kv: bool) !Checkpoint {
    if (pos == 0 or r.cache.pos != pos or r.verify != null) return error.Mistral5CachePositionMismatch;
    if (r.mtp_enabled and r.hidden.ctx == null) return error.Mistral5CheckpointMismatch;
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    var cp: Checkpoint = .{ .pos = pos, .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, count(r)) };
    @memset(cp.layers, .{ .conv_state = api.none, .ssm_state = api.none, .initialized = false });
    errdefer cp.deinit(a);
    for (r.cache.gdpConst(), cp.layers[0..gdp_n]) |g, *l| {
        if (g.cold) return error.Mistral5ColdLayer;
        l.conv_state = try api.copyOwned(g.hist);
        l.ssm_state = try api.copyOwned(g.state);
        l.initialized = true;
    }
    if (r.mtp_enabled) cp.layers[0].aux_state = try api.retain(r.hidden);
    for (cp.layers[gdp_n..], 0..) |*l, i| {
        const n = committed(pos, i, dsa_n);
        if (n == 0) continue;
        if (r.offload_rt) |rt| {
            if (include_offloaded_kv) {
                const slot = r.offload_slot orelse return error.InvalidSlot;
                const width: usize = @intCast(r.cache.kvWidth(i));
                const host_buf = try a.alloc(u8, n * width);
                defer a.free(host_buf);
                try fwd_call.offloadReadRowsHost(rt, slot, @intCast(i), n, host_buf);
                l.conv_state = try api.newData(host_buf.ptr, &.{ @intCast(n), @intCast(width) }, .uint8);
            } else {
                l.conv_state = api.none;
            }
        } else {
            l.conv_state = try captureRows(r.cache.dsaConst()[i].kv, n);
        }
        l.ssm_state = try captureRows(r.cache.dsaConst()[i].index, n);
        l.initialized = true;
    }
    return cp;
}

pub fn omitOffloadedKv(config: *const @import("../model.zig").ModelConfig, to_ssd: bool) bool {
    return to_ssd or (config.kv_offload_active and !config.prefix_cache.isRamActive());
}

fn diskTierActive(config: *const @import("../model.zig").ModelConfig) bool {
    return @import("../billing/policy.zig").diskAskFor(config).enabled();
}

pub fn captureCheckpoint(a: Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?Checkpoint {
    if (tp.isLost()) return error.TpLost;
    const m = try fwd_call.of(xfm);
    const r = fwd_call.modelRequest(m, ctx);
    const s = fwd_call.modelStream(m);
    const scope = api.enter(s);
    defer scope.end();
    if (r.defer_checkpoint_rows) {
        const cp = try captureLeanRequest(a, r, pos);
        fwd_call.modelBindSidecarSlot(m, @intFromPtr(ctx.cache), r.offload_slot, pos);
        return cp;
    }
    const cap = try ScopedLiveCap.enter(xfm, s, true);
    defer cap.end();
    const omit_offloaded_kv = r.offload_rt != null and omitOffloadedKv(&xfm.config, to_ssd);
    var cp = try captureRequestWithKv(a, r, pos, s, !omit_offloaded_kv);
    errdefer cp.deinit(a);
    fwd_call.modelBindSidecarSlot(m, @intFromPtr(ctx.cache), r.offload_slot, pos);
    if (tp.canLeadLive()) {
        const rid = m5_tp.reqIdOf(m, r);
        if (rid == 0 or r.tp_led) {
            const want_peer_gdp = (to_ssd or diskTierActive(&xfm.config)) and r.spec.gdp_count >= 2 and r.offload_rt == null;
            const taken = try m5_tp.leadSnapTakeWithPeerGdp(m, r, pos, !omit_offloaded_kv, want_peer_gdp);
            cp.tp_snap_id = taken.snap.id;
            cp.tp_snap_epoch = taken.snap.epoch.raw();
            cp.tp_snap_hooks = &m5_tp.snap_hooks;
            if (taken.peer_gdp) |pg| cp.layers[1].aux_state = pg;
        }
    }
    return cp;
}

/// Captures a detached decode-end restore point at the exact committed boundary `pos`.
/// Refuses any request with a pending pipelined forward, open verify, position drift,
/// or missing MTP handover hidden when MTP is active.
pub fn captureDecodeEndPoint(
    a: Allocator,
    xfm: *trunk.Trunk,
    ctx: *const trunk.ForwardCtx,
    trunk_stands_at: ?usize,
    has_pending: bool,
    pos: usize,
    to_ssd: bool,
    out: *std.ArrayList(Checkpoint),
) @import("../mtp_plan.zig").EndPoint {
    const mtp_plan = @import("../mtp_plan.zig");
    if (has_pending) return .serial_finish;
    const m = fwd_call.of(xfm) catch return .failed;
    const r = fwd_call.modelRequest(m, ctx);
    if (r.verify != null or r.cache.pos != ctx.cache.step) return .serial_finish;
    if (!mtp_plan.endPointStands(trunk_stands_at, r.cache.pos, pos)) return .serial_finish;
    if (r.mtp_enabled and r.hidden.ctx == null) return .serial_finish;
    if (out.items.len > 0 and out.items[out.items.len - 1].pos >= pos) return .taken;
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    const had_error = mlx.errorPending();
    const cp = (captureCheckpoint(a, xfm, ctx, pos, to_ssd) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("[prefix] decode-end restore point at {d} not taken: {s}\n", .{ pos, mlx.settledErrorName(err) });
        return .failed;
    }) orelse return .failed;
    out.append(a, cp) catch {
        var doomed = cp;
        doomed.deinit(a);
        return .failed;
    };
    // Drop duplicated DSA rows on earlier prefill checkpoints immediately so EOS never retains two full copies.
    leanPoints(out.items);
    return .taken;
}

fn check(x: api.Arr, dt: api.Dtype, shape: []const c_int) !void {
    if (x.ctx == null or api.dtype(x) != dt or !std.mem.eql(c_int, api.getShape(x), shape)) return error.Mistral5CheckpointMismatch;
}

/// The point whose rows `cp` restores with: itself, or for a lean point the first row holder above it.
fn rowHolder(cps: []const Checkpoint, cp: *const Checkpoint) ?*const Checkpoint {
    if (!cp.lean) return cp;
    for (cps) |*later| if (later.pos > cp.pos and holdsRows(later)) return later;
    return null;
}

/// `n` rows of `width` bytes: exactly on the point that owns them, at least on the one a lean point borrows from.
fn checkRows(x: api.Arr, n: usize, width: c_int, borrowed: bool) !void {
    if (x.ctx == null or api.dtype(x) != .uint8) return error.Mistral5CheckpointMismatch;
    const shape = api.getShape(x);
    if (shape.len != 2 or shape[1] != width) return error.Mistral5CheckpointMismatch;
    const have: usize = @intCast(shape[0]);
    if (if (borrowed) have < n else have != n) return error.Mistral5CheckpointMismatch;
}

/// Installs `cp`, its attention rows read from `rows`: `cp` itself, or for a lean point a later row holder.
pub fn install(r: State, cp: *const Checkpoint, rows: *const Checkpoint) !void {
    if (cp.isReleased() or cp.pos == 0 or cp.pos > r.limit or cp.layers.len != count(r) or r.verify != null) return error.Mistral5CheckpointMismatch;
    const borrowed = rows != cp;
    if (borrowed != cp.lean or !holdsRows(rows) or rows.pos < cp.pos or rows.layers.len != cp.layers.len) return error.Mistral5CheckpointMismatch;
    try r.reserve(cp.pos);
    errdefer r.reset();
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    for (r.cache.gdpSlice(), cp.layers[0..gdp_n]) |*g, l| {
        if (!l.initialized) return error.Mistral5CheckpointMismatch;
        try check(l.conv_state, .float32, api.getShape(g.hist));
        try check(l.ssm_state, .float32, api.getShape(g.state));
        try api.copyInto(g.hist, l.conv_state);
        try api.copyInto(g.state, l.ssm_state);
        g.cold = false;
    }
    for (rows.layers[gdp_n..], 0..) |l, i| {
        const n = committed(cp.pos, i, dsa_n);
        if (n == 0) continue;
        if (!l.initialized) return error.Mistral5CheckpointMismatch;
        try checkRows(l.ssm_state, n, native.index_width, borrowed);
        if (r.offload_rt) |rt| {
            if (l.conv_state.ctx != null) {
                try checkRows(l.conv_state, n, r.cache.kvWidth(i), borrowed);
                const slot = r.offload_slot orelse return error.InvalidSlot;
                const raw = try api.data(u8, l.conv_state);
                try fwd_call.offloadWriteRowsHost(rt, slot, @intCast(i), n, raw);
            }
        } else {
            try checkRows(l.conv_state, n, r.cache.kvWidth(i), borrowed);
            try types.copyRows(r.cache.dsaSlice()[i].kv, l.conv_state, n);
        }
        try types.copyRows(r.cache.dsaSlice()[i].index, l.ssm_state, n);
    }
    if (r.mtp_enabled) {
        try check(cp.layers[0].aux_state, .bfloat16, &.{ 1, @intCast(r.dim) });
        try api.set(&r.hidden, cp.layers[0].aux_state);
    }
    r.cache.pos = cp.pos;
}

pub fn restoreEntry(_: *pc.HotPrefixCache, r: State, e: *pc.Entry, cap: usize, prompt: []const u32) !usize {
    if (tp.isLost()) return error.TpLost;
    const tp_live = tp.on();
    if (tp_live and !tp.canLeadLive()) return 0;
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, @min(cap, prompt.len)) orelse return 0;
    if (cp.isReleased()) return 0;
    const rows = rowHolder(cps, cp) orelse return 0;
    const cp_snap = cpSnapId(cp);
    const rows_snap = cpSnapId(rows);
    if (tp_live) {
        const cur_epoch = tp.sessionEpoch();
        if (!cp_snap.matches(cur_epoch) or !rows_snap.matches(cur_epoch)) return 0;
        if (!m5_tp.canRestoreSnap(cp_snap, rows_snap)) return 0;
    }
    if (r.offload_rt != null) {
        const gdp_n: usize = r.spec.gdp_count;
        const dsa_n: usize = r.spec.dsa_count;
        for (rows.layers[gdp_n..], 0..) |l, i| {
            if (committed(cp.pos, i, dsa_n) > 0 and l.conv_state.ctx == null) return 0;
        }
    }
    try install(r, cp, rows);
    if (tp_live) {
        errdefer r.reset();
        try m5_tp.leadSnapRestore(r, cp_snap, rows_snap);
    }
    return cp.pos;
}

const DiskInto = struct {
    r: State,
    pos: usize,
    kvp_required: bool = false,
    allocator: ?Allocator = null,
    peer_gdp_expected: usize = 0,
    peer_gdp: ?[]u8 = null,
    gdp_hist: [native.max_gdp]bool = @splat(false),
    gdp_state: [native.max_gdp]bool = @splat(false),
    dsa_kv: [native.max_dsa + 1]usize = @splat(0),
    dsa_idx: [native.max_dsa + 1]usize = @splat(0),
    got_hidden: bool = false,
    got_peer_gdp: bool = false,
    failed: ?anyerror = null,

    fn deinitPeerGdp(self: *DiskInto) void {
        if (self.peer_gdp) |buf| {
            if (self.allocator) |a| a.free(buf);
            self.peer_gdp = null;
        }
    }

    fn fail(self: *DiskInto, e: anyerror) anyerror {
        self.failed = e;
        return e;
    }

    fn matches(arr: api.Arr, dt: api.Dtype, t: vt.Named) bool {
        return t.dtype == dt and std.mem.eql(c_int, t.shape, api.getShape(arr));
    }

    fn dest(ctx: *anyopaque, li: usize, field: u8, row: usize, t: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("../err_name.zig").CResult {
        const self: *DiskInto = @ptrCast(@alignCast(ctx));
        if (field > 1) return .fail(self.fail(error.Mistral5CheckpointMismatch));
        const res = destInner(ctx, li, @intCast(field), row, t.*) catch |e| return .fail(e);
        if (res) |slice| {
            out_ptr.* = slice.ptr;
            out_len.* = slice.len;
        } else {
            out_ptr.* = null;
            out_len.* = 0;
        }
        return .success();
    }

    fn destInner(ctx: *anyopaque, li: usize, field: u1, row: usize, t: vt.Named) anyerror!?[]u8 {
        const self: *DiskInto = @ptrCast(@alignCast(ctx));
        const r = self.r;
        const gdp_n: usize = r.spec.gdp_count;
        const dsa_n: usize = r.spec.dsa_count;
        if (li < gdp_n) {
            if (row != 0) return self.fail(error.Mistral5CheckpointMismatch);
            const g = &r.cache.gdpSlice()[li];
            const dst = if (field == 0) g.hist else g.state;
            if (!matches(dst, .float32, t)) return self.fail(error.Mistral5CheckpointMismatch);
            if (field == 0) self.gdp_hist[li] = true else self.gdp_state[li] = true;
            return api.core_mod.hostBytes(api.core_mod.of(dst)) catch |e| return self.fail(e);
        }
        const dsa_i = li - gdp_n;
        if (dsa_i >= r.cache.layerCount()) return self.fail(error.Mistral5CheckpointMismatch);
        if (field == 0 and self.kvp_required) return self.fail(error.Mistral5CheckpointMismatch);
        if (t.dtype != .uint8 or t.shape.len != 2 or t.shape[0] < 0) return self.fail(error.Mistral5CheckpointMismatch);
        const width: usize = @intCast(if (field == 0) r.cache.kvWidth(dsa_i) else native.index_width);
        if (t.shape[1] != @as(c_int, @intCast(width))) return self.fail(error.Mistral5CheckpointMismatch);
        const rows_n: usize = @intCast(t.shape[0]);
        if (rows_n == 0) return null;
        const expected_n = committed(self.pos, dsa_i, dsa_n);
        if (row > expected_n or rows_n > expected_n - row) return self.fail(error.Mistral5CheckpointMismatch);
        const dst = if (field == 0) r.cache.dsaSlice()[dsa_i].kv else r.cache.dsaSlice()[dsa_i].index;
        const raw = api.core_mod.hostBytes(api.core_mod.of(dst)) catch |e| return self.fail(e);
        const byte_off = row * width;
        const byte_len = rows_n * width;
        if (byte_off + byte_len > raw.len) return self.fail(error.Mistral5CheckpointMismatch);
        if (field == 0) self.dsa_kv[dsa_i] += rows_n else self.dsa_idx[dsa_i] += rows_n;
        return raw[byte_off..][0..byte_len];
    }

    fn auxDest(ctx: *anyopaque, li: usize, t: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("../err_name.zig").CResult {
        const res = auxDestInner(ctx, li, t.*) catch |e| return .fail(e);
        if (res) |slice| {
            out_ptr.* = slice.ptr;
            out_len.* = slice.len;
        } else {
            out_ptr.* = null;
            out_len.* = 0;
        }
        return .success();
    }

    fn auxDestInner(ctx: *anyopaque, li: usize, t: vt.Named) anyerror!?[]u8 {
        const self: *DiskInto = @ptrCast(@alignCast(ctx));
        const r = self.r;
        if (li == 1 and self.peer_gdp_expected > 0) {
            if (self.got_peer_gdp or t.dtype != .uint8 or t.shape.len != 1 or t.shape[0] != @as(c_int, @intCast(self.peer_gdp_expected)))
                return self.fail(error.Mistral5CheckpointMismatch);
            const a = self.allocator orelse return self.fail(error.Mistral5CheckpointMismatch);
            const buf = a.alloc(u8, self.peer_gdp_expected) catch |e| return self.fail(e);
            self.peer_gdp = buf;
            self.got_peer_gdp = true;
            return buf;
        }
        if (li != 0 or !r.mtp_enabled or r.hidden.ctx == null) return self.fail(error.Mistral5CheckpointMismatch);
        if (!matches(r.hidden, .bfloat16, t)) return self.fail(error.Mistral5CheckpointMismatch);
        self.got_hidden = true;
        return api.core_mod.hostBytes(api.core_mod.of(r.hidden)) catch |e| return self.fail(e);
    }

    fn validate(self: *const DiskInto) !void {
        const r = self.r;
        const gdp_n: usize = r.spec.gdp_count;
        const dsa_n: usize = r.spec.dsa_count;
        for (0..gdp_n) |i| {
            if (!self.gdp_hist[i] or !self.gdp_state[i]) return error.Mistral5CheckpointMismatch;
        }
        for (0..r.cache.layerCount()) |i| {
            const expected_n = committed(self.pos, i, dsa_n);
            if ((!self.kvp_required and self.dsa_kv[i] != expected_n) or self.dsa_idx[i] != expected_n) return error.Mistral5CheckpointMismatch;
        }
        if (r.mtp_enabled and !self.got_hidden) return error.Mistral5CheckpointMismatch;
        if (self.peer_gdp_expected > 0 and !self.got_peer_gdp) return error.Mistral5CheckpointMismatch;
    }
};

pub fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) void {
    const tier: *disk.DiskTier = @ptrCast(@alignCast(ctx.?));
    tier.unpinKvpEntry(entry_id);
}

fn fillRowCounts(n_trunk: usize, mtp_on: bool, pos: usize, out: *[types.max_dsa_layers]usize) []const usize {
    const total = n_trunk + @as(usize, @intFromBool(mtp_on));
    for (0..n_trunk) |i| out[i] = pos;
    if (mtp_on) out[n_trunk] = pos -| 1;
    return out[0..total];
}

fn restoreOffloadKvp(r: State, tier: *disk.DiskTier, entry_id: u64, pos: usize) !void {
    const rt = r.offload_rt orelse return;
    const slot = try r.attachOffload(rt);
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try tier.kvpDirPath(&dir_buf);
    try tier.pinKvpEntry(entry_id);
    var pin_owned = true;
    errdefer if (pin_owned) tier.unpinKvpEntry(entry_id);
    const info = fwd_call.offloadSlotInfo(rt, slot);
    var counts: [types.max_dsa_layers]usize = @splat(0);
    const slice = fillRowCounts(info.n_trunk, info.mtp_enabled, pos, &counts);
    const attached_base = try fwd_call.offloadRestoreSlotFromKvp(rt, slot, kvp_dir, entry_id, slice);
    if (attached_base) {
        fwd_call.offloadSetKvpPin(rt, slot, tier, entry_id);
        pin_owned = false;
        fwd_call.offloadWarmPrefillTail(rt, slot, pos, pos -| 1);
    } else {
        tier.unpinKvpEntry(entry_id);
        pin_owned = false;
    }
    r.last_kvp_restored_entry = entry_id;
}

/// Arch prefix-seam hook (`arch/prefix.zig:commitKvOffloadSidecar`): streams the request's offloaded
/// DSA KV pages into `<tier.root>/kvp/e<entry_id>.kvp` and registers it with `DiskTier`.
pub fn commitKvOffloadSidecar(
    xfm: *trunk.Trunk,
    kv: *trunk.KVCache,
    _: ?*const trunk.KVCache,
    _: usize,
    tier: *disk.DiskTier,
    entry_id: u64,
    limit_pos: usize,
    _: api.Stream,
) void {
    const m = fwd_call.of(xfm) catch return;
    const rt = fwd_call.modelKvOffload(m) orelse return;
    const bound = fwd_call.modelLookupSidecarSlot(m, @intFromPtr(kv));
    const own = fwd_call.modelOwn(m);
    const slot = bound orelse blk: {
        if (kv != &xfm.cache) return;
        break :blk own.offload_slot orelse return;
    };
    const raw_pos = if (limit_pos > 0) limit_pos else if (bound != null) fwd_call.modelSidecarCapturedPos(m, slot) else own.cache.pos;
    const pos = for (tier.entries.items) |*e| {
        if (e.id == entry_id) break @min(raw_pos, @as(usize, e.kv_len));
    } else raw_pos;
    const info = fwd_call.offloadSlotInfo(rt, slot);
    if (pos == 0 or !info.active) return;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = tier.kvpDirPath(&dir_buf) catch return;
    var counts: [types.max_dsa_layers]usize = @splat(0);
    const slice = fillRowCounts(info.n_trunk, info.mtp_enabled, pos, &counts);
    const wrote = fwd_call.offloadSnapshotSlotToKvp(rt, slot, kvp_dir, entry_id, slice) catch |err| {
        log.warn("[mistral5-prefix] .kvp sidecar e{d} snapshot failed: {s}\n", .{ entry_id, @errorName(err) });
        return;
    };
    if (!wrote) return;
    tier.adoptSealedKvp(entry_id, null, 0, 0) catch |err| {
        log.warn("[mistral5-prefix] .kvp sidecar e{d} adopt failed: {s}\n", .{ entry_id, @errorName(err) });
        tier.dropUnadoptedKvp(entry_id);
    };
}

/// Arch prefix-seam hook (`arch/prefix.zig:restoreKvOffloadSidecar`): verifies the inline `.kvp`
/// restore performed by `planDiskRestore`/`restoreDisk`, or restores directly when invoked standalone.
pub fn restoreKvOffloadSidecar(
    xfm: *trunk.Trunk,
    kv: *trunk.KVCache,
    _: ?[]trunk.SSMCacheEntry,
    _: ?*trunk.KVCache,
    tier: *disk.DiskTier,
    entry_id: u64,
    restored_tokens: usize,
    _: usize,
    _: api.Stream,
) !bool {
    const m = fwd_call.of(xfm) catch return false;
    const rt = fwd_call.modelKvOffload(m) orelse return false;
    const binding = fwd_call.modelRestoreBinding(m, @intFromPtr(kv)) orelse return false;
    const r = binding.request orelse {
        const matched = entry_id != 0 and binding.entry_id == entry_id;
        binding.* = .{};
        return matched;
    };
    if (r.last_kvp_restored_entry == entry_id and entry_id != 0) {
        r.last_kvp_restored_entry = 0;
        return true;
    }
    if (restored_tokens == 0) return false;
    r.offload_rt = rt;
    try restoreOffloadKvp(r, tier, entry_id, restored_tokens);
    r.last_kvp_restored_entry = 0;
    return true;
}

fn poisonDiskEntry(d: *disk.DiskTier, entry_id: u64, err: anyerror, refusals: u64) void {
    for (d.entries.items, 0..) |*e, idx| if (e.id == entry_id) {
        pc.HotPrefixCache.poisonUnreadable(d, idx, err, refusals);
        break;
    };
}

fn failDiskRestore(d: *disk.DiskTier, r: State, target: *trunk.KVCache, old_step: usize, entry_id: u64, err: anyerror, refusals: u64, had_error: bool) void {
    if (err != error.Cancelled) {
        log.warn("[mistral5-prefix] SSD restore e{d} failed ({s}); falling back cold\n", .{ entry_id, @errorName(err) });
        poisonDiskEntry(d, entry_id, err, refusals);
    }
    target.step = old_step;
    r.deinit();
    mlx.dropLatchedErrorUnless(had_error);
}

const DiskJob = struct {
    hc: *pc.HotPrefixCache,
    d: *disk.DiskTier,
    r: State,
    target: *trunk.KVCache,
    old_step: usize,
    entry_id: u64,
    s: api.Stream,
    into: DiskInto,
    point: *disk.DiskTier.PointJob,

    fn step(ctx: *anyopaque, max_bytes: u64, more_out: *bool) callconv(.c) @import("../err_name.zig").CResult {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        more_out.* = job.point.step(max_bytes) catch |e| return .fail(e);
        return .success();
    }

    fn finish(ctx: *anyopaque, failed: @import("../err_name.zig").CResult, out: *pc.LookupResult) callconv(.c) bool {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        defer job.hc.allocator.destroy(job);
        defer job.into.deinitPeerGdp();
        defer job.point.deinit();
        const scope = api.enter(job.s);
        defer scope.end();
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const had_error = mlx.errorPending();
        const refusals = mlx.memoryRefusals();
        const err = blk: {
            failed.unwrap() catch |e| break :blk e;
            job.d.endPoint(job.point, job.target, job.s) catch |e| break :blk e;
            job.into.validate() catch |e| break :blk e;
            if (job.d.kvp_required) {
                if (job.r.offload_rt == null) break :blk error.Mistral5CheckpointMismatch;
                restoreOffloadKvp(job.r, job.d, job.entry_id, job.point.pointPos()) catch |e| break :blk e;
            }
            for (job.r.cache.gdpSlice()) |*g| g.cold = false;
            job.r.cache.pos = job.point.pointPos();
            if (job.into.peer_gdp) |pg| {
                m5_tp.leadDiskRestore(job.r, job.point.pointPos(), pg) catch |e| break :blk e;
            }
            job.target.step = job.point.pointPos();
            job.hc.last_restored_disk_id = job.entry_id;
            out.* = .{
                .matched = job.point.pointPos(),
                .full_match = false,
                .slot_owned = true,
                .disk_restore = .{ .id = job.entry_id, .rows = job.point.pointPos() },
            };
            return true;
        };
        failDiskRestore(job.d, job.r, job.target, job.old_step, job.entry_id, err, refusals, had_error);
        return false;
    }
};

pub fn planDiskRestore(
    hc: *pc.HotPrefixCache,
    d: *disk.DiskTier,
    r: State,
    target: *trunk.KVCache,
    ram: usize,
    ids: []const u32,
    tools: bool,
    media: disk.MediaLimits,
) ?pc.LookupResult {
    if (tp.isLost()) return null;
    const tp_live = tp.on();
    if (tp_live and (!tp.canLeadLive() or d.kvp_required or r.offload_rt != null or r.spec.gdp_count < 2)) return null;
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    if (r.verify != null or match.cp == 0 or match.cp > r.limit) return null;
    if (d.kvp_required and r.offload_rt == null) return null;
    const s = d.arrays_on orelse hc.arrays_on orelse api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const had_error = mlx.errorPending();
    const refusals = mlx.memoryRefusals();
    const entry_id = d.entries.items[match.idx].id;
    const old_step = target.step;

    const job = hc.allocator.create(DiskJob) catch |err| {
        failDiskRestore(d, r, target, old_step, entry_id, err, refusals, had_error);
        return null;
    };
    const peer_gdp_expected: usize = if (tp_live) (@as(usize, tp.effSize()) - 1) * @as(usize, @intCast(r.spec.fixedBytes())) else 0;
    job.* = .{
        .hc = hc,
        .d = d,
        .r = r,
        .target = target,
        .old_step = old_step,
        .entry_id = entry_id,
        .s = s,
        .into = .{
            .r = r,
            .pos = match.cp,
            .kvp_required = d.kvp_required,
            .allocator = hc.allocator,
            .peer_gdp_expected = peer_gdp_expected,
        },
        .point = undefined,
    };
    r.reset();
    if (r.cache.capacity > 0) api.core_mod.close();
    r.reserve(match.cp) catch |err| {
        failDiskRestore(d, r, target, old_step, entry_id, err, refusals, had_error);
        hc.allocator.destroy(job);
        return null;
    };
    if (r.mtp_enabled) {
        r.hidden = api.core_mod.handle(api.ops_mod.reserve(&.{ 1, @intCast(r.dim) }, .bfloat16) catch |err| {
            failDiskRestore(d, r, target, old_step, entry_id, err, refusals, had_error);
            hc.allocator.destroy(job);
            return null;
        });
    }
    const sink: disk.DiskTier.PointSink = .{ .ctx = &job.into, .dest = DiskInto.dest, .aux_dest = DiskInto.auxDest };
    job.point = d.beginPoint(match.idx, match.cp, count(r), sink, s) catch |err| {
        failDiskRestore(d, r, target, old_step, entry_id, job.into.failed orelse err, refusals, had_error);
        job.into.deinitPeerGdp();
        hc.allocator.destroy(job);
        return null;
    };
    hc.pending_restore = .{ .ctx = job, .step = DiskJob.step, .finish = DiskJob.finish };
    return .{ .matched = 0, .full_match = false, .pending = true };
}

pub fn restoreDisk(hc: *pc.HotPrefixCache, d: *disk.DiskTier, r: State, target: *trunk.KVCache, ram: usize, ids: []const u32, tools: bool, media: disk.MediaLimits, s: api.Stream) ?pc.LookupResult {
    if (tp.isLost()) return null;
    const tp_live = tp.on();
    if (tp_live and (!tp.canLeadLive() or d.kvp_required or r.offload_rt != null or r.spec.gdp_count < 2)) return null;
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const old = target.step;
    var cp = d.restoreCheckpointInto(target, match.idx, match.cp, count(r), s) catch {
        target.step = old;
        return null;
    };
    defer cp.deinit(d.allocator);
    install(r, &cp, &cp) catch {
        target.step = old;
        return null;
    };
    if (tp_live) {
        const expected: usize = (@as(usize, tp.effSize()) - 1) * @as(usize, @intCast(r.spec.fixedBytes()));
        const pg = cp.layers[1].aux_state;
        if (pg.ctx == null or api.dtype(pg) != .uint8 or api.size(pg) != expected) {
            r.reset();
            target.step = old;
            return null;
        }
        const pg_bytes = api.core_mod.hostBytes(api.core_mod.of(pg)) catch {
            r.reset();
            target.step = old;
            return null;
        };
        m5_tp.leadDiskRestore(r, cp.pos, pg_bytes) catch {
            r.reset();
            target.step = old;
            return null;
        };
    }
    const id = d.entries.items[match.idx].id;
    if (d.kvp_required) {
        if (r.offload_rt == null) {
            r.reset();
            target.step = old;
            return null;
        }
        restoreOffloadKvp(r, d, id, cp.pos) catch {
            r.reset();
            target.step = old;
            return null;
        };
    }
    target.step = cp.pos;
    hc.last_restored_disk_id = id;
    return .{ .matched = cp.pos, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = id, .rows = @intCast(cp.pos) } };
}

pub fn stateDigest(r: State, h: *Hash, s: api.Stream) !void {
    const feed = @import("../restore_dump_client.zig").feedArray;
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, r.cache.pos)));
    if (r.cache.pos == 0) return;
    for (r.cache.gdpConst()) |g| {
        try feed(h, g.hist, s);
        try feed(h, g.state, s);
    }
    const dsa_n: usize = r.spec.dsa_count;
    for (r.cache.dsaConst(), 0..) |d, i| {
        const n = committed(r.cache.pos, i, dsa_n);
        if (n == 0) continue;
        if (r.offload_rt) |rt| {
            const slot = r.offload_slot orelse return error.InvalidSlot;
            const width: usize = @intCast(r.cache.kvWidth(i));
            const buf = try std.heap.c_allocator.alloc(u8, n * width);
            defer std.heap.c_allocator.free(buf);
            try fwd_call.offloadReadRowsHost(rt, slot, @intCast(i), n, buf);
            const kv_arr = try api.newData(buf.ptr, &.{ @intCast(n), @intCast(width) }, .uint8);
            defer api.free(kv_arr);
            try feed(h, kv_arr, s);
            const idx_view = try types.rows(d.index, 0, n);
            defer api.free(idx_view);
            try feed(h, idx_view, s);
        } else {
            for ([_]api.Arr{ d.kv, d.index }) |a| {
                const view = try types.rows(a, 0, n);
                defer api.free(view);
                try feed(h, view, s);
            }
        }
    }
    if (r.mtp_enabled) {
        h.update(&.{@intFromBool(r.hidden.ctx != null)});
        if (r.hidden.ctx != null) try feed(h, r.hidden, s);
    }
}

test "mistral5 head cache trails the target by one token across prefix boundaries" {
    try std.testing.expectEqual(0, committed(1, 8, 8));
    try std.testing.expectEqual(4, committed(5, 8, 8));
    try std.testing.expectEqual(5, committed(5, 7, 8));
    try std.testing.expectEqual(0, committed(1, 12, 12));
    try std.testing.expectEqual(4, committed(5, 12, 12));
    try std.testing.expectEqual(5, committed(5, 11, 12));
}

test "mistral5 prefix digest tags absent MTP history after plain decode" {
    var r: native.Request = .{ .mtp_enabled = true, .plain_keep_hidden = false };
    r.cache.spec = .{ .gdp_count = 0, .dsa_count = 0 };
    r.cache.pos = 1;
    var actual = Hash.init(.{});
    try stateDigest(&r, &actual, api.stream());
    var expected = Hash.init(.{});
    expected.update(&.{ 1, 0, 0, 0, 0, 0, 0, 0, 0 });
    try std.testing.expectEqualSlices(u8, &expected.finalResult(), &actual.finalResult());
}

test "mistral5 prefix request hooks follow per-arch dispatch without GLM-5 fixed stride bleed" {
    const prefix_arch = @import("../arch/prefix.zig");
    var r: native.Request = .{ .limit = 4096 };
    const ref = @import("../arch/handles.zig").RequestRef{
        .tag = .mistral5,
        .ptr = &r,
        .position_fn = &struct {
            fn f(p: *const anyopaque) callconv(.c) usize {
                return @as(*const native.Request, @ptrCast(@alignCast(p))).cache.pos;
            }
        }.f,
    };
    try std.testing.expectEqual(@as(?usize, null), prefix_arch.requestCheckpointStride(ref));
    try std.testing.expectEqual(@as(?usize, null), prefix_arch.requestCaptureStride(ref));
    try std.testing.expectEqual(@as(usize, 0), prefix_arch.requestCaptureBackoff(ref, 4, 0, 100));
    try std.testing.expectEqual(@as(?usize, null), prefix_arch.requestChunkEnd(ref, 0, 1024, 512, 512, 0, false));
}

test "mistral5 prefix: setDiskGrownSpec enables RAM, RAM+SSD, and SSD-only round-trips across grown segments" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const spec: native.Spec = .{
        .gdp_count = 1,
        .dsa_count = 1,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    const dim: u32 = 4;

    var cfg: @import("../model.zig").ModelConfig = .{};
    var m5c = try @import("mistral5_config.zig").Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer m5c.deinit(a);
    @import("mistral5_config.zig").Config.set(&cfg, m5c);

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    // Verify production setDiskGrownSpec marks points_hold_state and splits only trunk DSA layers.
    {
        var probe = try disk.DiskTier.init(a, t.io, base, "m5-spec-probe", 64 << 20, 128);
        defer probe.deinit();
        try setDiskGrownSpec(a, &cfg, &probe);
        try t.expect(probe.points_hold_state);
        const g = probe.grown orelse return error.TestExpectedGrown;
        try t.expectEqual(@as(u32, checkpoint_stride), g.span);
        try t.expectEqual(@as(usize, 40), g.divs.len);
        for (g.divs[0..32]) |dv| try t.expectEqual(@as(u32, 0), dv);
        for (g.divs[32..40]) |dv| try t.expectEqual(@as(u32, 1), dv);
        try t.expectEqual(@import("mistral5_bill.zig").kvBytesPerToken(&m5c), g.row_bytes);
    }

    const max_len: usize = 740;
    var tokens: [max_len]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);

    var src = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try src.reserve(max_len);
    // Populate deterministic GDP, trunk DSA, MTP DSA, and hidden state.
    {
        const g = &src.cache.gdpSlice()[0];
        const h_shape = api.getShape(g.hist);
        const s_shape = api.getShape(g.state);
        const h_n: usize = @intCast(h_shape[0] * h_shape[1]);
        const s_n: usize = @intCast(s_shape[0] * s_shape[1] * s_shape[2]);
        const h_data = try a.alloc(f32, h_n);
        defer a.free(h_data);
        for (h_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 29) + 1)) * 0.25;
        const s_data = try a.alloc(f32, s_n);
        defer a.free(s_data);
        for (s_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 31))) * 0.125 - 1.5;
        const h_arr = try api.newData(h_data.ptr, h_shape, .float32);
        defer api.free(h_arr);
        const s_arr = try api.newData(s_data.ptr, s_shape, .float32);
        defer api.free(s_arr);
        try api.copyInto(g.hist, h_arr);
        try api.copyInto(g.state, s_arr);
        g.cold = false;

        const kv0_w: usize = @intCast(native.fp8_kv_width);
        const kv1_w: usize = @intCast(native.bf16_kv_width);
        const idx_w: usize = @intCast(native.index_width);
        const kv0 = try a.alloc(u8, max_len * kv0_w);
        defer a.free(kv0);
        const idx0 = try a.alloc(u8, max_len * idx_w);
        defer a.free(idx0);
        const kv1 = try a.alloc(u8, max_len * kv1_w);
        defer a.free(kv1);
        const idx1 = try a.alloc(u8, max_len * idx_w);
        defer a.free(idx1);
        for (kv0, 0..) |*b, i| b.* = @truncate((i * 13 + 7) % 251);
        for (idx0, 0..) |*b, i| b.* = @truncate((i * 17 + 3) % 241);
        for (kv1, 0..) |*b, i| b.* = @truncate((i * 19 + 11) % 239);
        for (idx1, 0..) |*b, i| b.* = @truncate((i * 23 + 5) % 233);
        const kv0_a = try api.newData(kv0.ptr, &.{ max_len, native.fp8_kv_width }, .uint8);
        defer api.free(kv0_a);
        const idx0_a = try api.newData(idx0.ptr, &.{ max_len, native.index_width }, .uint8);
        defer api.free(idx0_a);
        const kv1_a = try api.newData(kv1.ptr, &.{ max_len, native.bf16_kv_width }, .uint8);
        defer api.free(kv1_a);
        const idx1_a = try api.newData(idx1.ptr, &.{ max_len, native.index_width }, .uint8);
        defer api.free(idx1_a);
        try types.copyRows(src.cache.dsaSlice()[0].kv, kv0_a, max_len);
        try types.copyRows(src.cache.dsaSlice()[0].index, idx0_a, max_len);
        try types.copyRows(src.cache.dsaSlice()[1].kv, kv1_a, max_len);
        try types.copyRows(src.cache.dsaSlice()[1].index, idx1_a, max_len);

        const hid_bf16 = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        src.hidden = try api.newData(&hid_bf16, &.{ 1, 4 }, .bfloat16);
    }

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    const test_divs = [_]u32{ 0, 1 };
    const trunk_row_bytes: u64 = @intCast(native.fp8_kv_width + native.index_width);

    // 1. RAM + SSD mode: RAM hit first, then flushDirtyEntries -> clear RAM -> SSD fallback hit.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-ram-ssd", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        hc.disk.?.points_hold_state = true;
        try hc.disk.?.setGrownSpec(600, &test_divs, trunk_row_bytes);

        const pos: usize = 640;
        src.cache.pos = pos;
        empty_kv.step = pos;
        const cps = try a.alloc(Checkpoint, 1);
        cps[0] = try captureRequest(a, &src, pos, s);
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, pos + 1);
        try t.expectEqual(pc.CommitStatus{ .ok = pos + 1 }, st);

        var want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const want_digest = want.finalResult();

        // RAM hit via lookupImpl.
        {
            var dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, false, &.{}, .whole);
            try t.expectEqual(pos, res.matched);
            try t.expectEqual(pos, dst_kv.step);
            try t.expectEqual(pos, offset);
            try t.expect(res.disk_restore == null);
            var got = Hash.init(.{});
            try stateDigest(&dst, &got, s);
            try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
        }

        // Flush to SSD, evict RAM, then verify SSD hit via lookupImpl.
        hc.flushDirtyEntries(s, "evict");
        try t.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        hc.evictAtNoSpill(0, "test");
        try t.expectEqual(@as(usize, 0), hc.entryCount());
        {
            var dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, false, &.{}, .whole);
            try t.expectEqual(pos, res.matched);
            try t.expectEqual(pos, dst_kv.step);
            try t.expectEqual(pos, offset);
            try t.expect(res.disk_restore != null);
            var got = Hash.init(.{});
            try stateDigest(&dst, &got, s);
            try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
        }

        // The on-disk point wins a tie with a loan. A failed stepped read can still use the loan.
        var dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();
        var loan = [_]Checkpoint{try captureRequest(a, &src, pos, s)};
        defer loan[0].deinit(a);
        try hc.entries.append(a, .{
            .tokens = tokens[0..pos],
            .has_tools = false,
            .quant_config = empty_kv.config,
            .snapshot = try empty_kv.snapshot(),
            .ssm_checkpoints = &loan,
            .kv_bytes = 0,
            .last_used = 0,
        });
        defer {
            var entry = hc.entries.pop().?;
            entry.snapshot.deinit();
        }
        var offset: usize = 0;
        const rec = @import("../arch/prefix.zig").recurrent("mistral5", &dst);
        const first = try hc.lookupImpl(&dst_kv, &offset, rec, s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, 1, false, &.{}, .stepped);
        try t.expect(first.pending);
        try t.expect(hc.finishRestore(&offset, error.InputOutput) == null);
        const fallback = try hc.lookupImpl(&dst_kv, &offset, rec, s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, 1, false, &.{}, .off);
        try t.expectEqual(pos, fallback.matched);
        try t.expect(!fallback.checked_out and fallback.disk_restore == null);
        var got = Hash.init(.{});
        try stateDigest(&dst, &got, s);
        try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
    }

    // 2. SSD-only HotPrefixCache (ram_enabled = false, 0-entry KVCache, background writer armed):
    // commit -> flush -> restoreDisk covering k=0 (pos=550), exact boundary k=1 (pos=600, empty trunk
    // tail + 599-row MTP DSA), and tail k=1 (pos=720).
    var hc = pc.HotPrefixCache.initWithMem(a, 0, 0);
    hc.arrays_on = s;
    hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-ssd-only", 64 << 20, 128);
    defer hc.deinit();
    hc.disk.?.arrays_on = s;
    hc.disk.?.points_hold_state = true;
    hc.disk.?.enableBackgroundWriter();
    try hc.disk.?.setGrownSpec(600, &test_divs, trunk_row_bytes);

    var restored_disk: ?disk.RestoredRows = null;
    for ([_]usize{ 550, 600, 720 }) |pos| {
        src.cache.pos = pos;
        empty_kv.step = pos;
        const cps = try a.alloc(Checkpoint, 1);
        cps[0] = try captureRequest(a, &src, pos, s);

        const st = try hc.commitWithMediaStateMeta(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, pos + 1, .{ .restored = restored_disk });
        try t.expectEqual(pc.CommitStatus{ .disk_only = pos + 1 }, st);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try t.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

        var dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();

        const res = restoreDisk(&hc, &hc.disk.?, &dst, &dst_kv, 0, tokens[0 .. pos + 1], false, .{}, s) orelse return error.TestExpectedRestore;
        try t.expectEqual(pos, res.matched);
        try t.expectEqual(pos, dst_kv.step);
        try t.expect(res.disk_restore != null);
        try t.expectEqual(@as(u32, @intCast(pos)), res.disk_restore.?.rows);
        restored_disk = res.disk_restore;

        var want = Hash.init(.{});
        var got = Hash.init(.{});
        try stateDigest(&src, &want, s);
        try stateDigest(&dst, &got, s);
        const want_digest = want.finalResult();
        try t.expectEqualSlices(u8, &want_digest, &got.finalResult());

        // Stepped planDiskRestore matches synchronous restore byte-for-byte across multiple units.
        {
            var stepped_dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer stepped_dst.deinit();
            var stepped_kv = try trunk.KVCache.init(a, 0);
            defer stepped_kv.deinit();
            const planned = planDiskRestore(&hc, &hc.disk.?, &stepped_dst, &stepped_kv, 0, tokens[0 .. pos + 1], false, .{}) orelse return error.TestExpectedRestore;
            try t.expect(planned.pending and hc.pending_restore != null);
            var steps: usize = 0;
            while (try hc.stepRestore(4096)) : (steps += 1) {}
            try t.expect(steps > 0);
            var stepped_off: usize = 0;
            const fin = hc.finishRestore(&stepped_off, null) orelse return error.TestExpectedRestore;
            try t.expectEqual(pos, fin.matched);
            try t.expectEqual(pos, stepped_off);
            try t.expectEqual(pos, stepped_kv.step);
            try t.expect(hc.pending_restore == null and hc.disk.?.restoring == null);
            var got_stepped = Hash.init(.{});
            try stateDigest(&stepped_dst, &got_stepped, s);
            try t.expectEqualSlices(u8, &want_digest, &got_stepped.finalResult());
        }
    }
    try t.expectEqual(@as(usize, 1), hc.disk.?.entries.items[0].grown.len);

    // Mid-restore cancel frees readied buffers with zero pool asks and leaves the SSD entry intact.
    {
        const pos: usize = 720;
        var cancel_dst = native.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
        defer cancel_dst.deinit();
        var cancel_kv = try trunk.KVCache.init(a, 0);
        defer cancel_kv.deinit();
        const planned = planDiskRestore(&hc, &hc.disk.?, &cancel_dst, &cancel_kv, 0, tokens[0 .. pos + 1], false, .{}) orelse return error.TestExpectedRestore;
        try t.expect(planned.pending and hc.pending_restore != null);
        try t.expect(try hc.stepRestore(4096));
        const asks = api.core_mod.stats().asks;
        var cancel_off: usize = 0;
        try t.expect(hc.finishRestore(&cancel_off, error.Cancelled) == null);
        try t.expectEqual(asks, api.core_mod.stats().asks);
        try t.expectEqual(@as(usize, 0), cancel_off);
        try t.expect(hc.pending_restore == null and hc.disk.?.restoring == null);
        try t.expectEqual(@as(usize, 0), cancel_kv.step);
        try t.expect(!hc.disk.?.entryPoisoned(hc.disk.?.entries.items[0].id));
    }
}

/// A request of `rows` deterministic attention rows, for the tests that commit points off it.
fn testRequest(a: Allocator, r: *native.Request, rows: usize) !void {
    try r.reserve(rows);
    for (r.cache.dsaSlice(), 0..) |d, li| for ([_]api.Arr{ d.kv, d.index }, 0..) |arr, which| {
        const width: usize = @intCast(api.getShape(arr)[1]);
        const bytes = try a.alloc(u8, rows * width);
        defer a.free(bytes);
        for (bytes, 0..) |*b, i| b.* = @truncate((i * (13 + 4 * li + 2 * which) + 7) % 251);
        const fresh = try api.newData(bytes.ptr, &.{ @intCast(rows), @intCast(width) }, .uint8);
        defer api.free(fresh);
        try types.copyRows(arr, fresh, rows);
    };
    r.cache.gdpSlice()[0].cold = false;
}

/// Stamps `r`'s fixed GDP state and MTP handover from `seed` and sets `r.cache.pos = pos`.
fn stampPoint(a: Allocator, r: *native.Request, pos: usize, seed: u16) !void {
    const g = &r.cache.gdpSlice()[0];
    for ([_]api.Arr{ g.hist, g.state }) |arr| {
        var n: usize = 1;
        for (api.getShape(arr)) |d| n *= @intCast(d);
        const vals = try a.alloc(f32, n);
        defer a.free(vals);
        for (vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(seed)) + @as(f32, @floatFromInt(i % 29)) * 0.25;
        const fresh = try api.newData(vals.ptr, api.getShape(arr), .float32);
        defer api.free(fresh);
        try api.copyInto(arr, fresh);
    }
    const hid = [_]u16{ 0x3F00, 0xBF80, 0x4000, seed };
    const hidden = try api.newData(&hid, &.{ 1, 4 }, .bfloat16);
    defer api.free(hidden);
    try api.set(&r.hidden, hidden);
    r.cache.pos = pos;
}

/// The one-point list of a turn that ends its prompt at `pos`, its fixed state set from `seed`.
fn testTurn(a: Allocator, r: *native.Request, pos: usize, seed: u16, s: api.Stream) ![]Checkpoint {
    try stampPoint(a, r, pos, seed);
    const cps = try a.alloc(Checkpoint, 1);
    errdefer a.free(cps);
    cps[0] = try captureRequest(a, r, pos, s);
    return cps;
}

const test_spec: native.Spec = .{ .gdp_count = 1, .dsa_count = 1, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };

/// What a lookup of `prompt` restores, and the digest of the state it left.
fn testLookup(hc: *pc.HotPrefixCache, prompt: []const u32, s: api.Stream) !struct { matched: usize, from_disk: bool, digest: [Hash.digest_length]u8 } {
    var dst = native.Request{ .spec = test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer dst.deinit();
    var dst_kv = try trunk.KVCache.init(std.testing.allocator, 0);
    defer dst_kv.deinit();
    var offset: usize = 0;
    const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, prompt, false, 0, null, &.{}, null, null, false, &.{}, .whole);
    try std.testing.expectEqual(res.matched, dst_kv.step);
    var got = Hash.init(.{});
    if (res.matched > 0) try stateDigest(&dst, &got, s);
    return .{ .matched = res.matched, .from_disk = res.disk_restore != null, .digest = got.finalResult() };
}

test "mistral5 prefix: a turn's point outlives a request that extends its entry" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const prefix_arch = @import("../arch/prefix.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var cfg: @import("../model.zig").ModelConfig = .{};
    cfg.model_type = "mistral5";
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    var src = native.Request{ .spec = test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try testRequest(a, &src, tokens.len);
    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    // RAM alone, then RAM over an SSD tier.
    for ([_]bool{ false, true }) |with_ssd| {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        if (with_ssd) hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-lean", 64 << 20, 128);
        defer hc.deinit();
        if (hc.disk) |*d| {
            d.arrays_on = s;
            d.points_hold_state = true;
            try d.setGrownSpec(600, &.{ 0, 1 }, native.fp8_kv_width + native.index_width);
        }
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);

        // The turn the user sees end: its prompt-end point at 560, its reply through 580.
        const turn: usize = 560;
        empty_kv.step = turn;
        try t.expectEqual(pc.CommitStatus{ .ok = 580 }, try hc.commitWithMediaState(&empty_kv, tokens[0..580], false, 0, 0, null, try testTurn(a, &src, turn, 1, s), null, turn + 1));
        var want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const turn_digest = want.finalResult();
        const one_point = hc.entries.items[0].ssm_bytes;

        // A side request appends its own message to the same conversation and moves the entry's end to 680.
        const side: usize = 680;
        empty_kv.step = side;
        try t.expectEqual(pc.CommitStatus{ .ok = 700 }, try hc.commitWithMediaState(&empty_kv, tokens[0..700], false, 0, 0, null, try testTurn(a, &src, side, 2, s), null, side + 1));
        want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const side_digest = want.finalResult();
        try t.expectEqual(@as(usize, 1), hc.entryCount());
        // The rows are held once: the older point keeps its fixed state alone, and the bill says so.
        const e = &hc.entries.items[0];
        const turn_rows: u64 = turn * (native.fp8_kv_width + native.index_width) + (turn - 1) * (native.bf16_kv_width + native.index_width);
        const side_rows: u64 = side * (native.fp8_kv_width + native.index_width) + (side - 1) * (native.bf16_kv_width + native.index_width);
        try t.expectEqual(2 * (one_point - turn_rows) + side_rows, e.ssm_bytes);
        try t.expectEqual(e.ssm_bytes, hc.residentBytes());

        // The user's real next message forks below the side request's end: it restores the turn's own point.
        var prompt: [660]u32 = undefined;
        @memcpy(prompt[0..620], tokens[0..620]);
        for (prompt[620..], 0..) |*tok, i| tok.* = @intCast(9000 + i);
        const forked = try testLookup(&hc, &prompt, s);
        try t.expectEqual(turn, forked.matched);
        try t.expect(!forked.from_disk);
        try t.expectEqualSlices(u8, &turn_digest, &forked.digest);

        if (!with_ssd) {
            // Its own commit forks a new entry that inherits the turn's point, good after the first entry goes.
            empty_kv.step = 640;
            try t.expectEqual(pc.CommitStatus{ .ok = 660 }, try hc.commitWithMediaState(&empty_kv, &prompt, false, 0, 0, null, try testTurn(a, &src, 640, 3, s), null, 641));
            try t.expectEqual(@as(usize, 2), hc.entryCount());
            hc.evictAtNoSpill(0, "test");
            var again: [620]u32 = undefined;
            @memcpy(again[0..600], prompt[0..600]);
            for (again[600..], 0..) |*tok, i| tok.* = @intCast(7000 + i);
            const inherited = try testLookup(&hc, &again, s);
            try t.expectEqual(turn, inherited.matched);
            try t.expectEqualSlices(u8, &turn_digest, &inherited.digest);
            continue;
        }

        // The SSD tier is given only the point that holds its rows: a lean one has no whole file to write.
        hc.flushDirtyEntries(s, "evict");
        try t.expectEqualSlices(u32, &.{@intCast(side)}, hc.disk.?.entries.items[0].ssm_positions);
        hc.evictAtNoSpill(0, "test");
        const from_ssd = try testLookup(&hc, tokens[0..700], s);
        try t.expectEqual(side, from_ssd.matched);
        try t.expect(from_ssd.from_disk);
        try t.expectEqualSlices(u8, &side_digest, &from_ssd.digest);
    }

    // Orphan-only fork with `max_entries = 1` and no incoming checkpoints must decline instead of evicting A.
    {
        var hc1 = pc.HotPrefixCache.initWithMem(a, 1, 64 << 20);
        hc1.arrays_on = s;
        defer hc1.deinit();
        hc1.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc1.lean_points = prefix_arch.leanPoints(&cfg);

        empty_kv.step = 560;
        try t.expectEqual(pc.CommitStatus{ .ok = 580 }, try hc1.commitWithMediaState(&empty_kv, tokens[0..580], false, 0, 0, null, try testTurn(a, &src, 560, 1, s), null, 561));
        empty_kv.step = 680;
        try t.expectEqual(pc.CommitStatus{ .ok = 700 }, try hc1.commitWithMediaState(&empty_kv, tokens[0..700], false, 0, 0, null, try testTurn(a, &src, 680, 2, s), null, 681));
        try t.expectEqual(@as(usize, 1), hc1.entryCount());
        // `sheddableCheckpointBytes` must NOT count the 680 row holder as sheddable.
        const e0 = &hc1.entries.items[0];
        const e0_cps = e0.ssm_checkpoints.?;
        try t.expectEqual(e0.ssm_bytes - trunk.ssmCheckpointBytes(&e0_cps[e0_cps.len - 1]), pc.HotPrefixCache.sheddableCheckpointBytes(e0));

        var fork_prompt: [620]u32 = undefined;
        @memcpy(fork_prompt[0..600], tokens[0..600]);
        for (fork_prompt[600..], 0..) |*tok, i| tok.* = @intCast(8000 + i);
        empty_kv.step = 620;
        try t.expectEqual(pc.CommitStatus.declined, try hc1.commitWithMediaState(&empty_kv, &fork_prompt, false, 0, 0, null, null, null, 620));
        // Non-null empty checkpoint slice must also normalize to null and decline without evicting A.
        try t.expectEqual(pc.CommitStatus.declined, try hc1.commitWithMediaState(&empty_kv, &fork_prompt, false, 0, 0, null, try a.alloc(Checkpoint, 0), null, 620));
        try t.expectEqual(@as(usize, 1), hc1.entryCount());
        try t.expectEqual(@as(usize, 560), (try testLookup(&hc1, &fork_prompt, s)).matched);
        try t.expectEqual(@as(usize, 680), (try testLookup(&hc1, tokens[0..700], s)).matched);

        // Capped SSD persistence of `[lean@560, full@680]` with `step = 600` must `.skipped` (no empty entry),
        // while `step = 680` persists and restores cleanly at 680.
        var d_cap = try disk.DiskTier.init(a, t.io, base, "m5-lean-cap", 64 << 20, 128);
        defer d_cap.deinit();
        d_cap.arrays_on = s;
        d_cap.points_hold_state = true;
        try d_cap.setGrownSpec(600, &.{ 0, 1 }, native.fp8_kv_width + native.index_width);
        const skipped = try d_cap.appendCommitWith(.{
            .kv_entries = empty_kv.entries,
            .step = 600,
            .config = empty_kv.config,
            .tokens = tokens[0..600],
            .has_tools = false,
            .ssm_checkpoints = e0_cps,
        }, s, .{});
        try t.expectEqual(disk.PersistOutcome.skipped, skipped);
        try t.expectEqual(@as(usize, 0), d_cap.entries.items.len);

        const ok = try d_cap.appendCommitWith(.{
            .kv_entries = empty_kv.entries,
            .step = 680,
            .config = empty_kv.config,
            .tokens = tokens[0..700],
            .has_tools = false,
            .ssm_checkpoints = e0_cps,
        }, s, .{});
        try t.expectEqual(disk.PersistOutcome.persisted, ok);
        try t.expectEqualSlices(u32, &.{680}, d_cap.entries.items[0].ssm_positions);
    }
}

test "mistral5 prefix: a long prefill leaves points a prompt that parts ways before its end restores from" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const prefix_arch = @import("../arch/prefix.zig");
    const prefill_plan = @import("../prefill_plan.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var cfg: @import("../model.zig").ModelConfig = .{};
    cfg.model_type = "mistral5";
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    var src = native.Request{ .spec = test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try testRequest(a, &src, tokens.len);
    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
    hc.arrays_on = s;
    defer hc.deinit();
    hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
    hc.lean_points = prefix_arch.leanPoints(&cfg);

    // A cold prefill of 660 tokens: a point every 16 tokens, then its prompt-end point at 650.
    const grid = 16;
    const last_grid: usize = 640;
    var held: std.ArrayList(Checkpoint) = .empty;
    errdefer {
        for (held.items) |*cp| cp.deinit(a);
        held.deinit(a);
    }
    var grid_digest: [Hash.digest_length]u8 = undefined;
    var pos: usize = grid;
    while (pos <= 650) : (pos = if (pos == last_grid) 650 else pos + grid) {
        const one = try testTurn(a, &src, pos, @intCast(pos), s);
        defer a.free(one);
        try held.append(a, one[0]);
        if (pos == last_grid) {
            var h = Hash.init(.{});
            try stateDigest(&src, &h, s);
            grid_digest = h.finalResult();
        }
        const freed = prefill_plan.thinHeld(a, &held, checkpointMax(16), .min_span_recency, hc.lean_points, hc.ssm_checkpoint_max);
        try t.expectEqual(pos > grid, freed);
        // One point's rows, however many points the prefill holds.
        var holders: usize = 0;
        for (held.items) |*cp| holders += @intFromBool(holdsRows(cp));
        try t.expectEqual(@as(usize, 1), holders);
    }
    try t.expectEqual(@as(usize, hc.ssm_checkpoint_max), held.items.len);
    empty_kv.step = 650;
    try t.expectEqual(pc.CommitStatus{ .ok = 660 }, try hc.commitWithMediaState(&empty_kv, tokens[0..660], false, 0, 0, null, try held.toOwnedSlice(a), null, 651));
    // Its reply ends at 690.
    empty_kv.step = 690;
    try t.expectEqual(pc.CommitStatus{ .ok = 700 }, try hc.commitWithMediaState(&empty_kv, tokens[0..700], false, 0, 0, null, try testTurn(a, &src, 690, 2, s), null, 691));
    try t.expectEqual(@as(usize, 1), hc.entryCount());

    // The same request sent again one turn later parts ways just below the first one's prompt end.
    var prompt: [680]u32 = undefined;
    @memcpy(prompt[0..645], tokens[0..645]);
    for (prompt[645..], 0..) |*tok, i| tok.* = @intCast(9000 + i);
    const again = try testLookup(&hc, &prompt, s);
    try t.expectEqual(last_grid, again.matched);
    try t.expectEqualSlices(u8, &grid_digest, &again.digest);
}

test "mistral5 prefix: oversized RAM-only commit and replace never corrupt resident entry into lean-only zombie" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const prefix_arch = @import("../arch/prefix.zig");
    const prefill_plan = @import("../prefill_plan.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var cfg: @import("../model.zig").ModelConfig = .{};
    cfg.model_type = "mistral5";
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    var src = native.Request{ .spec = test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try testRequest(a, &src, tokens.len);
    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();

    const makeLeanPair = struct {
        fn build(al: Allocator, r: *native.Request, st: api.Stream, lean_fn: ?prefix_arch.LeanPoints, cap: u32) ![]Checkpoint {
            var held: std.ArrayList(Checkpoint) = .empty;
            errdefer {
                for (held.items) |*cp| cp.deinit(al);
                held.deinit(al);
            }
            const p1 = try testTurn(al, r, 560, 11, st);
            defer al.free(p1);
            try held.append(al, p1[0]);
            _ = prefill_plan.thinHeld(al, &held, checkpointMax(16), .min_span_recency, lean_fn, cap);
            const p2 = try testTurn(al, r, 680, 12, st);
            defer al.free(p2);
            try held.append(al, p2[0]);
            _ = prefill_plan.thinHeld(al, &held, checkpointMax(16), .min_span_recency, lean_fn, cap);
            return held.toOwnedSlice(al);
        }
    }.build;

    // 1. Oversized replace of resident `[full@560]` with incoming `[lean@560, full@680]` when
    //    `lean@560 <= full@560 <= max_kv_bytes < (lean@560 + full@680)`: must decline and keep `[full@560]` intact.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        defer hc.deinit();
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);

        empty_kv.step = 560;
        try t.expectEqual(pc.CommitStatus{ .ok = 580 }, try hc.commitWithMediaState(&empty_kv, tokens[0..580], false, 0, 0, null, try testTurn(a, &src, 560, 1, s), null, 561));
        var want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const turn_digest = want.finalResult();
        const full_560_bytes = hc.entries.items[0].ssm_bytes;

        const pair = try makeLeanPair(a, &src, s, hc.lean_points, hc.ssm_checkpoint_max);
        const lean_560_bytes = trunk.ssmCheckpointBytes(&pair[0]);
        const full_680_bytes = trunk.ssmCheckpointBytes(&pair[1]);
        try t.expect(pair[0].lean and !pair[1].lean);
        try t.expect(lean_560_bytes < full_560_bytes and full_560_bytes < full_680_bytes);

        // Set budget strictly between `full_560_bytes` and `full_680_bytes`: `trimLenForRowHoldingBudget`
        // prices sliced `lean@560` at `full_560_bytes <= max_kv_bytes`, so `tl = 560 <= resident (580)`
        // returns `.kept_resident = 580` and leaves `[full@560]` intact without corrupting it.
        hc.max_kv_bytes = full_560_bytes + 1;
        empty_kv.step = 680;
        try t.expectEqual(pc.CommitStatus{ .kept_resident = 580 }, try hc.commitWithMediaState(&empty_kv, tokens[0..700], false, 0, 0, null, pair, null, 681));
        try t.expectEqual(@as(usize, 1), hc.entryCount());
        try t.expectEqual(full_560_bytes, hc.entries.items[0].ssm_bytes);
        try t.expectEqual(full_560_bytes, hc.residentBytes());
        const got = try testLookup(&hc, tokens[0..580], s);
        try t.expectEqual(@as(usize, 560), got.matched);
        try t.expectEqualSlices(u8, &turn_digest, &got.digest);
    }

    // 2. Oversized fresh commit of `[lean@560, full@680]` when `lean@560 <= max_kv_bytes < full@680`:
    //    must decline cleanly rather than trimming to `lean@560` and leaving a 0-byte zombie entry.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        defer hc.deinit();
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);

        const pair = try makeLeanPair(a, &src, s, hc.lean_points, hc.ssm_checkpoint_max);
        const lean_560_bytes = trunk.ssmCheckpointBytes(&pair[0]);
        const full_680_bytes = trunk.ssmCheckpointBytes(&pair[1]);
        try t.expect(lean_560_bytes < full_680_bytes);

        hc.max_kv_bytes = lean_560_bytes + (full_680_bytes - lean_560_bytes) / 2;
        empty_kv.step = 680;
        try t.expectEqual(pc.CommitStatus.declined, try hc.commitWithMediaState(&empty_kv, tokens[0..700], false, 0, 0, null, pair, null, 681));
        try t.expectEqual(@as(usize, 0), hc.entryCount());
        try t.expectEqual(@as(u64, 0), hc.residentBytes());
    }
}

/// The SSD namespace of a Mistral 5 load: includes `-cbias3-*` whenever cache bias is active
/// (and `pick_tolerance == 0`, since pick tolerance suppresses cache bias on Mistral 5), so exact,
/// raw scalar, every named preset (`verylow..max`), and `auto` stay strictly isolated.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, _: []const u8, _: *trunk.Trunk) !?[]u8 {
    const tp_size: u32 = if (tp.effSize() > 1)
        tp.effSize()
    else if (config.tpShardSpec() catch null) |sp|
        sp.worldSize()
    else
        1;
    const lora_digest: ?u64 = if (config.lora.billedActive() and config.lora.digest != 0) config.lora.digest else null;
    const base = if (@import("../expert_plan_types.zig").shared().pick_tolerance > 0)
        null
    else
        try @import("../arch/prefix_controller.zig").cacheBiasDiskLayoutKey(allocator, config);
    if (tp_size <= 1 and lora_digest == null) return base;
    defer if (base) |b| allocator.free(b);
    var key = std.ArrayList(u8).empty;
    errdefer key.deinit(allocator);
    if (base) |b| {
        try key.appendSlice(allocator, b);
    } else {
        const ns = config.cacheLayoutNamespace() orelse "";
        if (ns.len > 0) try key.appendSlice(allocator, ns);
    }
    if (lora_digest) |ld| {
        if (key.items.len > 0) try key.append(allocator, '-');
        try key.print(allocator, "lora-v1-{x:0>16}", .{ld});
    }
    if (tp_size > 1) {
        if (key.items.len > 0) try key.append(allocator, '-');
        try key.print(allocator, "tp{d}", .{tp_size});
    }
    return try key.toOwnedSlice(allocator);
}

test "shared prefill: a lean TP point cannot borrow local rows under its peer snapshot ID" {
    var xfm = @import("../test_support.zig").testTrunk("mistral5");
    const ctx: trunk.ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const cp: Checkpoint = .{ .pos = 4096, .layers = &.{}, .lean = true, .tp_snap_id = 1, .tp_snap_epoch = 2 };
    try std.testing.expect(try borrowCheckpoint(std.testing.allocator, &xfm, &ctx, &cp) == null);
}

test "mistral5 prefix: defer_checkpoint_rows keeps prefill and EOS lean and donates DSA rows once at commit" {
    const plan = @import("../tensor/plan/plan_api.zig");
    const t = std.testing;
    const a = t.allocator;
    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    const spec: native.Spec = .{ .gdp_count = 1, .dsa_count = 2, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };
    var r: native.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024, .defer_checkpoint_rows = true };
    defer r.deinit();
    try r.reserve(512);
    r.cache.gdpSlice()[0].cold = false;
    r.hidden = try api.zeros(&.{ 1, 4 }, .bfloat16);

    // 1. Prefill prompt-end capture at pos=16 stays lean (GDP + hidden only, zero DSA row duplication).
    r.cache.pos = 16;
    const cp_prompt = try captureLeanRequest(a, &r, 16);
    var cps: std.ArrayList(Checkpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(a);
        cps.deinit(a);
    }
    try cps.append(a, cp_prompt);
    try t.expect(cps.items[0].lean);
    const fixed_plus_hid = spec.fixedBytes() + 4 * 2;
    try t.expectEqual(fixed_plus_hid, trunk.ssmCheckpointBytes(&cps.items[0]));
    // During decode: live KV + checkpoints <= 1.05x single-copy KV (no 2x DSA amplification!).
    const live_kv = r.cache.residentBytes();
    try t.expect(trunk.ssmCheckpointBytes(&cps.items[0]) < live_kv / 4);

    // 2. Write-through lends zero-copy views temporarily and drops them back to lean cleanly.
    const lent = try lendRowsForWriteThrough(&r, &cps.items[0]);
    try t.expect(lent);
    try t.expect(!cps.items[0].lean);
    const expected_16_rows: u64 = 2 * 16 * (native.fp8_kv_width + native.index_width) + 15 * (native.bf16_kv_width + native.index_width);
    try t.expectEqual(fixed_plus_hid + expected_16_rows, trunk.ssmCheckpointBytes(&cps.items[0]));
    dropLentRows(&cps.items[0]);
    try t.expect(cps.items[0].lean);
    try t.expectEqual(fixed_plus_hid, trunk.ssmCheckpointBytes(&cps.items[0]));

    // 3. EOS capture at pos=32 stays lean (no 3x EOS spike!).
    r.cache.pos = 32;
    try cps.append(a, try captureLeanRequest(a, &r, 32));
    try t.expect(cps.items[0].lean and cps.items[1].lean);
    try t.expectEqual(2 * fixed_plus_hid, trunk.ssmCheckpointBytes(&cps.items[0]) + trunk.ssmCheckpointBytes(&cps.items[1]));

    // 4. Commit handoff attaches/donates DSA rows onto newest checkpoint ONLY and clears Request.cache buffers.
    try attachRowsFromRequest(a, &r, &cps.items[1], true, true);
    try t.expect(cps.items[0].lean);
    try t.expect(!cps.items[1].lean);
    const expected_32_rows: u64 = 2 * 32 * (native.fp8_kv_width + native.index_width) + 31 * (native.bf16_kv_width + native.index_width);
    try t.expectEqual(fixed_plus_hid + expected_32_rows, trunk.ssmCheckpointBytes(&cps.items[1]));
    try t.expectEqual(@as(u64, 0), r.cache.residentBytes());
    try t.expectEqual(@as(usize, 32), r.cache.pos);
}

test "mistral5 prefix: diskLayoutKey preserves cacheLayoutNamespace prefix under TP" {
    const t = std.testing;
    const a = t.allocator;
    var m5c = try @import("mistral5_config.zig").Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    m5c.applyRuntimeFlags(true);
    var cfg: @import("../model.zig").ModelConfig = .{
        .model_type = "mistral5",
        .stream_mtp_head = true,
        .tp = .{ .rank = 0, .size = 2 },
    };
    @import("mistral5_config.zig").Config.set(&cfg, m5c);
    var dummy_xfm: trunk.Trunk = undefined;
    const key = (try diskLayoutKey(a, &cfg, "", &dummy_xfm)).?;
    defer a.free(key);
    try t.expectEqualStrings("mistral5-gdp-dsa-mtp-i8gs16-v3-tp2", key);

    cfg.stream_mtp_head = false;
    const plain_key = (try diskLayoutKey(a, &cfg, "", &dummy_xfm)).?;
    defer a.free(plain_key);
    try t.expectEqualStrings("mistral5-gdp-dsa-v3-tp2", plain_key);
}

test "mistral5 prefix: cbias3 diskLayoutKey isolates off, raw, presets, and auto" {
    const t = std.testing;
    const a = t.allocator;
    const model_settings = @import("../model_settings.zig");
    const saved_flag = model_settings.shared().expert_cache_bias_flag;
    defer model_settings.shared().expert_cache_bias_flag = saved_flag;
    const saved_pick = @import("../expert_plan_types.zig").shared().pick_tolerance;
    defer @import("../expert_plan_types.zig").shared().pick_tolerance = saved_pick;
    @import("../expert_plan_types.zig").shared().pick_tolerance = 0;

    var cfg: @import("../model.zig").ModelConfig = .{
        .model_type = "mistral5",
        .expert_layout = .mxfp4_w12,
    };
    var dummy_xfm: trunk.Trunk = undefined;

    model_settings.shared().expert_cache_bias_flag = .off;
    try t.expectEqual(@as(?[]u8, null), try diskLayoutKey(a, &cfg, "", &dummy_xfm));

    model_settings.shared().expert_cache_bias_flag = .{ .preset = .verylow };
    const k_vlow = (try diskLayoutKey(a, &cfg, "", &dummy_xfm)).?;
    defer a.free(k_vlow);
    try t.expect(std.mem.startsWith(u8, k_vlow, "mistral5-gdp-dsa-v3-cbias3-p1-"));

    model_settings.shared().expert_cache_bias_flag = .{ .preset = .auto };
    const k_auto = (try diskLayoutKey(a, &cfg, "", &dummy_xfm)).?;
    defer a.free(k_auto);
    try t.expect(std.mem.startsWith(u8, k_auto, "mistral5-gdp-dsa-v3-cbias3-a"));

    model_settings.shared().expert_cache_bias_flag = .{ .raw = 0.70 };
    const k_raw = (try diskLayoutKey(a, &cfg, "", &dummy_xfm)).?;
    defer a.free(k_raw);
    try t.expect(std.mem.startsWith(u8, k_raw, "mistral5-gdp-dsa-v3-cbias3-r"));

    try t.expect(!std.mem.eql(u8, k_vlow, k_auto));
    try t.expect(!std.mem.eql(u8, k_auto, k_raw));
}
