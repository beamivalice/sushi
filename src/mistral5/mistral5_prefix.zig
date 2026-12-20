//! Detached checkpoints. GDP needs full state, attention only the committed row prefixes.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const vt = @import("../prefix_vfs_tensors.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const disk = @import("../kv_disk_cache.zig");
const model = @import("mistral5_model.zig");
const native = @import("mistral5_state.zig");
const offload = @import("mistral5_offload.zig");
const Allocator = std.mem.Allocator;
const Checkpoint = trunk.SSMCheckpoint;
const Hash = std.crypto.hash.sha2.Sha256;
pub const State = *model.Request;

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
// A detached point includes all historical rows. Keep one plus the incoming replacement.
pub fn checkpointMax(_: u32) u32 {
    return 1;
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

pub fn checkpointReserve(config: *const @import("../model.zig").ModelConfig, seq: u64, _: u64) u64 {
    if (seq == 0 or @import("../billing/policy.zig").launchCheckpointStride(config) == 0) return 0;
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return 0;
    const head = config.stream_mtp_head and c.mtp != null;
    const last: u64 = if (head) @as(u64, c.dim) * 2 else 0;
    const ram_only = config.prefix_cache.isRamActive() or
        (config.prefix_cache.stamped and !config.prefix_cache.plan.disk.enabled() and config.prefix_cache.plan.ram.enabled);
    const per_cp = if (config.kv_offload_active and !ram_only)
        native.Spec.fromConfig(c).offloadedBytesFor(seq, head)
    else
        native.bytesForConfig(c, seq, head);
    return 2 *| (per_cp +| last);
}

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
    const view = try model.rows(a, 0, n);
    defer api.free(view);
    return api.copyOwned(view);
}

pub fn captureRequest(a: Allocator, r: State, pos: usize, s: api.Stream) !Checkpoint {
    return captureRequestWithKv(a, r, pos, s, true);
}

/// Captures a checkpoint for SSD persistence under `--kv-offload on`, omitting offloaded KV
/// (which rides the `.kvp` sidecar instead of copying full KV back into RAM).
pub fn captureRequestForDisk(a: Allocator, r: State, pos: usize, s: api.Stream) !Checkpoint {
    return captureRequestWithKv(a, r, pos, s, r.offload_rt == null);
}

fn captureRequestWithKv(a: Allocator, r: State, pos: usize, _: api.Stream, include_offloaded_kv: bool) !Checkpoint {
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
                try rt.readRowsHost(slot, @intCast(i), n, host_buf);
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

pub fn captureCheckpoint(a: Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?Checkpoint {
    const m = try model.of(xfm);
    const r = m.request(ctx);
    const omit_offloaded_kv = r.offload_rt != null and omitOffloadedKv(&xfm.config, to_ssd);
    const cp = try captureRequestWithKv(a, r, pos, m.s, !omit_offloaded_kv);
    m.bindSidecarSlot(@intFromPtr(ctx.cache), r.offload_slot, pos);
    return cp;
}

fn check(x: api.Arr, dt: api.Dtype, shape: []const c_int) !void {
    if (x.ctx == null or api.dtype(x) != dt or !std.mem.eql(c_int, api.getShape(x), shape)) return error.Mistral5CheckpointMismatch;
}

fn install(r: State, cp: *const Checkpoint) !void {
    if (cp.isReleased() or cp.pos == 0 or cp.pos > r.limit or cp.layers.len != count(r) or r.verify != null) return error.Mistral5CheckpointMismatch;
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
    for (cp.layers[gdp_n..], 0..) |l, i| {
        const n = committed(cp.pos, i, dsa_n);
        if (n == 0) continue;
        if (!l.initialized) return error.Mistral5CheckpointMismatch;
        try check(l.ssm_state, .uint8, &.{ @intCast(n), native.index_width });
        if (r.offload_rt) |rt| {
            if (l.conv_state.ctx != null) {
                try check(l.conv_state, .uint8, &.{ @intCast(n), r.cache.kvWidth(i) });
                const slot = r.offload_slot orelse return error.InvalidSlot;
                const raw = try api.data(u8, l.conv_state);
                try rt.writeRowsHost(slot, @intCast(i), n, raw);
            }
        } else {
            try check(l.conv_state, .uint8, &.{ @intCast(n), r.cache.kvWidth(i) });
            try model.copyRows(r.cache.dsaSlice()[i].kv, l.conv_state, n);
        }
        try model.copyRows(r.cache.dsaSlice()[i].index, l.ssm_state, n);
    }
    if (r.mtp_enabled) {
        try check(cp.layers[0].aux_state, .bfloat16, &.{ 1, @intCast(r.dim) });
        try api.set(&r.hidden, cp.layers[0].aux_state);
    }
    r.cache.pos = cp.pos;
}

pub fn restoreEntry(_: *pc.HotPrefixCache, r: State, e: *pc.Entry, cap: usize, prompt: []const u32) !usize {
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, @min(cap, prompt.len)) orelse return 0;
    if (cp.isReleased()) return 0;
    if (r.offload_rt != null) {
        const gdp_n: usize = r.spec.gdp_count;
        const dsa_n: usize = r.spec.dsa_count;
        for (cp.layers[gdp_n..], 0..) |l, i| {
            if (committed(cp.pos, i, dsa_n) > 0 and l.conv_state.ctx == null) return 0;
        }
    }
    try install(r, cp);
    return cp.pos;
}

const DiskInto = struct {
    r: State,
    pos: usize,
    kvp_required: bool = false,
    gdp_hist: [native.max_gdp]bool = @splat(false),
    gdp_state: [native.max_gdp]bool = @splat(false),
    dsa_kv: [native.max_dsa + 1]usize = @splat(0),
    dsa_idx: [native.max_dsa + 1]usize = @splat(0),
    got_hidden: bool = false,
    failed: ?anyerror = null,

    fn fail(self: *DiskInto, e: anyerror) anyerror {
        self.failed = e;
        return e;
    }

    fn matches(arr: api.Arr, dt: api.Dtype, t: vt.Named) bool {
        return t.dtype == dt and std.mem.eql(c_int, t.shape, api.getShape(arr));
    }

    fn dest(ctx: *anyopaque, li: usize, field: u1, row: usize, t: vt.Named) anyerror!?[]u8 {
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

    fn auxDest(ctx: *anyopaque, li: usize, t: vt.Named) anyerror!?[]u8 {
        const self: *DiskInto = @ptrCast(@alignCast(ctx));
        const r = self.r;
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
    }
};

fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) void {
    const tier: *disk.DiskTier = @ptrCast(@alignCast(ctx.?));
    tier.unpinKvpEntry(entry_id);
}

fn fillRowCounts(n_trunk: usize, mtp_on: bool, pos: usize, out: *[offload.max_dsa_layers]usize) []const usize {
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
    var counts: [offload.max_dsa_layers]usize = @splat(0);
    const slice = fillRowCounts(rt.n_trunk, rt.mtp_enabled, pos, &counts);
    const attached_base = try rt.restoreSlotFromKvp(slot, kvp_dir, entry_id, slice);
    if (attached_base) {
        rt.setKvpPin(slot, .{ .ctx = tier, .entry_id = entry_id, .unpin_fn = unpinKvp });
        pin_owned = false;
        rt.warmPrefillTail(slot, pos, pos -| 1);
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
    const m = model.of(xfm) catch return;
    const rt = m.kv_offload orelse return;
    const bound = m.lookupSidecarSlot(@intFromPtr(kv));
    const slot = bound orelse blk: {
        if (kv != &xfm.cache) return;
        break :blk m.own.offload_slot orelse return;
    };
    const raw_pos = if (limit_pos > 0) limit_pos else if (bound != null) m.sidecar_slots[slot].captured_pos else m.own.cache.pos;
    const pos = for (tier.entries.items) |*e| {
        if (e.id == entry_id) break @min(raw_pos, @as(usize, e.kv_len));
    } else raw_pos;
    if (pos == 0 or slot >= rt.max_slots or rt.slot_free[slot]) return;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = tier.kvpDirPath(&dir_buf) catch return;
    var counts: [offload.max_dsa_layers]usize = @splat(0);
    const slice = fillRowCounts(rt.n_trunk, rt.mtp_enabled, pos, &counts);
    const wrote = rt.snapshotSlotToKvp(slot, kvp_dir, entry_id, slice) catch |err| {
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
    const m = model.of(xfm) catch return false;
    if (m.kv_offload == null) return false;
    const binding = m.restoreBinding(@intFromPtr(kv)) orelse return false;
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
    r.offload_rt = m.kv_offload;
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

    fn step(ctx: *anyopaque, max_bytes: u64) @import("../err_name.zig").Result(bool) {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        return .from(job.point.step(max_bytes));
    }

    fn finish(ctx: *anyopaque, failed: @import("../err_name.zig").Result(void)) ?pc.LookupResult {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        defer job.hc.allocator.destroy(job);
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
            if (job.d.kvp_required and job.r.offload_rt != null) {
                restoreOffloadKvp(job.r, job.d, job.entry_id, job.point.pos) catch |e| break :blk e;
            }
            for (job.r.cache.gdpSlice()) |*g| g.cold = false;
            job.r.cache.pos = job.point.pos;
            job.target.step = job.point.pos;
            job.hc.last_restored_disk_id = job.entry_id;
            return .{
                .matched = job.point.pos,
                .full_match = false,
                .slot_owned = true,
                .disk_restore = .{ .id = job.entry_id, .rows = job.point.pos },
            };
        };
        failDiskRestore(job.d, job.r, job.target, job.old_step, job.entry_id, err, refusals, had_error);
        return null;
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
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    if (r.verify != null or match.cp == 0 or match.cp > r.limit) return null;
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
    job.* = .{
        .hc = hc,
        .d = d,
        .r = r,
        .target = target,
        .old_step = old_step,
        .entry_id = entry_id,
        .s = s,
        .into = .{ .r = r, .pos = match.cp, .kvp_required = d.kvp_required },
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
        hc.allocator.destroy(job);
        return null;
    };
    hc.pending_restore = .{ .ctx = job, .step = DiskJob.step, .finish = DiskJob.finish };
    return .{ .matched = 0, .full_match = false, .pending = true };
}

pub fn restoreDisk(hc: *pc.HotPrefixCache, d: *disk.DiskTier, r: State, target: *trunk.KVCache, ram: usize, ids: []const u32, tools: bool, media: disk.MediaLimits, _: ?pc.DflashTarget, s: api.Stream) ?pc.LookupResult {
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const old = target.step;
    var cp = d.restoreCheckpointInto(target, match.idx, match.cp, count(r), s) catch {
        target.step = old;
        return null;
    };
    defer cp.deinit(d.allocator);
    install(r, &cp) catch {
        target.step = old;
        return null;
    };
    const id = d.entries.items[match.idx].id;
    if (d.kvp_required and r.offload_rt != null) {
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
    const feed = @import("../restore_dump.zig").feedArray;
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
            const buf = try rt.gpa.alloc(u8, n * width);
            defer rt.gpa.free(buf);
            try rt.readRowsHost(slot, @intCast(i), n, buf);
            const kv_arr = try api.newData(buf.ptr, &.{ @intCast(n), @intCast(width) }, .uint8);
            defer api.free(kv_arr);
            try feed(h, kv_arr, s);
            const idx_view = try model.rows(d.index, 0, n);
            defer api.free(idx_view);
            try feed(h, idx_view, s);
        } else {
            for ([_]api.Arr{ d.kv, d.index }) |a| {
                const view = try model.rows(a, 0, n);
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
    var r: model.Request = .{ .mtp_enabled = true, .plain_keep_hidden = false };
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
    var r: model.Request = .{ .limit = 4096 };
    const ref = @import("../arch/handles.zig").RequestRef{
        .tag = .mistral5,
        .ptr = &r,
        .position_fn = &struct {
            fn f(p: *const anyopaque) usize {
                return @as(*const model.Request, @ptrCast(@alignCast(p))).cache.pos;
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

    var src = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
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
        try model.copyRows(src.cache.dsaSlice()[0].kv, kv0_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[0].index, idx0_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[1].kv, kv1_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[1].index, idx1_a, max_len);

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
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, null, pos + 1);
        try t.expectEqual(pc.CommitStatus{ .ok = pos + 1 }, st);

        var want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const want_digest = want.finalResult();

        // RAM hit via lookupImpl.
        {
            var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, null, false, &.{}, .whole);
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
            var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, null, false, &.{}, .whole);
            try t.expectEqual(pos, res.matched);
            try t.expectEqual(pos, dst_kv.step);
            try t.expectEqual(pos, offset);
            try t.expect(res.disk_restore != null);
            var got = Hash.init(.{});
            try stateDigest(&dst, &got, s);
            try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
        }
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

        hc.commit_restored = restored_disk;
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, null, pos + 1);
        try t.expectEqual(pc.CommitStatus{ .disk_only = pos + 1 }, st);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try t.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

        var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();

        const res = restoreDisk(&hc, &hc.disk.?, &dst, &dst_kv, 0, tokens[0 .. pos + 1], false, .{}, null, s) orelse return error.TestExpectedRestore;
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
            var stepped_dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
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
        var cancel_dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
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

/// The SSD namespace of a Mistral 5 load: includes `-cbias<hex>` whenever cache bias is active
/// (and `pick_tolerance == 0`, since pick tolerance suppresses cache bias on Mistral 5), so exact,
/// raw scalar, and each auto-calibrated bracket stay strictly isolated.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, _: []const u8, _: *trunk.Trunk) !?[]u8 {
    if (@import("../expert_plan.zig").shared().pick_tolerance > 0) return null;
    return @import("../arch/prefix_controller.zig").cacheBiasDiskLayoutKey(allocator, config);
}
