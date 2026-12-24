//! Snapshot / restore-point prefix cache for Muse-Glimmer-1.5:
//! - Captures all 39 SWA-2048 BF16 ring snapshots (`conv_state`) + 13 Global NoPE KV prefixes (`ssm_state`)
//! - `leanPoints` drops older global prefixes while retaining each point's fixed SWA ring snapshot
//! - Supports both RAM (`restoreEntry`) and SSD (`restoreDisk` / `setDiskGrownSpec`) restore cleanly!
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache_client.zig");
const disk = @import("../kv_disk_client.zig");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const native = @import("glimmer_state.zig");
const bill = @import("glimmer_bill.zig");
const fwd_call = @import("glimmer_forward_call.zig");

const Allocator = std.mem.Allocator;
const ModelConfig = @import("../model.zig").ModelConfig;
const Checkpoint = trunk.SSMCheckpoint;
const Hash = std.crypto.hash.sha2.Sha256;

pub const State = *native.Request;

pub const checkpoint_stride: usize = 4096;
pub const entry_checkpoint_cap: u32 = 8;
pub const disk_checkpoint_cap: u32 = @import("../arch/prefix_controller.zig").default_disk_checkpoint_cap;

pub fn checkpointsRequired(_: *const ModelConfig) bool {
    return true;
}

pub fn restorePointModel(_: *trunk.Trunk) bool {
    return true;
}

pub fn checkpointMax(_: u32) u32 {
    return 1;
}

pub fn entryCheckpointMax(global: u32) u32 {
    return @import("../arch/prefix_controller.zig").checkpointMaxCap(entry_checkpoint_cap, global);
}

pub fn requestCaptureBackoff(_: u32, _: usize, _: usize) usize {
    return 0;
}

pub fn reset(r: State) void {
    r.reset();
}

fn layerCount(r: State) usize {
    return @as(usize, r.spec.swa_count) + @as(usize, r.spec.full_count);
}

fn holdsRows(cp: *const Checkpoint) bool {
    return !cp.lean and !cp.isReleased() and cp.layers.len > 0;
}

/// Global NoPE rows of an earlier point are a prefix of every later point's rows on the same prompt,
/// so an entry keeps global rows only on its newest point; older points stay lean (keeping SWA rings).
pub fn leanPoints(cps: []Checkpoint) void {
    var i = cps.len;
    while (i > 0 and !holdsRows(&cps[i - 1])) i -= 1;
    for (cps[0 .. i -| 1]) |*cp| {
        if (!holdsRows(cp)) continue;
        for (cp.layers) |*l| {
            if (l.ssm_state.ctx != null) {
                api.free(l.ssm_state);
                l.ssm_state = api.none;
                l.initialized = false;
            }
        }
        cp.lean = true;
    }
}

pub fn setDiskGrownSpec(allocator: Allocator, config: *const ModelConfig, d: *disk.DiskTier) !void {
    d.points_hold_state = true;
    const c = cfg.Config.ofPtr(config) orelse return;
    const swa_n: usize = c.num_sliding_layers;
    const full_n: usize = c.num_full_layers;
    const divs = try allocator.alloc(u32, swa_n + full_n);
    defer allocator.free(divs);
    @memset(divs[0..swa_n], 0);
    @memset(divs[swa_n..], 1);
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16;
    const row_bytes = bill.globalBytesPerToken(c, kv_mode.toKvBits());
    try d.setGrownSpec(@intCast(checkpoint_stride), divs, row_bytes);
}

pub fn checkpointReserve(config: *const ModelConfig, seq: u64, kv_bits: u64) u64 {
    const policy = @import("../billing/policy.zig");
    if (seq == 0 or policy.launchCheckpointStride(config) == 0) return 0;
    const c = cfg.Config.ofPtr(config) orelse return 0;
    const per_cp = bill.stateBytesFor(c, kv_bits, seq);
    const ram_only = !policy.diskTierOn(config) and (config.prefix_cache.isRamActive() or policy.ramTierOn(config));
    const lean_cap = entryCheckpointMax(@import("../runtime_state.zig").shared().ssm_checkpoint_max);
    const lean: u64 = if (ram_only) @as(u64, lean_cap -| 1) *| bill.swaRingBytes(c) else 0;
    return 2 *| per_cp +| lean;
}

pub fn diskLayoutKey(allocator: Allocator, config: *const ModelConfig, _: []const u8, _: *trunk.Trunk) !?[]u8 {
    const c = cfg.Config.ofPtr(config) orelse return null;
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16;
    return try std.fmt.allocPrint(allocator, "glimmer-v1-swa{d}x{d}-full{d}-kv{s}", .{
        c.num_sliding_layers,
        c.swaRingCapacity(),
        c.num_full_layers,
        @tagName(kv_mode),
    });
}

fn captureRows(a: api.Arr, n: usize) !api.Arr {
    const view = try types.rows(a, 0, n);
    defer api.free(view);
    return api.copyOwned(view);
}

pub fn captureRequest(a: Allocator, r: State, pos: usize, s: api.Stream) !Checkpoint {
    if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
    if (pos == 0 or r.cache.pos != pos) return error.GlimmerCachePositionMismatch;
    const scope = api.enter(s);
    defer scope.end();
    const swa_n: usize = r.spec.swa_count;
    const full_n: usize = r.spec.full_count;
    var cp: Checkpoint = .{ .pos = pos, .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, swa_n + full_n) };
    @memset(cp.layers, .{ .conv_state = api.none, .ssm_state = api.none, .initialized = false });
    errdefer cp.deinit(a);

    for (r.cache.swaConst(), cp.layers[0..swa_n]) |swa_buf, *l| {
        if (swa_buf.ctx == null) return error.GlimmerCheckpointMismatch;
        l.conv_state = try api.copyOwned(swa_buf);
        l.initialized = true;
    }
    for (r.cache.globalConst(), cp.layers[swa_n..]) |g_buf, *l| {
        if (g_buf.ctx == null) return error.GlimmerCheckpointMismatch;
        l.ssm_state = try captureRows(g_buf, pos);
        l.initialized = true;
    }
    return cp;
}

pub fn captureCheckpoint(a: Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, _: bool) !?Checkpoint {
    const m = try fwd_call.of(xfm);
    const r = fwd_call.modelRequest(m, ctx);
    return try captureRequest(a, r, pos, fwd_call.modelStream(m));
}

fn rowHolder(cps: []const Checkpoint, cp: *const Checkpoint) ?*const Checkpoint {
    if (!cp.lean) return cp;
    for (cps) |*later| if (later.pos > cp.pos and holdsRows(later)) return later;
    return null;
}

fn install(r: State, cp: *const Checkpoint, rows_cp: *const Checkpoint) !void {
    if (r.verify_start_pos != null or cp.isReleased() or cp.pos == 0 or cp.pos > r.limit or cp.layers.len != layerCount(r)) {
        return error.GlimmerCheckpointMismatch;
    }
    const borrowed = rows_cp != cp;
    if (borrowed != cp.lean or !holdsRows(rows_cp) or rows_cp.pos < cp.pos or rows_cp.layers.len != cp.layers.len) {
        return error.GlimmerCheckpointMismatch;
    }

    // Validate EVERY layer descriptor before reserving or mutating `r` so corrupt checkpoints
    // leave the caller's existing request state completely untouched.
    const swa_n: usize = r.spec.swa_count;
    const swa_rb = r.spec.swaRowBytes();
    const ring_c: c_int = @intCast(r.spec.ring_cap);
    for (cp.layers[0..swa_n]) |l| {
        if (!l.initialized or l.conv_state.ctx == null or api.dtype(l.conv_state) != .uint8) return error.GlimmerCheckpointMismatch;
        const sh = api.getShape(l.conv_state);
        if (sh.len != 2 or sh[0] != ring_c or sh[1] != swa_rb) return error.GlimmerCheckpointMismatch;
    }
    const g_rb = r.spec.globalRowBytes();
    for (rows_cp.layers[swa_n..]) |l| {
        if (!l.initialized or l.ssm_state.ctx == null or api.dtype(l.ssm_state) != .uint8) return error.GlimmerCheckpointMismatch;
        const sh = api.getShape(l.ssm_state);
        if (sh.len != 2 or sh[0] < 0 or sh[1] != g_rb) return error.GlimmerCheckpointMismatch;
        const have: usize = @intCast(sh[0]);
        if (if (borrowed) have < cp.pos else have != cp.pos) return error.GlimmerCheckpointMismatch;
    }
    const pos_u32 = std.math.cast(u32, cp.pos) orelse return error.GlimmerContextExceeded;

    try r.reserve(cp.pos);
    errdefer r.reset();
    r.clearVerify();

    for (r.cache.swaSlice(), cp.layers[0..swa_n]) |dst, l| {
        try api.copyInto(dst, l.conv_state);
    }
    for (r.cache.globalSlice(), rows_cp.layers[swa_n..]) |dst, l| {
        try types.copyRows(dst, l.ssm_state, cp.pos);
    }
    r.cache.pos = cp.pos;
    if (r.dflash) |df| {
        types.callCore("dflashStateReset", .{ df, pos_u32 });
    }
}

pub fn installRequest(r: State, cp: *const Checkpoint) !void {
    return install(r, cp, cp);
}

pub fn restoreEntry(_: *pc.HotPrefixCache, r: State, e: *pc.Entry, cap: usize, prompt: []const u32) !usize {
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, @min(cap, prompt.len)) orelse return 0;
    if (cp.isReleased()) return 0;
    const rows_cp = rowHolder(cps, cp) orelse return 0;
    try install(r, cp, rows_cp);
    return cp.pos;
}

pub fn restoreDisk(
    hc: *pc.HotPrefixCache,
    d: *disk.DiskTier,
    r: State,
    target: *trunk.KVCache,
    ram: usize,
    ids: []const u32,
    tools: bool,
    media: disk.MediaLimits,
    s: api.Stream,
) ?pc.LookupResult {
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const old = target.step;
    var cp = d.restoreCheckpointInto(target, match.idx, match.cp, layerCount(r), s) catch {
        target.step = old;
        return null;
    };
    defer cp.deinit(d.allocator);
    {
        const scope = api.enter(s);
        defer scope.end();
        install(r, &cp, &cp) catch {
            target.step = old;
            return null;
        };
    }
    const id = d.entries.items[match.idx].id;
    target.step = cp.pos;
    hc.last_restored_disk_id = id;
    return .{ .matched = cp.pos, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = id, .rows = @intCast(cp.pos) } };
}

pub fn stateDigest(r: State, h: *Hash, s: api.Stream) !void {
    const feed = @import("../restore_dump_client.zig").feedArray;
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, r.cache.pos)));
    if (r.cache.pos == 0) return;
    for (r.cache.swaConst()) |swa_buf| {
        if (swa_buf.ctx != null) try feed(h, swa_buf, s);
    }
    for (r.cache.globalConst()) |g_buf| {
        if (g_buf.ctx == null) continue;
        const view = try types.rows(g_buf, 0, r.cache.pos);
        defer api.free(view);
        try feed(h, view, s);
    }
}
