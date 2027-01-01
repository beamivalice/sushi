//! DeepSeek-V4.1 prefix-cache state. A restore point is the request's whole state at one position
//! (`dsv41_snapshot.captureState`: window rings, open pooling groups, compressed and index rows, DSpark
//! stage windows), stored as an `SSMCheckpoint` whose layers are the model's slots, so the cache's
//! checkpoint list, thinning, merge and byte bill serve it unchanged.
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const transformer = @import("../trunk.zig");
const model = @import("dsv41_forward_call.zig");
const dsv41_snapshot = @import("dsv41_forward_call.zig");
const expert_usage = @import("../expert_usage.zig");
const testing = std.testing;
const KVCache = transformer.KVCache;
const SSMCheckpoint = transformer.SSMCheckpoint;
const dsv41_model = @import("dsv41_forward_call.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const log = @import("../log.zig");
const pc = @import("../prefix_cache_client.zig");
const kv_quant = @import("../kv_quant.zig");
const prefix_arch = @import("../arch/prefix.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const restore_dump = @import("../restore_dump_client.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const store = @import("dsv41_store.zig");
const cfg_mod = @import("dsv41_config.zig");
const live_points = @import("../live_points.zig");
const expectError = @import("../test_expect.zig").expectError;

const Bridge = prefix_controller.EngineBridge(.{
    .pc = pc,
    .kv_disk_cache = kv_disk_cache,
    .live_points = live_points,
    .mlx = mlx,
    .trunk = transformer,
});
const Ctrl = prefix_controller.Controller(Bridge, Adapter);

/// Tokens a prompt's chunk loop holds back for its last forward: those after the last assistant opener (`opener`
/// its id), so the prompt-end snapshot sits before that opener. The pinned template renders everything before it the
/// same once the turn is history, where the think tag after it turns. Null (the shared count) when the last
/// forward would then be wider than a decode-width pass or the prompt's end holds no opener.
pub fn snapshotBackoff(opener: u32, prompt_ids: []const u32) ?usize {
    const n = prompt_ids.len;
    var i = n;
    while (i > 0 and n - i < cfg_mod.narrow_rows) {
        i -= 1;
        if (prompt_ids[i] == opener) return n - 1 - i;
    }
    return null;
}

/// The model whose request state a lookup restores into.
pub const State = *dsv41_model.Model;

/// What the hot cache keeps beside its entries: the record of each conversation whose state stays live between its
/// turns, which the next turn's state can be rolled back to.
pub const CacheState = Lives;

pub fn parkAllowance(hc: *const pc.HotPrefixCache) u64 {
    const retention = @import("dsv41_retention.zig");
    if (hc.seats_ram_enabled) return retention.parkAllowance(true, hc.seat_ram_cap, hc.residentBytes());
    return retention.parkAllowance(hc.ram_enabled, hc.max_kv_bytes, hc.residentBytes());
}

pub fn lives(hc: *pc.HotPrefixCache) *Lives {
    return hc.arch.ensure(.dsv41, Lives, hc.allocator) catch unreachable;
}

pub fn livesConst(hc: *const pc.HotPrefixCache) ?*const Lives {
    return hc.arch.get(.dsv41, Lives);
}

/// A one-row load keeps one record, of the state its model parks; a load that joins rows one per seat
/// (`dsv41_model.Seat`), by the seat's index.
pub const Lives = prefix_controller.Lives(Live);

/// Record `i`'s tokens, null past the last (`prefix_arch.liveRecord`).
pub fn liveRecord(cs: *const Lives, i: usize) ?prefix_arch.LiveRecord {
    return Ctrl.liveRecord(prefix_arch.LiveRecord, cs, i);
}

/// A one-row load's record (seat 0's on a load that joins rows).
pub fn records(hc: *pc.HotPrefixCache) []Live {
    return &Adapter.livesOf(hc).recs;
}

pub fn liveOf(hc: *pc.HotPrefixCache) *Live {
    return Ctrl.liveOf(hc);
}

/// The record of the state `m` runs: a one-row load's one, else that of the seat the lent request holds. Null for a
/// joined request with no seat and for the model's own state, which keep none: their points go to the SSD tier.
pub fn liveFor(hc: *pc.HotPrefixCache, m: *const dsv41_model.Model) ?*Live {
    return Ctrl.liveFor(hc, m);
}

/// Bytes the cache's live record of a one-row load's last request holds.
pub fn liveBytes(hc: *pc.HotPrefixCache) u64 {
    return liveOf(hc).bytes();
}

/// With joined rows a lookup restores into the request `dsv41_sched.restoreTarget` lent; with none lent it refuses.
pub fn checkLent(m: State) !void {
    return dsv41_model.checkLent(m);
}

/// When set during `releaseSeatsForVariant`, `seatMatch` spares only ablated seats
/// (an incoming ablated request whose exact profile is not carried in `ParkedAsk`).
threadlocal var release_ablated_only: bool = false;

pub fn liveVariant(m: State) bool {
    return m.lookup_ablation != null;
}

fn variantMatches(live: *const Live, m: *const model.Model) bool {
    if (release_ablated_only and m.lookup_ablation == null) return live.ablation != null;
    const key = @import("../ablation.zig").ablationCacheKey;
    return std.mem.eql(u8, &key(live.ablation), &key(m.lookup_ablation));
}

pub fn reset(m: State) void {
    dsv41_model.resetState(m);
}

/// The model's state at its position as a restore tape digests it: the arrays a restore point holds.
pub fn stateDigest(m: State, h: *std.crypto.hash.sha2.Sha256, _: mlx.mlx_stream) !void {
    const st = try model.ensureState(m);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, st.n)));
    const base_slots = dsv41_snapshot.slotCount(m);
    const slots = try m.gpa.alloc(store.Slot, base_slots + st.extra_rings.len);
    defer m.gpa.free(slots);
    @memset(slots, store.nil_slot);
    try dsv41_snapshot.captureStateShared(m, slots[0..base_slots]);
    defer for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
    if (st.extra_rings.len > 0) try store.captureExtraSlots(st, slots[base_slots..], true, model.stateStream(m));
    for (slots) |sl| for (sl) |a| try restore_dump.feedArray(h, a, m.s);
}

/// The request state is a checkpoint: without checkpoints nothing restores.
pub fn checkpointsRequired(config: *const @import("../model.zig").ModelConfig) bool {
    _ = config;
    return true;
}

pub fn handover(self: *pc.HotPrefixCache, m: State, _: mlx.mlx_stream) void {
    Ctrl.handover(self, m);
}

/// Snapshot layers a restore point holds: each model slot's four arrays ride two layers' conv and ssm fields
/// (the aux and pooled fields mean a QSA history to the cache, so they stay empty). A slot array the
/// state does not hold is a one-byte placeholder, which keeps every field a real array for the file format.
pub fn snapshotLayers(m: *const model.Model) usize {
    const extra = if (model.currentState(m) catch null) |st| st.extra_rings.len else 0;
    return 2 * (dsv41_snapshot.slotCount(m) + extra);
}

fn placeholder() mlx.HostArrayRefused!mlx.mlx_array {
    const zero: [1]u8 = .{0};
    return try mlx.newData(&zero, &[_]c_int{1}, .uint8);
}

/// `a`, or for an absent slot the checkpoint's one placeholder, shared: `first` is the handle that made it.
fn orPlaceholder(a: mlx.mlx_array, first: *mlx.mlx_array, placeholder_src: ?mlx.mlx_array) !mlx.mlx_array {
    if (a.ctx != null) return a;
    if (first.ctx == null) {
        if (placeholder_src) |ph| {
            var copy = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_array_set(&copy, ph));
            first.* = copy;
            return copy;
        }
        first.* = placeholder() catch return error.Dsv41CheckpointPlaceholder;
        return first.*;
    }
    var again = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(again);
    try mlx.check(mlx.mlx_array_set(&again, first.*));
    return again;
}

/// The model's state at `pos`, which must be where the request stands, as an owned checkpoint.
pub fn capture(allocator: std.mem.Allocator, m: *model.Model, pos: usize) !transformer.SSMCheckpoint {
    return captureWith(allocator, m, pos, false, false);
}

/// `capture` omitting offloaded `ls.comp` rows (which ride `.kvp` sidecars on SSD) while still owning
/// non-offloaded arrays when a short prefill point cannot share live row buffers across forwards.
pub fn captureOwnedForDisk(allocator: std.mem.Allocator, m: *model.Model, pos: usize) !transformer.SSMCheckpoint {
    return captureWith(allocator, m, pos, false, true);
}

/// `capture` whose rows share the request's own (`dsv41_snapshot.captureStateShared`): for a restore point the SSD tier stages
/// and releases before the next forward, so the prefill holds no copy of the state.
pub fn captureShared(allocator: std.mem.Allocator, m: *model.Model, pos: usize) !transformer.SSMCheckpoint {
    return captureWith(allocator, m, pos, true, true);
}

fn captureWith(allocator: std.mem.Allocator, m: *model.Model, pos: usize, share: bool, omit_offload_comp: bool) !transformer.SSMCheckpoint {
    const st = try model.ensureState(m);
    if (st.n != pos) return error.Dsv41CachePositionMismatch;
    const base_slots = dsv41_snapshot.slotCount(m);
    const extra = st.extra_rings.len;
    const slots = try allocator.alloc(store.Slot, base_slots + extra);
    defer allocator.free(slots);
    @memset(slots, store.nil_slot);
    try if (share)
        dsv41_snapshot.captureStateShared(m, slots[0..base_slots])
    else if (omit_offload_comp)
        dsv41_snapshot.captureStateOmittingOffloadComp(m, slots[0..base_slots])
    else
        dsv41_snapshot.captureState(m, slots[0..base_slots]);
    if (extra > 0) {
        errdefer for (slots[0..base_slots]) |*sl| dsv41_snapshot.freeSlot(sl);
        try store.captureExtraSlots(st, slots[base_slots..], share, model.stateStream(m));
    }
    const ph = m.placeholder orelse try m.ensurePlaceholder();
    return fromSlots(allocator, slots, pos, ph);
}

/// The checkpoint that takes ownership of the arrays in `slots`, which are freed on a failure.
fn fromSlots(allocator: std.mem.Allocator, slots: []store.Slot, pos: usize, placeholder_src: ?mlx.mlx_array) !transformer.SSMCheckpoint {
    const layers = allocator.alloc(transformer.SSMCacheEntrySnapshot, 2 * slots.len) catch |err| {
        for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
        return err;
    };
    // Filled in order, so a failure frees the snapshots made and the slots not yet taken.
    var first: mlx.mlx_array = .{ .ctx = null };
    for (0..2 * slots.len) |at| {
        const sl = &slots[at / 2];
        const h = at % 2;
        errdefer {
            for (layers[0..at]) |l| {
                _ = mlx.mlx_array_free(l.conv_state);
                _ = mlx.mlx_array_free(l.ssm_state);
            }
            for (slots[at / 2 ..]) |*rest| dsv41_snapshot.freeSlot(rest);
            allocator.free(layers);
        }
        const conv = try orPlaceholder(sl[2 * h], &first, placeholder_src);
        sl[2 * h] = .{ .ctx = null };
        errdefer _ = mlx.mlx_array_free(conv);
        const ssm = try orPlaceholder(sl[2 * h + 1], &first, placeholder_src);
        sl[2 * h + 1] = .{ .ctx = null };
        layers[at] = .{ .conv_state = conv, .ssm_state = ssm, .initialized = true };
    }
    return .{ .pos = pos, .layers = layers };
}

/// A kept point of the live state as the checkpoint `captureShared` took there, its rows views of the live ones.
fn captureLive(allocator: std.mem.Allocator, m: *model.Model, p: *const LivePoint) !transformer.SSMCheckpoint {
    const base_slots = dsv41_snapshot.slotCount(m);
    if (p.slots.len < base_slots) return error.Dsv41CheckpointMismatch;
    const slots = try allocator.alloc(store.Slot, p.slots.len);
    defer allocator.free(slots);
    @memset(slots, store.nil_slot);
    try dsv41_snapshot.captureLiveShared(m, p.slots[0..base_slots], p.pos, slots[0..base_slots]);
    if (p.slots.len > base_slots) {
        errdefer for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
        for (p.slots[base_slots..], slots[base_slots..]) |src, *dst| {
            for (0..3) |k| try store.shareInto(&dst[k], src[k]);
        }
    }
    const ph = m.placeholder orelse try m.ensurePlaceholder();
    return fromSlots(allocator, slots, p.pos, ph);
}

/// Makes the request's state `cp` over the first `cp.pos` of `ids`; the checkpoint's arrays are shared.
/// Accepts checkpoints written with either `dspark` on or off and any valid verify slack (`0` or
/// `ring_slack..=max_verify_slack`), remapping trunk window rings across `window + src_slack` <->
/// `window + dst_slack` and ignoring/zeroing optional DSpark stage rings.
pub fn restore(m: *model.Model, cp: *const transformer.SSMCheckpoint, ids: []const u32) !void {
    if (cp.layers.len % 2 != 0) return error.Dsv41CheckpointMismatch;
    const total_slots = cp.layers.len / 2;
    const cur_has_ds = m.dspark != null;
    const expected_extra: ?usize = if (m.loop) |lp|
        lp.extraLayers()
    else if (model.currentState(m) catch null) |cur|
        (if (cur.extra_rings.len > 0) cur.extra_rings.len else null)
    else
        null;

    const cur_base = store.slotCountFor(&m.cfg, cur_has_ds);
    const alt_base = store.slotCountFor(&m.cfg, !cur_has_ds);
    const saved_has_ds: bool = blk: {
        if (cp.layers.len >= 2 and store.present(cp.layers[0].conv_state)) {
            const w0 = store.dim(cp.layers[0].conv_state, 0);
            if (w0 == m.cfg.window) break :blk false;
            if (!cfg_mod.isValidWindowCap(w0, m.cfg.window)) return error.Dsv41CheckpointMismatch;
        }
        if (expected_extra) |exp_e| {
            if (total_slots == cur_base + exp_e) break :blk cur_has_ds;
            if (m.cfg.n_mtp > 0 and total_slots == alt_base + exp_e) break :blk !cur_has_ds;
            return error.Dsv41CheckpointMismatch;
        }
        if (total_slots == cur_base) break :blk cur_has_ds;
        if (m.cfg.n_mtp > 0 and total_slots == alt_base) break :blk !cur_has_ds;
        const no_ds_base = store.slotCountFor(&m.cfg, false);
        if (total_slots > no_ds_base) {
            if (m.cfg.n_mtp == 0) break :blk false;
            // With `w0 > window` (verify slack in `ring_slack..=max_verify_slack`), `extra_rings[0]` carries verify slack rows while DSpark `ds[0]` is always `cfg.window` rows.
            const first = cp.layers[2 * no_ds_base].conv_state;
            break :blk total_slots >= no_ds_base + m.cfg.n_mtp and store.present(first) and store.dim(first, 0) == m.cfg.window;
        }
        return error.Dsv41CheckpointMismatch;
    };
    const saved_base = store.slotCountFor(&m.cfg, saved_has_ds);
    if (total_slots < saved_base) return error.Dsv41CheckpointMismatch;
    const extra = total_slots - saved_base;
    if (expected_extra) |exp_e| {
        if (extra != exp_e) return error.Dsv41CheckpointMismatch;
    }
    const slots = try m.gpa.alloc(store.Slot, total_slots);
    defer m.gpa.free(slots);
    for (slots, 0..) |*sl, i| {
        const lo = cp.layers[2 * i];
        const hi = cp.layers[2 * i + 1];
        sl.* = .{ lo.conv_state, lo.ssm_state, hi.conv_state, hi.ssm_state };
    }
    const base_extra_win = m.extraRingWindow();
    const expected_src_extra_cap: usize = if (extra > 0) blk: {
        const e0 = slots[saved_base][0];
        if (!store.present(e0)) return error.Dsv41CheckpointMismatch;
        const ew = store.dim(e0, 0);
        if (!cfg_mod.isValidWindowCap(ew, base_extra_win)) return error.Dsv41CheckpointMismatch;
        break :blk ew;
    } else base_extra_win;
    const expected_dst_extra_cap = base_extra_win + (if (m.hasVerifySlack()) @as(usize, m.verifySlack()) else 0);
    for (slots[saved_base..]) |sl| {
        if (!store.present(sl[0]) or store.dim(sl[0], 0) != expected_src_extra_cap or store.dim(sl[0], 1) != m.cfg.head_dim) {
            return error.Dsv41CheckpointMismatch;
        }
        if (mlx.mlx_array_dtype(sl[0]) != m.act) return error.Dsv41CheckpointMismatch;
    }
    errdefer dsv41_model.resetState(m);
    try dsv41_snapshot.restoreStateWithDspark(m, slots[0..saved_base], saved_has_ds, cp.pos, ids);
    if (extra > 0) {
        const st = try model.ensureState(m);
        const s = model.stateStream(m);
        if (st.extra_rings.len == 0) {
            try st.initExtraRings(extra, expected_dst_extra_cap, m.cfg.head_dim, mlx.mlx_array_dtype(slots[saved_base][0]), s);
            try store.ensureFixedOwnersWith(st, &m.cfg, m.act, cur_has_ds, m.hasVerifySlack(), s);
        }
        if (expected_src_extra_cap == expected_dst_extra_cap) {
            try store.restoreExtraSlots(st, slots[saved_base..], s);
        } else {
            for (st.extra_rings, slots[saved_base..]) |*ls, sl| {
                const src_dt = mlx.mlx_array_dtype(sl[0]);
                ls.win.dt = src_dt;
                @memset(try mlx.engine.hostWritable(ls.win.buf.array), 0);
                const src_ring: store.Ring = .{
                    .buf = mlx_pages.InPlace.adopt(sl[0], .ring),
                    .cap = expected_src_extra_cap,
                    .width = ls.win.width,
                    .dt = src_dt,
                };
                try ls.win.copyRowsFrom(&src_ring, 0, cp.pos, s);
            }
        }
    }
}

/// Restore points a finished request keeps in RAM beside its live state: the deepest few, a point's fixed arrays only.
pub const live_point_cap: u32 = prefix_controller.default_live_point_cap;

/// One kept restore point: the fixed arrays (`captureState`'s non-row slots) at `pos`.
/// `disk_id`: the SSD tier entry the point's state was written to or restored from. Whether the tier still holds it
/// there is the tier's to say (`DiskTier.holdsPoint`): its budget, a cache clear or a poisoned read remove entries.
pub const LivePoint = struct { pos: usize, slots: []store.Slot, disk_id: ?u64 = null };

/// The slot's last request, as the next one can roll its live state back into: the points it took and the tokens the
/// state covers. The rows are the live state's own, append-only, so a point costs its fixed arrays alone. Held only
/// while the model runs the state it was recorded for (`store.State.id`).
pub const Live = struct {
    session_tag: [32]u8 = @splat(0),
    ablation: ?@import("../ablation.zig").Active = null,
    points: std.ArrayList(LivePoint) = .empty,
    tokens: []u32 = &.{},
    has_tools: bool = false,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    /// Media blocks of the published turn, so rollback and partial flushes truncate `vision_key` cleanly.
    media_chain: []pc.MediaSpan = &.{},
    /// SSD entry and rows this live state restored from, for segment linking on flush.
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    /// The KV scheme of the slot cache the record was published from: the SSD tier keys its entries on it.
    quant: kv_quant.KVQuantConfig = .dense,
    state_id: u64 = 0,
    /// Rows below this position are the request's restore or rollback: taken from a stored entry, not computed by it.
    base: usize = 0,
    /// A request finished over it; false while one is running, whose state is moving past the points.
    ready: bool = false,
    /// A request rolled the record back and runs past its last point: the tokens and points up to that point still
    /// stand, for the request's retry and a flush, until it publishes its own.
    open: bool = false,

    pub fn deinit(self: *Live, allocator: std.mem.Allocator) void {
        self.clear(allocator);
        self.points.deinit(allocator);
    }

    pub fn clear(self: *Live, allocator: std.mem.Allocator) void {
        for (self.points.items) |*p| freePoint(allocator, p);
        self.points.clearRetainingCapacity();
        allocator.free(self.tokens);
        self.tokens = &.{};
        allocator.free(self.media_chain);
        self.media_chain = &.{};
        self.vision_key = 0;
        self.media_start = null;
        self.restored_disk = null;
        self.ready = false;
        self.open = false;
        self.base = 0;
    }

    fn freePoint(allocator: std.mem.Allocator, p: *LivePoint) void {
        for (p.slots) |*sl| dsv41_snapshot.freeSlot(sl);
        allocator.free(p.slots);
    }

    /// RAM the record holds beyond the model's own state: the points' arrays and the token ids.
    pub fn bytes(self: *const Live) u64 {
        var n: u64 = @as(u64, self.tokens.len) * @sizeOf(u32);
        for (self.points.items) |p| for (p.slots) |sl| for (sl) |a| {
            n += store.arrayBytes(a);
        };
        return n;
    }

    fn preparePointSlot(self: *Live, allocator: std.mem.Allocator, n_slots: usize, pos: usize, pending_media_start: ?u32) ![]store.Slot {
        if (self.ready and !self.open) self.clear(allocator);
        prefix_controller.dropPointsAtOrPast(LivePoint, &self.points, pos, allocator, freePoint);
        const eff_ms = if (self.media_start) |p| (if (pending_media_start) |q| @min(p, q) else p) else pending_media_start;
        prefix_controller.trimPointsForAppend(LivePoint, &self.points, live_point_cap, self.open, self.base, eff_ms, allocator, freePoint);
        const slots = try allocator.alloc(store.Slot, n_slots);
        @memset(slots, store.nil_slot);
        return slots;
    }

    /// Keeps the fixed arrays of `cp`, a point of the request now running, and drops the shallowest past the cap.
    /// On Cooler with pre-allocated `Points` slots, copies into a free slot instead of retaining references to live
    /// state arrays or allocating from the pool.
    pub fn keep(self: *Live, allocator: std.mem.Allocator, m: *model.Model, cp: *const transformer.SSMCheckpoint, disk_id: ?u64) !void {
        return self.keepWithMedia(allocator, m, cp, disk_id, null);
    }

    pub fn keepWithMedia(self: *Live, allocator: std.mem.Allocator, m: *model.Model, cp: *const transformer.SSMCheckpoint, disk_id: ?u64, pending_media_start: ?u32) !void {
        const extra = if (model.currentState(m) catch null) |st| st.extra_rings.len else 0;
        const n_slots = dsv41_snapshot.slotCount(m) + extra;
        if (cp.layers.len != 2 * n_slots) return error.Dsv41CheckpointMismatch;
        const slots = try self.preparePointSlot(allocator, n_slots, cp.pos, pending_media_start);
        errdefer {
            for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
            allocator.free(slots);
        }
        if ((try model.liveSlot(m)).*) |*st| if (st.points != null) {
            const src_slots = try allocator.alloc(store.Slot, n_slots);
            defer allocator.free(src_slots);
            @memset(src_slots, store.nil_slot);
            for (src_slots, 0..) |*sl, j| {
                if (j < 2 * m.cfg.layers and j % 2 == 1) continue;
                const lo = cp.layers[2 * j];
                const hi = cp.layers[2 * j + 1];
                for ([4]mlx.mlx_array{ lo.conv_state, lo.ssm_state, hi.conv_state, hi.ssm_state }, 0..) |a, k| {
                    if (store.present(a)) sl[k] = a;
                }
            }
            try store.copyCheckpointIntoFixedSlot(st, &m.cfg, src_slots, model.stateStream(m), slots);
            try self.points.append(allocator, .{ .pos = cp.pos, .slots = slots, .disk_id = disk_id });
            return;
        };
        for (slots, 0..) |*sl, j| {
            if (j < 2 * m.cfg.layers and j % 2 == 1) continue;
            const lo = cp.layers[2 * j];
            const hi = cp.layers[2 * j + 1];
            for ([4]mlx.mlx_array{ lo.conv_state, lo.ssm_state, hi.conv_state, hi.ssm_state }, 0..) |a, k| {
                if (!store.present(a)) continue;
                sl[k] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&sl[k], a));
            }
        }
        try self.points.append(allocator, .{ .pos = cp.pos, .slots = slots, .disk_id = disk_id });
    }

    /// Captures a restored state (`restoreDiskInto`) directly into a pre-allocated `Points` slot, zero pool asks.
    pub fn keepRestoredFromState(self: *Live, allocator: std.mem.Allocator, m: *model.Model, pos: usize, disk_id: ?u64) !void {
        const st = try model.ensureState(m);
        if (st.n != pos) return error.Dsv41CachePositionMismatch;
        const slots = try self.preparePointSlot(allocator, dsv41_snapshot.slotCount(m) + st.extra_rings.len, pos, null);
        errdefer {
            for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
            allocator.free(slots);
        }
        try store.captureFixedSlot(st, &m.cfg, model.stateStream(m), slots);
        try self.points.append(allocator, .{ .pos = pos, .slots = slots, .disk_id = disk_id });
        self.base = pos;
        self.restored_disk = if (disk_id) |id| .{ .id = id, .rows = @intCast(pos) } else null;
    }

    /// `keep` for the point a request restored from: its rows below it came from a stored entry.
    pub fn keepRestored(self: *Live, allocator: std.mem.Allocator, m: *model.Model, cp: *const transformer.SSMCheckpoint, disk_id: ?u64) !void {
        try self.keep(allocator, m, cp, disk_id);
        self.base = cp.pos;
        self.restored_disk = if (disk_id) |id| .{ .id = id, .rows = @intCast(cp.pos) } else null;
    }

    /// Whether a point of the record is still only here, not on `disk`.
    pub fn unflushed(self: *const Live, disk: ?*const kv_disk_cache.DiskTier) bool {
        return self.ready and live_points.anyUnflushedFrom(self.points.items, self.base, disk);
    }

    /// The request over the state finished with `tokens` as its history: its points become what the next one may roll back to.
    pub fn publish(self: *Live, allocator: std.mem.Allocator, m: *const model.Model, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?u32) !void {
        return self.publishWithChain(allocator, m, tokens, has_tools, vision_key, media_start, &.{});
    }

    pub fn publishWithChain(self: *Live, allocator: std.mem.Allocator, m: *const model.Model, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?u32, media_chain: []const pc.MediaSpan) !void {
        const st = (try model.currentState(m)) orelse return self.clear(allocator);
        const covered = @min(st.n, tokens.len);
        self.dropPointsPast(allocator, covered);
        allocator.free(self.tokens);
        self.tokens = &.{};
        allocator.free(self.media_chain);
        self.media_chain = &.{};
        if (self.points.items.len == 0) return self.clear(allocator);
        self.tokens = allocator.dupe(u32, tokens[0..covered]) catch return self.clear(allocator);
        self.media_chain = if (media_chain.len > 0) allocator.dupe(pc.MediaSpan, media_chain) catch return self.clear(allocator) else &.{};
        const stamped = pc.truncatedMediaKey(self.media_chain, vision_key, if (media_start) |v| @as(usize, v) else null, covered);
        self.has_tools = has_tools;
        self.vision_key = stamped.key;
        self.media_start = stamped.start;
        self.state_id = st.id;
        self.session_tag = if (m.bound) |r| r.session_tag else @splat(0);
        self.ablation = if (m.bound) |r| r.ablation else null;
        self.ready = true;
        self.open = false;
    }

    /// The deepest point a request over `prompt` may roll the live state back to: at most `media_cap` tokens in, short of
    /// the prompt's end. Rows the reply grew past the request's own bill are trimmed by the rollback (`rollbackState`).
    pub fn pick(self: *const Live, m: *const model.Model, prompt: []const u32, has_tools: bool, media_cap: usize) !?usize {
        return self.pickIn((try model.currentState(m)) orelse return null, prompt, has_tools, media_cap);
    }

    /// The deepest point left by the turn's own prompt past its restored/rolled-back base (`self.base`) and short of
    /// `end` (the prompt's length): where a regenerate/edit of that prompt lands, never a shared restored prefix at
    /// `self.base`.
    pub fn pointBelow(self: *const Live, end: usize) ?usize {
        return prefix_controller.pointBelow(self.points.items, self.base, end);
    }

    /// Drops any points deeper than `pos` (e.g. unpublished prefill points on a cancelled rolled-back turn).
    pub fn dropPointsPast(self: *Live, allocator: std.mem.Allocator, pos: usize) void {
        prefix_controller.dropPointsPast(LivePoint, &self.points, pos, allocator, freePoint);
    }

    /// `pick` over `st`, the state the record would be rolled back in.
    pub fn pickIn(self: *const Live, st: *const store.State, prompt: []const u32, has_tools: bool, media_cap: usize) ?usize {
        _ = has_tools;
        if (!self.ready or self.state_id != st.id) return null;
        const limit = prefix_controller.restoreLimit(prefix_controller.sharedPrefixLen(self.tokens, prompt), st.n, prompt.len, media_cap);
        return prefix_controller.bestPointAtOrBelow(self.points.items, limit);
    }

    /// Rolls the live state back to point `idx`; the points past it go, and the record is open until its request publishes.
    /// The tokens up to the point stay: a request cancelled or failed before it publishes leaves the record as of the
    /// point, which its retry rolls back to again and a handover flushes.
    pub fn rollback(self: *Live, allocator: std.mem.Allocator, m: *model.Model, idx: usize, prompt: []const u32) !void {
        const p = self.points.items[idx];
        const base_slots = dsv41_snapshot.slotCount(m);
        const st = if ((try model.liveSlot(m)).*) |*s| s else return error.Dsv41NoLiveState;
        if (p.slots.len != base_slots + st.extra_rings.len) return error.Dsv41CheckpointMismatch;
        for (st.extra_rings, p.slots[base_slots..]) |*ls, sl| {
            if (!store.present(sl[0]) or store.dim(sl[0], 0) != ls.win.cap or store.dim(sl[0], 1) != ls.win.width) {
                return error.Dsv41CheckpointMismatch;
            }
            if (mlx.mlx_array_dtype(sl[0]) != ls.win.dt) return error.Dsv41CheckpointMismatch;
        }
        const kept = try allocator.dupe(u32, self.tokens[0..p.pos]);
        errdefer allocator.free(kept);
        {
            errdefer dsv41_model.resetState(m);
            try dsv41_snapshot.rollbackState(m, p.slots[0..base_slots], p.pos, prompt);
            if (p.slots.len > base_slots) {
                try store.rollbackExtraSlots(st, p.slots[base_slots..], model.stateStream(m));
            }
        }
        self.dropPointsPast(allocator, p.pos);
        allocator.free(self.tokens);
        self.tokens = kept;
        const stamped = pc.truncatedMediaKey(self.media_chain, self.vision_key, if (self.media_start) |v| @as(usize, v) else null, p.pos);
        self.vision_key = stamped.key;
        self.media_start = stamped.start;
        self.open = true;
        self.base = p.pos;
    }
};

/// The SSD tier indexes a prefix by its KV rows, and this cache holds none: layer 0 carries one byte per token
/// so the tier's chunk files, sizes and scan cover the entry. Done before a commit; the forward never reads it.
pub fn markRows(cache: *transformer.KVCache, s: mlx.mlx_stream) !void {
    const n = cache.step;
    if (n == 0 or cache.entries.len == 0) return;
    const e = &cache.entries[0];
    transformer.resetKVEntry(e);
    // A slot's cache takes the engine's KV scheme whatever the pack says.
    const slots = if (cache.config.scheme == .sym_i8)
        [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.values_scales, &e.keys_biases, &e.values_biases }
    else
        [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.keys_biases, &e.values_scales, &e.values_biases };
    for (slots[0..cache.config.bufferCount()]) |slot| {
        slot.deinit();
        const zeros = blk: {
            var made = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(made);
            try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{ 1, 1, @intCast(n), 1 }, 4, .uint8, s));
            break :blk made;
        };
        // The slot holds the zeros from here: an eval that fails leaves them the slot's to release.
        slot.* = mlx_pages.InPlace.adopt(zeros, .paged);
        try mlx.check(mlx.mlx_array_eval(slot.array));
    }
    e.offset = n;
    e.initialized = true;
}

/// Names the canonical trunk layout for the SSD cache namespace: trunk MLA/KV rows are identical whether DSpark
/// drafting is enabled or disabled, so both modes share `"dsv41-state-v7"` and remap window slack on cross-mode restore.
pub fn namespaceTag(dspark: bool) []const u8 {
    _ = dspark;
    return "dsv41-state-v7";
}

/// Tokens of compressed rows and index keys one `g<n>` segment of an SSD entry holds.
pub const row_span: u32 = prefix_controller.default_row_span;

/// Restore points one SSD entry keeps: the `row_span` grid out to a million tokens, with room for the prompt-end
/// and thought points of earlier turns. A point holds only its fixed arrays, so the cap bills a few MB apiece.
pub const disk_checkpoint_cap: u32 = prefix_controller.default_disk_checkpoint_cap;

pub fn restorePointModel(xfm: *const transformer.Trunk) bool {
    return dsv41_state.modelOf(xfm) != null;
}

/// The rows each layer's row stores hold between two chunks of a prefill (`dsv41_model.rowCaps`): the state the request
/// will run, else the model's own.
pub fn rowCaps(xfm: *transformer.Trunk, ctx: *const transformer.ForwardCtx, into: *[cfg_mod.max_layers]u32) !void {
    const m = dsv41_state.modelOf(xfm) orelse return;
    const lent = model.lendFor(m, dsv41_state.requestOf(ctx)) orelse (if (m.serves_rows) model.lendOwn(m) else null);
    defer if (lent) |l| l.end();
    const st = (try model.currentState(m)) orelse return;
    model.rowCaps(st, into);
}

/// Binds the request that ends at token `end` to the state it runs (`dsv41_model.bindRequest`).
pub fn bindRows(xfm: *transformer.Trunk, ctx: *const transformer.ForwardCtx, end: usize) !void {
    const m = dsv41_state.modelOf(xfm) orelse return;
    const request = dsv41_state.requestOf(ctx);
    // A load of one row runs the request's state from its first forward on: it takes it now, as that forward would.
    if (request) |r| if (!m.serves_rows) try model.bind(m, r);
    const lent = model.lendFor(m, request) orelse (if (m.serves_rows) model.lendOwn(m) else null);
    defer if (lent) |l| l.end();
    try model.bindRequest(m, end, ctx.cache.step == 0);
}

/// Effective offload check delegated to `dsv41_bill.pageGeometryFor` (single source of truth).
fn offloadActiveFor(config: *const @import("../model.zig").ModelConfig, c: *const cfg_mod.Config) bool {
    return config.kv_offload_active and @import("dsv41_bill.zig").pageGeometryFor(c).offloaded_layers > 0;
}

pub fn borrowCheckpoint(allocator: std.mem.Allocator, xfm: *transformer.Trunk, ctx: *const transformer.ForwardCtx, cp: *const SSMCheckpoint) !?SSMCheckpoint {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    if (m.kv_offload != null or offloadActiveFor(&xfm.config, &m.cfg)) return null;
    const req = dsv41_state.requestOf(ctx);
    if (m.serves_rows and req == null) return null;
    const lent = model.lendFor(m, req);
    defer if (lent) |l| l.end();
    const st = (try model.currentState(m)) orelse return null;
    if (st.n != cp.pos) return null;
    return try captureShared(allocator, m, cp.pos);
}

pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *transformer.Trunk, ctx: *const transformer.ForwardCtx, pos: usize, to_ssd: bool) !?SSMCheckpoint {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    const lent = model.lendFor(m, dsv41_state.requestOf(ctx));
    defer if (lent) |l| l.end();
    if (to_ssd) {
        return if (pos >= kv_disk_cache.MIN_PERSIST_TOKENS)
            try captureShared(allocator, m, pos)
        else
            try captureOwnedForDisk(allocator, m, pos);
    }
    // Under KV-offload, omit offloaded `ls.comp` rows even when `to_ssd == false` (short turns,
    // thought points, packed rows with tails), while still owning non-offloaded arrays.
    if (m.kv_offload != null or offloadActiveFor(&xfm.config, &m.cfg)) {
        return try captureOwnedForDisk(allocator, m, pos);
    }
    return try capture(allocator, m, pos);
}

/// Gives the SSD tier this model's split of its restore points.
/// On Cooler, marks `points_hold_state = true` so commits persist without allocating `[1, 1, n, 1]` row marker arrays.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    const extra: usize = if (config.loop.active) (if (cfg_mod.ofPtr(config)) |c| c.loopExtraLayers() else 0) else 0;
    return setDiskGrownSpecWithExtra(allocator, config, disk, extra);
}

/// RAM-resident bytes/token an SSD entry's `g*.safetensors` grows by under KV-offload: only the
/// owner layers' `idx_k` rows ride there; the KV-source `ls.comp` rows ride the `.kvp` sidecar.
/// (`dsv41_bill.indexBytesPerToken` — inlined: `dsv41_bill` imports this file, so this file cannot
/// import it back. The formula is `indexRowBytes(index_head_dim) / ratio` per owner layer.)
fn offloadIndexBytesPerToken(c: *const cfg_mod.Config) u64 {
    var raw: u64 = 0;
    for (0..c.layers) |l| {
        if (!c.isOwner(l)) continue;
        const r: u64 = @max(c.ratios[l], 1);
        raw += (c.index_head_dim / 2 + c.index_head_dim / 32) / r;
    }
    return raw;
}

/// `setDiskGrownSpec` with `extra_layers` pass window rings (0 extra when loop is off).
pub fn setDiskGrownSpecWithExtra(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, disk: *kv_disk_cache.DiskTier, extra_layers: usize) !void {
    disk.points_hold_state = true;
    const c = cfg_mod.ofPtr(config) orelse return;
    const divs = try rowDivisorsWithExtra(allocator, c, config.drafterOn(), extra_layers);
    defer allocator.free(divs);
    if (offloadActiveFor(config, c)) {
        // Offloaded `ls.comp` rows live in the `.kvp` sidecar, not `g*.safetensors`: zero their
        // divisors (only `idx_k` at 4*li+3 stays grown) and require the sidecar for a match.
        disk.kvp_required = true;
        for (0..c.layers) |li| divs[4 * li + 2] = 0;
        try disk.setGrownSpec(row_span, divs, offloadIndexBytesPerToken(c));
        return;
    }
    try disk.setGrownSpec(row_span, divs, c.stateBytesPerToken());
}

/// Reserve the prompt and bounded decode slack before lookup. A deeper parked state waits for rollback.
pub fn reserveRequest(m: State, prompt: usize, max_tokens: u64, past_end: u64) !void {
    return Adapter.reserveToEnd(m, Bridge.requestEndPos(prompt, max_tokens, past_end), prompt);
}

/// SSD bytes one cached token adds to an entry: its rows once, and its share of the fixed arrays of the restore
/// point on each `row_span`.
pub fn diskBytesPerToken(c: *const @import("dsv41_config.zig").Config, dspark: bool) u64 {
    return diskBytesPerTokenWithExtra(c, dspark, 0);
}

/// `diskBytesPerToken` including `extra_layers` pass window rings (bit-exact identical when `extra_layers == 0`).
pub fn diskBytesPerTokenWithExtra(c: *const @import("dsv41_config.zig").Config, dspark: bool, extra_layers: usize) u64 {
    return diskBytesPerTokenWithExtraSlack(c, dspark, dspark, extra_layers);
}

/// `diskBytesPerTokenWithExtra` splitting DSpark stage rings (`has_dspark`) from verify rollback slack (`has_verify_slack`).
pub const diskBytesPerTokenWithExtraSlack = @import("dsv41_bill.zig").diskBytesPerTokenWithExtraSlack;

/// The SSD tier's split of this model's restore points (`kv_disk_cache.GrownSpec`): per snapshot layer the tokens
/// per row of the rows it holds, 0 for a layer of fixed arrays. Caller frees.
pub fn rowDivisors(allocator: std.mem.Allocator, c: *const @import("dsv41_config.zig").Config, dspark: bool) ![]u32 {
    return rowDivisorsWithExtra(allocator, c, dspark, 0);
}

/// `rowDivisors` including `extra_layers` pass window rings (fixed arrays, divisor 0; bit-exact identical when `extra_layers == 0`).
pub fn rowDivisorsWithExtra(allocator: std.mem.Allocator, c: *const @import("dsv41_config.zig").Config, dspark: bool, extra_layers: usize) ![]u32 {
    const divs = try allocator.alloc(u32, 2 * store.slotCountWithExtra(c, dspark, extra_layers));
    @memset(divs, 0);
    for (0..c.layers) |li| {
        const r = store.rowRatios(c, li);
        divs[4 * li + 2] = r[0];
        divs[4 * li + 3] = r[1];
    }
    return divs;
}

/// Looped-decoder prefix-cache namespace salt: default (`depth <= 1 and digest == 0`) leaves keys bit-exact
/// unchanged so stock non-loop boots keep their existing SSD/RAM namespace.
pub const LoopKey = struct {
    digest: u64 = 0,
    depth: u32 = 1,
    cd_omega_bits: u32 = 0,
    cd_ref: u8 = 0,
    early_exit_cos_bits: u32 = 0,
    ring_window: u32 = 0,

    pub fn active(self: LoopKey) bool {
        return self.depth > 1 or self.digest != 0;
    }
};

/// The SSD namespace of a loaded DeepSeek model: `layoutKey` over the boot's arms, TP world size, and the expert drop list it names,
/// and the Engram token map it runs (the pack's `engram_token_map.json` or the built-in one): every Engram row reads it.
/// Salts with `LoopKey` whenever looped reasoning (`depth > 1` or a `control` adapter) is active on the model.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *transformer.Trunk) !?[]u8 {
    const m = dsv41_state.modelOf(xfm).?;
    const lk: LoopKey = if (m.loop) |lp|
        (if (lp.depth > 1 or lp.meta.control) .{
            .digest = lp.digest,
            .depth = @intCast(lp.depth),
            .cd_omega_bits = @bitCast(@as(f32, if (lp.cd_omega == 0.0) 0.0 else lp.cd_omega)),
            .cd_ref = @backingInt(lp.cd_ref),
            .early_exit_cos_bits = if (lp.earlyExitActive()) @bitCast(lp.early_exit_cos) else 0,
            .ring_window = lp.ring_window,
        } else .{})
    else
        .{};
    return diskLayoutKeyWithLoop(allocator, config, model_dir, xfm, lk);
}

/// `diskLayoutKey` salted with `loop_key` so looped and stock prefix entries never collide on SSD/RAM.
/// Bit-exact identical to `diskLayoutKey` when `loop_key.depth <= 1 and loop_key.digest == 0`.
pub fn diskLayoutKeyWithLoop(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *transformer.Trunk, loop_key: LoopKey) !?[]u8 {
    var drop: ?expert_usage.Drop = if (config.drop_expert == 0) null else try expert_usage.load(allocator, model_dir, config.expertDropRequest());
    defer if (drop) |*d| d.deinit();
    const m = dsv41_state.modelOf(xfm).?;
    const tp = @import("../tp_types.zig");
    const tp_world_size: u32 = if (tp.effSize() > 1)
        tp.effSize()
    else if (try config.tpSlicePlan()) |pl|
        pl.size
    else
        1;
    const base_key = try layoutKeyFull(allocator, m.hasVerifySlack(), m.attn_nax, m.fused, m.dspark_exact, if (drop) |*d| d else null, @import("../expert_plan_types.zig").shared().pick_tolerance, m.hc_mix_nax, config.expertCacheBiasKey(), config.activeEnvBiasProfileHash(allocator), tp_world_size, loop_key, m.kv_offload != null or offloadActiveFor(config, &m.cfg));
    const key = if (m.cfg.comp_i8) blk: {
        defer allocator.free(base_key);
        const qat_suffix: []const u8 = if (m.cfg.comp_i8_keep_fp4_qat) "-qat" else "";
        break :blk try std.fmt.allocPrint(allocator, "{s}-i8gs{d}{s}", .{ base_key, m.cfg.comp_i8_group, qat_suffix });
    } else base_key;
    if (m.token_map.len == 0) return key;
    defer allocator.free(key);
    return try std.fmt.allocPrint(allocator, "{s}-map{x:0>16}", .{ key, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(m.token_map)) });
}

/// The SSD namespace of one boot: `namespaceTag` plus what changes the numbers a stored state was computed
/// under. `drop` is the ranked list in use; a non-zero `pick_tolerance` (or `--expert-cache-bias`) stores states built on cache-dependent
/// picks, so no exact boot reads them. `attn_nax` is the attention arm that serves: the SIMD arm sums in another
/// order, so its states are no NAX boot's, and so does the ALU hyper-connection mix (`hc_mix_nax` off). A composed boot (`fused` off) runs the op chains, and DSpark rounds that
/// sum by width (`dspark_exact` off) change the verify rows; neither writes into the served namespace. Tensor-parallel boots (`tp_world_size > 1`) reduce across ranks with TP-specific
/// kernel paths, so each world size keeps its own `-tp<N>` namespace (dsv41 state is replicated across ranks, not rank-sharded). A single-node boot with
/// none of these keeps `namespaceTag`.
const BiasLayoutKey = @import("../expert_bias/preset.zig").BiasLayoutKey;

pub fn layoutKey(allocator: std.mem.Allocator, dspark: bool, attn_nax: bool, fused: bool, dspark_exact: bool, drop: ?*const expert_usage.Drop, pick_tolerance: f32, hc_mix_nax: bool, cache_bias: BiasLayoutKey, tp_world_size: u32) ![]u8 {
    return layoutKeyWithLoop(allocator, dspark, attn_nax, fused, dspark_exact, drop, pick_tolerance, hc_mix_nax, cache_bias, tp_world_size, .{});
}

/// `layoutKey` salted with `loop_key`. Bit-exact identical to `layoutKey` when `loop_key.depth <= 1 and loop_key.digest == 0`.
pub fn layoutKeyWithLoop(allocator: std.mem.Allocator, dspark: bool, attn_nax: bool, fused: bool, dspark_exact: bool, drop: ?*const expert_usage.Drop, pick_tolerance: f32, hc_mix_nax: bool, cache_bias: BiasLayoutKey, tp_world_size: u32, loop_key: LoopKey) ![]u8 {
    return layoutKeyWithLoopOffload(allocator, dspark, attn_nax, fused, dspark_exact, drop, pick_tolerance, hc_mix_nax, cache_bias, tp_world_size, loop_key, false);
}

/// `layoutKeyWithLoop` salted with KV-offload state: an offloaded boot's compact rows live in slabs, so its
/// prefix entries never collide with an all-RAM boot's (`-kvoff2`: `.kvp` sidecars, comp divisor 0).
pub fn layoutKeyWithLoopOffload(allocator: std.mem.Allocator, dspark: bool, attn_nax: bool, fused: bool, dspark_exact: bool, drop: ?*const expert_usage.Drop, pick_tolerance: f32, hc_mix_nax: bool, cache_bias: BiasLayoutKey, tp_world_size: u32, loop_key: LoopKey, kv_offload_on: bool) ![]u8 {
    return layoutKeyFull(allocator, dspark, attn_nax, fused, dspark_exact, drop, pick_tolerance, hc_mix_nax, cache_bias, null, tp_world_size, loop_key, kv_offload_on);
}

fn layoutKeyFull(allocator: std.mem.Allocator, dspark: bool, attn_nax: bool, fused: bool, dspark_exact: bool, drop: ?*const expert_usage.Drop, pick_tolerance: f32, hc_mix_nax: bool, cache_bias: BiasLayoutKey, env_bias_hash: ?u64, tp_world_size: u32, loop_key: LoopKey, kv_offload_on: bool) ![]u8 {
    var key = std.ArrayList(u8).empty;
    errdefer key.deinit(allocator);
    try key.appendSlice(allocator, namespaceTag(dspark));
    if (!attn_nax) try key.appendSlice(allocator, if (@import("dsv41_forward_call.zig").attnSmatOn()) "-smat" else "-simd");
    if (!hc_mix_nax) try key.appendSlice(allocator, "-hcalu");
    if (!fused) try key.appendSlice(allocator, "-composed");
    if (dspark and !dspark_exact) try key.appendSlice(allocator, "-dsparkinexact");
    if (drop) |d| try key.print(allocator, "-drop{d}-{x:0>16}", .{ d.n, d.digest() });
    if (pick_tolerance > 0) try key.print(allocator, "-pick{x:0>8}", .{@as(u32, @bitCast(pick_tolerance))});
    if (env_bias_hash) |eh| {
        try key.print(allocator, "-cbias3-env{x:0>16}", .{eh});
    } else {
        var bias_buf: [48]u8 = undefined;
        const bias_suffix = try cache_bias.formatSuffix(&bias_buf);
        if (bias_suffix.len > 0) try key.appendSlice(allocator, bias_suffix);
    }
    if (tp_world_size > 1) try key.print(allocator, "-tp{d}", .{tp_world_size});
    if (kv_offload_on) try key.appendSlice(allocator, "-kvoff2");
    if (loop_key.active()) {
        try key.print(allocator, "-loop{x:0>16}-T{d}", .{ loop_key.digest, loop_key.depth });
        if (loop_key.cd_omega_bits != 0 or loop_key.cd_ref != 0) {
            try key.print(allocator, "-cd{x:0>8}-r{d}", .{ loop_key.cd_omega_bits, loop_key.cd_ref });
        }
        if (loop_key.early_exit_cos_bits != 0) {
            try key.print(allocator, "-ee{x:0>8}", .{loop_key.early_exit_cos_bits});
        }
        if (loop_key.ring_window > 0) {
            try key.print(allocator, "-rw{d}", .{loop_key.ring_window});
        }
    }
    return key.toOwnedSlice(allocator);
}

/// A DeepSeek-V4.1 request restores its whole state from the entry's checkpoint into the model.
pub fn lookupAndRestoreDsv41(
    self: *pc.HotPrefixCache,
    target_cache: *KVCache,
    target_moe_seq_offset: *usize,
    dsv: *dsv41_model.Model,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const pc.MediaSpan,
    slot_id: ?usize,
    skip: bool,
) !pc.LookupResult {
    return self.lookupImpl(target_cache, target_moe_seq_offset, prefix_arch.recurrent("dsv41", dsv), s, prompt_ids, has_tools, vision_key, media_start, media_chain, null, slot_id, skip, &.{}, .whole);
}

/// DeepSeek: the live state rolled back in place to the deepest point of the slot's last request that this prompt
/// shares, when no stored point reaches further: no read, no copy. Null means the state is lost to this request:
/// the record was flushed to SSD and cleared.
pub fn rollbackLive(
    self: *pc.HotPrefixCache,
    m: State,
    target_cache: *KVCache,
    target_moe_seq_offset: *usize,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    return Ctrl.rollbackLive(self, m, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, ram_match);
}

/// Where a point's arrays land in the request's state, and the rows each took.
/// Supports cross-`dspark` SSD restores (`saved_has_ds != (m.dspark != null)`) by staging mismatched-capacity
/// window rings into temporary host buffers that `installDisk` remaps into `st`'s ring slots.
const Into = struct {
    m: State,
    counts: [2 * (2 * cfg_mod.max_layers + cfg_mod.max_targets)][2]usize = @splat(.{ 0, 0 }),
    failed: ?anyerror = null,
    saved_has_ds: bool = false,
    cross_dspark: bool = false,
    remap_wins: [cfg_mod.max_layers]?[]u8 = @splat(null),
    remap_src_cap: usize = 0,
    remap_extra: ?[]?[]u8 = null,
    remap_extra_src_cap: usize = 0,

    pub fn deinit(self: *Into) void {
        for (&self.remap_wins) |*slot| {
            if (slot.*) |buf| self.m.gpa.free(buf);
            slot.* = null;
        }
        if (self.remap_extra) |extras| {
            for (extras) |slot| if (slot) |buf| self.m.gpa.free(buf);
            self.m.gpa.free(extras);
            self.remap_extra = null;
        }
    }

    fn onMeta(ctx: *anyopaque, file_layers: usize) callconv(.c) @import("../err_name.zig").CResult {
        const Res = @import("../err_name.zig").CResult;
        const self: *Into = @ptrCast(@alignCast(ctx));
        const cur_has_ds = self.m.dspark != null;
        const extra = if (model.currentState(self.m) catch null) |st| st.extra_rings.len else 0;
        const cur_layers = 2 * store.slotCountWithExtra(&self.m.cfg, cur_has_ds, extra);
        if (file_layers == cur_layers) {
            self.saved_has_ds = cur_has_ds;
            self.cross_dspark = false;
            return Res.success();
        }
        const alt_layers = 2 * store.slotCountWithExtra(&self.m.cfg, !cur_has_ds, extra);
        if (self.m.cfg.n_mtp > 0 and file_layers == alt_layers) {
            self.saved_has_ds = !cur_has_ds;
            self.cross_dspark = true;
            return Res.success();
        }
        return Res.fail(self.fail(error.Dsv41CheckpointMismatch));
    }

    fn allocRingStage(self: *Into, target: *?[]u8, expected_rows: usize, dtype: mlx.mlx_dtype, want_dt: mlx.mlx_dtype, shape: []const c_int, width: usize) ![]u8 {
        if (shape.len != 2 or shape[0] < 0 or shape[1] < 0) return error.Dsv41CheckpointMismatch;
        const rows: usize = @intCast(shape[0]);
        const cols: usize = @intCast(shape[1]);
        if (dtype != want_dt or rows != expected_rows or cols != width) return error.Dsv41CheckpointMismatch;
        const item_size: usize = @intCast(@import("../tensor/core.zig").itemSize(dtype));
        const total = std.math.mul(usize, rows, cols * item_size) catch return error.Dsv41CheckpointMismatch;
        if (target.* != null) return error.Dsv41CheckpointMismatch;
        const buf = try self.m.gpa.alloc(u8, total);
        target.* = buf;
        return buf;
    }

    fn dest(ctx: *anyopaque, li: usize, field: u8, row: usize, t: *const @import("../safetensors.zig").Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("../err_name.zig").CResult {
        const Res = @import("../err_name.zig").CResult;
        const self: *Into = @ptrCast(@alignCast(ctx));
        if (field > 1) return Res.fail(self.fail(error.Dsv41CheckpointMismatch));
        const res = destInner(ctx, li, @intCast(field), row, t.*) catch |e| return Res.fail(e);
        if (res) |slice| {
            out_ptr.* = slice.ptr;
            out_len.* = slice.len;
        } else {
            out_ptr.* = null;
            out_len.* = 0;
        }
        return Res.success();
    }

    fn destInner(ctx: *anyopaque, li: usize, field: u1, row: usize, t: @import("../safetensors.zig").Named) anyerror!?[]u8 {
        const self: *Into = @ptrCast(@alignCast(ctx));
        if (t.dtype == .uint8 and t.shape.len == 1 and t.shape[0] == 1) return null;
        const c = &self.m.cfg;
        const st = (model.currentState(self.m) catch |e| return self.fail(e)) orelse return self.fail(error.Dsv41CheckpointMismatch);
        const trunk_snap = 4 * c.layers;
        const saved_base_snap = 2 * store.slotCountFor(c, self.saved_has_ds);
        if (li < trunk_snap) {
            const layer_idx = li / 4;
            const sub = li % 4;
            if (sub == 0 and field == 0 and row == 0 and t.shape.len == 2 and t.shape[0] > 0) {
                const ls = &st.layers[layer_idx];
                const src_rows: usize = @intCast(t.shape[0]);
                if (src_rows != ls.win.cap) {
                    if (!cfg_mod.isValidWindowCap(src_rows, c.window)) return self.fail(error.Dsv41CheckpointMismatch);
                    if (self.remap_src_cap != 0 and self.remap_src_cap != src_rows) return self.fail(error.Dsv41CheckpointMismatch);
                    self.remap_src_cap = src_rows;
                    const buf = self.allocRingStage(&self.remap_wins[layer_idx], src_rows, t.dtype, ls.win.dt, t.shape, ls.win.width) catch |e| return self.fail(e);
                    self.counts[li][field] = ls.win.cap;
                    return buf;
                }
            }
            if (li >= self.counts.len) return self.fail(error.Dsv41CheckpointMismatch);
            const out = dsv41_snapshot.restoreDest(self.m, li, field, row, t.dtype, t.shape) catch |e| return self.fail(e);
            self.counts[li][field] += @intCast(t.shape[0]);
            return out;
        }
        if (li < saved_base_snap) {
            if (self.m.dspark == null) return null;
            if (li >= self.counts.len) return self.fail(error.Dsv41CheckpointMismatch);
            const out = dsv41_snapshot.restoreDest(self.m, li, field, row, t.dtype, t.shape) catch |e| return self.fail(e);
            self.counts[li][field] += @intCast(t.shape[0]);
            return out;
        }
        const ei_snap = li - saved_base_snap;
        const ei = ei_snap / 2;
        if (ei >= st.extra_rings.len or ei_snap >= st.restore_extra_counts.len) return self.fail(error.Dsv41CheckpointMismatch);
        if (ei_snap % 2 == 0 and field == 0 and row == 0 and t.shape.len == 2 and t.shape[0] > 0) {
            const ls = &st.extra_rings[ei];
            const src_rows: usize = @intCast(t.shape[0]);
            if (src_rows != ls.win.cap) {
                const base_ew = self.m.extraRingWindow();
                if (!cfg_mod.isValidWindowCap(src_rows, base_ew)) return self.fail(error.Dsv41CheckpointMismatch);
                if (self.remap_extra_src_cap != 0 and self.remap_extra_src_cap != src_rows) return self.fail(error.Dsv41CheckpointMismatch);
                self.remap_extra_src_cap = src_rows;
                if (self.remap_extra == null) {
                    const extras = self.m.gpa.alloc(?[]u8, st.extra_rings.len) catch |e| return self.fail(e);
                    @memset(extras, null);
                    self.remap_extra = extras;
                }
                const buf = self.allocRingStage(&self.remap_extra.?[ei], src_rows, t.dtype, ls.win.dt, t.shape, ls.win.width) catch |e| return self.fail(e);
                st.restore_extra_counts[ei_snap][field] = ls.win.cap;
                return buf;
            }
        }
        const cur_base_snap = 2 * dsv41_snapshot.slotCount(self.m);
        const out = dsv41_snapshot.restoreDest(self.m, cur_base_snap + ei_snap, field, row, t.dtype, t.shape) catch |e| return self.fail(e);
        st.restore_extra_counts[ei_snap][field] += @intCast(t.shape[0]);
        return out;
    }

    fn fail(self: *Into, e: anyerror) anyerror {
        self.failed = e;
        return e;
    }
};

fn altSnapshotLayers(m: *const model.Model) ?usize {
    if (m.cfg.n_mtp == 0) return null;
    const extra = if (model.currentState(m) catch null) |st| st.extra_rings.len else 0;
    return 2 * store.slotCountWithExtra(&m.cfg, m.dspark == null, extra);
}

/// Per-KV-source row counts at `pos` tokens, ordinal-ordered for the offload runtime's `.kvp` calls.
fn kvOffloadRowCounts(m: *const dsv41_model.Model, pos: usize, counts: *[dsv41_offload.max_kv_sources]usize) usize {
    @memset(counts, 0);
    var n_kv: usize = 0;
    for (0..m.cfg.layers) |li| {
        if (!m.cfg.isKvSource(li)) continue;
        const ord = dsv41_offload.kvSourceOrdinal(&m.cfg, li) orelse continue;
        const r = m.cfg.ratios[li];
        counts[ord] = if (r > 0) pos / r else 0;
        n_kv = @max(n_kv, @as(usize, ord) + 1);
    }
    return n_kv;
}

/// Snapshots the live state's offloaded `ls.comp` rows at `pos` into the entry's `.kvp` sidecar and
/// registers it with the tier; a no-op without a KV-offload runtime/slot. Called after the entry's
/// index record exists (`entry_id`), from write-through, live-flush, and end-of-turn disk commits.
pub fn commitKvOffloadSidecarFor(m: *dsv41_model.Model, disk: *kv_disk_cache.DiskTier, entry_id: u64, pos: usize) void {
    const rt = m.kv_offload orelse return;
    const st = (model.currentState(m) catch return) orelse return;
    const slot = st.offload_slot orelse return;
    var row_counts: [dsv41_offload.max_kv_sources]usize = @splat(0);
    const n_kv = kvOffloadRowCounts(m, pos, &row_counts);
    if (n_kv == 0) return;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = disk.kvpDirPath(&dir_buf) catch return;
    const wrote = rt.snapshotSlotToKvp(slot, kvp_dir, entry_id, row_counts[0..n_kv]) catch |err| {
        log.warn("  [dsv41-prefix] .kvp sidecar e{d} snapshot failed: {s}\n", .{ entry_id, @errorName(err) });
        return;
    };
    if (!wrote) return;
    disk.adoptSealedKvp(entry_id, null, 0, 0) catch |err| {
        log.warn("  [dsv41-prefix] .kvp sidecar e{d} adopt failed: {s}\n", .{ entry_id, @errorName(err) });
        disk.dropUnadoptedKvp(entry_id);
    };
}

/// Arch prefix-seam hook (`arch/prefix.zig:commitKvOffloadSidecar`): snapshots the currently bound
/// (or single-row) DeepSeek-V4.1 state's offloaded `ls.comp` rows into `<tier.root>/kvp/e<entry_id>.kvp`.
pub fn commitKvOffloadSidecar(
    xfm: *transformer.Trunk,
    _: *KVCache,
    _: ?*const KVCache,
    _: usize,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    limit_pos: usize,
    _: mlx.mlx_stream,
) void {
    const m = dsv41_state.modelOf(xfm) orelse return;
    commitKvOffloadSidecarFor(m, tier, entry_id, limit_pos);
}

/// Zero-pool Cooler SSD restore, its plan: `m`'s buffers readied for entry `idx`'s point at `pos` (`restoreBegin`)
/// and the reads that fill them planned, each into the state's own bytes (`restoreDest`).
fn planDiskInto(d: *kv_disk_cache.DiskTier, m: State, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
    try dsv41_snapshot.restoreBegin(m, pos);
    return d.beginPoint(idx, pos, snapshotLayers(m), .{
        .ctx = into,
        .dest = Into.dest,
        .alt_n_layers = altSnapshotLayers(m),
        .on_meta = Into.onMeta,
    }, model.stateStream(m)) catch |e| return into.failed orelse e;
}

/// The state stands at the point `job` read, over `ids` (`restoreEnd`).
fn installDisk(d: *kv_disk_cache.DiskTier, m: State, target_cache: *KVCache, job: *kv_disk_cache.DiskTier.PointJob, into: *const Into, ids: []const u32) !void {
    try d.endPoint(job, target_cache, model.stateStream(m));
    const base_snap = 2 * dsv41_snapshot.slotCount(m);
    const st = (try model.currentState(m)) orelse return error.Dsv41NoLiveState;
    var counts_buf = into.counts;
    for (st.layers, 0..) |*ls, li| {
        if (into.remap_wins[li]) |src_buf| {
            const dst_raw = try mlx.engine.hostWritable(ls.win.buf.array);
            const dst_bytes: usize = @intCast(store.arrayBytes(ls.win.buf.array));
            if (dst_raw.len < dst_bytes) return error.Dsv41CheckpointMismatch;
            store.Ring.remapHostBytes(dst_raw[0..dst_bytes], ls.win.cap, src_buf, into.remap_src_cap, job.pointPos());
        }
    }
    if (into.remap_extra) |extras| {
        for (st.extra_rings, 0..) |*ls, ei| {
            if (extras[ei]) |src_buf| {
                const dst_raw = try mlx.engine.hostWritable(ls.win.buf.array);
                const dst_bytes: usize = @intCast(store.arrayBytes(ls.win.buf.array));
                if (dst_raw.len < dst_bytes) return error.Dsv41CheckpointMismatch;
                store.Ring.remapHostBytes(dst_raw[0..dst_bytes], ls.win.cap, src_buf, into.remap_extra_src_cap, job.pointPos());
            }
        }
    }
    if (into.cross_dspark and !into.saved_has_ds and m.dspark != null) {
        for (st.ds, 0..) |*ring, si| {
            @memset(try mlx.engine.hostWritable(ring.buf.array), 0);
            counts_buf[2 * (2 * m.cfg.layers + si)][0] = ring.cap;
        }
    }
    if (st.extra_rings.len == 0) {
        try finishDiskRestore(d, m, job, ids, counts_buf[0..base_snap]);
        return;
    }
    const total = base_snap + st.restore_extra_counts.len;
    const all_counts = try m.gpa.alloc([2]usize, total);
    defer m.gpa.free(all_counts);
    @memcpy(all_counts[0..base_snap], counts_buf[0..base_snap]);
    @memcpy(all_counts[base_snap..], st.restore_extra_counts);
    try finishDiskRestore(d, m, job, ids, all_counts);
}

fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) callconv(.c) void {
    const tier: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(ctx.?));
    tier.unpinKvpEntry(entry_id);
}

fn restorePinnedKvp(tier: *kv_disk_cache.DiskTier, rt: *dsv41_offload.Runtime, slot: u8, kvp_dir: []const u8, entry_id: u64, counts: []const usize) !void {
    try tier.pinKvpEntry(entry_id);
    errdefer tier.unpinKvpEntry(entry_id);
    try rt.restoreSlotFromKvp(slot, kvp_dir, entry_id, counts);
    rt.setKvpPin(slot, .{ .ctx = tier, .entry_id = entry_id, .unpin_fn = unpinKvp });
}

/// `restoreEnd` over `counts`, then — under KV-offload — the comp rows, which live only in the
/// entry's `.kvp` sidecar: restore them into the state's offload slot (`restoreEnd` already set
/// `ls.comp.used`; a sidecar failure resets the state).
fn finishDiskRestore(d: *kv_disk_cache.DiskTier, m: State, job: *kv_disk_cache.DiskTier.PointJob, ids: []const u32, counts: []const [2]usize) !void {
    m.last_kvp_restored_entry = 0;
    errdefer {
        m.last_kvp_restored_entry = 0;
        dsv41_model.resetState(m);
    }
    try dsv41_snapshot.restoreEnd(m, job.pointPos(), ids, counts);
    const rt = m.kv_offload orelse return;
    var row_counts: [dsv41_offload.max_kv_sources]usize = @splat(0);
    const n_kv = kvOffloadRowCounts(m, job.pointPos(), &row_counts);
    if (n_kv == 0) {
        m.last_kvp_restored_entry = job.entryId();
        return;
    }
    const st = try model.ensureState(m);
    const slot = (try st.ensureOffloadSlot()) orelse return error.Dsv41OffloadNoSlot;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try d.kvpDirPath(&dir_buf);
    try restorePinnedKvp(d, rt, slot, kvp_dir, job.entryId(), row_counts[0..n_kv]);
    m.last_kvp_restored_entry = job.entryId();
}

/// Entry `idx`'s point at `pos` read whole into `m`'s state, which then stands at it.
pub fn restoreDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *KVCache, idx: usize, pos: u32, ids: []const u32) !void {
    return Ctrl.restoreDiskInto(d, m, target_cache, idx, pos, ids);
}

/// The SSD arm planned and left pending on `self` where the state is read in place (a load on the engine); the MLX
/// arm restores whole.
pub fn planDiskRestore(
    self: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
) ?pc.LookupResult {
    return Ctrl.planDiskRestore(self, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
}

/// DeepSeek's SSD arm: the stored point under the match that beats the RAM match restores into the model.
pub fn restoreDisk(
    self: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    _: mlx.mlx_stream,
) ?pc.LookupResult {
    return Ctrl.restoreDisk(self, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
}

/// Installs the entry's checkpoint under `restore_cap` into the model; 0 when none serves.
pub fn restoreEntry(self: *pc.HotPrefixCache, m: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return Ctrl.restoreEntry(self, m, e, restore_cap, prompt_ids);
}

/// DeepSeek-V4.1 restores its `.kvp` sidecar inline inside `finishDiskRestore` / `restoreDiskFallback`
/// while the request seat is lent. `prefill_driver` calls this hook after `restore_end` (which unbinds
/// `m` in joined-rows mode), so verify the inline-restore receipt recorded on `m` without calling
/// `currentState(m)` post-unbind.
pub fn restoreKvOffloadSidecar(
    xfm: *transformer.Trunk,
    _: *KVCache,
    _: ?[]transformer.SSMCacheEntry,
    _: ?*KVCache,
    _: *kv_disk_cache.DiskTier,
    entry_id: u64,
    _: usize,
    _: usize,
    _: mlx.mlx_stream,
) !bool {
    const m = dsv41_state.modelOf(xfm) orelse return false;
    if (m.kv_offload == null) return false;
    const restored_id = m.last_kvp_restored_entry;
    m.last_kvp_restored_entry = 0;
    if (m.serves_rows) return entry_id != 0 and restored_id == entry_id;
    const st = (try model.currentState(m)) orelse return false;
    return st.offload_slot != null or (entry_id != 0 and restored_id == entry_id);
}

/// DeepSeek's write-through: the request's restore points on the tier's row-segment grid go to the SSD tier and every
/// point leaves RAM at once, the newest too: the writer has copied each into its own bounded host buffers when the
/// commit returns. A point off the grid is kept live only (`Live`) except for a shared prompt or an unseated tip
/// (`live_points.Stage.tip` of `stage`). Below the tier's floor nothing is written: the points stay for the commit
/// and are kept live, so the next turn rolls back to them as above it.
pub fn writeThroughDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, cache: *transformer.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, cps: []SSMCheckpoint, stage: live_points.Stage) void {
    writeThroughDsv41WithMeta(self, m, cache, prompt, has_tools, media, .{}, cps, stage);
}

pub fn writeThroughDsv41WithMeta(self: *pc.HotPrefixCache, m: *dsv41_model.Model, cache: *transformer.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, meta: pc.CommitMeta, cps: []SSMCheckpoint, stage: live_points.Stage) void {
    if (cps.len == 0) return;
    if (m.bound) |r| if (r.ablation != null) {
        if (liveFor(self, m)) |live| keepLive(self, live, m, cps, media.start);
        for (cps) |*cp| cp.release();
        return;
    };
    Ctrl.writeThroughChain(self, m, cache, prompt, has_tools, media, meta.media_chain, meta.restored, cps, stage, dsv41_model.stateStream(m));
}

/// A restore at `pos` from a stored entry: a joined request with no record keeps where its rows stop being the entry's.
fn restoredAt(m: *dsv41_model.Model, pos: usize) void {
    if (m.serves_rows) if (m.bound) |r| {
        r.rows_base = pos;
    };
}

fn keepLive(self: *pc.HotPrefixCache, live: *Live, m: *model.Model, cps: []SSMCheckpoint, pending_media_start: ?u32) void {
    for (cps) |*cp| if (!cp.isReleased()) live.keepWithMedia(self.allocator, m, cp, null, pending_media_start) catch |err| {
        log.warn("  [dsv41-prefix] live point at {d} not kept: {s}\n", .{ cp.pos, @errorName(err) });
    };
}

/// The request's state at `tokens.len`, which must be where the model stands, as one restore point straight to the
/// SSD tier: shared rows, staged and released before the next forward appends.
pub fn writeDecodePointDsv41(self: *pc.HotPrefixCache, cache: *transformer.KVCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) !void {
    return writeDecodePointDsv41WithMeta(self, cache, m, tokens, has_tools, media, .{});
}

pub fn writeDecodePointDsv41WithMeta(self: *pc.HotPrefixCache, cache: *transformer.KVCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, meta: pc.CommitMeta) !void {
    if (m.bound) |r| if (r.ablation != null) return;
    var cps = [1]SSMCheckpoint{try captureShared(self.allocator, m, tokens.len)};
    defer cps[0].deinit(self.allocator);
    Ctrl.writeThroughChain(self, m, cache, tokens, has_tools, media, meta.media_chain, meta.restored, &cps, .decode, dsv41_model.stateStream(m));
}

/// A finished request's state stands right behind `pos`, the reply the next prompt repeats: one more point of the
/// request's record, where the next turn's rollback changes nothing and prefills only what is new. A request with no
/// record (a RAM tier, checkpoints off) keeps none, and neither does a state that stands elsewhere.
pub fn keepEndPointDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, pos: usize, pending_media_start: ?u32) !bool {
    const live = liveFor(self, m) orelse return false;
    if ((live.ready and !live.open) or live.points.items.len == 0) return false;
    const st = (try model.currentState(m)) orelse return false;
    if (st.n != pos or live.points.items[live.points.items.len - 1].pos >= pos) return false;
    const handled = Bridge.Latch.begin();
    defer handled.drop();
    var cp = captureShared(self.allocator, m, pos) catch |err| {
        log.warn("  [dsv41-prefix] restore point behind the reply at {d} not taken: {s}\n", .{ pos, @errorName(err) });
        return false;
    };
    defer cp.deinit(self.allocator);
    live.keepWithMedia(self.allocator, m, &cp, null, pending_media_start) catch |err| {
        log.warn("  [dsv41-prefix] restore point behind the reply at {d} not kept: {s}\n", .{ pos, @errorName(err) });
        return false;
    };
    return true;
}

/// The request over `m`'s state finished with `tokens`: the points it kept are what the next prompt may roll back to.
/// True when the record holds points that are not on SSD.
pub fn publishLiveDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, quant: kv_quant.KVQuantConfig) !bool {
    return publishLiveDsv41WithChain(self, m, tokens, has_tools, media, &.{}, quant);
}

pub fn publishLiveDsv41WithChain(self: *pc.HotPrefixCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, chain: []const pc.MediaSpan, quant: kv_quant.KVQuantConfig) !bool {
    const live = liveFor(self, m) orelse return false;
    try live.publishWithChain(self.allocator, m, tokens, has_tools, media.key, media.start, chain);
    live.quant = quant;
    if (live.ready and m.serves_rows) if (m.bound) |r| if (r.seat) |seat| {
        prefix_controller.commitPendingTurn(&m.seats[seat].turn, &r.pending_turn);
    };
    return live.unflushed(if (self.disk) |*d| d else null);
}

/// The state is about to be replaced: its record reaches SSD (`flushLiveDsv41`), then goes.
pub fn releaseLive(self: *pc.HotPrefixCache, m: *dsv41_model.Model, why: []const u8) void {
    Ctrl.releaseLive(self, m, why);
}

/// Drops the live record without flushing to SSD (used by admin RAM/full clears).
pub fn discardLive(self: *pc.HotPrefixCache, m: *dsv41_model.Model) void {
    Ctrl.discardLive(self, m);
}

/// `flushLiveDsv41` for a resident model, if it is a DeepSeek one: its one record, or every parked seat's. Inference
/// thread.
pub fn flushResident(entry: @import("../arch/sched_types.zig").LoadedView, why: []const u8) void {
    const hc = entry.prefix_cache orelse return;
    const xfm = entry.trunk orelse return;
    const m = dsv41_state.modelOf(xfm) orelse return;
    Ctrl.flushAll(hc, m, why);
}

/// The seat a joined request over `prompt` runs (`dsv41_model.takeSeat`), chosen before its lookup: the one whose
/// conversation the prompt continues furthest, else one that parks nothing, else the least recently used. A seat that
/// parks another conversation gives it up with its record's points on SSD: the request may roll its state back to a
/// prefix the two share, or start it over. With every seat held the request runs unseated, by name in the log.
pub fn seatRequest(self: *pc.HotPrefixCache, m: *dsv41_model.Model, r: *dsv41_model.Request, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, request_id: u64) void {
    Ctrl.seatRequest(self, m, r, null, prompt, has_tools, media_limits, request_id);
}

/// Seat `i`'s record goes when the state it describes is gone (`state`: what the seat's conversation holds now): a
/// tick that failed freed that state, and the record's points still share its point slots' arrays, which no line
/// bills. Such a record can serve and flush nothing.
pub fn dropOrphanRecord(self: *pc.HotPrefixCache, i: usize, state: ?*const store.State) void {
    const live = &Adapter.livesOf(self).recs[i];
    if (state) |st| {
        if (st.n > 0 and live.ready and live.state_id == st.id) return;
    } else if (live.points.items.len == 0 and live.tokens.len == 0 and !live.ready) return;
    live.clear(self.allocator);
}

/// Admission takes the room of parked conversations: each one's record reaches SSD and its state is released, the least
/// recently used first and the one `prompt` continues last, until `want` bytes went or none is parked. The bytes
/// released.
pub fn releaseSeats(self: *pc.HotPrefixCache, m: *dsv41_model.Model, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits) u64 {
    return releaseSeatsFor(self, m, want, prompt, has_tools, media_limits, null);
}

/// Like `releaseSeats`, matching the incoming request's explicit ablation (null = plain) instead of any
/// lingering `m.lookup_ablation` from a prior request.
pub fn releaseSeatsFor(
    self: *pc.HotPrefixCache,
    m: *dsv41_model.Model,
    want: u64,
    prompt: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    incoming_ablation: ?@import("../ablation.zig").Active,
) u64 {
    const prev = m.lookup_ablation;
    const prev_only = release_ablated_only;
    m.lookup_ablation = incoming_ablation;
    release_ablated_only = false;
    defer {
        m.lookup_ablation = prev;
        release_ablated_only = prev_only;
    }
    return Ctrl.releaseSeats(self, m, want, prompt, has_tools, media_limits, null);
}

/// Like `releaseSeats` for an incoming ablated request whose exact profile is not passed in `ParkedAsk`:
/// avoids mis-matching plain seats as the incoming request's own conversation.
pub fn releaseSeatsForVariant(
    self: *pc.HotPrefixCache,
    m: *dsv41_model.Model,
    want: u64,
    prompt: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
) u64 {
    const prev = m.lookup_ablation;
    const prev_only = release_ablated_only;
    m.lookup_ablation = null;
    release_ablated_only = true;
    defer {
        m.lookup_ablation = prev;
        release_ablated_only = prev_only;
    }
    return Ctrl.releaseSeats(self, m, want, prompt, has_tools, media_limits, null);
}

/// Drops parked seats up to `want` bytes without flushing their live records onto SSD (admin RAM/full clears).
pub fn discardSeats(self: *pc.HotPrefixCache, m: *dsv41_model.Model, want: u64) u64 {
    const prev = m.lookup_ablation;
    const prev_only = release_ablated_only;
    m.lookup_ablation = null;
    release_ablated_only = false;
    defer {
        m.lookup_ablation = prev;
        release_ablated_only = prev_only;
    }
    return Ctrl.releaseSeatsWithFlush(self, m, want, &.{}, false, .{}, null, false);
}

/// What a parked seat holds: its state's buffers and its record's tokens. The record's points are the state's own slots.
fn seatBytes(self: *pc.HotPrefixCache, m: *const dsv41_model.Model, i: usize) u64 {
    const st = &m.seats[i];
    if (st.holder != null) return 0;
    const state = &(st.req.state orelse return 0);
    return store.heldBytes(state) + @as(u64, Adapter.livesOf(self).recs[i].tokens.len) * @sizeOf(u32);
}

/// Flushes and drops a parked seat (e.g., when oversized or when parking shrink failed).
pub fn dropSeatWithFlush(hc: *pc.HotPrefixCache, m: State, i: usize) void {
    {
        const lent = Adapter.lendSeat(m, i);
        defer lent.end();
        releaseLive(hc, m, "park");
    }
    model.dropSeat(m, i);
}

/// A seat that cannot fit alone would evict healthy siblings before itself in LRU order.
pub fn dropOversizedSeat(hc: *pc.HotPrefixCache, m: State, i: usize, allowance: u64) void {
    if (seatBytes(hc, m, i) <= allowance) return;
    dropSeatWithFlush(hc, m, i);
}

/// Every parked seat's bytes (`seatBytes`): what the model keeps for its conversations' next turns.
pub fn seatsBytes(self: *pc.HotPrefixCache, m: *const dsv41_model.Model) u64 {
    return Ctrl.seatsBytes(self, m);
}

/// Writes the live record's flush-eligible points that are not on SSD yet while the rows they lean on are still the
/// state's own (all unflushed on-grid points plus up to `prefix_controller.flush_off_grid_cap` newest off-grid tips
/// above the highest grid point and `base_tip`). Run
/// where the state is about to be lost (another conversation takes the slot, unload, shutdown, idle) and before anything
/// appends to it; a point a later prefill overwrote is no longer in the record. A record with images is written under
/// its vision key, which hashes the pixels, so only a prompt with the same images restores past the first image row.
pub fn flushLiveDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, why: []const u8) void {
    Ctrl.flushLive(self, m, why);
}

/// How `flushLiveDsv41` captures a kept point and readies the rows marker the tier indexes it by.
const FlushCtx = struct {
    m: *dsv41_model.Model,
    s: mlx.mlx_stream,
    points_hold_state: bool,

    pub fn capture(self: FlushCtx, allocator: std.mem.Allocator, p: *const LivePoint) !SSMCheckpoint {
        return captureLive(allocator, self.m, p);
    }

    pub fn prepare(self: FlushCtx, cache: *KVCache) !void {
        if (!self.points_hold_state) try markRows(cache, self.s);
    }
};

/// DeepSeek adapter for `prefix_controller.Controller`.
const Adapter = struct {
    pub const Model = State;
    pub const ConstModel = *const dsv41_model.Model;
    pub const Request = *dsv41_model.Request;
    pub const Record = Live;
    pub const WriteThroughCache = *KVCache;
    pub const DiskInto = Into;
    pub const log_tag = "[dsv41-prefix]";
    pub const require_ssd_first = true;
    pub const always_release_on_write_through = false;

    pub fn livesOf(hc: *pc.HotPrefixCache) *Lives {
        return lives(hc);
    }

    pub fn clearLive(live: *Live, hc: *pc.HotPrefixCache, _: State) void {
        live.clear(hc.allocator);
    }

    pub fn cleanSeat(hc: *pc.HotPrefixCache, m: ConstModel, i: usize) void {
        const st = &m.seats[i];
        dropOrphanRecord(hc, i, if (st.req.state) |*state| state else null);
    }

    pub fn seatMatch(live: *const Live, m: ConstModel, i: usize, _: ?kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, cap: usize) ?usize {
        if (!variantMatches(live, m)) return null;
        const state = &(m.seats[i].req.state orelse return null);
        const idx = live.pickIn(state, prompt, has_tools, cap) orelse return null;
        return live.points.items[idx].pos;
    }

    pub fn lendSeat(m: State, i: usize) @TypeOf(dsv41_model.lend(m, &m.seats[i].req)) {
        return dsv41_model.lend(m, &m.seats[i].req);
    }

    pub const takeSeat = dsv41_model.takeSeat;
    pub const dropSeat = dsv41_model.dropSeat;
    pub const seatBytes = @import("dsv41_prefix.zig").seatBytes;
    pub const liveVariant = @import("dsv41_prefix.zig").liveVariant;
    pub const stateStream = dsv41_model.stateStream;
    pub const keepLiveCheckpoints = keepLive;
    pub const restoreFromCheckpoint = restore;
    pub const resetModel = reset;

    pub fn flushStatePos(live: *const Live, m: State) ?usize {
        const st = (model.currentState(m) catch |e| {
            log.err("[dsv41-prefix] live record not flushed: {s}\n", .{@errorName(e)});
            return null;
        }) orelse return null;
        if (live.ablation != null or !live.ready or live.state_id != st.id) return null;
        return st.n;
    }

    pub fn makeFlushCtx(disk: *kv_disk_cache.DiskTier, m: State) FlushCtx {
        return .{ .m = m, .s = dsv41_model.stateStream(m), .points_hold_state = disk.points_hold_state };
    }

    pub fn flushQuant(live: *const Live, _: State) kv_quant.KVQuantConfig {
        return live.quant;
    }

    pub fn logFlush(why: []const u8, f: prefix_controller.FlushResult) void {
        log.info("[dsv41-prefix] live points to SSD ({s}): {d} points to {d}, {d:.2} GB staged, held {d} ms\n", .{ why, f.points, f.top, @as(f64, @floatFromInt(f.bytes)) / 1e9, f.elapsed_ns / std.time.ns_per_ms });
    }

    pub fn prepareWriteThrough(disk: *kv_disk_cache.DiskTier, cache: *KVCache, s: mlx.mlx_stream) !void {
        if (!disk.points_hold_state) {
            markRows(cache, s) catch |err| {
                log.warn("  [disk-cache] DeepSeek prefill write-through rows not marked: {s}\n", .{@errorName(err)});
                return err;
            };
        }
    }

    pub fn markWrittenOnDisk(live: *Live, _: State, disk: *kv_disk_cache.DiskTier, id: u64) void {
        live_points.markOnDisk(live.points.items, disk, id);
    }

    pub fn afterWriteThrough(disk: *kv_disk_cache.DiskTier, m: State, id: u64, pos: usize) void {
        commitKvOffloadSidecarFor(m, disk, id, pos);
    }

    pub fn afterFlush(disk: *kv_disk_cache.DiskTier, m: State, f: prefix_controller.FlushResult) void {
        if (f.id) |id| if (f.top > 0) commitKvOffloadSidecarFor(m, disk, id, f.top);
    }

    pub fn logWriteThrough(prompt_len: usize, stage: live_points.Stage, w: prefix_controller.WrittenResult) void {
        // The prefill waits here while the writer's bounded buffer is full: the stall a slow SSD costs.
        log.info("[dsv41-prefix] restore points to SSD at {d}: {d:.2} GB staged, {s} held {d} ms\n", .{ prompt_len, @as(f64, @floatFromInt(w.bytes)) / 1e9, if (stage == .decode) "decode" else "prefill", w.elapsed_ns / std.time.ns_per_ms });
    }

    fn logLiveMiss(live: *const Live, m: State, prompt: []const u32, cap: usize, variant_match: bool) void {
        if (!live.ready) return;
        const st_opt = model.currentState(m) catch null;
        const state_match = if (st_opt) |s| live.state_id == s.id else false;
        const st_n = if (st_opt) |s| s.n else 0;
        const shared = prefix_controller.sharedPrefixLen(live.tokens, prompt);
        const pts = live.points.items;
        const lo = if (pts.len > 0) pts[0].pos else 0;
        const hi = if (pts.len > 0) pts[pts.len - 1].pos else 0;
        log.info("[dsv41-prefix] live miss: variant_match={any} state_match={any} shared={d} media_cap={d} live_has_media={any} live_ms={?d} pts={d} ({d}..{d}) prompt={d} st_n={d}\n", .{
            variant_match,
            state_match,
            shared,
            cap,
            live.vision_key != 0,
            live.media_start,
            pts.len,
            lo,
            hi,
            prompt.len,
            st_n,
        });
    }

    pub fn matchLive(live: *Live, m: State, _: *KVCache, prompt: []const u32, has_tools: bool, cap: usize) ?prefix_controller.LiveMatch {
        if (!variantMatches(live, m)) {
            logLiveMiss(live, m, prompt, cap, false);
            return null;
        }
        const idx = (live.pick(m, prompt, has_tools, cap) catch |e| {
            log.err("[dsv41-prefix] no rollback: {s}\n", .{@errorName(e)});
            return null;
        }) orelse {
            logLiveMiss(live, m, prompt, cap, true);
            return null;
        };
        return .{ .pos = live.points.items[idx].pos, .point_idx = idx };
    }

    pub fn beforeRollbackFlush(live: *const Live, _: State, prompt: []const u32) void {
        // A prompt that parts from the last turn inside it prefills from an earlier point: the log says where it left.
        const shared = prefix_controller.sharedPrefixLen(live.tokens, prompt);
        if (shared < @min(live.tokens.len, prompt.len)) log.info("[dsv41-prefix] the prompt leaves the last turn's {d} tokens at {d}\n", .{ live.tokens.len, shared });
    }

    pub fn rollbackCoveredPos(m: State) usize {
        return if (model.currentState(m) catch null) |st| st.n else 0;
    }

    pub fn applyRollback(hc: *pc.HotPrefixCache, live: *Live, m: State, match: prefix_controller.LiveMatch, prompt: []const u32) !void {
        live.rollback(hc.allocator, m, match.point_idx.?, prompt) catch |err| {
            log.warn("  [dsv41-prefix] live state not rolled back: {s}; a stored point serves\n", .{@errorName(err)});
            live.clear(hc.allocator);
            return err;
        };
    }

    pub fn onEntryRestored(hc: *pc.HotPrefixCache, m: State, cp: *const SSMCheckpoint, latch: Bridge.Latch) void {
        restoredAt(m, cp.pos);
        if (liveFor(hc, m)) |live| live.keepRestored(hc.allocator, m, cp, null) catch latch.drop();
    }

    pub fn reserveToEnd(m: State, end: usize, prompt: usize) !void {
        const reach = @import("dsv41_retention.zig").initialReach(end, prompt);
        const cur = try model.ensureState(m);
        cur.end_tokens = end;
        if (reach >= cur.n) try model.reserveFor(m, reach) else cur.reach = reach;
    }

    pub fn usesDirectDiskRestore(_: State) bool {
        return true;
    }

    pub fn planDiskInto(d: *kv_disk_cache.DiskTier, m: State, _: *KVCache, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
        return @import("dsv41_prefix.zig").planDiskInto(d, m, idx, pos, into);
    }

    pub const installDisk = @import("dsv41_prefix.zig").installDisk;

    pub fn onDiskRestored(hc: *pc.HotPrefixCache, m: State, entry_id: u64, cp: u32, prompt_len: usize, ns: u64, latch: Bridge.Latch) pc.LookupResult {
        hc.last_restored_disk_id = entry_id;
        restoredAt(m, cp);
        if (liveFor(hc, m)) |live| live.keepRestoredFromState(hc.allocator, m, cp, entry_id) catch latch.drop();
        log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (dsv41@{d})\n", .{ cp, prompt_len, ns / std.time.ns_per_ms, cp });
        return Bridge.diskLookupResult(entry_id, cp);
    }

    pub fn logDiskRestoreFailed(err: anyerror) void {
        log.warn("  [disk-cache] DeepSeek restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
    }

    pub fn restoreDiskFallback(
        hc: *pc.HotPrefixCache,
        d: *kv_disk_cache.DiskTier,
        m: State,
        target_cache: *KVCache,
        idx: usize,
        cp_pos: u32,
        entry_id: u64,
        prompt_ids: []const u32,
        refusals: u64,
        latch: Bridge.Latch,
        sw: Bridge.Timer,
    ) ?pc.LookupResult {
        const s = model.stateStream(m);
        var cp = d.restoreCheckpointIntoWithAlt(target_cache, idx, cp_pos, snapshotLayers(m), altSnapshotLayers(m), s) catch |err| {
            log.warn("  [disk-cache] DeepSeek restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
            pc.HotPrefixCache.poisonUnreadable(d, idx, err, refusals);
            target_cache.truncate(0, s) catch {};
            latch.drop();
            return null;
        };
        defer cp.deinit(d.allocator);
        restore(m, &cp, prompt_ids) catch |err| {
            log.warn("  [disk-cache] DeepSeek state not installed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
            target_cache.truncate(0, s) catch {};
            reset(m);
            latch.drop();
            return null;
        };
        // KV-offload: the comp rows of this checkpoint live in the `.kvp` sidecar, not in the
        // safetensors the fallback just installed (`restoreState` skipped them); pull them in now
        // the state stands at the point. A failure leaves the state reset, as above.
        m.last_kvp_restored_entry = 0;
        if (m.kv_offload) |rt| blk: {
            if (d.kvp_required) {
                var row_counts: [dsv41_offload.max_kv_sources]usize = @splat(0);
                const n_kv = kvOffloadRowCounts(m, cp_pos, &row_counts);
                if (n_kv == 0) {
                    m.last_kvp_restored_entry = entry_id;
                    break :blk;
                }
                const st = model.ensureState(m) catch |err| {
                    log.warn("  [disk-cache] DeepSeek .kvp not restored: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    target_cache.truncate(0, s) catch {};
                    reset(m);
                    latch.drop();
                    return null;
                };
                const slot = (st.ensureOffloadSlot() catch |err| {
                    log.warn("  [disk-cache] DeepSeek .kvp not restored: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    target_cache.truncate(0, s) catch {};
                    reset(m);
                    latch.drop();
                    return null;
                }) orelse {
                    log.warn("  [disk-cache] DeepSeek .kvp not restored: no offload slot — falling back to RAM/cold path\n", .{});
                    target_cache.truncate(0, s) catch {};
                    reset(m);
                    latch.drop();
                    return null;
                };
                var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
                const kvp_dir = d.kvpDirPath(&dir_buf) catch |err| {
                    log.warn("  [disk-cache] DeepSeek .kvp not restored: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    target_cache.truncate(0, s) catch {};
                    reset(m);
                    latch.drop();
                    return null;
                };
                restorePinnedKvp(d, rt, slot, kvp_dir, entry_id, row_counts[0..n_kv]) catch |err| {
                    log.warn("  [disk-cache] DeepSeek .kvp not restored: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    target_cache.truncate(0, s) catch {};
                    reset(m);
                    latch.drop();
                    return null;
                };
                m.last_kvp_restored_entry = entry_id;
            } else {
                // Offload live but the tier was not told to require sidecars: the checkpoint's
                // safetensors hold no comp rows, so forbid this fallback rather than install garbage.
                log.warn("  [disk-cache] DeepSeek .kvp required but tier has no sidecar — falling back to RAM/cold path\n", .{});
                target_cache.truncate(0, s) catch {};
                reset(m);
                latch.drop();
                return null;
            }
        }
        hc.last_restored_disk_id = entry_id;
        restoredAt(m, cp.pos);
        if (liveFor(hc, m)) |live| {
            if (cp.layers.len == snapshotLayers(m)) {
                live.keepRestored(hc.allocator, m, &cp, entry_id) catch latch.drop();
            } else {
                live.keepRestoredFromState(hc.allocator, m, cp.pos, entry_id) catch latch.drop();
            }
        }
        log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (dsv41@{d})\n", .{ cp_pos, prompt_ids.len, sw.read() / std.time.ns_per_ms, cp_pos });
        return Bridge.diskLookupResult(entry_id, cp_pos);
    }
};

test "snapshotBackoff: the last forward starts at the prompt's last assistant opener when it fits a decode-width pass" {
    const A = 900;
    const T = 901;
    // A plain turn ends opener, think tag: one token is held back and the last forward is two rows.
    try testing.expectEqual(@as(?usize, 1), snapshotBackoff(A, &.{ 5, 6, 7, A, T }));
    // A restored remainder is those two rows alone.
    try testing.expectEqual(@as(?usize, 1), snapshotBackoff(A, &.{ A, T }));
    try testing.expectEqual(@as(?usize, 0), snapshotBackoff(A, &.{ 5, A }));
    // Text the server appended after the tag rides the same forward: opener + 15 more is the widest.
    var forced: [21]u32 = @splat(8);
    forced[4] = A;
    try testing.expectEqual(@as(?usize, 15), snapshotBackoff(A, forced[0..20]));
    try testing.expectEqual(@as(?usize, null), snapshotBackoff(A, &forced));
    // The last opener counts, an earlier turn's does not.
    try testing.expectEqual(@as(?usize, 1), snapshotBackoff(A, &.{ A, T, 9, 9, A, T }));
    try testing.expectEqual(@as(?usize, null), snapshotBackoff(A, &.{ 5, 6, 7 }));
    try testing.expectEqual(@as(?usize, null), snapshotBackoff(A, &.{}));
}

test "layoutKey: a boot that drops other experts or picks leniently has its own namespace" {
    const a = testing.allocator;
    const full = try layoutKey(a, false, true, true, true, null, 0, true, .off, 1);
    defer a.free(full);
    try testing.expectEqualStrings(namespaceTag(false), full);

    var d8 = try expert_usage.fixedDrop(a, 1, &.{ &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &.{ 8, 9, 10, 11, 12, 13, 14, 15 } });
    defer d8.deinit();
    var d8_same = try expert_usage.fixedDrop(a, 1, &.{ &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &.{ 8, 9, 10, 11, 12, 13, 14, 15 } });
    defer d8_same.deinit();
    // Same count, another list: still another namespace.
    var d8_other = try expert_usage.fixedDrop(a, 1, &.{ &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &.{ 9, 8, 10, 11, 12, 13, 14, 16 } });
    defer d8_other.deinit();
    var d16 = try expert_usage.fixedDrop(a, 1, &.{ &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, &.{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 } });
    defer d16.deinit();

    const k8 = try layoutKey(a, false, true, true, true, &d8, 0, true, .off, 1);
    defer a.free(k8);
    const k8_same = try layoutKey(a, false, true, true, true, &d8_same, 0, true, .off, 1);
    defer a.free(k8_same);
    const k8_other = try layoutKey(a, false, true, true, true, &d8_other, 0, true, .off, 1);
    defer a.free(k8_other);
    const k16 = try layoutKey(a, false, true, true, true, &d16, 0, true, .off, 1);
    defer a.free(k16);
    const k8_dspark = try layoutKey(a, true, true, true, true, &d8, 0, true, .off, 1);
    defer a.free(k8_dspark);
    const k_lossy = try layoutKey(a, false, true, true, true, null, 0.3, true, .off, 1);
    defer a.free(k_lossy);
    const k_lossier = try layoutKey(a, false, true, true, true, null, 0.4, true, .off, 1);
    defer a.free(k_lossier);
    const k8_lossy = try layoutKey(a, false, true, true, true, &d8, 0.3, true, .off, 1);
    defer a.free(k8_lossy);
    const k_simd = try layoutKey(a, false, false, true, true, null, 0, true, .off, 1);
    defer a.free(k_simd);
    const k8_simd = try layoutKey(a, false, false, true, true, &d8, 0, true, .off, 1);
    defer a.free(k8_simd);

    const k_composed = try layoutKey(a, false, true, false, true, null, 0, true, .off, 1);
    defer a.free(k_composed);
    const k_composed_simd = try layoutKey(a, false, false, false, true, null, 0, true, .off, 1);
    defer a.free(k_composed_simd);
    const k_dspark = try layoutKey(a, true, true, true, true, null, 0, true, .off, 1);
    defer a.free(k_dspark);
    const k_dspark_inexact = try layoutKey(a, true, true, true, false, null, 0, true, .off, 1);
    defer a.free(k_dspark_inexact);
    const k_dspark_composed = try layoutKey(a, true, true, false, false, null, 0, true, .off, 1);
    defer a.free(k_dspark_composed);
    const k_tp2 = try layoutKey(a, false, true, true, true, null, 0, true, .off, 2);
    defer a.free(k_tp2);
    const k_tp4 = try layoutKey(a, false, true, true, true, null, 0, true, .off, 4);
    defer a.free(k_tp4);
    const k_dspark_tp2 = try layoutKey(a, true, true, true, true, null, 0, true, .off, 2);
    defer a.free(k_dspark_tp2);

    // C2: DSV4.1 trunk namespace is decoupled from drafterOn() so toggling --mtp preserves SSD trunk cache,
    // while inexact DSpark verify (`dspark && !dspark_exact`) and lossy `-cbias3-` remain strictly isolated.
    try testing.expectEqualStrings("dsv41-state-v7", full);
    try testing.expectEqualStrings("dsv41-state-v7-simd", k_simd);
    try testing.expectEqualStrings("dsv41-state-v7", k_dspark);
    try testing.expectEqualStrings("dsv41-state-v7-dsparkinexact", k_dspark_inexact);
    try testing.expectEqualStrings("dsv41-state-v7-tp2", k_tp2);
    try testing.expectEqualStrings("dsv41-state-v7-tp4", k_tp4);
    try testing.expectEqualStrings("dsv41-state-v7-tp2", k_dspark_tp2);
    try testing.expectEqualStrings(k8, k8_dspark);
    // The ALU mix sums in another order than the matrix-unit one: its states are their own, beside either attention arm.
    const k_hcalu = try layoutKey(a, false, true, true, true, null, 0, false, .off, 1);
    defer a.free(k_hcalu);
    const k_simd_hcalu = try layoutKey(a, false, false, true, true, null, 0, false, .off, 1);
    defer a.free(k_simd_hcalu);
    try testing.expectEqualStrings("dsv41-state-v7-hcalu", k_hcalu);
    try testing.expectEqualStrings("dsv41-state-v7-simd-hcalu", k_simd_hcalu);
    {
        const attn_override = @import("dsv41_forward_call.zig").attnSmatOverridePtr();
        const prev = attn_override.*;
        defer attn_override.* = prev;
        attn_override.* = true;
        const k_smat_hcalu = try layoutKey(a, false, false, true, true, null, 0, false, .off, 1);
        defer a.free(k_smat_hcalu);
        try testing.expectEqualStrings("dsv41-state-v7-smat-hcalu", k_smat_hcalu);
        const k_nax_unaffected = try layoutKey(a, false, true, true, true, null, 0, true, .off, 1);
        defer a.free(k_nax_unaffected);
        try testing.expectEqualStrings("dsv41-state-v7", k_nax_unaffected);
    }
    const no_dspark = try layoutKey(a, false, true, true, false, null, 0, true, .off, 1);
    defer a.free(no_dspark);
    try testing.expectEqualStrings(full, no_dspark);

    try testing.expectEqualStrings(k8, k8_same);
    const distinct = [_][]const u8{ full, k8, k8_other, k16, k_lossy, k_lossier, k8_lossy, k_simd, k8_simd, k_composed, k_composed_simd, k_dspark_inexact, k_dspark_composed, k_tp2, k_tp4 };
    for (distinct, 0..) |x, i| for (distinct[i + 1 ..]) |y| try testing.expect(!std.mem.eql(u8, x, y));

    // A cache-biased boot stores states no exact boot may read, and typed `-cbias3-` isolates exact, raw,
    // every named preset (verylow..max), and auto from one another and from legacy `-cbias` / `-cbias2-`.
    const k_raw = try layoutKey(a, false, true, true, true, null, 0, true, .{ .raw = @bitCast(@as(f32, 0.70)) }, 1);
    defer a.free(k_raw);
    try testing.expect(std.mem.startsWith(u8, k_raw, full) and k_raw.len > full.len);
    try testing.expect(std.mem.indexOf(u8, k_raw, "-cbias3-r") != null);
    const k_verylow = try layoutKey(a, false, true, true, true, null, 0, true, .{ .preset = .{ .preset = .verylow, .bits = @bitCast(@as(f32, 0.20)) } }, 1);
    defer a.free(k_verylow);
    try testing.expect(std.mem.indexOf(u8, k_verylow, "-cbias3-p1-") != null);
    const k_med = try layoutKey(a, false, true, true, true, null, 0, true, .{ .preset = .{ .preset = .medium, .bits = @bitCast(@as(f32, 0.70)) } }, 1);
    defer a.free(k_med);
    try testing.expect(std.mem.indexOf(u8, k_med, "-cbias3-p3-") != null);
    const k_auto = try layoutKey(a, false, true, true, true, null, 0, true, .{ .auto = @bitCast(@as(f32, 0.70)) }, 1);
    defer a.free(k_auto);
    try testing.expect(std.mem.indexOf(u8, k_auto, "-cbias3-a") != null);
    const k_env = try layoutKeyFull(a, false, true, true, true, null, 0, true, .off, @import("../model.zig").ModelConfig.envBiasProfileHash(&.{ 0.70, 1.20 }), 1, .{}, false);
    defer a.free(k_env);
    try testing.expect(std.mem.indexOf(u8, k_env, "-cbias3-env") != null);
    const bias_keys = [_][]const u8{ full, k_raw, k_verylow, k_med, k_auto, k_env };
    for (bias_keys, 0..) |x, i| for (bias_keys[i + 1 ..]) |y| try testing.expect(!std.mem.eql(u8, x, y));
}

test "diskLayoutKey: L-70 separates single-node and TP boots sharing one SSD prefix-cache dir" {
    const a = testing.allocator;
    const tp = @import("../tp_types.zig");
    const saved_planned = tp.shared().planned_size;
    defer tp.shared().planned_size = saved_planned;

    var mdl: dsv41_model.Model = undefined;
    mdl.attn_nax = true;
    mdl.fused = true;
    mdl.dspark_exact = true;
    mdl.hc_mix_nax = true;
    mdl.token_map = &.{};
    mdl.loop = null;
    mdl.kv_offload = null;

    var xfm: transformer.Trunk = undefined;
    xfm.arch_state = .{};
    dsv41_state.of(&xfm).model = &mdl;

    const cfg: @import("../model.zig").ModelConfig = .{ .model_type = "deepseek_v41" };

    tp.shared().planned_size = 1;
    const k1 = (try diskLayoutKey(a, &cfg, "", &xfm)).?;
    defer a.free(k1);
    try testing.expectEqualStrings("dsv41-state-v7", k1);

    tp.shared().planned_size = 2;
    const k2 = (try diskLayoutKey(a, &cfg, "", &xfm)).?;
    defer a.free(k2);
    try testing.expectEqualStrings("dsv41-state-v7-tp2", k2);

    tp.shared().planned_size = 4;
    const k4 = (try diskLayoutKey(a, &cfg, "", &xfm)).?;
    defer a.free(k4);
    try testing.expectEqualStrings("dsv41-state-v7-tp4", k4);
}

/// Thought tokens under which the prompt-end snapshot's re-prefill is cheap enough to skip a decode restore point.
pub const min_thought_tokens: usize = 512;

/// Whether the point behind a finished thought can match the next prompt. The server delivers the thought with
/// "\n" and " " trimmed off both ends and the template re-renders it as delivered, so a thought whose first or last
/// token carries one diverges from the generated tokens there.
pub fn thoughtEdgesSurviveTrim(first_token: []const u8, last_token: []const u8) bool {
    const trimmed = "\n ";
    if (first_token.len > 0 and std.mem.indexOfScalar(u8, trimmed, first_token[0]) != null) return false;
    if (last_token.len > 0 and std.mem.indexOfScalar(u8, trimmed, last_token[last_token.len - 1]) != null) return false;
    return true;
}

test "thoughtEdgesSurviveTrim: a thought the server trims leaves no point" {
    try std.testing.expect(thoughtEdgesSurviveTrim("The", "."));
    try std.testing.expect(thoughtEdgesSurviveTrim("<", "tools"));
    try std.testing.expect(!thoughtEdgesSurviveTrim("\nThe", "."));
    try std.testing.expect(!thoughtEdgesSurviveTrim(" The", "."));
    try std.testing.expect(!thoughtEdgesSurviveTrim("The", ".\n"));
    try std.testing.expect(!thoughtEdgesSurviveTrim("The", " "));
    // A tab is not trimmed.
    try std.testing.expect(thoughtEdgesSurviveTrim("\tThe", ".\t"));
}

/// Checkpoints one RAM entry or one prefill keeps in memory: each is a full copy of the request's state.
pub const checkpoint_cap: u32 = prefix_controller.default_checkpoint_cap;

pub const checkpointMax = prefix_controller.checkpointMax;

test "dsv41 Live.preparePointSlot preserves rollback anchor when open and writeThroughDsv41 consumes commit metadata on early return" {
    const a = testing.allocator;
    var live: Live = .{};
    defer live.deinit(a);
    live.open = true;
    live.base = 100;
    for (0..live_point_cap) |i| {
        const slots = try a.alloc(store.Slot, 0);
        try live.points.append(a, .{ .pos = 100 + i * 100, .slots = slots });
    }
    const next_slots = try live.preparePointSlot(a, 0, 100 + @as(usize, live_point_cap) * 100, null);
    try live.points.append(a, .{ .pos = 100 + @as(usize, live_point_cap) * 100, .slots = next_slots });
    // Anchor at pos=100 must remain at index 0; pos=200 (the shallowest post-rollback point) was evicted instead.
    try testing.expectEqual(@as(usize, 100), live.points.items[0].pos);
    try testing.expectEqual(@as(usize, 300), live.points.items[1].pos);

    // First-image saturation before publish: pending_media_start spares pre-media anchor without mutating self.media_start.
    var img_live: Live = .{};
    defer img_live.deinit(a);
    for (1..11) |k| {
        const s = try img_live.preparePointSlot(a, 0, k * 100, 150);
        try img_live.points.append(a, .{ .pos = k * 100, .slots = s });
    }
    try testing.expectEqual(@as(usize, 100), img_live.points.items[0].pos);
    try testing.expectEqual(@as(?u32, null), img_live.media_start);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 8, .key = 0xABCD }};
    var dummy_model: model.Model = undefined;
    dummy_model.s = mlx.gpuStream();
    dummy_model.bound = null;
    var dummy_cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    // Explicit CommitMeta: an empty checkpoint batch returns cleanly without storing any state on `hc`.
    writeThroughDsv41WithMeta(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, .{
        .restored = .{ .id = 7, .rows = 128 },
        .media_chain = &chain,
    }, &.{}, .chunk);
}

test "diskLayoutKeyWithLoop: bit-exact invariant when loop is off and strictly distinct across (digest, depth, omega, ref)" {
    const a = testing.allocator;
    const tp = @import("../tp_types.zig");
    const saved_planned = tp.shared().planned_size;
    defer tp.shared().planned_size = saved_planned;
    tp.shared().planned_size = 1;

    var mdl: dsv41_model.Model = undefined;
    mdl.attn_nax = true;
    mdl.fused = true;
    mdl.dspark_exact = true;
    mdl.hc_mix_nax = true;
    mdl.token_map = &.{};
    mdl.loop = null;
    mdl.kv_offload = null;

    var xfm: transformer.Trunk = undefined;
    xfm.arch_state = .{};
    dsv41_state.of(&xfm).model = &mdl;
    const cfg: @import("../model.zig").ModelConfig = .{ .model_type = "deepseek_v41" };

    const stock = (try diskLayoutKey(a, &cfg, "", &xfm)).?;
    defer a.free(stock);
    const default_loop = (try diskLayoutKeyWithLoop(a, &cfg, "", &xfm, .{})).?;
    defer a.free(default_loop);
    const depth0 = (try diskLayoutKeyWithLoop(a, &cfg, "", &xfm, .{ .digest = 0, .depth = 0, .cd_omega_bits = 0x3f800000, .cd_ref = 1 })).?;
    defer a.free(depth0);
    try testing.expectEqualStrings(stock, default_loop);
    try testing.expectEqualStrings(stock, depth0);

    // Active loop variants: every distinct (digest, depth, cd_omega_bits, cd_ref) yields a distinct key.
    const variants = [_]LoopKey{
        .{ .digest = 0x1111, .depth = 1 }, // control adapter at depth 1
        .{ .digest = 0x1111, .depth = 2 },
        .{ .digest = 0x1111, .depth = 3 },
        .{ .digest = 0x2222, .depth = 2 },
        .{ .digest = 0x1111, .depth = 2, .cd_omega_bits = 0x3f800000, .cd_ref = 0 },
        .{ .digest = 0x1111, .depth = 2, .cd_omega_bits = 0x40000000, .cd_ref = 0 },
        .{ .digest = 0x1111, .depth = 2, .cd_omega_bits = 0x3f800000, .cd_ref = 1 },
        .{ .digest = 0x1111, .depth = 2, .cd_omega_bits = 0, .cd_ref = 1 },
        .{ .digest = 0x1111, .depth = 2, .ring_window = 4096 },
        .{ .digest = 0x1111, .depth = 2, .ring_window = 8192 },
    };
    var keys: [variants.len][]u8 = undefined;
    var made: usize = 0;
    defer for (keys[0..made]) |k| a.free(k);
    for (variants, 0..) |lk, i| {
        keys[i] = (try diskLayoutKeyWithLoop(a, &cfg, "", &xfm, lk)).?;
        made += 1;
        try testing.expect(!std.mem.eql(u8, stock, keys[i]));
    }
    for (keys, 0..) |x, i| {
        for (keys[i + 1 ..]) |y| try testing.expect(!std.mem.eql(u8, x, y));
    }

    // rowDivisorsWithExtra and diskBytesPerTokenWithExtra stay bit-exact when extra_layers == 0.
    var dcfg: cfg_mod.Config = .{ .layers = 2, .window = 8, .head_dim = 4, .kv_sources = 0b01 };
    dcfg.ratios[0] = 4;
    dcfg.ratios[1] = 1;
    const divs0 = try rowDivisors(a, &dcfg, false);
    defer a.free(divs0);
    const divs_zero = try rowDivisorsWithExtra(a, &dcfg, false, 0);
    defer a.free(divs_zero);
    const divs_two = try rowDivisorsWithExtra(a, &dcfg, false, 2);
    defer a.free(divs_two);
    try testing.expectEqualSlices(u32, divs0, divs_zero);
    try testing.expectEqual(divs0.len + 4, divs_two.len);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, divs_two[divs0.len..]);
    try testing.expectEqual(diskBytesPerToken(&dcfg, false), diskBytesPerTokenWithExtra(&dcfg, false, 0));
    try testing.expect(diskBytesPerTokenWithExtra(&dcfg, false, 2) >= diskBytesPerToken(&dcfg, false));
}

test "dsv41 prefix: extra_rings checkpoint persist/restore round-trip and zero extra layers when loop is off" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{ .layers = 2, .window = 4, .head_dim = 4, .kv_sources = 0, .index_sources = 0 };
    c.ratios[0] = 1;
    c.ratios[1] = 1;

    const layers = try testing.allocator.alloc(store.LState, 2);
    layers[0] = .{ .win = try store.Ring.init(c.window, c.head_dim, .float32, s) };
    layers[1] = .{ .win = try store.Ring.init(c.window, c.head_dim, .float32, s) };
    var mdl: dsv41_model.Model = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = c,
        .act = .float32,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = store.none,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .dec_state = .{ .gpa = testing.allocator, .layers = layers, .n = 3 },
    };
    defer if (mdl.dec_state) |*ds| ds.deinit();
    defer if (mdl.placeholder) |ph| {
        _ = mlx.mlx_array_free(ph);
    };
    const ids = [_]u32{ 11, 22, 33 };

    // Non-loop: 0 extra layers in SSMCheckpoint.
    var cp0 = try capture(testing.allocator, &mdl, 3);
    defer cp0.deinit(testing.allocator);
    try testing.expectEqual(2 * store.slotCountWithExtra(&c, false, 0), cp0.layers.len);

    // Looped: attach 2 extra rings with distinct payloads, persist to SSMCheckpoint, overwrite state, and restore.
    try mdl.dec_state.?.initExtraRings(2, c.window, c.head_dim, .float32, s);
    const writeF32 = struct {
        fn run(ring: *store.Ring, start: f32, stream: mlx.mlx_stream) !void {
            var vals: [16]f32 = undefined;
            for (&vals, 0..) |*v, i| v.* = start + @as(f32, @floatFromInt(i));
            const src = blk: {
                const host = mlx.engine.enter(stream);
                defer host.end();
                break :blk try mlx.newData(&vals, &[_]c_int{ 4, 4 }, .float32);
            };
            defer _ = mlx.mlx_array_free(src);
            try ring.writeAll(src, stream);
        }
    }.run;
    const readF32 = struct {
        fn run(ring: *const store.Ring, stream: mlx.mlx_stream) ![16]f32 {
            var sc = store.Scope.plain(testing.allocator, stream);
            defer sc.deinit();
            const v = try ring.read(&sc, 0, ring.cap);
            const cont = try sc.contiguous(v);
            try mlx.check(mlx.mlx_array_eval(cont));
            var out: [16]f32 = undefined;
            @memcpy(&out, (mlx.mlx_array_data_float32(cont) orelse return error.HostRead)[0..16]);
            return out;
        }
    }.run;

    try writeF32(&mdl.dec_state.?.layers[0].win, 10.0, s);
    try writeF32(&mdl.dec_state.?.layers[1].win, 20.0, s);
    try writeF32(&mdl.dec_state.?.extra_rings[0].win, 110.0, s);
    try writeF32(&mdl.dec_state.?.extra_rings[1].win, 220.0, s);

    var cp_loop = try capture(testing.allocator, &mdl, 3);
    defer cp_loop.deinit(testing.allocator);
    try testing.expectEqual(2 * store.slotCountWithExtra(&c, false, 2), cp_loop.layers.len);
    // Non-loop checkpoint must not restore into a looped state.
    try expectError(error.Dsv41CheckpointMismatch, restore(&mdl, &cp0, &ids));

    // Overwrite all rings and reset position, then restore from cp_loop.
    try writeF32(&mdl.dec_state.?.layers[0].win, 0.0, s);
    try writeF32(&mdl.dec_state.?.layers[1].win, 0.0, s);
    try writeF32(&mdl.dec_state.?.extra_rings[0].win, 0.0, s);
    try writeF32(&mdl.dec_state.?.extra_rings[1].win, 0.0, s);
    mdl.dec_state.?.n = 0;

    try restore(&mdl, &cp_loop, &ids);
    try testing.expectEqual(@as(usize, 3), mdl.dec_state.?.n);
    try testing.expectEqual(@as(f32, 10.0), (try readF32(&mdl.dec_state.?.layers[0].win, s))[0]);
    try testing.expectEqual(@as(f32, 20.0), (try readF32(&mdl.dec_state.?.layers[1].win, s))[0]);
    try testing.expectEqual(@as(f32, 110.0), (try readF32(&mdl.dec_state.?.extra_rings[0].win, s))[0]);
    try testing.expectEqual(@as(f32, 220.0), (try readF32(&mdl.dec_state.?.extra_rings[1].win, s))[0]);
    try testing.expectEqual(@as(f32, 235.0), (try readF32(&mdl.dec_state.?.extra_rings[1].win, s))[15]);

    // Fresh-state looped `restore()` (m.dec_state == null) initializes extra_rings and rejects malformed extra slots atomically.
    var mdl2: dsv41_model.Model = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = c,
        .act = .float32,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = store.none,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
    };
    defer if (mdl2.dec_state) |*ds| ds.deinit();
    defer if (mdl2.placeholder) |ph| {
        _ = mlx.mlx_array_free(ph);
    };
    try restore(&mdl2, &cp_loop, &ids);
    try testing.expect(mdl2.dec_state != null);
    try testing.expectEqual(@as(usize, 3), mdl2.dec_state.?.n);
    try testing.expectEqual(@as(usize, 2), mdl2.dec_state.?.extra_rings.len);
    try testing.expectEqual(@as(f32, 110.0), (try readF32(&mdl2.dec_state.?.extra_rings[0].win, s))[0]);
    try testing.expectEqual(@as(f32, 220.0), (try readF32(&mdl2.dec_state.?.extra_rings[1].win, s))[0]);

    // Malformed extra slot shape is rejected BEFORE mutating existing state.
    var bad_ring = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_ring);
    try mlx.check(mlx.mlx_zeros(&bad_ring, &[_]c_int{ 2, 4 }, 2, .float32, s));
    var bad_layers = try testing.allocator.dupe(transformer.SSMCacheEntrySnapshot, cp_loop.layers);
    defer testing.allocator.free(bad_layers);
    bad_layers[2 * (2 * c.layers)].conv_state = bad_ring;
    const bad_cp: transformer.SSMCheckpoint = .{ .pos = 1, .layers = bad_layers };
    try expectError(error.Dsv41CheckpointMismatch, restore(&mdl2, &bad_cp, &ids));
    try testing.expectEqual(@as(usize, 3), mdl2.dec_state.?.n);
    try testing.expectEqual(@as(f32, 110.0), (try readF32(&mdl2.dec_state.?.extra_rings[0].win, s))[0]);

    // Live.rollback rejects mismatched extra slot count before mutating live state.
    var live: Live = .{};
    defer live.deinit(testing.allocator);
    live.tokens = try testing.allocator.dupe(u32, &ids);
    const short_slots = try testing.allocator.alloc(store.Slot, 2 * c.layers);
    @memset(short_slots, store.nil_slot);
    try live.points.append(testing.allocator, .{ .pos = 1, .slots = short_slots });
    try expectError(error.Dsv41CheckpointMismatch, live.rollback(testing.allocator, &mdl2, 0, &ids));
    try testing.expectEqual(@as(usize, 3), mdl2.dec_state.?.n);
}

test "dsv41 prefix: capture and restore preserve comp, idx_k, pend_kv, pend_gate, and extra_rings" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{
        .layers = 2,
        .window = 4,
        .head_dim = 4,
        .index_head_dim = 4,
        .kv_sources = 0b01,
        .index_sources = 0b01,
    };
    c.ratios[0] = 4;
    c.ratios[1] = 1;

    const layers = try testing.allocator.alloc(store.LState, 2);
    layers[0] = .{
        .win = try store.Ring.init(c.window, c.head_dim, .float32, s),
        .comp = .{ .width = c.head_dim, .dtype = .float32, .pack = null },
        .idx_k = .{ .width = c.index_head_dim, .dtype = .float32, .pack = null },
    };
    layers[1] = .{ .win = try store.Ring.init(c.window, c.head_dim, .float32, s) };
    var mdl: dsv41_model.Model = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = c,
        .act = .float32,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = store.none,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .dec_state = .{ .gpa = testing.allocator, .layers = layers, .n = 5 },
    };
    defer if (mdl.dec_state) |*ds| ds.deinit();
    defer if (mdl.placeholder) |ph| {
        _ = mlx.mlx_array_free(ph);
    };
    try mdl.dec_state.?.initExtraRings(1, c.window, c.head_dim, .float32, s);
    try store.reserveState(&mdl.dec_state.?, &c, .float32, false, 8, s);

    // Populate comp (1 row for pos=5, r=4), idx_k (1 row), pend_kv/pend_gate (1 row = 5 % 4), and extra_rings[0].
    const makeRow = struct {
        fn run(vals: [4]f32, stream: mlx.mlx_stream) !mlx.mlx_array {
            const host = mlx.engine.enter(stream);
            defer host.end();
            return try mlx.newData(&vals, &[_]c_int{ 1, 4 }, .float32);
        }
    }.run;
    {
        var sc = store.Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const comp_row = try makeRow(.{ 1.5, 2.5, 3.5, 4.5 }, s);
        defer _ = mlx.mlx_array_free(comp_row);
        const idx_row = try makeRow(.{ 5.5, 6.5, 7.5, 8.5 }, s);
        defer _ = mlx.mlx_array_free(idx_row);
        try mdl.dec_state.?.layers[0].comp.?.append(&sc, comp_row);
        try mdl.dec_state.?.layers[0].idx_k.?.append(&sc, idx_row);
    }
    {
        const pk = try makeRow(.{ 9.25, 10.25, 11.25, 12.25 }, s);
        defer _ = mlx.mlx_array_free(pk);
        const pg = try makeRow(.{ 13.75, 14.75, 15.75, 16.75 }, s);
        defer _ = mlx.mlx_array_free(pg);
        try store.writeFixed(&mdl.dec_state.?.layers[0].pend_kv_buf, pk, &.{ 3, 4 }, s);
        try store.writeFixed(&mdl.dec_state.?.layers[0].pend_gate_buf, pg, &.{ 3, 4 }, s);
        mdl.dec_state.?.layers[0].pend_kv = try store.headRows(mdl.dec_state.?.layers[0].pend_kv_buf.?, 1, s);
        mdl.dec_state.?.layers[0].pend_gate = try store.headRows(mdl.dec_state.?.layers[0].pend_gate_buf.?, 1, s);
    }
    {
        var ev: [16]f32 = undefined;
        for (&ev, 0..) |*v, i| v.* = 50.0 + @as(f32, @floatFromInt(i));
        const src = blk: {
            const host = mlx.engine.enter(s);
            defer host.end();
            break :blk try mlx.newData(&ev, &[_]c_int{ 4, 4 }, .float32);
        };
        defer _ = mlx.mlx_array_free(src);
        try mdl.dec_state.?.extra_rings[0].win.writeAll(src, s);
    }

    var cp = try capture(testing.allocator, &mdl, 5);
    defer cp.deinit(testing.allocator);

    // Wipe state completely, then restore and verify comp, idx_k, pend_kv, pend_gate, and extra_rings[0].
    mdl.dec_state.?.reset();
    try testing.expectEqual(@as(usize, 0), mdl.dec_state.?.n);
    try testing.expectEqual(@as(usize, 0), mdl.dec_state.?.layers[0].comp.?.used);
    try testing.expectEqual(@as(usize, 0), mdl.dec_state.?.layers[0].idx_k.?.used);
    try testing.expect(mdl.dec_state.?.layers[0].pend_kv.ctx == null);

    try restore(&mdl, &cp, &.{ 1, 2, 3, 4, 5 });
    try testing.expectEqual(@as(usize, 5), mdl.dec_state.?.n);
    try testing.expectEqual(@as(usize, 1), mdl.dec_state.?.layers[0].comp.?.used);
    try testing.expectEqual(@as(usize, 1), mdl.dec_state.?.layers[0].idx_k.?.used);
    try testing.expectEqual(@as(usize, 1), store.rowsOf(mdl.dec_state.?.layers[0].pend_kv));
    try testing.expectEqual(@as(usize, 1), store.rowsOf(mdl.dec_state.?.layers[0].pend_gate));

    const readFirst4 = struct {
        fn run(arr: mlx.mlx_array, stream: mlx.mlx_stream) ![4]f32 {
            var sc = store.Scope.plain(testing.allocator, stream);
            defer sc.deinit();
            const cont = try sc.contiguous(arr);
            try mlx.check(mlx.mlx_array_eval(cont));
            var out: [4]f32 = undefined;
            @memcpy(&out, (mlx.mlx_array_data_float32(cont) orelse return error.HostRead)[0..4]);
            return out;
        }
    }.run;
    {
        var sc = store.Scope.plain(testing.allocator, s);
        defer sc.deinit();
        try testing.expectEqualSlices(f32, &.{ 1.5, 2.5, 3.5, 4.5 }, &(try readFirst4(try mdl.dec_state.?.layers[0].comp.?.rows(&sc, 1), s)));
        try testing.expectEqualSlices(f32, &.{ 5.5, 6.5, 7.5, 8.5 }, &(try readFirst4(try mdl.dec_state.?.layers[0].idx_k.?.rows(&sc, 1), s)));
    }
    try testing.expectEqualSlices(f32, &.{ 9.25, 10.25, 11.25, 12.25 }, &(try readFirst4(mdl.dec_state.?.layers[0].pend_kv, s)));
    try testing.expectEqualSlices(f32, &.{ 13.75, 14.75, 15.75, 16.75 }, &(try readFirst4(mdl.dec_state.?.layers[0].pend_gate, s)));
    try testing.expectEqualSlices(f32, &.{ 50.0, 51.0, 52.0, 53.0 }, &(try readFirst4(mdl.dec_state.?.extra_rings[0].win.buf.array, s)));
}

test "live prefix lookup isolates profile strengths while plain and zero share" {
    const t = std.testing;
    var m: model.Model = undefined;
    m.lookup_ablation = null;
    var live: Live = .{};
    m.bound = null;
    m.serves_rows = false;
    m.own_lent = false;
    var state: store.State = undefined;
    state.n = 3;
    state.id = 99;
    m.dec_state = state;
    var tokens = [_]u32{ 1, 2, 3 };
    var points: [1]LivePoint = undefined;
    live.tokens = &tokens;
    live.ready = true;
    live.state_id = state.id;
    live.points = .initBuffer(&points);
    live.points.appendAssumeCapacity(.{ .pos = 3, .slots = &.{} });
    var cache: KVCache = undefined;
    const prompt = &[_]u32{ 1, 2, 3, 4 };
    try t.expectEqual(@as(usize, 3), Adapter.matchLive(&live, &m, &cache, prompt, false, 4).?.pos);
    try t.expect(!liveVariant(&m));
    try t.expect(variantMatches(&live, &m));
    const active: @import("../ablation.zig").Active = .{ .direction = &.{ 1, 0 }, .profile_idx = 0, .hash = 9, .strength = 1 };
    m.lookup_ablation = active;
    try t.expect(liveVariant(&m));
    try t.expect(!variantMatches(&live, &m));
    try t.expect(Adapter.matchLive(&live, &m, &cache, prompt, false, 4) == null);
    live.ablation = active;
    try t.expect(variantMatches(&live, &m));
    live.ablation.?.strength = 0.5;
    try t.expect(!variantMatches(&live, &m));
}

test "dsv41 prefix: LoopKey early_exit_cos_bits isolates early-exit namespaces while default 0 stays unchanged" {
    const t = std.testing;
    const alloc = t.allocator;
    const base_lk: LoopKey = .{ .digest = 0x123456789abcdef0, .depth = 3, .cd_omega_bits = 0, .cd_ref = 0, .early_exit_cos_bits = 0 };
    const k_off = try layoutKeyWithLoop(alloc, true, true, true, true, null, 0, true, .off, 1, base_lk);
    defer alloc.free(k_off);
    try t.expect(std.mem.indexOf(u8, k_off, "-ee") == null);

    var lk_98 = base_lk;
    lk_98.early_exit_cos_bits = @bitCast(@as(f32, 0.98));
    const k_98 = try layoutKeyWithLoop(alloc, true, true, true, true, null, 0, true, .off, 1, lk_98);
    defer alloc.free(k_98);
    try t.expect(!std.mem.eql(u8, k_off, k_98));
    try t.expect(std.mem.indexOf(u8, k_98, "-ee") != null);

    var lk_99 = base_lk;
    lk_99.early_exit_cos_bits = @bitCast(@as(f32, 0.99));
    const k_99 = try layoutKeyWithLoop(alloc, true, true, true, true, null, 0, true, .off, 1, lk_99);
    defer alloc.free(k_99);
    try t.expect(!std.mem.eql(u8, k_98, k_99));
}

test "dsv41 prefix: --no-mtp + lookup_spec omits st.ds from slotCount and diskLayoutKeyWithLoop while carrying verify slack" {
    const t = std.testing;
    const a = t.allocator;
    const cfg_file = @import("dsv41_config.zig");
    const dc = try cfg_file.parseText(cfg_file.release_config);
    var cfg = @import("../model.zig").ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .stream_mtp_head = false,
    };
    cfg_file.set(&cfg, dc);
    try t.expect(dc.n_mtp > 0);
    try t.expect(!cfg.drafterOn());

    var m: model.Model = undefined;
    m.cfg = dc;
    m.dspark = null;
    m.lookup_spec = false;
    m.attn_nax = true;
    m.fused = true;
    m.dspark_exact = true;
    m.hc_mix_nax = true;
    m.kv_offload = null;
    m.token_map = &.{};

    var xfm: transformer.Trunk = undefined;
    xfm.arch_state = .{};
    @import("dsv41_state.zig").of(&xfm).model = &m;

    const plain_slots = dsv41_snapshot.slotCount(&m);
    const plain_key = (try diskLayoutKeyWithLoop(a, &cfg, "", &xfm, .{})).?;
    defer a.free(plain_key);

    // Enable head-less lookup_spec on `--no-mtp`: verify slack turns on, but slotCount stays 2*layers (no st.ds)
    // and diskLayoutKeyWithLoop matches plain `--no-mtp`.
    m.lookup_spec = true;
    try t.expect(m.hasVerifySlack());
    try t.expectEqual(plain_slots, dsv41_snapshot.slotCount(&m));
    try t.expectEqual(@as(usize, 2 * dc.layers), dsv41_snapshot.slotCount(&m));
    const lookup_key = (try diskLayoutKeyWithLoop(a, &cfg, "", &xfm, .{})).?;
    defer a.free(lookup_key);
    try t.expectEqualStrings(plain_key, lookup_key);
    // Fixed-byte billing for lookup_spec adds backbone ring_slack only, never n_mtp * window stage rings.
    const plain_fixed = dc.stateFixedBytesWith(false, false);
    const lookup_fixed = dc.stateFixedBytesWith(false, true);
    const dspark_fixed = dc.stateFixedBytesWith(true, true);
    try t.expectEqual(plain_fixed + @as(u64, dc.layers) * cfg_mod.ring_slack * dc.head_dim * cfg_mod.act_bytes, lookup_fixed);
    try t.expectEqual(lookup_fixed + @as(u64, dc.n_mtp) * dc.window * dc.head_dim * cfg_mod.act_bytes, dspark_fixed);
}

test "dsv41 prefix: RAM capture/restore remaps across verify slacks 64->64, 64->16, and 16->64" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{
        .layers = 2,
        .window = 4,
        .head_dim = 4,
        .index_head_dim = 4,
        .kv_sources = 0b01,
        .index_sources = 0b01,
    };
    c.ratios[0] = 4;
    c.ratios[1] = 1;

    const pos: usize = 6; // live window rows are logical positions [2, 6)
    const ids = [_]u32{ 10, 11, 12, 13, 14, 15 };

    const seedModel = struct {
        fn run(cfg: *const cfg_mod.Config, stream: mlx.mlx_stream, slack: u32) !dsv41_model.Model {
            const cap: usize = cfg.window + slack;
            const layers = try testing.allocator.alloc(store.LState, 2);
            errdefer testing.allocator.free(layers);
            layers[0] = .{
                .win = try store.Ring.init(cap, cfg.head_dim, .float32, stream),
                .comp = .{ .width = cfg.head_dim, .dtype = .float32, .pack = null },
                .idx_k = .{ .width = cfg.index_head_dim, .dtype = .float32, .pack = null },
            };
            layers[1] = .{ .win = try store.Ring.init(cap, cfg.head_dim, .float32, stream) };
            var mdl: dsv41_model.Model = .{
                .gpa = testing.allocator,
                .s = stream,
                .cfg = cfg.*,
                .act = .float32,
                .qat_on = false,
                .lookup_spec = true,
                .embed = undefined,
                .head = undefined,
                .norm = store.none,
                .layers = &.{},
                .rope_plain = undefined,
                .rope_yarn = undefined,
                .verify_slack = slack,
                .dec_state = .{ .gpa = testing.allocator, .layers = layers, .n = pos, .verify_slack_rows = slack },
            };
            try store.reserveStateWith(&mdl.dec_state.?, cfg, .float32, false, true, 8, stream);
            // Populate each layer's live window slots `p % cap` for p in [pos - window .. pos).
            for (mdl.dec_state.?.layers, 0..) |*ls, li| {
                const raw = try mlx.engine.hostWritable(ls.win.buf.array);
                const floats: []f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                @memset(floats, 0);
                for (pos - cfg.window..pos) |p| {
                    const slot = p % ls.win.cap;
                    for (0..cfg.head_dim) |d| {
                        floats[slot * cfg.head_dim + d] = @floatFromInt(li * 1000 + p * 10 + d + 1);
                    }
                }
            }
            {
                var sc = store.Scope.plain(testing.allocator, stream);
                defer sc.deinit();
                const vals = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
                const row_a = blk: {
                    const host = mlx.engine.enter(stream);
                    defer host.end();
                    break :blk try mlx.newData(&vals, &[_]c_int{ 1, 4 }, .float32);
                };
                defer _ = mlx.mlx_array_free(row_a);
                try mdl.dec_state.?.layers[0].comp.?.append(&sc, row_a);
                try mdl.dec_state.?.layers[0].idx_k.?.append(&sc, row_a);
            }
            return mdl;
        }
    }.run;

    const verifyLiveRows = struct {
        fn check(mdl: *dsv41_model.Model, expect_slack: u32) !void {
            const st = mdl.dec_state.?;
            try testing.expectEqual(pos, st.n);
            const expect_cap: usize = mdl.cfg.window + expect_slack;
            for (st.layers, 0..) |*ls, li| {
                try testing.expectEqual(expect_cap, ls.win.cap);
                const raw = try mlx.engine.hostWritable(ls.win.buf.array);
                const floats: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                for (pos - mdl.cfg.window..pos) |p| {
                    const slot = p % expect_cap;
                    for (0..mdl.cfg.head_dim) |d| {
                        const want: f32 = @floatFromInt(li * 1000 + p * 10 + d + 1);
                        try testing.expectEqual(want, floats[slot * mdl.cfg.head_dim + d]);
                    }
                }
            }
        }
    }.check;

    const cases = [_]struct { src_slack: u32, dst_slack: u32 }{
        .{ .src_slack = 64, .dst_slack = 64 },
        .{ .src_slack = 64, .dst_slack = 16 },
        .{ .src_slack = 16, .dst_slack = 64 },
    };
    for (cases) |tc| {
        var src_m = try seedModel(&c, s, tc.src_slack);
        defer if (src_m.dec_state) |*ds| ds.deinit();
        defer if (src_m.placeholder) |ph| {
            _ = mlx.mlx_array_free(ph);
        };
        var cp = try capture(testing.allocator, &src_m, pos);
        defer cp.deinit(testing.allocator);

        var dst_m = try seedModel(&c, s, tc.dst_slack);
        defer if (dst_m.dec_state) |*ds| ds.deinit();
        defer if (dst_m.placeholder) |ph| {
            _ = mlx.mlx_array_free(ph);
        };
        dst_m.dec_state.?.reset();
        try restore(&dst_m, &cp, &ids);
        try verifyLiveRows(&dst_m, tc.dst_slack);
    }

    // copyCheckpointIntoFixedSlot rejects a mismatched ring cap (16-slack into 64-slack live state)
    // instead of silently writing a narrower ring into a wider Points slot.
    {
        var src_16 = try seedModel(&c, s, 16);
        defer if (src_16.dec_state) |*ds| ds.deinit();
        defer if (src_16.placeholder) |ph| {
            _ = mlx.mlx_array_free(ph);
        };
        var dst_64 = try seedModel(&c, s, 64);
        defer if (dst_64.dec_state) |*ds| ds.deinit();
        defer if (dst_64.placeholder) |ph| {
            _ = mlx.mlx_array_free(ph);
        };
        var cp_16 = try capture(testing.allocator, &src_16, pos);
        defer cp_16.deinit(testing.allocator);
        var live: Live = .{};
        defer live.deinit(testing.allocator);
        try expectError(error.Dsv41CheckpointMismatch, live.keep(testing.allocator, &dst_64, &cp_16, null));
    }
}
