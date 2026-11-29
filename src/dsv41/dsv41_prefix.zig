//! DeepSeek-V4.1 prefix-cache state. A restore point is the request's whole state at one position
//! (`dsv41_model.captureState`: window rings, open pooling groups, compressed and index rows, DSpark
//! stage windows), stored as an `SSMCheckpoint` whose layers are the model's slots, so the cache's
//! checkpoint list, thinning, merge and byte bill serve it unchanged.
const std = @import("std");
const arch_handle = @import("../arch/handle.zig");
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const transformer = @import("../trunk.zig");
const model = @import("dsv41_model.zig");
const expert_usage = @import("../expert_usage.zig");
const testing = std.testing;
const KVCache = transformer.KVCache;
const SSMCheckpoint = transformer.SSMCheckpoint;
const dsv41_model = @import("dsv41_model.zig");
const io_util = @import("../io_util.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const log = @import("../log.zig");
const pc = @import("../prefix_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const prefix_arch = @import("../arch/prefix.zig");
const restore_dump = @import("../restore_dump.zig");
const dsv41_state = @import("dsv41_state.zig");
const store = @import("dsv41_store.zig");
const cfg_mod = @import("dsv41_config.zig");
const live_points = @import("../live_points.zig");
const arch_seats = @import("../arch/seats.zig");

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

/// A one-row load keeps one record, of the state its model parks; a load that joins rows one per seat
/// (`dsv41_model.Seat`), by the seat's index.
pub const Lives = struct {
    recs: [arch_seats.max]Live = @splat(.{}),

    pub fn deinit(self: *Lives, allocator: std.mem.Allocator) void {
        for (&self.recs) |*r| r.deinit(allocator);
    }
};

/// Record `i`'s tokens, null past the last (`prefix_arch.liveRecord`).
pub fn liveRecord(cs: *const Lives, i: usize) ?prefix_arch.LiveRecord {
    if (i >= cs.recs.len) return null;
    const r = &cs.recs[i];
    return .{
        .tokens = r.tokens,
        .has_tools = r.has_tools,
        .quant = r.quant,
        .vision_key = r.vision_key,
        .media_start = if (r.media_start) |m| @as(usize, m) else null,
        .ready = r.ready,
    };
}

/// A one-row load's record (seat 0's on a load that joins rows).
pub fn liveOf(hc: *pc.HotPrefixCache) *Live {
    if (comptime !prefix_arch.has("dsv41")) unreachable;
    return &hc.arch.dsv41.recs[0];
}

/// The record of the state `m` runs: a one-row load's one, else that of the seat the lent request holds. Null for a
/// joined request with no seat and for the model's own state, which keep none: their points go to the SSD tier.
pub fn liveFor(hc: *pc.HotPrefixCache, m: *const dsv41_model.Model) ?*Live {
    if (comptime !prefix_arch.has("dsv41")) unreachable;
    if (!m.serves_rows) return &hc.arch.dsv41.recs[0];
    const r = m.bound orelse return null;
    return &hc.arch.dsv41.recs[r.seat orelse return null];
}

/// Bytes the cache's live record of a one-row load's last request holds.
pub fn liveBytes(hc: *pc.HotPrefixCache) u64 {
    return liveOf(hc).bytes();
}

/// With joined rows a lookup restores into the request `dsv41_sched.restoreTarget` lent; with none lent it refuses.
pub fn checkLent(m: State) !void {
    return dsv41_model.checkLent(m);
}

pub fn reset(m: State) void {
    dsv41_model.resetState(m);
}

/// The model's state at its position as a restore tape digests it: the arrays a restore point holds.
pub fn stateDigest(m: State, h: *std.crypto.hash.sha2.Sha256, _: mlx.mlx_stream) !void {
    const st = try model.ensureState(m);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, st.n)));
    const slots = try m.gpa.alloc(model.Slot, model.slotCount(m));
    defer m.gpa.free(slots);
    @memset(slots, model.nil_slot);
    try model.captureStateShared(m, slots);
    defer for (slots) |*sl| model.freeSlot(sl);
    for (slots) |sl| for (sl) |a| try restore_dump.feedArray(h, a, m.s);
}

/// The request state is a checkpoint: without checkpoints nothing restores.
pub fn checkpointsRequired(config: *const @import("../model.zig").ModelConfig) bool {
    _ = config;
    return true;
}

pub fn handover(self: *pc.HotPrefixCache, m: State, _: mlx.mlx_stream) void {
    releaseLive(self, m, "handover");
}

/// Snapshot layers a restore point holds: each model slot's four arrays ride two layers' conv and ssm fields
/// (the aux and pooled fields mean a QSA history to the cache, so they stay empty). A slot array the
/// state does not hold is a one-byte placeholder, which keeps every field a real array for the file format.
pub fn snapshotLayers(m: *const model.Model) usize {
    return 2 * model.slotCount(m);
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
    return captureWith(allocator, m, pos, false);
}

/// `capture` whose rows share the request's own (`model.captureStateShared`): for a restore point the SSD tier stages
/// and releases before the next forward, so the prefill holds no copy of the state.
pub fn captureShared(allocator: std.mem.Allocator, m: *model.Model, pos: usize) !transformer.SSMCheckpoint {
    return captureWith(allocator, m, pos, true);
}

fn captureWith(allocator: std.mem.Allocator, m: *model.Model, pos: usize, share: bool) !transformer.SSMCheckpoint {
    if ((try model.ensureState(m)).n != pos) return error.Dsv41CachePositionMismatch;
    const slots = try allocator.alloc(model.Slot, model.slotCount(m));
    defer allocator.free(slots);
    @memset(slots, model.nil_slot);
    try if (share) model.captureStateShared(m, slots) else model.captureState(m, slots);
    if (m.onEngine()) {
        const ph = m.placeholder orelse try m.ensurePlaceholder();
        return fromSlots(allocator, slots, pos, ph);
    }
    // The placeholder of the absent slots is made where the state is, and the pool is told of it like a copy.
    const host = mlx.engine.enter(model.stateStream(m));
    defer host.end();
    mlx.engine.room(&.{1});
    return fromSlots(allocator, slots, pos, null);
}

/// The checkpoint that takes ownership of the arrays in `slots`, which are freed on a failure.
fn fromSlots(allocator: std.mem.Allocator, slots: []model.Slot, pos: usize, placeholder_src: ?mlx.mlx_array) !transformer.SSMCheckpoint {
    const layers = allocator.alloc(transformer.SSMCacheEntrySnapshot, 2 * slots.len) catch |err| {
        for (slots) |*sl| model.freeSlot(sl);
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
            for (slots[at / 2 ..]) |*rest| model.freeSlot(rest);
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
    const slots = try allocator.alloc(model.Slot, p.slots.len);
    defer allocator.free(slots);
    @memset(slots, model.nil_slot);
    try model.captureLiveShared(m, p.slots, p.pos, slots);
    if (m.onEngine()) {
        const ph = m.placeholder orelse try m.ensurePlaceholder();
        return fromSlots(allocator, slots, p.pos, ph);
    }
    const host = mlx.engine.enter(model.stateStream(m));
    defer host.end();
    mlx.engine.room(&.{1});
    return fromSlots(allocator, slots, p.pos, null);
}

/// Makes the request's state `cp` over the first `cp.pos` of `ids`; the checkpoint's arrays are shared.
pub fn restore(m: *model.Model, cp: *const transformer.SSMCheckpoint, ids: []const u32) !void {
    if (cp.layers.len != snapshotLayers(m)) return error.Dsv41CheckpointMismatch;
    const slots = try m.gpa.alloc(model.Slot, cp.layers.len / 2);
    defer m.gpa.free(slots);
    for (slots, 0..) |*sl, i| {
        const lo = cp.layers[2 * i];
        const hi = cp.layers[2 * i + 1];
        sl.* = .{ lo.conv_state, lo.ssm_state, hi.conv_state, hi.ssm_state };
    }
    try model.restoreState(m, slots, cp.pos, ids);
}

/// Restore points a finished request keeps in RAM beside its live state: the deepest few, a point's fixed arrays only.
pub const live_point_cap: u32 = 8;

/// One kept restore point: the fixed arrays (`captureState`'s non-row slots) at `pos`.
/// `disk_id`: the SSD tier entry the point's state was written to or restored from. Whether the tier still holds it
/// there is the tier's to say (`DiskTier.holdsPoint`): its budget, a cache clear or a poisoned read remove entries.
pub const LivePoint = struct { pos: usize, slots: []model.Slot, disk_id: ?u64 = null };

/// The slot's last request, as the next one can roll its live state back into: the points it took and the tokens the
/// state covers. The rows are the live state's own, append-only, so a point costs its fixed arrays alone. Held only
/// while the model runs the state it was recorded for (`model.State.id`).
pub const Live = struct {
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
        for (p.slots) |*sl| model.freeSlot(sl);
        allocator.free(p.slots);
    }

    /// RAM the record holds beyond the model's own state: the points' arrays and the token ids.
    pub fn bytes(self: *const Live) u64 {
        var n: u64 = @as(u64, self.tokens.len) * @sizeOf(u32);
        for (self.points.items) |p| for (p.slots) |sl| for (sl) |a| {
            n += model.arrayBytes(a);
        };
        return n;
    }

    fn preparePointSlot(self: *Live, allocator: std.mem.Allocator, n_slots: usize, pos: usize) ![]model.Slot {
        if (self.ready and !self.open) self.clear(allocator);
        while (self.points.items.len > 0 and self.points.items[self.points.items.len - 1].pos >= pos) {
            var p = self.points.pop().?;
            freePoint(allocator, &p);
        }
        if (self.points.items.len >= live_point_cap) {
            // While a rollback is open, keep the rollback anchor at index 0 so a cancel/retry or handover
            // still has the point we rolled back to; evict the shallowest post-rollback point instead.
            const evict_idx: usize = if (self.open and self.points.items.len > 1 and self.points.items[0].pos == self.base) 1 else 0;
            var p = self.points.orderedRemove(evict_idx);
            freePoint(allocator, &p);
        }
        const slots = try allocator.alloc(model.Slot, n_slots);
        @memset(slots, model.nil_slot);
        return slots;
    }

    /// Keeps the fixed arrays of `cp`, a point of the request now running, and drops the shallowest past the cap.
    /// On Cooler with pre-allocated `Points` slots, copies into a free slot instead of retaining references to live
    /// state arrays or allocating from the pool.
    pub fn keep(self: *Live, allocator: std.mem.Allocator, m: *model.Model, cp: *const transformer.SSMCheckpoint, disk_id: ?u64) !void {
        const n_slots = model.slotCount(m);
        if (cp.layers.len != 2 * n_slots) return error.Dsv41CheckpointMismatch;
        const slots = try self.preparePointSlot(allocator, n_slots, cp.pos);
        errdefer {
            for (slots) |*sl| model.freeSlot(sl);
            allocator.free(slots);
        }
        if (m.onEngine()) if ((try model.liveSlot(m)).*) |*st| if (st.points != null) {
            const src_slots = try allocator.alloc(model.Slot, n_slots);
            defer allocator.free(src_slots);
            @memset(src_slots, model.nil_slot);
            for (src_slots, 0..) |*sl, j| {
                if (j < 2 * m.cfg.layers and j % 2 == 1) continue;
                const lo = cp.layers[2 * j];
                const hi = cp.layers[2 * j + 1];
                for ([4]mlx.mlx_array{ lo.conv_state, lo.ssm_state, hi.conv_state, hi.ssm_state }, 0..) |a, k| {
                    if (model.present(a)) sl[k] = a;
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
                if (!model.present(a)) continue;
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
        const slots = try self.preparePointSlot(allocator, model.slotCount(m), pos);
        errdefer {
            for (slots) |*sl| model.freeSlot(sl);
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
        return self.ready and live_points.anyUnflushed(self.points.items, disk);
    }

    /// The request over the state finished with `tokens` as its history: its points become what the next one may roll back to.
    pub fn publish(self: *Live, allocator: std.mem.Allocator, m: *const model.Model, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?u32) !void {
        return self.publishWithChain(allocator, m, tokens, has_tools, vision_key, media_start, &.{});
    }

    pub fn publishWithChain(self: *Live, allocator: std.mem.Allocator, m: *const model.Model, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?u32, media_chain: []const pc.MediaSpan) !void {
        const st = (try model.currentState(m)) orelse return self.clear(allocator);
        const covered = @min(st.n, tokens.len);
        while (self.points.items.len > 0 and self.points.items[self.points.items.len - 1].pos > covered) {
            var p = self.points.pop().?;
            freePoint(allocator, &p);
        }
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
        var i = self.points.items.len;
        while (i > 0) {
            i -= 1;
            const pos = self.points.items[i].pos;
            if (pos > self.base and pos < end) return pos;
        }
        return null;
    }

    /// Drops any points deeper than `pos` (e.g. unpublished prefill points on a cancelled rolled-back turn).
    pub fn dropPointsPast(self: *Live, allocator: std.mem.Allocator, pos: usize) void {
        while (self.points.items.len > 0 and self.points.items[self.points.items.len - 1].pos > pos) {
            var q = self.points.pop().?;
            freePoint(allocator, &q);
        }
    }

    /// `pick` over `st`, the state the record would be rolled back in.
    pub fn pickIn(self: *const Live, st: *const model.State, prompt: []const u32, has_tools: bool, media_cap: usize) ?usize {
        if (!self.ready or self.state_id != st.id or self.has_tools != has_tools) return null;
        var shared: usize = 0;
        const max_shared = @min(self.tokens.len, prompt.len);
        while (shared < max_shared and self.tokens[shared] == prompt[shared]) shared += 1;
        const limit = @min(@min(shared, st.n), @min(media_cap, prompt.len -| 1));
        var i = self.points.items.len;
        while (i > 0) {
            i -= 1;
            if (self.points.items[i].pos <= limit) return i;
        }
        return null;
    }

    /// Rolls the live state back to point `idx`; the points past it go, and the record is open until its request publishes.
    /// The tokens up to the point stay: a request cancelled or failed before it publishes leaves the record as of the
    /// point, which its retry rolls back to again and a handover flushes.
    pub fn rollback(self: *Live, allocator: std.mem.Allocator, m: *model.Model, idx: usize, prompt: []const u32) !void {
        const p = self.points.items[idx];
        const kept = try allocator.dupe(u32, self.tokens[0..p.pos]);
        errdefer allocator.free(kept);
        try model.rollbackState(m, p.slots, p.pos, prompt);
        while (self.points.items.len > idx + 1) {
            var q = self.points.pop().?;
            freePoint(allocator, &q);
        }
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
    // A slot's cache takes the engine's KV scheme whatever the pack says, and a quantized entry owns six buffers.
    const slots = [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.keys_biases, &e.values_scales, &e.values_biases };
    for (slots[0 .. if (cache.config.scheme == .off) 2 else 6]) |slot| {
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

/// Names the stored layout for the SSD cache namespace: a restore point written under another layout, or
/// with a different set of slots, is never read.
pub fn namespaceTag(dspark: bool) []const u8 {
    return if (dspark) "dsv41-state-v6-dspark" else "dsv41-state-v6";
}

/// Tokens of compressed rows and index keys one `g<n>` segment of an SSD entry holds.
pub const row_span: u32 = 8192;

/// Restore points one SSD entry keeps: the `row_span` grid out to a million tokens, with room for the prompt-end
/// and thought points of earlier turns. A point holds only its fixed arrays, so the cap bills a few MB apiece.
pub const disk_checkpoint_cap: u32 = 160;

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

pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *transformer.Trunk, ctx: *const transformer.ForwardCtx, pos: usize, to_ssd: bool) !?SSMCheckpoint {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    const lent = model.lendFor(m, dsv41_state.requestOf(ctx));
    defer if (lent) |l| l.end();
    return if (to_ssd and pos >= kv_disk_cache.MIN_PERSIST_TOKENS) try captureShared(allocator, m, pos) else try capture(allocator, m, pos);
}

/// Gives the SSD tier this model's split of its restore points.
/// On Cooler, marks `points_hold_state = true` so commits persist without allocating `[1, 1, n, 1]` row marker arrays.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    if (@import("../cooler_side.zig").onEngine(config)) disk.points_hold_state = true;
    const c = config.dsv41 orelse return;
    const divs = try rowDivisors(allocator, &c, config.drafterOn());
    defer allocator.free(divs);
    try disk.setGrownSpec(row_span, divs, c.stateBytesPerToken());
}

/// Reserves `m`'s state for a request of `prompt` tokens and `max_tokens` (`past_end` speculative rows past reply)
/// before lookup, so a Cooler restore into it asks the pool for nothing. A deeper parked state keeps `cur.reach`
/// clamped to `end` so `restoreBegin` never preserves a deeper evicted conversation's reach.
pub fn reserveRequest(m: State, prompt: usize, max_tokens: u64, past_end: u64) !void {
    const end: usize = @intCast(transformer.KVCache.requestEnd(prompt, max_tokens, prompt +| max_tokens, past_end));
    const cur = if ((try model.liveSlot(m)).*) |*st| st else return try model.reserveNew(m, end);
    if (end >= cur.n) try model.reserveFor(m, end) else cur.reach = end;
}

/// SSD bytes one cached token adds to an entry: its rows once, and its share of the fixed arrays of the restore
/// point on each `row_span`.
pub fn diskBytesPerToken(c: *const @import("dsv41_config.zig").Config, dspark: bool) u64 {
    return c.stateBytesPerToken() +| (c.stateFixedBytes(dspark) +| row_span - 1) / row_span;
}

/// The SSD tier's split of this model's restore points (`kv_disk_cache.GrownSpec`): per snapshot layer the tokens
/// per row of the rows it holds, 0 for a layer of fixed arrays. Caller frees.
pub fn rowDivisors(allocator: std.mem.Allocator, c: *const @import("dsv41_config.zig").Config, dspark: bool) ![]u32 {
    const divs = try allocator.alloc(u32, 2 * model.slotCountFor(c, dspark));
    @memset(divs, 0);
    for (0..c.layers) |li| {
        const r = model.rowRatios(c, li);
        divs[4 * li + 2] = r[0];
        divs[4 * li + 3] = r[1];
    }
    return divs;
}

/// The SSD namespace of a loaded DeepSeek model: `layoutKey` over the boot's arms and the expert drop list it names,
/// and the Engram token map it runs (the pack's `engram_token_map.json` or the built-in one): every Engram row reads it.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *transformer.Trunk) !?[]u8 {
    var drop: ?expert_usage.Drop = if (config.drop_expert == 0) null else try expert_usage.load(allocator, model_dir, config.expertDropRequest());
    defer if (drop) |*d| d.deinit();
    const m = xfm.arch_state.dsv41.model.?;
    const key = try layoutKey(allocator, config.drafterOn(), m.attn_nax, m.fused, m.dspark_exact, if (drop) |*d| d else null, @import("../expert_stream.zig").pick_tolerance, m.hc_mix_nax, config.expertCacheBias());
    if (m.token_map.len == 0) return key;
    defer allocator.free(key);
    return try std.fmt.allocPrint(allocator, "{s}-map{x:0>16}", .{ key, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(m.token_map)) });
}

/// The SSD namespace of one boot: `namespaceTag` plus what changes the numbers a stored state was computed
/// under. `drop` is the ranked list in use; a non-zero `pick_tolerance` (or `--expert-cache-bias`) stores states built on cache-dependent
/// picks, so no exact boot reads them. `attn_nax` is the attention arm that serves: the SIMD arm sums in another
/// order, so its states are no NAX boot's, and so does the ALU hyper-connection mix (`hc_mix_nax` off). A composed boot (`fused` off) runs the op chains, and DSpark rounds that
/// sum by width (`dspark_exact` off) change the verify rows; neither writes into the served namespace. A boot with
/// none of these keeps `namespaceTag`.
pub fn layoutKey(allocator: std.mem.Allocator, dspark: bool, attn_nax: bool, fused: bool, dspark_exact: bool, drop: ?*const expert_usage.Drop, pick_tolerance: f32, hc_mix_nax: bool, cache_bias: f32) ![]u8 {
    var key = std.ArrayList(u8).empty;
    errdefer key.deinit(allocator);
    try key.appendSlice(allocator, namespaceTag(dspark));
    if (!attn_nax) try key.appendSlice(allocator, "-simd");
    if (!hc_mix_nax) try key.appendSlice(allocator, "-hcalu");
    if (!fused) try key.appendSlice(allocator, "-composed");
    if (dspark and !dspark_exact) try key.appendSlice(allocator, "-dsparkinexact");
    if (drop) |d| try key.print(allocator, "-drop{d}-{x:0>16}", .{ d.n, d.digest() });
    if (pick_tolerance > 0) try key.print(allocator, "-pick{x:0>8}", .{@as(u32, @bitCast(pick_tolerance))});
    if (cache_bias > 0) try key.print(allocator, "-cbias{x:0>8}", .{@as(u32, @bitCast(cache_bias))});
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
    return self.lookupImpl(target_cache, target_moe_seq_offset, prefix_arch.recurrent("dsv41", dsv), s, prompt_ids, has_tools, vision_key, media_start, media_chain, null, null, slot_id, skip, &.{}, .whole);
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
    // A joined request with no seat keeps no record: its turn restores from the SSD tier.
    const live = liveFor(self, m) orelse return null;
    if (rollbackLiveInPlace(self, live, m, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, ram_match)) |res| return res;
    releaseLive(self, m, "handover");
    return null;
}

fn rollbackLiveInPlace(
    self: *pc.HotPrefixCache,
    live: *Live,
    m: State,
    target_cache: *KVCache,
    target_moe_seq_offset: *usize,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    const cap = media_limits.ceilingFor(live.vision_key, live.media_start);
    const idx = (live.pick(m, prompt_ids, has_tools, cap) catch |e| {
        log.err("[dsv41-prefix] no rollback: {s}\n", .{@errorName(e)});
        return null;
    }) orelse return null;
    const pos = live.points.items[idx].pos;
    var stored: usize = if (ram_match) |rm| blk: {
        const cps = self.entries.items[rm.idx].ssm_checkpoints orelse break :blk 0;
        break :blk (pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, rm.shared) orelse break :blk 0).pos;
    } else 0;
    if (self.disk) |*d| if (d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits)) |hm| {
        stored = @max(stored, hm.cp);
    };
    if (stored > pos) return null;
    // A prompt that parts from the last turn inside it prefills from an earlier point: the log says where it left.
    const shared = std.mem.indexOfDiff(u32, live.tokens, prompt_ids) orelse live.tokens.len;
    if (shared < @min(live.tokens.len, prompt_ids.len)) log.info("[dsv41-prefix] the prompt leaves the last turn's {d} tokens at {d}\n", .{ live.tokens.len, shared });
    // Rolling back strictly below an unflushed tip would discard it permanently: flush to SSD while its rows stand.
    if (self.disk) |*d| if (self.ssd_first and idx + 1 < live.points.items.len) {
        const covered = if (model.currentState(m) catch null) |st| @min(live.tokens.len, st.n) else 0;
        var has_unflushed_above = false;
        for (live.points.items[idx + 1 ..]) |*p| if (p.pos <= covered and p.pos >= kv_disk_cache.MIN_PERSIST_TOKENS and !live_points.onDisk(p.disk_id, p.pos, d)) {
            has_unflushed_above = true;
            break;
        };
        if (has_unflushed_above) flushLiveDsv41(self, m, "rollback");
    };
    const handled = Handled.begin();
    live.rollback(self.allocator, m, idx, prompt_ids) catch |err| {
        log.warn("  [dsv41-prefix] live state not rolled back: {s}; a stored point serves\n", .{@errorName(err)});
        live.clear(self.allocator);
        handled.drop();
        return null;
    };
    target_cache.truncate(0, s) catch handled.drop();
    target_cache.step = pos;
    target_moe_seq_offset.* = pos;
    self.last_restored_live = true;
    return .{ .matched = pos, .full_match = false, .slot_owned = true };
}

/// Where a point's arrays land in the request's state, and the rows each took.
const Into = struct {
    m: State,
    counts: [2 * (2 * cfg_mod.max_layers + cfg_mod.max_targets)][2]usize = @splat(.{ 0, 0 }),
    failed: ?anyerror = null,

    fn dest(ctx: *anyopaque, li: usize, field: u1, row: usize, t: @import("../prefix_vfs_tensors.zig").Named) anyerror!?[]u8 {
        const self: *Into = @ptrCast(@alignCast(ctx));
        if (t.dtype == .uint8 and t.shape.len == 1 and t.shape[0] == 1) return null;
        if (li >= self.counts.len) return self.fail(error.Dsv41CheckpointMismatch);
        const out = model.restoreDest(self.m, li, field, row, t.dtype, t.shape) catch |e| return self.fail(e);
        self.counts[li][field] += @intCast(t.shape[0]);
        return out;
    }

    fn fail(self: *Into, e: anyerror) anyerror {
        self.failed = e;
        return e;
    }
};

/// Zero-pool Cooler SSD restore, its plan: `m`'s buffers readied for entry `idx`'s point at `pos` (`restoreBegin`)
/// and the reads that fill them planned, each into the state's own bytes (`restoreDest`).
fn planDiskInto(d: *kv_disk_cache.DiskTier, m: State, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
    try model.restoreBegin(m, pos);
    return d.beginPoint(idx, pos, snapshotLayers(m), .{ .ctx = into, .dest = Into.dest }, model.stateStream(m)) catch |e| return into.failed orelse e;
}

/// The state stands at the point `job` read, over `ids` (`restoreEnd`).
fn installDisk(d: *kv_disk_cache.DiskTier, m: State, target_cache: *KVCache, job: *kv_disk_cache.DiskTier.PointJob, into: *const Into, ids: []const u32) !void {
    try d.endPoint(job, target_cache, model.stateStream(m));
    try model.restoreEnd(m, job.pos, ids, into.counts[0..snapshotLayers(m)]);
}

/// Entry `idx`'s point at `pos` read whole into `m`'s state, which then stands at it.
pub fn restoreDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *KVCache, idx: usize, pos: u32, ids: []const u32) !void {
    var into: Into = .{ .m = m };
    const job = try planDiskInto(d, m, idx, pos, &into);
    defer job.deinit();
    while (try job.step(std.math.maxInt(u64))) {}
    try installDisk(d, m, target_cache, job, &into, ids);
}

/// A restore into the state that would not read or install: the state is left empty for the RAM or cold path, and an
/// entry whose file is unreadable dies. A request that left its restore (`error.Cancelled`) blames no entry.
fn stateRestoreFailed(d: *kv_disk_cache.DiskTier, m: State, target_cache: *KVCache, entry_id: u64, err: anyerror, refusals: u64, handled: Handled) void {
    if (err != error.Cancelled) {
        log.warn("  [disk-cache] DeepSeek restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
        for (d.entries.items, 0..) |*e, idx| if (e.id == entry_id) {
            pc.HotPrefixCache.poisonUnreadable(d, idx, err, refusals);
            break;
        };
    }
    target_cache.truncate(0, model.stateStream(m)) catch {};
    reset(m);
    handled.drop();
}

/// The request stands on rows `[0, cp)` of the tier's entry `entry_id`, read into its state where they are on SSD.
fn stateRestoredFromDisk(self: *pc.HotPrefixCache, m: State, entry_id: u64, cp: u32, prompt_len: usize, ns: u64, handled: Handled) pc.LookupResult {
    self.last_restored_disk_id = entry_id;
    restoredAt(m, cp);
    if (liveFor(self, m)) |live| live.keepRestoredFromState(self.allocator, m, cp, entry_id) catch handled.drop();
    log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (dsv41@{d})\n", .{ cp, prompt_len, ns / std.time.ns_per_ms, cp });
    return .{ .matched = cp, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = entry_id, .rows = cp } };
}

/// `restoreDisk` on the engine in parts (`pc.PendingRestore`): the plan here, the reads in steps that touch no
/// state, the install at `finish`. The model is lent to the request for the plan and the finish, not between.
const DiskJob = struct {
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *KVCache,
    ids: []const u32,
    entry_id: u64,
    /// The restore's own time: what ran between its steps is not in it.
    ns: u64 = 0,
    into: Into,
    point: *kv_disk_cache.DiskTier.PointJob,

    fn step(ctx: *anyopaque, max_bytes: u64) anyerror!bool {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        const sw = io_util.Stopwatch.init(job.d.io);
        defer job.ns += sw.read();
        return job.point.step(max_bytes);
    }

    fn finish(ctx: *anyopaque, failed: ?anyerror) ?pc.LookupResult {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        defer job.hc.allocator.destroy(job);
        defer job.point.deinit();
        const sw = io_util.Stopwatch.init(job.d.io);
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const handled = Handled.begin();
        // Counted from here: a read's error is no memory refusal, whatever other requests were refused meanwhile.
        const refusals = mlx.memoryRefusals();
        const err = failed orelse blk: {
            installDisk(job.d, job.m, job.target_cache, job.point, &job.into, job.ids) catch |e| break :blk e;
            return stateRestoredFromDisk(job.hc, job.m, job.entry_id, job.point.pos, job.ids.len, job.ns + sw.read(), handled);
        };
        stateRestoreFailed(job.d, job.m, job.target_cache, job.entry_id, err, refusals, handled);
        return null;
    }
};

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
    if (!m.onEngine()) return restoreDisk(self, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits, null, model.stateStream(m));
    const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits) orelse return null;
    if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const sw = io_util.Stopwatch.init(d.io);
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const handled = Handled.begin();
    const refusals = mlx.memoryRefusals();
    const entry_id = d.entries.items[hm.idx].id;
    const job = self.allocator.create(DiskJob) catch |err| {
        stateRestoreFailed(d, m, target_cache, entry_id, err, refusals, handled);
        return null;
    };
    job.* = .{ .hc = self, .d = d, .m = m, .target_cache = target_cache, .ids = prompt_ids, .entry_id = entry_id, .into = .{ .m = m }, .point = undefined };
    job.point = planDiskInto(d, m, hm.idx, hm.cp, &job.into) catch |err| {
        self.allocator.destroy(job);
        stateRestoreFailed(d, m, target_cache, entry_id, err, refusals, handled);
        return null;
    };
    job.ns = sw.read();
    self.pending_restore = .{ .ctx = job, .step = DiskJob.step, .finish = DiskJob.finish };
    return .{ .matched = 0, .full_match = false, .pending = true };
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
    dflash_target: ?pc.DflashTarget,
    _: mlx.mlx_stream,
) ?pc.LookupResult {
    _ = dflash_target;
    const s = model.stateStream(m);
    const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits) orelse return null;
    if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const sw = io_util.Stopwatch.init(d.io);
    // The arrays read back are state: they take their own room in the engine's pool, whatever cap the last forward left.
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const handled = Handled.begin();
    const refusals = mlx.memoryRefusals();
    const entry_id = d.entries.items[hm.idx].id;
    if (m.onEngine()) {
        restoreDiskInto(d, m, target_cache, hm.idx, hm.cp, prompt_ids) catch |err| {
            stateRestoreFailed(d, m, target_cache, entry_id, err, refusals, handled);
            return null;
        };
        return stateRestoredFromDisk(self, m, entry_id, hm.cp, prompt_ids.len, sw.read(), handled);
    } else {
        var cp = d.restoreCheckpointInto(target_cache, hm.idx, hm.cp, snapshotLayers(m), s) catch |err| {
            log.warn("  [disk-cache] DeepSeek restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
            pc.HotPrefixCache.poisonUnreadable(d, hm.idx, err, refusals);
            target_cache.truncate(0, s) catch {};
            handled.drop();
            return null;
        };
        defer cp.deinit(d.allocator);
        restore(m, &cp, prompt_ids) catch |err| {
            log.warn("  [disk-cache] DeepSeek state not installed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
            target_cache.truncate(0, s) catch {};
            reset(m);
            handled.drop();
            return null;
        };
        self.last_restored_disk_id = entry_id;
        restoredAt(m, cp.pos);
        if (liveFor(self, m)) |live| live.keepRestored(self.allocator, m, &cp, entry_id) catch handled.drop();
    }
    log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (dsv41@{d})\n", .{ hm.cp, prompt_ids.len, sw.read() / std.time.ns_per_ms, hm.cp });
    return .{ .matched = hm.cp, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = entry_id, .rows = hm.cp } };
}

/// Installs the entry's checkpoint under `restore_cap` into the model; 0 when none serves.
pub fn restoreEntry(self: *pc.HotPrefixCache, m: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, restore_cap) orelse return 0;
    if (cp.isReleased() or cp.pos > prompt_ids.len) return 0;
    try restore(m, cp, prompt_ids);
    const handled = Handled.begin();
    restoredAt(m, cp.pos);
    if (liveFor(self, m)) |live| live.keepRestored(self.allocator, m, cp, null) catch handled.drop();
    return cp.pos;
}

/// A step this file handles itself when it fails (a log line and a fallback): what the failure latched goes with it,
/// so the next request, whose own first check would read the latch, does not meet it.
const Handled = struct {
    had: bool,

    fn begin() Handled {
        return .{ .had = mlx.errorPending() };
    }
    fn drop(self: Handled) void {
        mlx.dropLatchedErrorUnless(self.had);
    }
};

/// DeepSeek's write-through: the request's restore points on the tier's row-segment grid go to the SSD tier and every
/// point leaves RAM at once, the newest too: the writer has copied each into its own bounded host buffers when the
/// commit returns. A point off the grid is kept live only (`Live`); a request with no record writes one, its tip
/// (`live_points.Stage.tip` of `stage`). Below the tier's floor nothing is written: the points stay for the commit
/// and are kept live, so the next turn rolls back to them as above it.
pub fn writeThroughDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, cache: *transformer.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, cps: []SSMCheckpoint, stage: live_points.Stage) void {
    const meta = self.takeCommitMeta();
    writeThroughChain(self, m, cache, prompt, has_tools, media, meta.media_chain, meta.restored, cps, stage);
}

fn writeThroughChain(self: *pc.HotPrefixCache, m: *dsv41_model.Model, cache: *transformer.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, chain: []const pc.MediaSpan, restored: ?kv_disk_cache.RestoredRows, cps: []SSMCheckpoint, stage: live_points.Stage) void {
    const s = dsv41_model.stateStream(m);
    if (self.disk == null) return;
    const handled = Handled.begin();
    defer handled.drop();
    var pending = false;
    for (cps) |*cp| pending = pending or !cp.isReleased();
    if (!pending) return;
    const live = liveFor(self, m);
    if (prompt.len < kv_disk_cache.MIN_PERSIST_TOKENS) return if (live) |l| keepLive(self, l, m, cps);
    // The points share the request's rows: one that outlived this call would make the next forward copy the store.
    defer for (cps) |*cp| cp.release();
    if (!self.disk.?.points_hold_state) {
        markRows(cache, s) catch |err| {
            log.warn("  [disk-cache] DeepSeek prefill write-through rows not marked: {s}\n", .{@errorName(err)});
            return;
        };
    }
    // A point off the row-segment grid stays live, and reaches the tier at the handover. A joined request with no seat
    // keeps no record: its tip goes to the tier, with the rows past the last segment in its own file.
    if (live) |l| keepLive(self, l, m, cps);
    if (!live_points.releaseOffGrid(live_points.gridSpan(&self.disk.?), cps, stage.tip(live != null, prompt.len))) return;
    var sw = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    const w = live_points.write(self, cache.entries, cache.config, prompt, has_tools, media, chain, restored, cps, restoredBase(self, m), s);
    if (w.id) |id| if (live) |l| live_points.markOnDisk(l.points.items, &self.disk.?, id);
    // The prefill waits here while the writer's bounded buffer is full: the stall a slow SSD costs.
    log.info("[dsv41-prefix] restore points to SSD at {d}: {d:.2} GB staged, {s} held {d} ms\n", .{ prompt.len, @as(f64, @floatFromInt(w.bytes)) / 1e9, if (stage == .decode) "decode" else "prefill", sw.read() / std.time.ns_per_ms });
}

/// Rows below this position are the running request's restore, taken from a stored entry: its live record's, else
/// (a joined request with no seat) the lent request's own.
fn restoredBase(self: *pc.HotPrefixCache, m: *const dsv41_model.Model) usize {
    if (liveFor(self, m)) |live| return live.base;
    return if (m.bound) |r| r.rows_base else 0;
}

/// A restore at `pos` from a stored entry: a joined request with no record keeps where its rows stop being the entry's.
fn restoredAt(m: *dsv41_model.Model, pos: usize) void {
    if (m.serves_rows) if (m.bound) |r| {
        r.rows_base = pos;
    };
}

fn keepLive(self: *pc.HotPrefixCache, live: *Live, m: *model.Model, cps: []SSMCheckpoint) void {
    for (cps) |*cp| if (!cp.isReleased()) live.keep(self.allocator, m, cp, null) catch |err| {
        log.warn("  [dsv41-prefix] live point at {d} not kept: {s}\n", .{ cp.pos, @errorName(err) });
    };
}

/// The request's state at `tokens.len`, which must be where the model stands, as one restore point straight to the
/// SSD tier: shared rows, staged and released before the next forward appends.
pub fn writeDecodePointDsv41(self: *pc.HotPrefixCache, cache: *transformer.KVCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) !void {
    const meta = self.takeCommitMeta();
    var cps = [1]SSMCheckpoint{try captureShared(self.allocator, m, tokens.len)};
    defer cps[0].deinit(self.allocator);
    writeThroughChain(self, m, cache, tokens, has_tools, media, meta.media_chain, meta.restored, &cps, .decode);
}

/// A finished request's state stands right behind `pos`, the reply the next prompt repeats: one more point of the
/// request's record, where the next turn's rollback changes nothing and prefills only what is new. A request with no
/// record (a RAM tier, checkpoints off) keeps none, and neither does a state that stands elsewhere.
pub fn keepEndPointDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, pos: usize) !bool {
    const live = liveFor(self, m) orelse return false;
    if ((live.ready and !live.open) or live.points.items.len == 0) return false;
    const st = (try model.currentState(m)) orelse return false;
    if (st.n != pos or live.points.items[live.points.items.len - 1].pos >= pos) return false;
    const handled = Handled.begin();
    defer handled.drop();
    var cp = captureShared(self.allocator, m, pos) catch |err| {
        log.warn("  [dsv41-prefix] restore point behind the reply at {d} not taken: {s}\n", .{ pos, @errorName(err) });
        return false;
    };
    defer cp.deinit(self.allocator);
    live.keep(self.allocator, m, &cp, null) catch |err| {
        log.warn("  [dsv41-prefix] restore point behind the reply at {d} not kept: {s}\n", .{ pos, @errorName(err) });
        return false;
    };
    return true;
}

/// The request over `m`'s state finished with `tokens`: the points it kept are what the next prompt may roll back to.
/// True when the record holds points that are not on SSD.
pub fn publishLiveDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, quant: kv_quant.KVQuantConfig) !bool {
    const chain = self.takeCommitMeta().media_chain;
    const live = liveFor(self, m) orelse return false;
    try live.publishWithChain(self.allocator, m, tokens, has_tools, media.key, media.start, chain);
    live.quant = quant;
    if (live.ready and m.serves_rows) if (m.bound) |r| if (r.seat) |seat| if (r.pending_turn.asked > 0) {
        m.seats[seat].turn = r.pending_turn;
        r.pending_turn = .{};
    };
    return live.unflushed(if (self.disk) |*d| d else null);
}

/// The state is about to be replaced: its record reaches SSD (`flushLiveDsv41`), then goes.
pub fn releaseLive(self: *pc.HotPrefixCache, m: *dsv41_model.Model, why: []const u8) void {
    const live = liveFor(self, m) orelse return;
    flushLiveDsv41(self, m, why);
    live.clear(self.allocator);
}

/// `flushLiveDsv41` for a resident model, if it is a DeepSeek one: its one record, or every parked seat's. Inference
/// thread.
pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.dsv41.model orelse return;
    if (!m.serves_rows) return flushLiveDsv41(hc, m, why);
    for (m.seats) |*seat| if (seat.holder == null and seat.req.state != null) {
        const lent = dsv41_model.lend(m, &seat.req);
        defer lent.end();
        flushLiveDsv41(hc, m, why);
    };
}

/// The seat a joined request over `prompt` runs (`dsv41_model.takeSeat`), chosen before its lookup: the one whose
/// conversation the prompt continues furthest, else one that parks nothing, else the least recently used. A seat that
/// parks another conversation gives it up with its record's points on SSD: the request may roll its state back to a
/// prefix the two share, or start it over. With every seat held the request runs unseated, by name in the log.
pub fn seatRequest(self: *pc.HotPrefixCache, m: *dsv41_model.Model, r: *dsv41_model.Request, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, request_id: u64) void {
    if (!m.serves_rows or m.seats.len == 0 or r.seat != null or r.state != null) return;
    var views: [arch_seats.max]arch_seats.View = undefined;
    const all = seatViews(self, m, prompt, has_tools, media_limits, &views);
    const i = arch_seats.take(all) orelse
        return log.info("[dsv41-prefix] every live seat is held ({d}): this request keeps no live record, and its next turn restores from the SSD tier req={d}\n", .{ m.seats.len, request_id });
    if (all[i].parked and all[i].reach == 0) {
        const lent = dsv41_model.lend(m, &m.seats[i].req);
        defer lent.end();
        flushLiveDsv41(self, m, "another conversation takes the seat");
    }
    dsv41_model.takeSeat(m, r, i);
    r.pending_turn = .{ .asked = prompt.len, .landed = all[i].reach };
}

/// Seat `i`'s record goes when the state it describes is gone (`state`: what the seat's conversation holds now): a
/// tick that failed freed that state, and the record's points still share its point slots' arrays, which no line
/// bills. Such a record can serve and flush nothing.
pub fn dropOrphanRecord(self: *pc.HotPrefixCache, i: usize, state: ?*const model.State) void {
    const live = &self.arch.dsv41.recs[i];
    if (state) |st| {
        if (st.n > 0 and live.ready and live.state_id == st.id) return;
    } else if (live.points.items.len == 0 and live.tokens.len == 0 and !live.ready) return;
    live.clear(self.allocator);
}

/// The model's seats as `arch_seats` chooses among them for a request over `prompt`.
fn seatViews(self: *pc.HotPrefixCache, m: *const dsv41_model.Model, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, views: *[arch_seats.max]arch_seats.View) []const arch_seats.View {
    for (m.seats, views[0..m.seats.len], 0..) |*st, *v, i| {
        const live = &self.arch.dsv41.recs[i];
        v.* = .{ .held = st.holder != null, .parked = st.req.state != null, .used = st.used };
        if (v.held) continue;
        dropOrphanRecord(self, i, if (st.req.state) |*state| state else null);
        const state = &(st.req.state orelse continue);
        const idx = live.pickIn(state, prompt, has_tools, media_limits.ceilingFor(live.vision_key, live.media_start)) orelse continue;
        const pos = live.points.items[idx].pos;
        if (pos >= st.turn.ownFrom(live.pointBelow(st.turn.asked))) v.reach = pos;
    }
    return views[0..m.seats.len];
}

/// Admission takes the room of parked conversations: each one's record reaches SSD and its state is released, the least
/// recently used first and the one `prompt` continues last, until `want` bytes went or none is parked. The bytes
/// released.
pub fn releaseSeats(self: *pc.HotPrefixCache, m: *dsv41_model.Model, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits) u64 {
    var views: [arch_seats.max]arch_seats.View = undefined;
    const spare = arch_seats.take(seatViews(self, m, prompt, has_tools, media_limits, &views));
    const own: ?usize = if (spare) |i| (if (views[i].reach > 0) i else null) else null;
    var got: u64 = 0;
    while (got < want) {
        for (m.seats, views[0..m.seats.len]) |*st, *v| v.* = .{ .held = st.holder != null, .parked = st.req.state != null, .used = st.used };
        const i = arch_seats.release(views[0..m.seats.len], own) orelse break;
        const st = &m.seats[i];
        got += seatBytes(self, m, i);
        {
            const lent = dsv41_model.lend(m, &st.req);
            defer lent.end();
            releaseLive(self, m, "admission");
        }
        dsv41_model.dropSeat(m, i);
    }
    return got;
}

/// What a parked seat holds: its state's buffers and its record's tokens. The record's points are the state's own slots.
fn seatBytes(self: *pc.HotPrefixCache, m: *const dsv41_model.Model, i: usize) u64 {
    const st = &m.seats[i];
    if (st.holder != null) return 0;
    const state = &(st.req.state orelse return 0);
    return store.heldBytes(state) + @as(u64, self.arch.dsv41.recs[i].tokens.len) * @sizeOf(u32);
}

/// Every parked seat's bytes (`seatBytes`): what the model keeps for its conversations' next turns.
pub fn seatsBytes(self: *pc.HotPrefixCache, m: *const dsv41_model.Model) u64 {
    var bytes: u64 = 0;
    for (0..m.seats.len) |i| bytes += seatBytes(self, m, i);
    return bytes;
}

/// Writes the live record's points that are not on SSD yet, while the rows they lean on are still the state's own: all
/// of them (up to `live_point_cap`), so what a rewind of the last turns would restore from RAM restores from SSD too. Run
/// where the state is about to be lost (another conversation takes the slot, unload, shutdown, idle) and before anything
/// appends to it; a point a later prefill overwrote is no longer in the record. A record with images is written under
/// its vision key, which hashes the pixels, so only a prompt with the same images restores past the first image row.
pub fn flushLiveDsv41(self: *pc.HotPrefixCache, m: *dsv41_model.Model, why: []const u8) void {
    // A joined request with no seat keeps no record: each point went to the tier as it was taken.
    const live = liveFor(self, m) orelse return;
    const s = dsv41_model.stateStream(m);
    const st = (model.currentState(m) catch |e| return log.err("[dsv41-prefix] live record not flushed: {s}\n", .{@errorName(e)})) orelse return;
    if (self.disk == null or !self.ssd_first or !live.ready or live.state_id != st.id) return;
    // A pixel key with no boundary proves nothing about where its rows begin (`diskTextLen`).
    if (live.vision_key != 0 and live.media_start == null) return;
    const handled = Handled.begin();
    defer handled.drop();
    var sw = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    const rec: live_points.Record = .{ .tokens = live.tokens, .has_tools = live.has_tools, .vision_key = live.vision_key, .media_start = if (live.media_start) |v| @as(usize, v) else null, .media_chain = live.media_chain, .restored = live.restored_disk, .base = live.base };
    const f = live_points.flush(FlushCtx{ .m = m, .s = s, .points_hold_state = self.disk.?.points_hold_state }, self, live.points.items, rec, @min(live.tokens.len, st.n), m.cfg.layers, live.quant, s, "[dsv41-prefix]");
    if (f.points == 0) return;
    log.info("[dsv41-prefix] live points to SSD ({s}): {d} points to {d}, {d:.2} GB staged, held {d} ms\n", .{ why, f.points, f.top, @as(f64, @floatFromInt(f.bytes)) / 1e9, sw.read() / std.time.ns_per_ms });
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
    const full = try layoutKey(a, false, true, true, true, null, 0, true, 0);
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

    const k8 = try layoutKey(a, false, true, true, true, &d8, 0, true, 0);
    defer a.free(k8);
    const k8_same = try layoutKey(a, false, true, true, true, &d8_same, 0, true, 0);
    defer a.free(k8_same);
    const k8_other = try layoutKey(a, false, true, true, true, &d8_other, 0, true, 0);
    defer a.free(k8_other);
    const k16 = try layoutKey(a, false, true, true, true, &d16, 0, true, 0);
    defer a.free(k16);
    const k8_dspark = try layoutKey(a, true, true, true, true, &d8, 0, true, 0);
    defer a.free(k8_dspark);
    const k_lossy = try layoutKey(a, false, true, true, true, null, 0.3, true, 0);
    defer a.free(k_lossy);
    const k_lossier = try layoutKey(a, false, true, true, true, null, 0.4, true, 0);
    defer a.free(k_lossier);
    const k8_lossy = try layoutKey(a, false, true, true, true, &d8, 0.3, true, 0);
    defer a.free(k8_lossy);
    const k_simd = try layoutKey(a, false, false, true, true, null, 0, true, 0);
    defer a.free(k_simd);
    const k8_simd = try layoutKey(a, false, false, true, true, &d8, 0, true, 0);
    defer a.free(k8_simd);

    const k_composed = try layoutKey(a, false, true, false, true, null, 0, true, 0);
    defer a.free(k_composed);
    const k_composed_simd = try layoutKey(a, false, false, false, true, null, 0, true, 0);
    defer a.free(k_composed_simd);
    const k_dspark = try layoutKey(a, true, true, true, true, null, 0, true, 0);
    defer a.free(k_dspark);
    const k_dspark_inexact = try layoutKey(a, true, true, true, false, null, 0, true, 0);
    defer a.free(k_dspark_inexact);
    const k_dspark_composed = try layoutKey(a, true, true, false, false, null, 0, true, 0);
    defer a.free(k_dspark_composed);

    // The served keys are unchanged, and a model without DSpark has no verify rows to sum differently.
    try testing.expectEqualStrings("dsv41-state-v6", full);
    try testing.expectEqualStrings("dsv41-state-v6-simd", k_simd);
    try testing.expectEqualStrings("dsv41-state-v6-dspark", k_dspark);
    // The ALU mix sums in another order than the matrix-unit one: its states are their own, beside either attention arm.
    const k_hcalu = try layoutKey(a, false, true, true, true, null, 0, false, 0);
    defer a.free(k_hcalu);
    const k_simd_hcalu = try layoutKey(a, false, false, true, true, null, 0, false, 0);
    defer a.free(k_simd_hcalu);
    try testing.expectEqualStrings("dsv41-state-v6-hcalu", k_hcalu);
    try testing.expectEqualStrings("dsv41-state-v6-simd-hcalu", k_simd_hcalu);
    const no_dspark = try layoutKey(a, false, true, true, false, null, 0, true, 0);
    defer a.free(no_dspark);
    try testing.expectEqualStrings(full, no_dspark);

    try testing.expectEqualStrings(k8, k8_same);
    const distinct = [_][]const u8{ full, k8, k8_other, k16, k8_dspark, k_lossy, k_lossier, k8_lossy, k_simd, k8_simd, k_composed, k_composed_simd, k_dspark, k_dspark_inexact, k_dspark_composed };
    for (distinct, 0..) |x, i| for (distinct[i + 1 ..]) |y| try testing.expect(!std.mem.eql(u8, x, y));

    // A cache-biased boot stores states no exact boot may read.
    const k_bias = try layoutKey(a, false, true, true, true, null, 0, true, 0.2);
    defer a.free(k_bias);
    try testing.expect(std.mem.startsWith(u8, k_bias, full) and k_bias.len > full.len);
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
pub const checkpoint_cap: u32 = 4;

pub fn checkpointMax(global: u32) u32 {
    return if (global == 0) checkpoint_cap else @min(global, checkpoint_cap);
}

test "dsv41 Live.preparePointSlot preserves rollback anchor when open and writeThroughDsv41 consumes commit metadata on early return" {
    const a = testing.allocator;
    var live: Live = .{};
    defer live.deinit(a);
    live.open = true;
    live.base = 100;
    for (0..live_point_cap) |i| {
        const slots = try a.alloc(model.Slot, 0);
        try live.points.append(a, .{ .pos = 100 + i * 100, .slots = slots });
    }
    const next_slots = try live.preparePointSlot(a, 0, 100 + @as(usize, live_point_cap) * 100);
    try live.points.append(a, .{ .pos = 100 + @as(usize, live_point_cap) * 100, .slots = next_slots });
    // Anchor at pos=100 must remain at index 0; pos=200 (the shallowest post-rollback point) was evicted instead.
    try testing.expectEqual(@as(usize, 100), live.points.items[0].pos);
    try testing.expectEqual(@as(usize, 300), live.points.items[1].pos);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 8, .key = 0xABCD }};
    hc.commit_restored = .{ .id = 7, .rows = 128 };
    hc.commit_media_chain = &chain;
    var dummy_model: model.Model = undefined;
    dummy_model.s = mlx.gpuStream();
    var dummy_cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    // hc.disk == null -> early return, yet commit_restored and commit_media_chain must both be cleared.
    writeThroughDsv41(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, &.{}, .chunk);
    try testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.commit_restored);
    try testing.expectEqual(@as(usize, 0), hc.commit_media_chain.len);
}
