//! Cooler-native SSD expert streaming for Mistral 5 (dense or ragged MXFP4 and grouped PAIR1).
//! Strictly MLX-free (`cooler-no-mlx-import` compliant): allocates one contiguous `api.ExternalSlab`
//! (`MTLStorageModeShared`, wired-pinned) per MoE layer, uses `expert_stream/cache.zig`'s 2-segment SLRU / LRU
//! `GroupCache`, reads misses in parallel with `F_NOCACHE` via `expert_io.IoPool`, and dispatches
//! into the same projection kernels as the resident banks.
const std = @import("std");
const api = @import("../tensor/api.zig");
const expert_bias_ctrl = @import("../expert_bias/controller.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const expert_bias_preset = @import("../expert_bias/preset.zig");
const bias_auto_mod = @import("../expert_bias/bias_auto.zig");
const cache_mod = @import("../expert_stream_types.zig");
const expert_plan = @import("../expert_plan_types.zig");
const expert_usage = @import("../expert_usage.zig");
const expert_io = @import("../expert_io_types.zig");
const expert_stats = @import("../expert_stats.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const ssd_io_governor = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const cfg = @import("mistral5_config.zig");
const lossless = @import("mistral5_lossless_kernels.zig");
const moe_mod = @import("mistral5_moe.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const store = @import("mistral5_store.zig");
const pair1_moe = @import("mistral5_pair1_moe.zig");
const SlotLayout = @import("../pair1_slots.zig").Layer;
const expectError = @import("../test_expect.zig").expectError;

const Allocator = std.mem.Allocator;
const Arr = api.Arr;
const GroupCache = cache_mod.GroupCache;
const RouteScratch = cache_mod.RouteScratch;

pub const LayoutKind = enum { dense, ragged, pair1 };
/// Maximum row count that applies `cache_bias` and samples router gaps (prefill chunks stay exact).
pub const decode_bias_max_rows: usize = 16;

/// Full-model (global, checkpoint-indexed `[0..full_num_experts)`) expert ID.
/// Distinct from `LocalExpertId` and `CacheSlotId` so global vs shard-local swaps fail to compile.
pub const GlobalExpertId = enum(u32) {
    _,

    pub inline fn raw(self: GlobalExpertId) u32 {
        return @backingInt(self);
    }

    pub inline fn index(self: GlobalExpertId) usize {
        return @intCast(self.raw());
    }

    pub inline fn fromIndex(idx: usize) GlobalExpertId {
        return @fromBackingInt(@intCast(@as(u32, @intCast(idx))));
    }

    /// Maps a global expert ID into this shard's `[expert_lo..expert_lo + local_count)` domain,
    /// returning `null` if the expert belongs to another TP rank.
    pub inline fn toLocal(self: GlobalExpertId, expert_lo: u16, local_count: u16) ?LocalExpertId {
        const g = self.raw();
        if (g < expert_lo) return null;
        const off = g - expert_lo;
        if (off >= local_count) return null;
        return @fromBackingInt(@intCast(off));
    }
};

/// Shard-local expert ID (`[0..num_experts)`), distinct from `GlobalExpertId` and `CacheSlotId`.
pub const LocalExpertId = enum(u32) {
    _,

    pub inline fn raw(self: LocalExpertId) u32 {
        return @backingInt(self);
    }

    pub inline fn index(self: LocalExpertId) usize {
        return @intCast(self.raw());
    }

    pub inline fn asU16(self: LocalExpertId) u16 {
        return @intCast(self.raw());
    }

    pub inline fn fromU16(v: u16) LocalExpertId {
        return @fromBackingInt(@intCast(@as(u32, v)));
    }

    pub inline fn fromIndex(idx: usize) LocalExpertId {
        return @fromBackingInt(@intCast(@as(u32, @intCast(idx))));
    }

    /// Maps a shard-local expert ID back to its global checkpoint expert ID (`expert_lo + local`).
    pub inline fn toGlobal(self: LocalExpertId, expert_lo: u16) GlobalExpertId {
        return @fromBackingInt(@intCast(self.raw() + @as(u32, expert_lo)));
    }

    /// Validates a raw GPU route ID in `[0..num_experts)` (or returns `null` for TP inactive sentinel `== num_experts`).
    pub inline fn decodeRoute(raw_id: u32, num_experts: u16, allow_sentinel: bool) error{ExpertOutOfRange}!?LocalExpertId {
        if (allow_sentinel and raw_id == num_experts) return null;
        if (raw_id >= num_experts) return error.ExpertOutOfRange;
        return @fromBackingInt(@intCast(raw_id));
    }
};

/// Physical cache-slab slot index (`[0..slots)`), or `.inactive` when unmapped / TP-filtered.
pub const CacheSlotId = enum(u32) {
    inactive = std.math.maxInt(u32),
    _,

    pub inline fn raw(self: CacheSlotId) u32 {
        return @backingInt(self);
    }

    pub inline fn index(self: CacheSlotId) usize {
        std.debug.assert(self != .inactive);
        return @intCast(self.raw());
    }

    pub inline fn asU16(self: CacheSlotId) u16 {
        std.debug.assert(self != .inactive);
        return @intCast(self.raw());
    }

    pub inline fn fromU16(v: u16) CacheSlotId {
        return @fromBackingInt(@intCast(@as(u32, v)));
    }

    pub inline fn fromIndex(idx: usize) CacheSlotId {
        return @fromBackingInt(@intCast(@as(u32, @intCast(idx))));
    }

    pub inline fn fromCacheMapping(mapped: i32) CacheSlotId {
        return if (mapped < 0) .inactive else @fromBackingInt(@intCast(@as(u32, @intCast(mapped))));
    }

    /// Encodes a physical slot (or `.inactive` -> `slots_sentinel`) for GPU `u32` route/spec buffers.
    pub inline fn toGpuU32(self: CacheSlotId, slots_sentinel: u16) u32 {
        return if (self == .inactive) slots_sentinel else self.raw();
    }
};

comptime {
    std.debug.assert(@sizeOf(GlobalExpertId) == @sizeOf(u32));
    std.debug.assert(@sizeOf(LocalExpertId) == @sizeOf(u32));
    std.debug.assert(@sizeOf(CacheSlotId) == @sizeOf(u32));
    std.debug.assert(@alignOf(CacheSlotId) == @alignOf(u32));
}

const slab_align: usize = 256;
const page_align: usize = 4096;

fn alignUp(n: usize, a: usize) usize {
    return std.mem.alignForward(usize, n, a);
}

fn freeAll(arrs: []const Arr) void {
    for (arrs) |a| api.free(a);
}

fn sortReadOps(ops: []expert_io.ReadOp) void {
    std.mem.sortUnstable(expert_io.ReadOp, ops, {}, struct {
        fn lt(_: void, a: expert_io.ReadOp, b: expert_io.ReadOp) bool {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.offset != b.offset) return a.offset < b.offset;
            if (a.dst.len != b.dst.len) return a.dst.len < b.dst.len;
            return @intFromPtr(a.dst.ptr) < @intFromPtr(b.dst.ptr);
        }
    }.lt);
}

const SlabCursor = struct {
    pos: usize = 0,

    fn next(self: *SlabCursor, size: usize) usize {
        const p = self.pos;
        self.pos = alignUp(p + size, slab_align);
        return p;
    }
};

pub const FileSpan = struct {
    file_idx: u16 = 0,
    offset: u64 = 0,
    len: u64 = 0,
};

pub const DenseExpertSpan = struct {
    w1: FileSpan = .{},
    ws1: FileSpan = .{},
    w2: FileSpan = .{},
    ws2: FileSpan = .{},
};

pub const RaggedScaleMeta = struct {
    mode: u8 = 0,
    mode_rel: u32 = 0,
    /// Mode 0 raw scales or Mode 1/2 packed 2-bit codes (relative to expert `start`).
    data_rel: u32 = 0,
    data_len: u32 = 0,
    /// Mode 1 LUT (4 bytes) or Mode 2 row_base (`rows` bytes), relative to expert `start`.
    aux_rel: u32 = 0,
    aux_len: u32 = 0,
    esc_idx_rel: u32 = 0,
    esc_val_rel: u32 = 0,
    esc_count: u32 = 0,
};

pub const RaggedExpertSpan = struct {
    file_idx: u16 = 0,
    start: u64 = 0,
    total_len: u32 = 0,
    h: u32 = 0,
    w1_rel: u32 = 0,
    w1_len: u32 = 0,
    w2_rel: u32 = 0,
    w2_len: u32 = 0,
    ws1: RaggedScaleMeta = .{},
    ws2: RaggedScaleMeta = .{},
};

const DenseSlotBank = struct {
    w1: Arr = api.none,
    w1_scale: Arr = api.none,
    w2: Arr = api.none,
    w2_scale: Arr = api.none,
    off_w1: usize = 0,
    off_ws1: usize = 0,
    off_w2: usize = 0,
    off_ws2: usize = 0,
    slot_w1: usize = 0,
    slot_ws1: usize = 0,
    slot_w2: usize = 0,
    slot_ws2: usize = 0,

    fn deinit(self: *DenseSlotBank) void {
        freeAll(&.{ self.w1, self.w1_scale, self.w2, self.w2_scale });
        self.* = .{};
    }
};

const RaggedSlotBank = struct {
    bank: lossless.RaggedBank = undefined,
    initialized: bool = false,
    max_h: u32 = 32,
    off_w1: usize = 0,
    off_w2: usize = 0,
    off_ws1: usize = 0,
    off_ws2: usize = 0,
    off_expert_h: usize = 0,
    slot_w1: usize = 0,
    slot_w2: usize = 0,
    slot_ws1: usize = 0,
    slot_ws2: usize = 0,

    fn freeScales(s: *const lossless.Scales) void {
        freeAll(&.{ s.raw, s.codes, s.scale_mode, s.lut, s.row_base, s.row_off, s.esc_off, s.esc_idx, s.esc_val });
    }

    fn deinit(self: *RaggedSlotBank) void {
        if (!self.initialized) return;
        freeAll(&.{ self.bank.expert_h, self.bank.w1_data, self.bank.w2_data, self.bank.w1_offs16, self.bank.w2_offs16, self.bank.ws1_offs, self.bank.ws2_offs });
        freeScales(&self.bank.ws1);
        freeScales(&self.bank.ws2);
        self.initialized = false;
    }
};

const ShardLookup = struct {
    allocator: Allocator,
    dir: []const u8,
    src: *const store.Source,
    indices: std.AutoHashMapUnmanaged(std.c.fd_t, u16) = .empty,
    files: std.ArrayList(std.c.fd_t) = .empty,

    fn deinit(self: *ShardLookup) void {
        for (self.files.items) |fd| _ = std.c.close(fd);
        self.files.deinit(self.allocator);
        self.indices.deinit(self.allocator);
    }

    fn openHintedIdx(self: *ShardLookup, src_fd: std.c.fd_t) !u16 {
        if (self.indices.get(src_fd)) |idx| return idx;
        const name = self.src.shard_names.get(src_fd) orelse return error.MissingWeight;
        const path = try std.fmt.allocPrintSentinel(self.allocator, "{s}/{s}", .{ self.dir, name }, 0);
        defer self.allocator.free(path);
        const idx = std.math.cast(u16, self.files.items.len) orelse return error.Overflow;
        try self.files.ensureUnusedCapacity(self.allocator, 1);
        try self.indices.ensureUnusedCapacity(self.allocator, 1);
        const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = true });
        self.files.appendAssumeCapacity(fd);
        self.indices.putAssumeCapacity(src_fd, idx);
        return idx;
    }
};

pub const Pair1ExpertSpan = struct {
    parts: [6]FileSpan,
    h: u32,
    n1: u32,
    n2: u32,
};

// The resident planner validates both metadata strides and all group shapes.
// Its coalesced columns retain one source piece per group, without loading weights.
fn pair1Spans(src: *store.Source, prefix: []const u8, m: cfg.MoeConfig, e_lo: usize, e_hi: usize, out: []Pair1ExpertSpan, lookup: *ShardLookup) !SlotLayout {
    const schema = @import("mistral5_weights.zig");
    var plan = store.Plan{ .src = src };
    _ = try src.pair1Count(prefix);
    const meta = try plan.pair1Meta(prefix);
    _ = try schema.pair1Bank(src.arena.allocator(), &plan, prefix, m, meta);
    var layout: SlotLayout = .{};
    var base: usize = 0;
    for (0..meta.words.len / meta.stride) |g| {
        const row = meta.words[g * meta.stride ..][0..meta.stride];
        const count: usize = row[0];
        const ov_lo = @max(base, e_lo);
        const ov_hi = @min(base + count, e_hi);
        if (ov_lo < ov_hi) {
            const local_slice = out[ov_lo - e_lo .. ov_hi - e_lo];
            for (local_slice) |*e| e.* = .{ .h = row[1], .n1 = row[2], .n2 = row[row.len - 1], .parts = undefined };
            for (plan.outputs.items[1..], 0..) |column, col| {
                const part = column.parts[g];
                const idx = try lookup.openHintedIdx(part.fd);
                const size = @divExact(part.entry.nbytes, count);
                layout.include(col, size);
                for (local_slice, 0..) |*e, i| {
                    const in_group = (ov_lo - base) + i;
                    e.parts[col] = .{ .file_idx = idx, .offset = part.offset + in_group * size, .len = size };
                }
            }
        }
        base += count;
    }
    return layout;
}

pub const Pair1SlotBank = struct {
    layout: SlotLayout,
    slots: u16,
    fields: [6]Arr = @splat(api.none),
    meta: Arr = api.none,

    fn deinit(self: *Pair1SlotBank) void {
        api.free(self.meta);
        freeAll(&self.fields);
    }

    pub fn asBank(self: Pair1SlotBank) pair1_moe.Pair1MoeBank {
        const f = self.fields;
        return .{
            .experts = self.slots,
            .width = @intCast(self.layout.strides[1] / 2),
            .max_h = @intCast(self.layout.strides[2] / 2),
            .canonical_h = @intCast(self.layout.strides[2] / 2),
            .meta = self.meta,
            .w1 = .{ .trellis_pm = f[0], .suh = f[1], .svh = f[2] },
            .w2 = .{ .trellis_pm = f[3], .suh = f[4], .svh = f[5] },
        };
    }

    fn setMeta(self: Pair1SlotBank, bytes: []u8, slot: CacheSlotId, h: u32, n1: u32, n2: u32) void {
        const s = slot.index();
        const strides = self.layout.strides;
        const entry = pair1_moe.Layout.Entry{
            .up = @intCast(s * strides[0] / 4),
            .down = @intCast(s * strides[3] / 4),
            .sign = @intCast(s * strides[2] / 2),
            .h = h,
            .n1 = n1,
            .n2 = n2,
        };
        const offset = self.layout.offset(self.slots, 6) + s * 12;
        std.mem.bytesAsSlice(u32, bytes[offset..][0..12])[0..3].* = entry.prefix(@intCast(s));
    }

    fn reset(self: Pair1SlotBank, bytes: []u8) void {
        @memset(bytes, 0);
        // Prepare clamps inactive IDs to the last slot even before its first fill.
        for (0..self.slots) |s| self.setMeta(bytes, CacheSlotId.fromIndex(s), 128, 24, 24);
    }

    fn fill(self: Pair1SlotBank, bytes: []u8, spans: []const Pair1ExpertSpan, misses: []const MissEntry, fds: []const std.c.fd_t, pool: *expert_io.IoPool, ops: []expert_io.ReadOp) !u64 {
        var total: u64 = 0;
        for (misses, 0..) |miss, i| {
            const expert = &spans[miss.expert.index()];
            const s = miss.slot.index();
            for (expert.parts, 0..) |part, col| {
                const off = self.layout.offset(self.slots, col) + s * self.layout.strides[col];
                ops[i * 6 + col] = .{ .fd = fds[part.file_idx], .offset = part.offset, .dst = bytes[off..][0..part.len] };
                total += part.len;
            }
        }
        try pool.readBatch(ops);
        for (misses) |miss| {
            const e = &spans[miss.expert.index()];
            self.setMeta(bytes, miss.slot, e.h, e.n1, e.n2);
        }
        return total;
    }
};

fn remapPair1Wave(ids: []const u32, experts: []const LocalExpertId, mapping: []const i32, slots: u16, out: []u32) void {
    _ = remapPair1WaveCount(ids, experts, mapping, slots, out);
}

fn remapPair1WaveCount(ids: []const u32, experts: []const LocalExpertId, mapping: []const i32, slots: u16, out: []u32) usize {
    var local: [512]CacheSlotId = @splat(.inactive);
    for (experts) |e| local[e.index()] = CacheSlotId.fromCacheMapping(mapping[e.index()]);
    var matched: usize = 0;
    for (ids, out) |raw_e, *dst| {
        const slot: CacheSlotId = if (raw_e < mapping.len) local[raw_e] else .inactive;
        if (slot != .inactive) matched += 1;
        dst.* = slot.toGpuU32(slots);
    }
    return matched;
}

const SlotBank = union(LayoutKind) {
    dense: DenseSlotBank,
    ragged: RaggedSlotBank,
    pair1: Pair1SlotBank,
};

const LayerCache = struct {
    cache: GroupCache,
    slots: u16,
    slab: *api.ExternalSlab,
    bank: SlotBank,
    max_h: u32,
    hits_total: u64 = 0,
    misses_total: u64 = 0,
    evictions_total: u64 = 0,

    spec_host: [512]i32 = @splat(-1),
    spec_map: Arr = api.none,
    spec_offset: usize,
    spec_ready: usize = 0,
    /// A recent miss made the early-route path (fill overlaps latent/shared) cheaper than a speculative hit probe.
    prefer_early: bool = false,
    pinned: bool = false,
    router_bias_src_ctx: ?*anyopaque = null,
    router_bias_src_gen: u32 = 0,
    router_bias_src_store: ?*const anyopaque = null,
    router_bias_src_offset: usize = 0,
    router_bias_host: ?[]f32 = null,
    router_bias_b0: f32 = 0.0,

    inline fn slotOf(self: *const LayerCache, local: LocalExpertId) CacheSlotId {
        return CacheSlotId.fromCacheMapping(self.cache.expert_to_slot[local.index()]);
    }

    inline fn specSlotOf(self: *const LayerCache, local: LocalExpertId) CacheSlotId {
        return CacheSlotId.fromCacheMapping(self.spec_host[local.index()]);
    }

    fn refreshSpec(self: *LayerCache) void {
        const host = self.spec_host[0..self.cache.expert_to_slot.len];
        _ = cache_mod.refreshSpecMap(self.cache.expert_to_slot, self.cache.ready, host);
        self.spec_ready = std.mem.countScalar(bool, self.cache.ready, true);
        // Pre-clamp misses once per fill. Only the host mirror needs the negative sentinel.
        // The extra trailing slot `gpu[host.len]` permanently holds `self.slots` so TP-filtered
        // sentinel routes (`local_id == local_experts`) map in-bounds to the inactive slot sentinel.
        const gpu = std.mem.bytesAsSlice(u32, self.slab.bytes()[self.spec_offset..][0 .. (host.len + 1) * 4]);
        gpu[host.len] = CacheSlotId.inactive.toGpuU32(self.slots);
        const fallback = CacheSlotId.fromIndex(std.mem.findScalar(bool, self.cache.ready, true) orelse return);
        for (gpu[0..host.len], host) |*dst, mapped| {
            const slot = CacheSlotId.fromCacheMapping(mapped);
            dst.* = if (slot == .inactive) fallback.raw() else slot.raw();
        }
    }

    fn deinitViews(self: *LayerCache) void {
        api.free(self.spec_map);
        switch (self.bank) {
            .pair1 => |*b| b.deinit(),
            .dense => |*b| b.deinit(),
            .ragged => |*b| b.deinit(),
        }
    }
};

pub const MissEntry = struct {
    expert: LocalExpertId,
    slot: CacheSlotId,
};

pub const StatsSnapshot = struct {
    routes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    fill_bytes: u64 = 0,
    fill_ns: u64 = 0,
};

fn readU32Le(bytes: []const u8, idx: usize) u32 {
    return std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little);
}

const mode2_fast_lut: [256]u32 = blk: {
    @setEvalBranchQuota(4000);
    var tbl: [256]u32 = undefined;
    for (0..256) |b| {
        const c0: u32 = @intCast(b & 3);
        const c1: u32 = @intCast((b >> 2) & 3);
        const c2: u32 = @intCast((b >> 4) & 3);
        const c3: u32 = @intCast(b >> 6);
        tbl[b] = if (c0 == 3 or c1 == 3 or c2 == 3 or c3 == 3)
            0xFFFF_FFFF
        else
            c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    break :blk tbl;
};

/// Losslessly decodes a Mistral 5 Mode 0/1/2 UE8M0 scale payload into flat `[rows * cols]` raw bytes,
/// validating mode, lengths, and strictly increasing escape indices.
pub fn decodeRaggedScales(
    mode: u8,
    data: []const u8,
    aux: []const u8,
    esc_idx_bytes: []const u8,
    esc_val: []const u8,
    rows: usize,
    cols: usize,
    out_raw: []u8,
) !void {
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidScale;
    if (out_raw.len < total) return error.InvalidScale;
    if (total == 0) {
        if (mode > 2 or data.len != 0 or esc_val.len != 0 or esc_idx_bytes.len != 0) return error.InvalidScale;
        return;
    }
    switch (mode) {
        0 => {
            if (data.len != total) return error.InvalidScale;
            @memcpy(out_raw[0..total], data);
        },
        1 => {
            if (aux.len != 4) return error.InvalidScale;
            const need_codes = (total - 1) / 4 + 1;
            if (data.len != need_codes) return error.InvalidScale;
            const esc_count = esc_val.len;
            if (esc_idx_bytes.len % 4 != 0 or esc_idx_bytes.len / 4 != esc_count) return error.InvalidScale;
            const table: [4]u8 = aux[0..4].*;
            var fast: [256]u32 = undefined;
            for (0..256) |b| {
                const c0 = b & 3;
                const c1 = (b >> 2) & 3;
                const c2 = (b >> 4) & 3;
                const c3 = b >> 6;
                fast[b] = if (c0 == 3 or c1 == 3 or c2 == 3 or c3 == 3)
                    0xFFFF_FFFF
                else
                    @as(u32, table[c0]) | (@as(u32, table[c1]) << 8) | (@as(u32, table[c2]) << 16) | (@as(u32, table[c3]) << 24);
            }
            var esc_pos: usize = 0;
            var idx: usize = 0;
            while (total - idx >= 4) : (idx += 4) {
                const byte = data[idx >> 2];
                const packed_val = fast[byte];
                if (packed_val != 0xFFFF_FFFF) {
                    std.mem.writeInt(u32, out_raw[idx..][0..4], packed_val, .little);
                } else {
                    var k: usize = 0;
                    while (k < 4) : (k += 1) {
                        const code = (byte >> @intCast(2 * k)) & 3;
                        const at = idx + k;
                        if (code != 3) {
                            out_raw[at] = table[@intCast(code)];
                        } else {
                            if (esc_pos >= esc_count or readU32Le(esc_idx_bytes, esc_pos) != at) return error.InvalidScale;
                            out_raw[at] = esc_val[esc_pos];
                            esc_pos += 1;
                        }
                    }
                }
            }
            while (idx < total) : (idx += 1) {
                const byte = data[idx >> 2];
                const code = (byte >> @intCast(2 * (idx & 3))) & 3;
                if (code != 3) {
                    out_raw[idx] = table[@intCast(code)];
                } else {
                    if (esc_pos >= esc_count or readU32Le(esc_idx_bytes, esc_pos) != idx) return error.InvalidScale;
                    out_raw[idx] = esc_val[esc_pos];
                    esc_pos += 1;
                }
            }
            if (esc_pos != esc_count) return error.InvalidScale;
        },
        2 => {
            if (aux.len != rows) return error.InvalidScale;
            const row_stride = (cols - 1) / 4 + 1;
            const need_data = std.math.mul(usize, rows, row_stride) catch return error.InvalidScale;
            if (data.len != need_data) return error.InvalidScale;
            const esc_count = esc_val.len;
            if (esc_idx_bytes.len % 4 != 0 or esc_idx_bytes.len / 4 != esc_count) return error.InvalidScale;
            var esc_pos: usize = 0;
            for (0..rows) |r| {
                const base = aux[r];
                const row_codes = data[r * row_stride ..][0..row_stride];
                const row_out = r * cols;
                var c: usize = 0;
                if (base <= 252) {
                    const base4 = @as(u32, base) * 0x0101_0101;
                    while (cols - c >= 4) : (c += 4) {
                        const byte = row_codes[c >> 2];
                        const packed_val = mode2_fast_lut[byte];
                        if (packed_val != 0xFFFF_FFFF) {
                            std.mem.writeInt(u32, out_raw[row_out + c ..][0..4], packed_val + base4, .little);
                        } else {
                            var k: usize = 0;
                            while (k < 4) : (k += 1) {
                                const code = (byte >> @intCast(2 * k)) & 3;
                                const at = row_out + c + k;
                                if (code != 3) {
                                    out_raw[at] = base + code;
                                } else {
                                    if (esc_pos >= esc_count or readU32Le(esc_idx_bytes, esc_pos) != at) return error.InvalidScale;
                                    out_raw[at] = esc_val[esc_pos];
                                    esc_pos += 1;
                                }
                            }
                        }
                    }
                }
                while (c < cols) : (c += 1) {
                    const byte = row_codes[c >> 2];
                    const code = (byte >> @intCast(2 * (c & 3))) & 3;
                    const at = row_out + c;
                    if (code != 3) {
                        out_raw[at] = std.math.add(u8, base, code) catch return error.InvalidScale;
                    } else {
                        if (esc_pos >= esc_count or readU32Le(esc_idx_bytes, esc_pos) != at) return error.InvalidScale;
                        out_raw[at] = esc_val[esc_pos];
                        esc_pos += 1;
                    }
                }
            }
            if (esc_pos != esc_count) return error.InvalidScale;
        },
        else => return error.InvalidScale,
    }
}

/// Deduplicates `ids` into `out_unique` (cached hits first, then uncached misses) so multi-wave
/// execution always consumes resident hits in wave 0 before any eviction occurs.
pub fn collectHitsFirst(
    ids: []const u32,
    num_experts: usize,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []u16,
) !usize {
    const n_exp = std.math.cast(u16, num_experts) orelse return error.ExpertOutOfRange;
    return collectHitsFirstTyped(u16, ids, n_exp, cached_mask, seen, out_unique, false);
}

fn collectLocalHitsFirst(
    ids: []const u32,
    num_experts: u16,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []LocalExpertId,
    allow_sentinel: bool,
) !usize {
    return collectHitsFirstTyped(LocalExpertId, ids, num_experts, cached_mask, seen, out_unique, allow_sentinel);
}

/// Deduplicates routed expert IDs across multiple prefill chunks (`chunks[0..K]`) into `out_unique`
/// with cached hits placed first and misses appended in deterministic first-seen order.
pub fn collectGroupedHitsFirst(
    chunks: []const []const u32,
    num_experts: usize,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []u16,
) !usize {
    const n_exp = std.math.cast(u16, num_experts) orelse return error.ExpertOutOfRange;
    return collectGroupedHitsFirstTyped(u16, chunks, n_exp, cached_mask, seen, out_unique, false);
}

fn collectLocalGroupedHitsFirst(
    chunks: []const []const u32,
    num_experts: u16,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []LocalExpertId,
    allow_sentinel: bool,
) !usize {
    return collectGroupedHitsFirstTyped(LocalExpertId, chunks, num_experts, cached_mask, seen, out_unique, allow_sentinel);
}

fn collectGroupedHitsFirstTyped(
    comptime OutT: type,
    chunks: []const []const u32,
    num_experts: u16,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []OutT,
    allow_sentinel: bool,
) !usize {
    const n_exp: usize = num_experts;
    @memset(seen[0..n_exp], false);
    var hits_n: usize = 0;
    var misses_n: usize = 0;
    for (chunks) |ids| {
        for (ids) |raw_e| {
            const local = (try LocalExpertId.decodeRoute(raw_e, num_experts, allow_sentinel)) orelse continue;
            const e = local.index();
            if (seen[e]) continue;
            seen[e] = true;
            if (cached_mask[e]) {
                out_unique[hits_n] = if (OutT == LocalExpertId) local else local.asU16();
                hits_n += 1;
            } else {
                misses_n += 1;
            }
        }
    }
    if (misses_n == 0) return hits_n;
    var pos = hits_n;
    for (chunks) |ids| {
        for (ids) |raw_e| {
            const local = (try LocalExpertId.decodeRoute(raw_e, num_experts, allow_sentinel)) orelse continue;
            const e = local.index();
            if (!seen[e]) continue;
            seen[e] = false;
            if (!cached_mask[e]) {
                out_unique[pos] = if (OutT == LocalExpertId) local else local.asU16();
                pos += 1;
            }
        }
    }
    return pos;
}

fn collectHitsFirstTyped(
    comptime OutT: type,
    ids: []const u32,
    num_experts: u16,
    cached_mask: []const bool,
    seen: []bool,
    out_unique: []OutT,
    allow_sentinel: bool,
) !usize {
    const n_exp: usize = num_experts;
    @memset(seen[0..n_exp], false);
    var hits_n: usize = 0;
    var misses_n: usize = 0;
    // First pass: mark seen and place cached hits at the front.
    for (ids) |raw_e| {
        const local = (try LocalExpertId.decodeRoute(raw_e, num_experts, allow_sentinel)) orelse continue;
        const e = local.index();
        if (seen[e]) continue;
        seen[e] = true;
        if (cached_mask[e]) {
            out_unique[hits_n] = if (OutT == LocalExpertId) local else local.asU16();
            hits_n += 1;
        } else {
            misses_n += 1;
        }
    }
    if (misses_n == 0) return hits_n;
    // Second pass: append misses in deterministic first-seen order.
    var pos = hits_n;
    for (ids) |raw_e| {
        const local = (try LocalExpertId.decodeRoute(raw_e, num_experts, allow_sentinel)) orelse continue;
        const e = local.index();
        if (!seen[e]) continue;
        seen[e] = false;
        if (!cached_mask[e]) {
            out_unique[pos] = if (OutT == LocalExpertId) local else local.asU16();
            pos += 1;
        }
    }
    return pos;
}

pub const StreamEngine = struct {
    allocator: Allocator,
    layout: LayoutKind,
    num_experts: u16,
    expert_offset: u16 = 0,
    full_num_experts: u16 = 0,
    latent_dim: u32,
    max_hidden_dim: u32,
    slots_per_layer: u16,
    cache_bytes: u64,
    /// Unified per-layer router-gap calibrator, adaptive controller (`[verylow, high]`), and warmup guard (`v4`).
    bias_ctrl: expert_bias_ctrl.BiasController,
    route_spec: bool = true,
    spec_hits: u64 = 0,
    spec_redos: u64 = 0,
    fds: []std.c.fd_t,
    io_pool: expert_io.IoPool,
    layers: []LayerCache,
    pair1_spans: []Pair1ExpertSpan = &.{},
    dense_spans: []DenseExpertSpan = &.{},
    ragged_spans: []RaggedExpertSpan = &.{},
    ragged_bounce: []u8 = &.{},
    route_scratch: RouteScratch = .{},
    // Per-forward telemetry accumulators (reset in `beginForward`, flushed in `finishForward`).
    fwd_start_ns: u64 = 0,
    fwd_routes: u64 = 0,
    fwd_hits: u64 = 0,
    fwd_fill_bytes: u64 = 0,
    fwd_fill_ns: u64 = 0,
    /// Row count of the current forward's routed calls (0 after `beginForward` until the first route);
    /// the adaptive controller feeds only decode-width forwards (`<= decode_bias_max_rows`).
    fwd_rows: usize = 0,
    // Cumulative counters for diagnostics and tests.
    total_routes: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_evictions: u64 = 0,
    total_fill_bytes: u64 = 0,
    total_fill_ns: u64 = 0,
    total_waves: u64 = 0,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        model_dir: []const u8,
        c: *const cfg.Config,
        requested_slots: u16,
        cache_budget: u64,
    ) !*StreamEngine {
        return initRange(allocator, io, model_dir, c, requested_slots, cache_budget, 0, std.math.cast(u16, c.moe.num_experts) orelse return error.InvalidGeometry);
    }

    pub fn initRange(
        allocator: Allocator,
        io: std.Io,
        model_dir: []const u8,
        c: *const cfg.Config,
        requested_slots: u16,
        cache_budget: u64,
        expert_lo: u16,
        expert_hi: u16,
    ) !*StreamEngine {
        var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
        defer dir.close(io);
        var src = try store.Source.open(io, allocator, dir);
        defer src.deinit();
        return initFromSourceRange(allocator, model_dir, &src, c, requested_slots, cache_budget, expert_lo, expert_hi);
    }

    pub fn initFromSource(
        allocator: Allocator,
        model_dir: []const u8,
        src: *store.Source,
        c: *const cfg.Config,
        requested_slots: u16,
        cache_budget: u64,
    ) !*StreamEngine {
        return initFromSourceRange(allocator, model_dir, src, c, requested_slots, cache_budget, 0, std.math.cast(u16, c.moe.num_experts) orelse return error.InvalidGeometry);
    }

    pub fn initFromSourceRange(
        allocator: Allocator,
        model_dir: []const u8,
        src: *store.Source,
        c: *const cfg.Config,
        requested_slots: u16,
        cache_budget: u64,
        expert_lo: u16,
        expert_hi: u16,
    ) !*StreamEngine {
        const m = c.moe;
        const full_experts: u16 = std.math.cast(u16, m.num_experts) orelse return error.InvalidGeometry;
        const num_moe: usize = c.num_moe_blocks;
        if (num_moe == 0 or full_experts == 0 or full_experts > 512 or expert_lo >= expert_hi or expert_hi > full_experts) return error.InvalidGeometry;
        const num_experts: u16 = expert_hi - expert_lo;
        const slots: u16 = @min(@max(@as(u16, 1), requested_slots), num_experts);
        if (c.hybridProbe()) return error.ExpertStreamingUnsupportedLayout;
        const layout: LayoutKind = if (c.pack) |pack| switch (pack.expert_format) {
            .mxfp4 => .ragged,
            .pair1 => .pair1,
        } else .dense;

        const self = try allocator.create(StreamEngine);
        errdefer allocator.destroy(self);

        var lookup = ShardLookup{ .allocator = allocator, .dir = model_dir, .src = src };
        defer lookup.deinit();

        var pair1_spans: []Pair1ExpertSpan = &.{};
        errdefer if (pair1_spans.len != 0) allocator.free(pair1_spans);
        const layouts = try allocator.alloc(SlotLayout, num_moe);
        defer allocator.free(layouts);
        @memset(layouts, .{});
        var dense_spans: []DenseExpertSpan = &.{};
        var ragged_spans: []RaggedExpertSpan = &.{};
        errdefer if (dense_spans.len != 0) allocator.free(dense_spans);
        errdefer if (ragged_spans.len != 0) allocator.free(ragged_spans);

        const layer_max_hs = try allocator.alloc(u32, num_moe);
        defer allocator.free(layer_max_hs);
        @memset(layer_max_hs, m.expert_hidden_dim);

        var max_ragged_scale_bytes: usize = 0;

        if (layout == .pair1) {
            pair1_spans = try allocator.alloc(Pair1ExpertSpan, num_moe * num_experts);
            var li: usize = 0;
            for (c.layerSlice()) |spec| {
                if (spec.ffn != .moe) continue;
                if (li >= num_moe) return error.InvalidGeometry;
                var buf: [64]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&buf, "layers.{d}.", .{spec.mixer_sublayer});
                layouts[li] = try pair1Spans(src, prefix, m, expert_lo, expert_hi, pair1_spans[li * num_experts ..][0..num_experts], &lookup);
                layer_max_hs[li] = @intCast(layouts[li].strides[2] / 2);
                li += 1;
            }
            if (li != num_moe) return error.InvalidGeometry;
            var required: u64 = 0;
            for (layouts) |layer| required += layer.slabBytes(slots, num_experts);
            if (cache_budget != 0 and required > cache_budget) return error.ExpertCacheTooSmall;
        } else if (layout == .dense) {
            dense_spans = try allocator.alloc(DenseExpertSpan, num_moe * num_experts);
            @memset(dense_spans, .{});
            const l_dim: c_int = @intCast(m.latent_dim);
            const h_dim: c_int = @intCast(m.expert_hidden_dim);
            const w1_shape = [2]c_int{ h_dim, @divExact(l_dim, 2) };
            const ws1_shape = [2]c_int{ h_dim, @divExact(l_dim, 32) };
            const w2_shape = [2]c_int{ l_dim, @divExact(h_dim, 2) };
            const ws2_shape = [2]c_int{ l_dim, @divExact(h_dim, 32) };

            var moe_idx: usize = 0;
            for (c.layerSlice()) |spec| {
                if (spec.ffn != .moe) continue;
                var key_buf: [192]u8 = undefined;
                for (0..num_experts) |local_i| {
                    const local_e = LocalExpertId.fromIndex(local_i);
                    const disk_e: GlobalExpertId = local_e.toGlobal(expert_lo);
                    const dst = &dense_spans[moe_idx * num_experts + local_e.index()];
                    inline for (.{
                        .{ "w1.weight", w1_shape, &dst.w1 },
                        .{ "w1.weight_scale", ws1_shape, &dst.ws1 },
                        .{ "w2.weight", w2_shape, &dst.w2 },
                        .{ "w2.weight_scale", ws2_shape, &dst.ws2 },
                    }) |item| {
                        const key = try std.fmt.bufPrint(&key_buf, "layers.{d}.experts.{d}.{s}", .{ spec.mixer_sublayer, disk_e.raw(), item[0] });
                        const part = src.entries.get(key) orelse return error.MissingWeight;
                        if (part.entry.wire_dtype != .u8 and part.entry.wire_dtype != .f8_e8m0) return error.InvalidWeightDtype;
                        if (!std.mem.eql(c_int, part.entry.shape, &item[1])) return error.InvalidWeightShape;
                        const expect_bytes: usize = @intCast(@as(u64, @intCast(item[1][0])) * @as(u64, @intCast(item[1][1])));
                        if (part.entry.nbytes != expect_bytes) return error.InvalidWeightShape;
                        const file_idx = try lookup.openHintedIdx(part.fd);
                        item[2].* = .{
                            .file_idx = file_idx,
                            .offset = part.offset,
                            .len = part.entry.nbytes,
                        };
                    }
                }
                moe_idx += 1;
            }
        } else {
            ragged_spans = try allocator.alloc(RaggedExpertSpan, num_moe * num_experts);
            @memset(ragged_spans, .{});
            const heights_buf = try allocator.alloc(u32, full_experts);
            defer allocator.free(heights_buf);
            const offsets_buf = try allocator.alloc(u64, full_experts + 1);
            defer allocator.free(offsets_buf);

            var moe_idx: usize = 0;
            for (c.layerSlice()) |spec| {
                if (spec.ffn != .moe) continue;
                var key_buf: [192]u8 = undefined;
                const h_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.experts.expert_h", .{spec.mixer_sublayer});
                const h_part = src.entries.get(h_key) orelse return error.MissingWeight;
                if (h_part.entry.wire_dtype != .u32 or !std.mem.eql(c_int, h_part.entry.shape, &.{@as(c_int, full_experts)}))
                    return error.InvalidWeightShape;
                try io_util.readExact(h_part.fd, std.mem.sliceAsBytes(heights_buf), h_part.offset);

                const off_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.experts.offsets", .{spec.mixer_sublayer});
                const off_part = src.entries.get(off_key) orelse return error.MissingWeight;
                if (off_part.entry.wire_dtype != .u64 or !std.mem.eql(c_int, off_part.entry.shape, &.{@as(c_int, full_experts) + 1}))
                    return error.InvalidWeightShape;
                if (off_part.fd != h_part.fd) return error.InvalidExpertOffset;
                try io_util.readExact(off_part.fd, std.mem.sliceAsBytes(offsets_buf), off_part.offset);

                const file_idx = try lookup.openHintedIdx(h_part.fd);
                // `h_part.offset - h_part.entry.offset` is this shard's `data_start`.
                const shard_data_start = h_part.offset - h_part.entry.offset;
                if (offsets_buf[0] != 0 or offsets_buf[full_experts] != h_part.entry.offset) return error.InvalidExpertOffset;

                var max_h: u32 = 32;
                for (0..num_experts) |local_i| {
                    const local_e = LocalExpertId.fromIndex(local_i);
                    const global_e: GlobalExpertId = local_e.toGlobal(expert_lo);
                    const h = heights_buf[global_e.index()];
                    if (h > 7168 or h > m.expert_hidden_dim or h % 32 != 0) return error.InvalidWeightShape;
                    max_h = @max(max_h, h);
                    const start_rel = offsets_buf[global_e.index()];
                    const end_rel = offsets_buf[global_e.index() + 1];
                    if (end_rel < start_rel) return error.InvalidExpertOffset;
                    const total_len: u32 = std.math.cast(u32, end_rel - start_rel) orelse return error.Overflow;

                    const dst = &ragged_spans[moe_idx * num_experts + local_e.index()];
                    dst.file_idx = file_idx;
                    dst.start = shard_data_start + start_rel;
                    dst.total_len = total_len;
                    dst.h = h;

                    inline for (.{
                        .{ 1, @as(u64, h) * @as(u64, m.latent_dim / 2), &dst.w1_rel, &dst.w1_len, &dst.ws1 },
                        .{ 2, @as(u64, m.latent_dim) * @as(u64, h / 2), &dst.w2_rel, &dst.w2_len, &dst.ws2 },
                    }) |mat| {
                        const w_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.experts.{d}.w{d}.weight", .{ spec.mixer_sublayer, global_e.raw(), mat[0] });
                        const wp = src.entries.get(w_key) orelse return error.MissingWeight;
                        try checkExpertPart(wp, h_part.fd, start_rel, end_rel);
                        if (wp.entry.nbytes != mat[1]) return error.InvalidExpertOffset;
                        mat[2].* = @intCast(wp.entry.offset - start_rel);
                        mat[3].* = @intCast(wp.entry.nbytes);
                        mat[4].* = try inspectRaggedScale(src, spec.mixer_sublayer, global_e, mat[0], h_part.fd, start_rel, end_rel);
                    }
                    if (h > 0) {
                        const r1 = try raggedScaleRun(dst.ws1);
                        const r2 = try raggedScaleRun(dst.ws2);
                        if (@as(u64, r1.lo) + @as(u64, r1.len) > total_len or @as(u64, r2.lo) + @as(u64, r2.len) > total_len)
                            return error.InvalidExpertOffset;
                        const scale_bytes = std.math.add(usize, @as(usize, r1.len), @as(usize, r2.len)) catch return error.Overflow;
                        max_ragged_scale_bytes = @max(max_ragged_scale_bytes, scale_bytes);
                    }
                }
                layer_max_hs[moe_idx] = max_h;
                moe_idx += 1;
            }
        }

        const fds = try lookup.files.toOwnedSlice(allocator);
        errdefer {
            for (fds) |fd| _ = std.c.close(fd);
            allocator.free(fds);
        }

        const layers = try allocator.alloc(LayerCache, num_moe);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |*lc| {
                lc.deinitViews();
                api.freeExternalSlabNoSync(lc.slab);
                lc.cache.deinit();
            }
            api.synchronize(api.stream()) catch {};
            allocator.free(layers);
        }

        const policy_env = cache_mod.policyFromEnv();
        if (policy_env.unknown) |bad| {
            log.warn("[mistral5-stream] unknown SUSHI_EXPERT_CACHE_POLICY={s}, using slru\n", .{bad});
        }
        const cache_policy = policy_env.policy;
        if (slots < num_experts and policy_env.explicit) {
            log.info("[mistral5-stream] cache eviction policy: {s}\n", .{@tagName(cache_policy)});
        }

        var total_cache_bytes: u64 = 0;
        for (layers, 0..) |*lc, li| {
            lc.* = try initLayerCache(allocator, layout, slots, num_experts, m.latent_dim, layer_max_hs[li], layouts[li], cache_policy);
            total_cache_bytes += lc.slab.allocated_bytes;
            built_layers += 1;
        }

        const ragged_bounce: []u8 = if (layout == .ragged and max_ragged_scale_bytes > 0)
            try allocator.alloc(u8, max_ragged_scale_bytes * @as(usize, @min(slots, @as(u16, 16))))
        else
            &.{};
        errdefer if (ragged_bounce.len != 0) allocator.free(ragged_bounce);

        const per_expert_bytes: u64 = switch (layout) {
            .dense => if (dense_spans.len > 0) blk: {
                const sp = dense_spans[0];
                break :blk sp.w1.len +| sp.ws1.len +| sp.w2.len +| sp.ws2.len;
            } else 0,
            .pair1 => if (pair1_spans.len > 0) blk: {
                var sum: u64 = 0;
                for (pair1_spans) |sp| for (sp.parts) |p| {
                    sum +|= p.len;
                };
                break :blk sum / pair1_spans.len;
            } else 0,
            .ragged => blk: {
                var sum: u64 = 0;
                for (ragged_spans) |sp| sum +|= sp.total_len;
                break :blk if (ragged_spans.len > 0) sum / ragged_spans.len else 0;
            },
        };
        const score_kind: expert_bias_math.RouterScoreKind = if (m.bias_on_score) .positive_score_with_bias else .signed_logit_with_bias;
        self.* = .{
            .allocator = allocator,
            .layout = layout,
            .num_experts = num_experts,
            .expert_offset = expert_lo,
            .full_num_experts = full_experts,
            .latent_dim = m.latent_dim,
            .max_hidden_dim = m.expert_hidden_dim,
            .slots_per_layer = slots,
            .cache_bytes = total_cache_bytes,
            .bias_ctrl = expert_bias_ctrl.BiasController.init(allocator, .{
                .layers = num_moe,
                .experts = num_experts,
                .score_kind = score_kind,
                .scale = expert_bias_preset.CacheBiasScale.unified,
                .auto_key = biasAutoKey(model_dir, score_kind, @intCast(num_moe), num_experts, per_expert_bytes),
                .allow_auto = slots < num_experts and expert_plan.shared().pick_tolerance == 0,
            }),
            .fds = fds,
            .io_pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers),
            .layers = layers,
            .pair1_spans = pair1_spans,
            .dense_spans = dense_spans,
            .ragged_spans = ragged_spans,
            .ragged_bounce = ragged_bounce,
        };
        errdefer self.bias_ctrl.deinit();
        errdefer self.io_pool.deinit();
        errdefer self.route_scratch.deinit(allocator);
        try self.warmCache(model_dir);
        expert_stats.shared().process.engine(true, total_cache_bytes);
        log.info("[mistral5-stream] layout={s} layers={d} experts={d} slots/layer={d} cache={d:.3} GB fds={d}\n", .{
            @tagName(layout),
            num_moe,
            num_experts,
            slots,
            @as(f64, @floatFromInt(total_cache_bytes)) / 1e9,
            fds.len,
        });
        return self;
    }

    fn warmCache(self: *StreamEngine, model_dir: []const u8) !void {
        const start = timeline.nowNs();
        const io = std.Io.Threaded.global_single_threaded.io();
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const n = try std.Io.Dir.cwd().realPathFile(io, model_dir, &path);
        var usage = expert_plan.readWarmUsage(self.allocator, path[0..n], self.layers.len, self.full_num_experts);
        defer if (usage) |*u| u.deinit();
        var filled: usize = 0;
        var bytes: u64 = 0;
        for (self.layers, 0..) |*lc, li| {
            const ranked = if (usage) |u| try expert_usage.rank(self.allocator, u.counts[li][self.expert_offset..][0..self.num_experts]) else null;
            defer if (ranked) |ids| self.allocator.free(ids);
            var ids: [512]LocalExpertId = undefined;
            var count: usize = 0;
            for (0..self.num_experts) |i| {
                const e = if (ranked) |order| LocalExpertId.fromU16(order[order.len - 1 - i]) else LocalExpertId.fromIndex(i);
                if (lc.slots < self.num_experts and self.layout == .ragged and self.ragged_spans[self.spanIndex(li, e)].h == 0) continue;
                ids[count] = e;
                count += 1;
                if (count == lc.slots) break;
            }
            if (count == 0) continue;
            // Touch the hottest ranked entries last so they survive the first demand miss.
            if (ranked != null) std.mem.reverse(LocalExpertId, ids[0..count]);
            bytes += try self.resolveAndFillWave(li, ids[0..count], true);
            filled += count;
        }
        const elapsed = timeline.nowNs() -| start;
        const size: f64 = @floatFromInt(bytes);
        log.info("[mistral5-stream] warm-cache: filled {d} experts ({d:.2} GB) in {d} ms ({d:.1} GB/s, ranked={})\n", .{
            filled, size / 1e9, elapsed / std.time.ns_per_ms, size / @as(f64, @floatFromInt(@max(1, elapsed))), usage != null,
        });
    }

    /// Current effective scalar target delta (`> 0` when cache bias or `SUSHI_BIAS_PROFILE` is active).
    pub fn effectiveTargetDelta(self: *const StreamEngine) f32 {
        if (self.bias_ctrl.isEnvLocked()) {
            if (self.bias_ctrl.per_layer) |pl| {
                var hi: f32 = 0;
                for (pl) |v| hi = @max(hi, v);
                if (hi > 0) return hi;
            }
        }
        return self.bias_ctrl.target_delta;
    }

    /// Effective cache-bias tolerance `delta` for `moe_idx` (0 when bias is off or `pick_tolerance > 0`).
    pub fn layerBias(self: *const StreamEngine, moe_idx: usize) f32 {
        if (expert_plan.shared().pick_tolerance > 0) return 0;
        return self.bias_ctrl.layerDelta(moe_idx);
    }

    /// Decode-width-gated cache-bias tolerance: returns 0 for wide prefill chunks (`rows > decode_bias_max_rows`).
    pub fn layerBiasForRows(self: *const StreamEngine, moe_idx: usize, rows: usize) f32 {
        if (rows > decode_bias_max_rows) return 0;
        return self.layerBias(moe_idx);
    }

    /// Suppresses `Adaptive` and router-gap sampling during synthetic warmup; leaving warmup resets `Adaptive`.
    pub fn setBiasWarmup(self: *StreamEngine, on: bool) void {
        self.bias_ctrl.setWarmup(on);
    }

    /// Whether `SUSHI_BIAS_PROFILE` locked the per-layer profile from load time.
    pub fn isBiasEnvLocked(self: *const StreamEngine) bool {
        return self.bias_ctrl.isEnvLocked();
    }

    /// Configures load-time or hot-swapped cache bias on Mistral 5 via `BiasController.reconfigure`.
    /// Switching between auto-calibrated presets (`verylow|low|medium|high|max|auto`) reuses `per_layer`
    /// in-place when sizes match. The `auto` preset arms `Adaptive.initForScale(CacheBiasScale.unified)`
    /// strictly inside `[verylow, high]`. Returns false without mutating engine state on OOM or when
    /// `SUSHI_BIAS_PROFILE` locks the profile (callers at load time check `isBiasEnvLocked()`).
    pub fn configureCacheBias(self: *StreamEngine, bias: f32, label: ?[]const u8, auto: bool, adaptive: bool) bool {
        const can_auto = self.slots_per_layer < self.num_experts and expert_plan.shared().pick_tolerance == 0;
        const had_ratios = self.bias_ctrl.ratios != null;
        const had_cal = self.bias_ctrl.calibrator != null;
        self.bias_ctrl.reconfigure(.{
            .target_delta = bias,
            .label = label,
            .auto_calibrate = auto,
            .adaptive = adaptive,
            .allow_auto = can_auto,
            .allow_adaptive = can_auto,
            .use_disk_cache = true,
        }) catch |err| switch (err) {
            error.EnvProfileLocked, error.OutOfMemory => return false,
        };
        if (!had_ratios and self.bias_ctrl.ratios != null and self.bias_ctrl.per_layer != null) {
            log.info("[mistral5-stream] cache bias auto ({s}): loaded cached per-layer ratio profile ({d} layers, target mean {d:.2})\n", .{
                label orelse "preset",
                self.bias_ctrl.ratios.?.len,
                self.bias_ctrl.target_delta,
            });
        } else if (!had_cal and self.bias_ctrl.calibrator != null) {
            log.info("[mistral5-stream] cache bias auto ({s}): calibrating per-layer router gaps ({d} layers x {d} samples)\n", .{
                label orelse "preset",
                self.layers.len,
                bias_auto_mod.samples_per_layer,
            });
        }
        return true;
    }

    pub fn biasAutoKey(
        model_dir: []const u8,
        score_kind: expert_bias_math.RouterScoreKind,
        layers: u16,
        experts: u16,
        per_expert_bytes: u64,
    ) u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        var path: [std.fs.max_path_bytes]u8 = undefined;
        if (std.Io.Dir.cwd().realPathFile(io, model_dir, &path)) |n| {
            return bias_auto_mod.keyV4(path[0..n], score_kind, layers, experts, per_expert_bytes);
        } else |_| {
            var trimmed = model_dir;
            while (trimmed.len > 1 and trimmed[trimmed.len - 1] == '/') trimmed = trimmed[0 .. trimmed.len - 1];
            return bias_auto_mod.keyV4(trimmed, score_kind, layers, experts, per_expert_bytes);
        }
    }

    fn ensureRouterBiasHost(self: *StreamEngine, lc: *LayerCache, bias: Arr) ![]const f32 {
        const n: usize = self.num_experts;
        if (n > 512 or !std.mem.eql(c_int, api.getShape(bias), &.{self.num_experts}) or api.dtype(bias) != .float32) {
            return error.TensorShape;
        }
        const is_ours = api.core_mod.isOurs(bias);
        const bt = if (is_ours) api.core_mod.of(bias) else null;
        const src_gen: u32 = if (bt) |t| t.gen else 0;
        const src_store: ?*const anyopaque = if (bt) |t| @ptrCast(t.store) else null;
        const src_offset: usize = if (bt) |t| t.offset else 0;
        if (is_ours) {
            if (lc.router_bias_host) |cached| {
                if (lc.router_bias_src_ctx == bias.ctx and
                    lc.router_bias_src_gen == src_gen and
                    lc.router_bias_src_store == src_store and
                    lc.router_bias_src_offset == src_offset and
                    cached.len == n)
                {
                    return cached;
                }
            }
        }
        try api.engine.waitWritten(bias);
        const bvals = try api.data(f32, bias);
        if (bvals.len != n) return error.TensorShape;
        const host = if (lc.router_bias_host) |existing| blk: {
            if (existing.len == n) break :blk existing;
            self.allocator.free(existing);
            lc.router_bias_host = null;
            break :blk try self.allocator.alloc(f32, n);
        } else try self.allocator.alloc(f32, n);
        @memcpy(host, bvals);
        var scratch: [512]f32 = undefined;
        lc.router_bias_host = host;
        lc.router_bias_b0 = expert_bias_math.biasAnchorQ05(host, scratch[0..n]);
        if (is_ours) {
            lc.router_bias_src_ctx = bias.ctx;
            lc.router_bias_src_gen = src_gen;
            lc.router_bias_src_store = src_store;
            lc.router_bias_src_offset = src_offset;
        } else {
            lc.router_bias_src_ctx = null;
            lc.router_bias_src_gen = 0;
            lc.router_bias_src_store = null;
            lc.router_bias_src_offset = 0;
        }
        return host;
    }

    fn applyBiasAuto(self: *StreamEngine) void {
        if (self.bias_ctrl.tryApplyCalibrated(true)) {
            if (self.bias_ctrl.per_layer) |scaled| {
                var mean: f32 = 0;
                for (scaled) |v| mean += v;
                log.info("[mistral5-stream] cache bias auto ({s}): applied per-layer profile ({d} layers, mean {d:.2})\n", .{
                    self.bias_ctrl.label orelse "preset",
                    scaled.len,
                    mean / @as(f32, @floatFromInt(scaled.len)),
                });
            }
        }
    }

    /// Samples decode-width critical-delta flip gaps in the exact key space of `sushi_m5_router`:
    /// Nano (`bias_on_score == true`): `sigmoid(logits)` + cached `bias_host` + `b0` (`.positive_score_with_bias`).
    /// Flash (`bias_on_score == false`): raw `logits` + cached `bias_host` (`.signed_logit_with_bias`).
    fn sampleRouterGaps(self: *StreamEngine, moe_idx: usize, lc: *LayerCache, logits: Arr, bias: Arr, opts: moe_mod.RouteOpts) void {
        if (api.core_mod.dryOn()) return;
        if (expert_plan.shared().pick_tolerance > 0) return;
        const want_kind: expert_bias_math.RouterScoreKind = if (opts.bias_on_score) .positive_score_with_bias else .signed_logit_with_bias;
        if (self.bias_ctrl.score_kind != want_kind) return;
        const layer_full = lc.slots >= self.num_experts;
        if (!self.bias_ctrl.shouldSample(moe_idx, layer_full)) return;
        const had = api.engine.errorPending();
        defer api.engine.dropLatchedErrorUnless(had);
        if (api.dtype(logits) != .float32 or api.dtype(bias) != .float32) return;
        const n: usize = self.num_experts;
        if (n < 2 or n > 512) return;
        const base_bias = self.ensureRouterBiasHost(lc, bias) catch return;
        api.engine.waitWritten(logits) catch return;
        const lvals = api.data(f32, logits) catch return;
        if (lvals.len == 0 or lvals.len % n != 0) return;
        if (opts.bias_on_score) {
            const rows = lvals.len / n;
            var score_buf: [512]f32 = undefined;
            for (0..rows) |r| {
                for (lvals[r * n ..][0..n], score_buf[0..n]) |v, *dst| {
                    dst.* = 1.0 / (1.0 + @exp(-v));
                }
                self.bias_ctrl.recordSamples(moe_idx, score_buf[0..n], base_bias, lc.router_bias_b0, n);
            }
        } else {
            self.bias_ctrl.recordSamples(moe_idx, lvals, base_bias, 0.0, n);
        }
    }

    pub fn deinit(self: *StreamEngine) void {
        expert_stats.shared().process.engine(false, self.cache_bytes);
        self.bias_ctrl.deinit();
        api.synchronize(api.stream()) catch {};
        for (self.layers) |*lc| {
            if (lc.router_bias_host) |bh| {
                self.allocator.free(bh);
                lc.router_bias_host = null;
                lc.router_bias_src_ctx = null;
                lc.router_bias_src_gen = 0;
                lc.router_bias_src_store = null;
                lc.router_bias_src_offset = 0;
            }
            lc.deinitViews();
            api.freeExternalSlabNoSync(lc.slab);
            lc.cache.deinit();
        }
        api.synchronize(api.stream()) catch {};
        self.allocator.free(self.layers);
        self.io_pool.deinit();
        for (self.fds) |fd| _ = std.c.close(fd);
        self.allocator.free(self.fds);
        if (self.pair1_spans.len != 0) self.allocator.free(self.pair1_spans);
        if (self.dense_spans.len != 0) self.allocator.free(self.dense_spans);
        if (self.ragged_spans.len != 0) self.allocator.free(self.ragged_spans);
        if (self.ragged_bounce.len != 0) self.allocator.free(self.ragged_bounce);
        self.route_scratch.deinit(self.allocator);
        const a = self.allocator;
        self.* = undefined;
        a.destroy(self);
    }

    inline fn spanIndex(self: *const StreamEngine, moe_idx: usize, local: LocalExpertId) usize {
        return moe_idx * self.num_experts + local.index();
    }

    /// Preserve ranked residents and fill empty slots. A partial pin rejects out-of-set routes.
    pub fn pinLayer(self: *StreamEngine, moe_idx: usize) !void {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        const lc = &self.layers[moe_idx];
        if (lc.pinned) return;
        if (lc.spec_ready < lc.slots) {
            try api.synchronize(api.stream());
            var raw_ids: [512]u16 = undefined;
            const ready = lc.cache.collectReady(&raw_ids);
            var ids: [512]LocalExpertId = undefined;
            var n: usize = ready.len;
            for (ready, ids[0..n]) |e, *dst| dst.* = LocalExpertId.fromU16(e);
            for (0..self.num_experts) |e_i| {
                if (n == lc.slots) break;
                const local = LocalExpertId.fromIndex(e_i);
                if (lc.slotOf(local) != .inactive) continue;
                ids[n] = local;
                n += 1;
            }
            _ = try self.resolveAndFillWave(moe_idx, ids[0..n], true);
        }
        lc.pinned = true;
    }

    pub fn unpinLayer(self: *StreamEngine, moe_idx: usize) void {
        if (moe_idx < self.layers.len) self.layers[moe_idx].pinned = false;
    }

    /// Drops every sample synthetic warm forwards fed: user traffic restarts learning from the configured target.
    pub fn resetBiasAdaptive(self: *StreamEngine) void {
        self.bias_ctrl.resetAdaptive();
    }

    pub fn beginForward(self: *StreamEngine) void {
        self.fwd_start_ns = timeline.nowNs();
        self.fwd_routes = 0;
        self.fwd_hits = 0;
        self.fwd_fill_bytes = 0;
        self.fwd_fill_ns = 0;
        self.fwd_rows = 0;
    }

    pub fn finishForward(self: *StreamEngine) void {
        const wall_ns = timeline.nowNs() -| self.fwd_start_ns;
        expert_stats.shared().process.recordForward(.{
            .wall_ns = wall_ns,
            .routes = self.fwd_routes,
            .hits = self.fwd_hits,
            .fill_bytes = self.fwd_fill_bytes,
            .fill_ns = self.fwd_fill_ns,
            .ssd_read_bytes = self.fwd_fill_bytes,
        });
        // `--expert-cache-bias auto`: feed decode-width hit accounting and walk the target mean strictly
        // inside `[verylow, high]`; `BiasController` suppresses warmup and wide prefill chunks automatically.
        if (self.fwd_routes > 0) {
            if (self.bias_ctrl.onDecodeForward(self.fwd_rows, self.fwd_hits, self.fwd_routes)) |new_target| {
                const ema = if (self.bias_ctrl.adaptive) |ad| ad.ema * 100.0 else 0.0;
                log.info("[mistral5-stream] bias adaptive: target mean {d:.2} (hits EMA {d:.1}%)\n", .{ new_target, ema });
            }
        }
    }

    pub fn stats(self: *const StreamEngine) StatsSnapshot {
        return .{
            .routes = self.total_routes,
            .hits = self.total_hits,
            .misses = self.total_misses,
            .evictions = self.total_evictions,
            .fill_bytes = self.total_fill_bytes,
            .fill_ns = self.total_fill_ns,
        };
    }

    fn recordSpecHit(self: *StreamEngine, lc: *LayerCache, count: usize) void {
        lc.hits_total += count;
        self.fwd_routes += count;
        self.fwd_hits += count;
        self.total_routes += count;
        self.total_hits += count;
        self.total_waves += 1;
        self.spec_hits += 1;
    }

    fn confirmSpec(self: *StreamEngine, lc: *LayerCache, ids: []const u32, allow_sentinel: bool) bool {
        // Validate the entire route before touching LRU. A redo resolves it exactly once.
        for (ids) |raw_e| {
            const local = (LocalExpertId.decodeRoute(raw_e, self.num_experts, allow_sentinel) catch return false) orelse continue;
            const slot = lc.slotOf(local);
            if (slot == .inactive or !cache_mod.specPickHeld(&lc.spec_host, local.asU16(), slot.asU16())) return false;
        }
        var seen: [512]bool = @splat(false);
        var count: usize = 0;
        for (ids) |raw_e| {
            const local = (LocalExpertId.decodeRoute(raw_e, self.num_experts, allow_sentinel) catch unreachable) orelse continue;
            if (seen[local.index()]) continue;
            seen[local.index()] = true;
            lc.cache.touchHit(lc.specSlotOf(local).asU16());
            count += 1;
        }
        lc.prefer_early = false;
        self.recordSpecHit(lc, count);
        return true;
    }

    pub const HostRoutes = struct {
        ids: []u32,
        weights: Arr,
    };

    pub const PendingRoutes = struct {
        ids: Arr,
        weights: Arr,
        t: usize,
        topk: usize,
    };

    /// Frees a `beginRouteHost` result that never reached `finishRouteHost`.
    pub fn freePendingRoutes(pending: *PendingRoutes) void {
        api.free(pending.ids);
        api.free(pending.weights);
        pending.* = .{ .ids = api.none, .weights = api.none, .t = 0, .topk = 0 };
    }

    /// Frees a `finishRouteHost` result after its expert wave has been queued.
    pub fn freeHostRoutes(self: *StreamEngine, routes: *HostRoutes) void {
        api.free(routes.weights);
        if (routes.ids.len != 0) self.allocator.free(routes.ids);
        routes.* = .{ .ids = &.{}, .weights = api.none };
    }

    /// Whether this layer should route before the caller queues latent/shared work, overlapping router
    /// readback and any SSD fill with that GPU work. Unbiased narrow decode keeps the speculative
    /// slot-map path until a miss marks the layer miss-heavy; cache-biased decode never speculates,
    /// so it also routes early.
    pub fn earlyRoutes(self: *const StreamEngine, moe_idx: usize, rows: usize, top_k: usize) bool {
        if (moe_idx >= self.layers.len) return false;
        const lc = &self.layers[moe_idx];
        if (lc.spec_ready >= self.num_experts) return false;
        if (rows > 7 or !self.route_spec or lc.spec_ready < top_k or self.layerBiasForRows(moe_idx, rows) > 0) return true;
        return lc.prefer_early;
    }

    /// Queues the router kernels without reading their ids, so the caller can queue latent/shared work
    /// behind them before `finishRouteHost` waits for the routes.
    pub fn beginRouteHost(self: *StreamEngine, moe_idx: usize, logits: Arr, bias: Arr, opts: moe_mod.RouteOpts) !PendingRoutes {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        const dims = api.getShape(logits);
        if (dims.len != 2 or dims[0] <= 0 or dims[1] != self.num_experts) return error.TensorShape;
        const t: usize = @intCast(dims[0]);
        const topk: usize = opts.top_k;
        if (topk == 0) return error.TensorShape;
        const lc = &self.layers[moe_idx];
        self.fwd_rows = t;
        if (t <= decode_bias_max_rows) self.sampleRouterGaps(moe_idx, lc, logits, bias, opts);
        self.applyBiasAuto();
        const eff_bias = self.layerBiasForRows(moe_idx, t);
        const routes = try self.routeTokens(lc, logits, bias, eff_bias, opts);
        return .{ .ids = routes[0], .weights = routes[1], .t = t, .topk = topk };
    }

    /// Reads the host ids queued by `beginRouteHost`, leaving the router's weights for the expert wave.
    pub fn finishRouteHost(self: *StreamEngine, pending: *PendingRoutes) !HostRoutes {
        try api.engine.waitWritten(pending.ids);
        const host = try api.data(u32, pending.ids);
        if (host.len != pending.t * pending.topk) return error.TensorShape;
        const ids = try self.allocator.dupe(u32, host);
        api.free(pending.ids);
        pending.ids = api.none;
        const weights = pending.weights;
        pending.weights = api.none;
        return .{ .ids = ids, .weights = weights };
    }

    /// Evaluates one streamed MoE layer's routed latent path (`router -> LRU fill -> expert GEMMs -> mixNorm`).
    /// Exact numerical parity with resident `mistral5_moe.routedLatent` across decode and prefill.
    pub fn routedLatent(
        self: *StreamEngine,
        moe_idx: usize,
        latent: Arr,
        logits: Arr,
        bias: Arr,
        norm: Arr,
        eps: f32,
        opts: moe_mod.RouteOpts,
    ) !Arr {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        const l_dims = api.getShape(latent);
        if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] != @as(c_int, @intCast(self.latent_dim)) or api.dtype(latent) != .bfloat16)
            return error.TensorShape;
        const t: usize = @intCast(l_dims[0]);
        const topk: usize = opts.top_k;
        const total_pairs = t * topk;

        if (!std.mem.eql(c_int, api.getShape(logits), &.{ l_dims[0], self.num_experts })) return error.TensorShape;
        const lc = &self.layers[moe_idx];
        self.fwd_rows = t;
        if (t <= decode_bias_max_rows) self.sampleRouterGaps(moe_idx, lc, logits, bias, opts);
        self.applyBiasAuto();
        const eff_bias = self.layerBiasForRows(moe_idx, t);
        const routes = try self.routeTokens(lc, logits, bias, eff_bias, opts);
        defer api.free(routes[0]);
        defer api.free(routes[1]);

        const dense_use_nax = self.layout == .dense and mxfp4_nax.isAvailable(t) and
            (self.latent_dim % 64 == 0) and (self.max_hidden_dim % 64 == 0);

        const full = lc.spec_ready == self.num_experts;
        const speculate = self.route_spec and eff_bias == 0 and lc.spec_ready >= topk and (full or t <= 7);
        const host_ids = if (speculate) blk: {
            // Separate the router writer from the speculative readers so only the former must retire on a hit.
            if (!full) try api.asyncEval(&routes);
            const local = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(lc.spec_map), api.core_mod.of(routes[0]), 0));
            defer api.free(local);
            const out = try self.singleWave(lc, latent, local, routes[1], norm, eps, opts.clamp_scale, dense_use_nax);
            if (full) {
                // Without readback count routed pairs, since distinct picks are unknown.
                self.recordSpecHit(lc, total_pairs);
                return out;
            }
            errdefer api.free(out);
            var spec_in_flight = false;
            errdefer if (spec_in_flight) {
                api.synchronize(api.stream()) catch {};
            };
            try api.asyncEval(&.{out});
            spec_in_flight = true;
            try api.engine.waitWritten(routes[0]);
            const ids = try api.data(u32, routes[0]);
            if (ids.len != total_pairs) return error.TensorShape;
            if (self.confirmSpec(lc, ids, false)) {
                spec_in_flight = false;
                return out;
            }
            // Even a clamped miss read a real slot. Retire all readers before any SSD overwrite.
            try api.eval(out);
            spec_in_flight = false;
            api.free(out);
            if (!lc.pinned) self.spec_redos += 1;
            break :blk ids;
        } else blk: {
            try api.eval(routes[0]);
            break :blk try api.data(u32, routes[0]);
        };
        if (host_ids.len != total_pairs) return error.TensorShape;
        return self.routedLatentFromHost(moe_idx, latent, host_ids, routes[1], norm, eps, opts);
    }

    /// Executes one streamed MoE layer from host routes already read by `finishRouteHost`; the caller's
    /// latent/shared GPU work may still be in flight while `resolveAndFillWave` reads the misses.
    pub fn routedLatentFromHost(
        self: *StreamEngine,
        moe_idx: usize,
        latent: Arr,
        host_ids: []const u32,
        weights: Arr,
        norm: Arr,
        eps: f32,
        opts: moe_mod.RouteOpts,
    ) !Arr {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        const l_dims = api.getShape(latent);
        if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] != @as(c_int, @intCast(self.latent_dim)) or api.dtype(latent) != .bfloat16)
            return error.TensorShape;
        const t: usize = @intCast(l_dims[0]);
        const latent_dim: c_int = l_dims[1];
        const topk: usize = opts.top_k;
        if (topk == 0 or topk > moe_mod.max_top_k) return error.TensorShape;
        const topk_i: c_int = @intCast(topk);
        const total_pairs = std.math.mul(usize, t, topk) catch return error.TensorShape;
        if (total_pairs > std.math.maxInt(c_int) or host_ids.len != total_pairs) return error.TensorShape;
        if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
        const w_dims = api.getShape(weights);
        if (api.dtype(weights) != .float32 or w_dims.len != 2 or w_dims[0] != l_dims[0] or w_dims[1] != topk_i)
            return error.TensorShape;
        const lc = &self.layers[moe_idx];
        self.fwd_rows = t;
        const dense_use_nax = self.layout == .dense and mxfp4_nax.isAvailable(t) and
            (self.latent_dim % 64 == 0) and (self.max_hidden_dim % 64 == 0);

        var cached_mask: [512]bool = @splat(false);
        var seen_mask: [512]bool = @splat(false);
        var unique_buf: [512]LocalExpertId = undefined;
        lc.cache.cachedMask(cached_mask[0..self.num_experts]);
        const unique_count = try collectLocalHitsFirst(
            host_ids,
            self.num_experts,
            cached_mask[0..self.num_experts],
            seen_mask[0..self.num_experts],
            unique_buf[0..self.num_experts],
            false,
        );
        const unique = unique_buf[0..unique_count];

        var hits: usize = 0;
        while (hits < unique_count and cached_mask[unique[hits].index()]) hits += 1;
        if (lc.pinned and hits != unique_count) return error.PinnedLayerMiss;
        // A full hit slab leaves no safe destination until its readers retire.
        const split = self.layout != .pair1 and hits > 0 and hits < @min(unique_count, lc.slots);
        if (!split and unique_count <= lc.slots and lc.slots >= topk) {
            _ = try self.resolveAndFillWave(moe_idx, unique, false);
            self.total_waves += 1;

            const remapped_host = try self.allocator.alloc(u32, total_pairs);
            defer self.allocator.free(remapped_host);
            for (host_ids, remapped_host) |raw_e, *dst| {
                const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, false)).?;
                const slot = lc.slotOf(local);
                std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                dst.* = slot.raw();
            }
            const remapped = try api.newData(remapped_host.ptr, &.{ @intCast(t), topk_i }, .uint32);
            defer api.free(remapped);

            return self.singleWave(lc, latent, remapped, weights, norm, eps, opts.clamp_scale, dense_use_nax);
        }

        if (lc.bank == .pair1) {
            // Preserve token count and rank positions so every wave selects the resident kernel path.
            const ids = try self.allocator.alloc(u32, total_pairs);
            defer self.allocator.free(ids);
            var sum = api.none;
            defer api.free(sum);
            var start: usize = 0;
            while (start < unique.len) : (start += lc.slots) {
                const wave = unique[start..@min(start + lc.slots, unique.len)];
                _ = try self.resolveAndFillWave(moe_idx, wave, false);
                self.total_waves += 1;
                remapPair1Wave(host_ids, wave, lc.cache.expert_to_slot, lc.slots, ids);
                const local = try api.newData(ids.ptr, &.{ @intCast(t), topk_i }, .uint32);
                defer api.free(local);
                const values = try pair1_moe.forwardPair1Moe(latent, local, weights, lc.bank.pair1.asBank(), topk_i);
                defer api.free(values);
                const next = if (start == 0) try api.retain(values) else try api.binary(.add, sum, values);
                api.free(sum);
                sum = next;
                // Retire all slab readers before the next wave replaces slots and their prefixes.
                if (start + lc.slots < unique.len) try api.eval(sum);
            }
            return moe_mod.mixNorm(sum, weights, norm, eps, latent_dim, 0);
        }

        // Multi-wave path: partition unique experts into waves of <= lc.slots (hits first in wave 0).
        const scratch = try self.allocator.alloc(u32, 3 * total_pairs);
        defer self.allocator.free(scratch);
        const inv_perm = scratch[0..total_pairs];
        const wave_tokens = scratch[total_pairs .. 2 * total_pairs];
        const wave_slots: []CacheSlotId = @ptrCast(scratch[2 * total_pairs ..]);
        // Ragged pair projection only checks the weight shape. The final mix applies router weights once.
        const pair_shape = [_]c_int{ @intCast(total_pairs), 1 };
        const pair_weights = if (dense_use_nax) blk: {
            const ones = try self.allocator.alloc(f32, total_pairs);
            defer self.allocator.free(ones);
            @memset(ones, 1);
            break :blk try api.newData(ones.ptr, &pair_shape, .float32);
        } else if (self.layout == .ragged) try api.reshape(weights, &pair_shape) else api.none;
        defer api.free(pair_weights);

        const nax_rows: usize = @intCast(lossless.naxMinRows());
        const has_nax = @import("sushi_device").current().has(.matrix_g17);
        const ragged_want_sorted = self.layout == .ragged and lossless.needsSort(t, total_pairs, nax_rows);
        const dense_allow_mma = t >= @as(usize, @intCast(moe_mod.mma_min_rows));
        if (unique_count > lc.slots and unique_count < 2 * lc.slots and hits >= unique_count - lc.slots) {
            // Overflow split: run the first `overflow` hits as wave A, fill wave B (the rest of the
            // first block) while A computes, then after A retires reuse A's slots for the overflow
            // misses while B computes; no extra memory and output is bit-identical.
            const overflow = unique_count - lc.slots;
            const waves = [3][]const LocalExpertId{ unique[0..overflow], unique[overflow..lc.slots], unique[lc.slots..unique_count] };
            var ov_wave_outs: [3]Arr = @splat(api.none);
            defer for (ov_wave_outs) |w| api.free(w);
            var in_wave: [512]bool = @splat(false);
            var in_flight = false;
            errdefer if (in_flight) {
                api.synchronize(api.stream()) catch {};
            };
            var out_cursor: u32 = 0;
            for (waves, 0..) |wave_experts, wi| {
                if (wi == 1) _ = try self.resolveAndFillWavePinned(moe_idx, unique[0..lc.slots], &.{}, false);
                if (wi == 2) {
                    try api.engine.waitWritten(ov_wave_outs[0]);
                    _ = try self.resolveAndFillWavePinned(moe_idx, waves[2], waves[1], false);
                }
                self.total_waves += 1;
                for (wave_experts) |e| in_wave[e.index()] = true;
                defer for (wave_experts) |e| {
                    in_wave[e.index()] = false;
                };
                var p_count: usize = 0;
                for (host_ids, 0..) |raw_e, pair_idx| {
                    const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, false)).?;
                    if (!in_wave[local.index()]) continue;
                    const slot = lc.slotOf(local);
                    std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                    wave_tokens[p_count] = @intCast(pair_idx / topk);
                    wave_slots[p_count] = slot;
                    inv_perm[pair_idx] = out_cursor;
                    out_cursor += 1;
                    p_count += 1;
                }
                std.debug.assert(p_count > 0);
                ov_wave_outs[wi] = try self.runWave(
                    lc,
                    latent,
                    wave_tokens[0..p_count],
                    wave_slots[0..p_count],
                    pair_weights,
                    opts.clamp_scale,
                    dense_use_nax,
                    dense_allow_mma,
                    ragged_want_sorted,
                    has_nax,
                );
                if (wi < 2) {
                    try api.asyncEval(&.{ov_wave_outs[wi]});
                    in_flight = true;
                }
            }
            std.debug.assert(out_cursor == total_pairs);
            const stacked = try api.concat(&ov_wave_outs, 0);
            defer api.free(stacked);
            const inv_idx = try api.newData(inv_perm.ptr, &.{@intCast(total_pairs)}, .uint32);
            defer api.free(inv_idx);
            const pairs = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(stacked), api.core_mod.of(inv_idx), 0));
            defer api.free(pairs);
            return moe_mod.mixNorm(pairs, weights, norm, eps, latent_dim, topk_i);
        }
        const num_waves = (unique_count + lc.slots - 1) / lc.slots + @as(usize, @intFromBool(split));
        const wave_outs = try self.allocator.alloc(Arr, num_waves);
        @memset(wave_outs, api.none);
        defer {
            for (wave_outs) |w| api.free(w);
            self.allocator.free(wave_outs);
        }
        var in_wave: [512]bool = @splat(false);
        var out_cursor: u32 = 0;
        var hit_wave_in_flight = false;
        errdefer if (hit_wave_in_flight) {
            api.synchronize(api.stream()) catch {};
        };

        for (0..num_waves) |w| {
            const hit_wave = split and w == 0;
            const block = if (split) w -| 1 else w;
            const start = block * lc.slots;
            const end = @min(start + lc.slots, unique_count);
            const wave_experts = if (hit_wave) unique[0..hits] else if (split and w == 1) unique[hits..end] else unique[start..end];
            // Resolve the whole first block together, pinning every in-flight hit during admission.
            if (!hit_wave) _ = try self.resolveAndFillWave(moe_idx, unique[start..end], false);
            self.total_waves += 1;

            for (wave_experts) |e| in_wave[e.index()] = true;
            defer for (wave_experts) |e| {
                in_wave[e.index()] = false;
            };

            var p_count: usize = 0;
            for (host_ids, 0..) |raw_e, pair_idx| {
                const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, false)).?;
                if (!in_wave[local.index()]) continue;
                const slot = lc.slotOf(local);
                std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                wave_tokens[p_count] = @intCast(pair_idx / topk);
                wave_slots[p_count] = slot;
                inv_perm[pair_idx] = out_cursor;
                out_cursor += 1;
                p_count += 1;
            }
            std.debug.assert(p_count > 0);

            wave_outs[w] = try self.runWave(
                lc,
                latent,
                wave_tokens[0..p_count],
                wave_slots[0..p_count],
                pair_weights,
                opts.clamp_scale,
                dense_use_nax,
                dense_allow_mma,
                ragged_want_sorted,
                has_nax,
            );
            if (hit_wave) {
                try api.asyncEval(&.{wave_outs[w]});
                hit_wave_in_flight = true;
            } else if (w + 1 < num_waves) {
                // The next block can reuse any slot, including those read by the hit wave.
                try api.eval(wave_outs[w]);
                hit_wave_in_flight = false;
            }
        }
        std.debug.assert(out_cursor == total_pairs);

        const stacked = if (num_waves == 1)
            try api.retain(wave_outs[0])
        else
            try api.concat(wave_outs, 0);
        defer api.free(stacked);

        const inv_idx = try api.newData(inv_perm.ptr, &.{@intCast(total_pairs)}, .uint32);
        defer api.free(inv_idx);
        const pairs = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(stacked), api.core_mod.of(inv_idx), 0));
        defer api.free(pairs);
        return moe_mod.mixNorm(pairs, weights, norm, eps, latent_dim, topk_i);
    }

    /// Evaluates a local top-k subset of routed experts for TP, returning the weighted FP32 `[T, latent_dim]`
    /// partial sum prior to AllReduce and `mixNormRotated`. Caller supplies deterministic `(local_ids, local_weights)`.
    pub fn routedLatentPartial(
        self: *StreamEngine,
        moe_idx: usize,
        latent: Arr,
        local_ids: Arr,
        local_weights: Arr,
        clamp_scale: f32,
    ) !Arr {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        const l_dims = api.getShape(latent);
        const id_dims = api.getShape(local_ids);
        if (l_dims.len != 2 or id_dims.len != 2 or l_dims[0] <= 0 or l_dims[0] != id_dims[0] or
            l_dims[1] != @as(c_int, @intCast(self.latent_dim)) or api.dtype(latent) != .bfloat16)
            return error.TensorShape;
        const t: usize = @intCast(l_dims[0]);
        const topk_i: c_int = id_dims[1];
        if (topk_i <= 0) return error.TensorShape;
        const topk: usize = @intCast(topk_i);
        const total_pairs = t * topk;

        const lc = &self.layers[moe_idx];
        self.fwd_rows = t;

        const dense_use_nax = self.layout == .dense and mxfp4_nax.isAvailable(t) and
            (self.latent_dim % 64 == 0) and (self.max_hidden_dim % 64 == 0);

        const full = lc.spec_ready == self.num_experts;
        const speculate = self.route_spec and lc.spec_ready >= topk and (full or t <= 7);
        const host_ids = if (speculate) blk: {
            if (!full) try api.asyncEval(&.{ local_ids, local_weights });
            const local = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(lc.spec_map), api.core_mod.of(local_ids), 0));
            defer api.free(local);
            const out = try self.singleWavePartial(lc, latent, local, local_weights, clamp_scale, dense_use_nax);
            if (full) {
                self.recordSpecHit(lc, total_pairs);
                return out;
            }
            errdefer api.free(out);
            var spec_in_flight = false;
            errdefer if (spec_in_flight) {
                api.synchronize(api.stream()) catch {};
            };
            try api.asyncEval(&.{out});
            spec_in_flight = true;
            try api.engine.waitWritten(local_ids);
            const ids = try api.data(u32, local_ids);
            if (ids.len != total_pairs) return error.TensorShape;
            if (self.confirmSpec(lc, ids, true)) {
                spec_in_flight = false;
                return out;
            }
            try api.eval(out);
            spec_in_flight = false;
            api.free(out);
            if (!lc.pinned) self.spec_redos += 1;
            break :blk ids;
        } else blk: {
            try api.eval(local_ids);
            break :blk try api.data(u32, local_ids);
        };
        if (host_ids.len != total_pairs) return error.TensorShape;

        var cached_mask: [512]bool = @splat(false);
        var seen_mask: [512]bool = @splat(false);
        var unique_buf: [512]LocalExpertId = undefined;
        lc.cache.cachedMask(cached_mask[0..self.num_experts]);
        const unique_count = try collectLocalHitsFirst(
            host_ids,
            self.num_experts,
            cached_mask[0..self.num_experts],
            seen_mask[0..self.num_experts],
            unique_buf[0..self.num_experts],
            true,
        );
        if (unique_count == 0) {
            return api.zeros(&.{ @intCast(t), @intCast(self.latent_dim) }, .float32);
        }
        const unique = unique_buf[0..unique_count];

        var hits: usize = 0;
        while (hits < unique_count and cached_mask[unique[hits].index()]) hits += 1;
        if (lc.pinned and hits != unique_count) return error.PinnedLayerMiss;
        const split = self.layout != .pair1 and hits > 0 and hits < @min(unique_count, lc.slots);
        if (!split and unique_count <= lc.slots and lc.slots >= topk) {
            _ = try self.resolveAndFillWave(moe_idx, unique, false);
            self.total_waves += 1;

            const remapped_host = try self.allocator.alloc(u32, total_pairs);
            defer self.allocator.free(remapped_host);
            for (host_ids, remapped_host) |raw_e, *dst| {
                const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, true)) orelse {
                    dst.* = CacheSlotId.inactive.toGpuU32(lc.slots);
                    continue;
                };
                const slot = lc.slotOf(local);
                std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                dst.* = slot.raw();
            }
            const remapped = try api.newData(remapped_host.ptr, &.{ @intCast(t), topk_i }, .uint32);
            defer api.free(remapped);

            return self.singleWavePartial(lc, latent, remapped, local_weights, clamp_scale, dense_use_nax);
        }

        if (lc.bank == .pair1) {
            const ids = try self.allocator.alloc(u32, total_pairs);
            defer self.allocator.free(ids);
            var sum = api.none;
            errdefer api.free(sum);
            var start: usize = 0;
            while (start < unique.len) : (start += lc.slots) {
                const wave = unique[start..@min(start + lc.slots, unique.len)];
                _ = try self.resolveAndFillWave(moe_idx, wave, false);
                self.total_waves += 1;
                remapPair1Wave(host_ids, wave, lc.cache.expert_to_slot, lc.slots, ids);
                const local = try api.newData(ids.ptr, &.{ @intCast(t), topk_i }, .uint32);
                defer api.free(local);
                const values = try pair1_moe.forwardPair1Moe(latent, local, local_weights, lc.bank.pair1.asBank(), topk_i);
                defer api.free(values);
                const next = if (start == 0) try api.retain(values) else try api.binary(.add, sum, values);
                api.free(sum);
                sum = next;
                if (start + lc.slots < unique.len) try api.eval(sum);
            }
            return sum;
        }

        const num_waves = (unique_count + lc.slots - 1) / lc.slots + @as(usize, @intFromBool(split));
        const wave_outs = try self.allocator.alloc(Arr, num_waves);
        @memset(wave_outs, api.none);
        defer {
            for (wave_outs) |w| api.free(w);
            self.allocator.free(wave_outs);
        }
        const scratch = try self.allocator.alloc(u32, 3 * total_pairs);
        defer self.allocator.free(scratch);
        const inv_perm = scratch[0..total_pairs];
        @memset(inv_perm, std.math.maxInt(u32));
        const wave_tokens = scratch[total_pairs .. 2 * total_pairs];
        const wave_slots: []CacheSlotId = @ptrCast(scratch[2 * total_pairs ..]);
        const pair_shape = [_]c_int{ @intCast(total_pairs), 1 };
        const pair_weights = if (dense_use_nax) blk: {
            const ones = try self.allocator.alloc(f32, total_pairs);
            defer self.allocator.free(ones);
            @memset(ones, 1);
            break :blk try api.newData(ones.ptr, &pair_shape, .float32);
        } else if (self.layout == .ragged) try api.reshape(local_weights, &pair_shape) else api.none;
        defer api.free(pair_weights);

        const nax_rows: usize = @intCast(lossless.naxMinRows());
        const has_nax = @import("sushi_device").current().has(.matrix_g17);
        const ragged_want_sorted = self.layout == .ragged and lossless.needsSort(t, total_pairs, nax_rows);
        const dense_allow_mma = t >= @as(usize, @intCast(moe_mod.mma_min_rows));
        var in_wave: [512]bool = @splat(false);
        var out_cursor: u32 = 0;
        var hit_wave_in_flight = false;
        errdefer if (hit_wave_in_flight) {
            api.synchronize(api.stream()) catch {};
        };

        for (0..num_waves) |w| {
            const hit_wave = split and w == 0;
            const block = if (split) w -| 1 else w;
            const start = block * lc.slots;
            const end = @min(start + lc.slots, unique_count);
            const wave_experts = if (hit_wave) unique[0..hits] else if (split and w == 1) unique[hits..end] else unique[start..end];
            if (!hit_wave) _ = try self.resolveAndFillWave(moe_idx, unique[start..end], false);
            self.total_waves += 1;

            for (wave_experts) |e| in_wave[e.index()] = true;
            defer for (wave_experts) |e| {
                in_wave[e.index()] = false;
            };

            var p_count: usize = 0;
            for (host_ids, 0..) |raw_e, pair_idx| {
                const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, true)) orelse continue;
                if (!in_wave[local.index()]) continue;
                const slot = lc.slotOf(local);
                std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                wave_tokens[p_count] = @intCast(pair_idx / topk);
                wave_slots[p_count] = slot;
                inv_perm[pair_idx] = out_cursor;
                out_cursor += 1;
                p_count += 1;
            }
            std.debug.assert(p_count > 0);

            wave_outs[w] = try self.runWave(
                lc,
                latent,
                wave_tokens[0..p_count],
                wave_slots[0..p_count],
                pair_weights,
                clamp_scale,
                dense_use_nax,
                dense_allow_mma,
                ragged_want_sorted,
                has_nax,
            );
            if (hit_wave) {
                try api.asyncEval(&.{wave_outs[w]});
                hit_wave_in_flight = true;
            } else if (w + 1 < num_waves) {
                try api.eval(wave_outs[w]);
                hit_wave_in_flight = false;
            }
        }
        std.debug.assert(out_cursor <= total_pairs);
        const need_zero_row = out_cursor < total_pairs;
        if (need_zero_row) {
            for (inv_perm) |*idx| {
                if (idx.* == std.math.maxInt(u32)) idx.* = out_cursor;
            }
        }

        const base_stacked = if (num_waves == 1)
            try api.retain(wave_outs[0])
        else
            try api.concat(wave_outs, 0);
        defer api.free(base_stacked);

        const stacked = if (need_zero_row) blk: {
            const z = try api.zeros(&.{ 1, @intCast(self.latent_dim) }, .float32);
            defer api.free(z);
            break :blk try api.concat(&.{ base_stacked, z }, 0);
        } else try api.retain(base_stacked);
        defer api.free(stacked);

        const inv_idx = try api.newData(inv_perm.ptr, &.{@intCast(total_pairs)}, .uint32);
        defer api.free(inv_idx);
        const pairs = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(stacked), api.core_mod.of(inv_idx), 0));
        defer api.free(pairs);
        return mxfp4_nax.mixPairs(lossless.specs[5], pairs, local_weights);
    }

    pub const GroupedChunk = struct {
        latent: Arr,
        host_ids: []const u32,
        weights: Arr,
    };

    fn evalActive(arrs: []const Arr) !void {
        var batch: [16]Arr = undefined;
        var n: usize = 0;
        for (arrs) |a| {
            if (a.ctx == null) continue;
            batch[n] = a;
            n += 1;
            if (n == batch.len) {
                try api.evalAll(&batch);
                n = 0;
            }
        }
        if (n > 0) try api.evalAll(batch[0..n]);
    }

    fn asyncEvalActive(arrs: []const Arr) !void {
        var batch: [16]Arr = undefined;
        var n: usize = 0;
        for (arrs) |a| {
            if (a.ctx == null) continue;
            batch[n] = a;
            n += 1;
            if (n == batch.len) {
                try api.asyncEval(&batch);
                n = 0;
            }
        }
        if (n > 0) try api.asyncEval(batch[0..n]);
    }

    /// Wave-major grouped routed latent execution across `chunks[0..K]` for one streamed MoE layer:
    /// unions unique routed experts across all `K` chunks (cached hits first), runs the outer `lc.slots`
    /// wave loop ONCE per layer, and reduces every wave immediately into per-chunk FP32 `out_sums[k]`
    /// (`[len_k, latent_dim]`) prior to `mixNormRotated(..., topk=0)`. Uses zero extra slab RAM and
    /// supports `.pair1`, `.ragged`, and `.dense`.
    pub fn routedLatentGrouped(
        self: *StreamEngine,
        moe_idx: usize,
        chunks: []const GroupedChunk,
        clamp_scale: f32,
        out_sums: []Arr,
    ) !void {
        if (moe_idx >= self.layers.len) return error.InvalidGeometry;
        if (chunks.len == 0 or chunks.len != out_sums.len) return error.TensorShape;
        @memset(out_sums, api.none);
        errdefer freeAll(out_sums);

        const lat_c: c_int = @intCast(self.latent_dim);
        var topk: usize = 0;
        var total_t: usize = 0;
        var max_pairs: usize = 0;
        for (chunks, 0..) |ch, ci| {
            const l_dims = api.getShape(ch.latent);
            const w_dims = api.getShape(ch.weights);
            if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] != lat_c or api.dtype(ch.latent) != .bfloat16)
                return error.TensorShape;
            if (w_dims.len != 2 or w_dims[0] != l_dims[0] or w_dims[1] <= 0 or api.dtype(ch.weights) != .float32)
                return error.TensorShape;
            const t_k: usize = @intCast(l_dims[0]);
            const tk: usize = @intCast(w_dims[1]);
            if (ci == 0) topk = tk else if (tk != topk) return error.TensorShape;
            const pairs_k = t_k * topk;
            if (ch.host_ids.len != pairs_k) return error.TensorShape;
            total_t += t_k;
            max_pairs = @max(max_pairs, pairs_k);
        }
        const topk_i: c_int = @intCast(topk);
        const lc = &self.layers[moe_idx];
        self.fwd_rows = total_t;

        const id_slices = try self.allocator.alloc([]const u32, chunks.len);
        defer self.allocator.free(id_slices);
        for (chunks, id_slices) |ch, *dst| dst.* = ch.host_ids;

        var cached_mask: [512]bool = @splat(false);
        var seen_mask: [512]bool = @splat(false);
        var unique_buf: [512]LocalExpertId = undefined;
        lc.cache.cachedMask(cached_mask[0..self.num_experts]);
        const unique_count = try collectLocalGroupedHitsFirst(
            id_slices,
            self.num_experts,
            cached_mask[0..self.num_experts],
            seen_mask[0..self.num_experts],
            unique_buf[0..self.num_experts],
            false,
        );
        const unique = unique_buf[0..unique_count];

        var hits: usize = 0;
        while (hits < unique_count and cached_mask[unique[hits].index()]) hits += 1;
        if (lc.pinned and hits != unique_count) return error.PinnedLayerMiss;

        const dense_nax_geom = self.layout == .dense and (self.latent_dim % 64 == 0) and (self.max_hidden_dim % 64 == 0);
        const split = self.layout != .pair1 and hits > 0 and hits < @min(unique_count, lc.slots);

        // Single-wave fast path: every unique expert across all K chunks fits in `lc.slots` at once.
        if (!split and unique_count <= lc.slots and lc.slots >= topk) {
            _ = try self.resolveAndFillWave(moe_idx, unique, false);
            self.total_waves += 1;

            const remapped_host = try self.allocator.alloc(u32, max_pairs);
            defer self.allocator.free(remapped_host);
            for (chunks, 0..) |ch, k| {
                const t_k: usize = @intCast(api.getShape(ch.latent)[0]);
                const pairs_k = t_k * topk;
                for (ch.host_ids, remapped_host[0..pairs_k]) |raw_e, *dst| {
                    const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, false)).?;
                    const slot = lc.slotOf(local);
                    std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                    dst.* = slot.raw();
                }
                const remapped = try api.newData(remapped_host.ptr, &.{ @intCast(t_k), topk_i }, .uint32);
                defer api.free(remapped);
                const dense_use_nax = dense_nax_geom and mxfp4_nax.isAvailable(t_k);
                out_sums[k] = try self.singleWavePartial(lc, ch.latent, remapped, ch.weights, clamp_scale, dense_use_nax);
            }
            return;
        }

        // Multi-wave PAIR1: outer wave loop runs ONCE across all K chunks, reducing directly into FP32 `out_sums[k]`.
        if (lc.bank == .pair1) {
            const ids_buf = try self.allocator.alloc(u32, max_pairs);
            defer self.allocator.free(ids_buf);
            var start: usize = 0;
            while (start < unique.len) : (start += lc.slots) {
                const wave = unique[start..@min(start + lc.slots, unique.len)];
                _ = try self.resolveAndFillWave(moe_idx, wave, false);
                self.total_waves += 1;

                for (chunks, 0..) |ch, k| {
                    const t_k: usize = @intCast(api.getShape(ch.latent)[0]);
                    const pairs_k = t_k * topk;
                    const matched = remapPair1WaveCount(ch.host_ids, wave, lc.cache.expert_to_slot, lc.slots, ids_buf[0..pairs_k]);
                    if (matched == 0) continue;
                    const local = try api.newData(ids_buf.ptr, &.{ @intCast(t_k), topk_i }, .uint32);
                    defer api.free(local);
                    const values = try pair1_moe.forwardPair1Moe(ch.latent, local, ch.weights, lc.bank.pair1.asBank(), topk_i);
                    defer api.free(values);
                    const next = if (out_sums[k].ctx == null) try api.retain(values) else try api.binary(.add, out_sums[k], values);
                    api.free(out_sums[k]);
                    out_sums[k] = next;
                }
                // Retire ALL K chunks' slab readers before the next wave replaces slots and their prefixes.
                if (start + lc.slots < unique.len) try evalActive(out_sums);
            }
            for (chunks, 0..) |ch, k| {
                if (out_sums[k].ctx == null) {
                    out_sums[k] = try api.zeros(&.{ api.getShape(ch.latent)[0], lat_c }, .float32);
                }
            }
            return;
        }

        // Multi-wave `.ragged` / `.dense`: preserve `collectLocalGroupedHitsFirst` + split hit-wave,
        // execute all K chunks inside each resident wave, and immediately reduce each wave into per-chunk
        // FP32 `out_sums[k] [len_k, latent_dim]` so transient VRAM stays bounded (no cross-wave stacking).
        const num_waves = (unique_count + lc.slots - 1) / lc.slots + @as(usize, @intFromBool(split));
        const scratch = try self.allocator.alloc(u32, 3 * max_pairs);
        defer self.allocator.free(scratch);
        const gather_idx = scratch[0..max_pairs];
        const wave_tokens = scratch[max_pairs .. 2 * max_pairs];
        const wave_slots: []CacheSlotId = @ptrCast(scratch[2 * max_pairs ..]);

        var any_dense_nax = false;
        if (dense_nax_geom) {
            for (chunks) |ch| {
                if (mxfp4_nax.isAvailable(@intCast(api.getShape(ch.latent)[0]))) {
                    any_dense_nax = true;
                    break;
                }
            }
        }
        const dense_ones = if (any_dense_nax) blk: {
            const ones = try self.allocator.alloc(f32, max_pairs);
            defer self.allocator.free(ones);
            @memset(ones, 1);
            break :blk try api.newData(ones.ptr, &.{ @intCast(max_pairs), 1 }, .float32);
        } else api.none;
        defer api.free(dense_ones);

        const zero_row = try api.zeros(&.{ 1, lat_c }, .float32);
        defer api.free(zero_row);

        const nax_rows: usize = @intCast(lossless.naxMinRows());
        const has_nax = @import("sushi_device").current().has(.matrix_g17);
        var in_wave: [512]bool = @splat(false);
        var hit_wave_in_flight = false;
        errdefer if (hit_wave_in_flight) {
            api.synchronize(api.stream()) catch {};
        };

        for (0..num_waves) |w| {
            const hit_wave = split and w == 0;
            const block = if (split) w -| 1 else w;
            const start = block * lc.slots;
            const end = @min(start + lc.slots, unique_count);
            const wave_experts = if (hit_wave) unique[0..hits] else if (split and w == 1) unique[hits..end] else unique[start..end];
            // Resolve the whole first block together, pinning every in-flight hit during admission.
            if (!hit_wave) _ = try self.resolveAndFillWave(moe_idx, unique[start..end], false);
            self.total_waves += 1;

            for (wave_experts) |e| in_wave[e.index()] = true;
            defer for (wave_experts) |e| {
                in_wave[e.index()] = false;
            };

            for (chunks, 0..) |ch, k| {
                const t_k: usize = @intCast(api.getShape(ch.latent)[0]);
                const pairs_k = t_k * topk;
                var p_count: usize = 0;
                for (ch.host_ids, 0..) |raw_e, pair_idx| {
                    const local = (try LocalExpertId.decodeRoute(raw_e, self.num_experts, false)).?;
                    if (!in_wave[local.index()]) {
                        gather_idx[pair_idx] = std.math.maxInt(u32);
                        continue;
                    }
                    const slot = lc.slotOf(local);
                    std.debug.assert(slot != .inactive and lc.cache.ready[slot.index()]);
                    wave_tokens[p_count] = @intCast(pair_idx / topk);
                    wave_slots[p_count] = slot;
                    gather_idx[pair_idx] = @intCast(p_count);
                    p_count += 1;
                }
                if (p_count == 0) continue;

                const dense_use_nax = dense_nax_geom and mxfp4_nax.isAvailable(t_k);
                const dense_allow_mma = t_k >= @as(usize, @intCast(moe_mod.mma_min_rows));
                const ragged_want_sorted = self.layout == .ragged and lossless.needsSort(t_k, pairs_k, nax_rows);
                const pair_weights = if (dense_use_nax)
                    try api.retain(dense_ones)
                else if (self.layout == .ragged)
                    try api.reshape(ch.weights, &.{ @intCast(pairs_k), 1 })
                else
                    api.none;
                defer api.free(pair_weights);

                const wave_pairs = try self.runWave(
                    lc,
                    ch.latent,
                    wave_tokens[0..p_count],
                    wave_slots[0..p_count],
                    pair_weights,
                    clamp_scale,
                    dense_use_nax,
                    dense_allow_mma,
                    ragged_want_sorted,
                    has_nax,
                );
                defer api.free(wave_pairs);

                const wave_sum = blk: {
                    if (p_count == pairs_k) {
                        const idx_arr = try api.newData(gather_idx.ptr, &.{@intCast(pairs_k)}, .uint32);
                        defer api.free(idx_arr);
                        const gathered = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(wave_pairs), api.core_mod.of(idx_arr), 0));
                        defer api.free(gathered);
                        break :blk try mxfp4_nax.mixPairs(lossless.specs[5], gathered, ch.weights);
                    }
                    for (gather_idx[0..pairs_k]) |*gi| {
                        if (gi.* == std.math.maxInt(u32)) gi.* = @intCast(p_count);
                    }
                    const stacked = try api.concat(&.{ wave_pairs, zero_row }, 0);
                    defer api.free(stacked);
                    const idx_arr = try api.newData(gather_idx.ptr, &.{@intCast(pairs_k)}, .uint32);
                    defer api.free(idx_arr);
                    const gathered = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(stacked), api.core_mod.of(idx_arr), 0));
                    defer api.free(gathered);
                    break :blk try mxfp4_nax.mixPairs(lossless.specs[5], gathered, ch.weights);
                };
                defer api.free(wave_sum);

                const next = if (out_sums[k].ctx == null) try api.retain(wave_sum) else try api.binary(.add, out_sums[k], wave_sum);
                api.free(out_sums[k]);
                out_sums[k] = next;
            }

            if (hit_wave) {
                try asyncEvalActive(out_sums);
                hit_wave_in_flight = true;
            } else if (w + 1 < num_waves) {
                // Retire EVERY active chunk's readers (including hit_wave) before the next block can evict any slot.
                try evalActive(out_sums);
                hit_wave_in_flight = false;
            }
        }

        for (chunks, 0..) |ch, k| {
            if (out_sums[k].ctx == null) {
                out_sums[k] = try api.zeros(&.{ api.getShape(ch.latent)[0], lat_c }, .float32);
            }
        }
    }

    // Only bias selection keys at decode widths (`t <= decode_bias_max_rows`); wide prefill chunks stay exact.
    // Nano (`bias_on_score == true`) uploads packed `[T, 2*E]` (`[eff_bias, mult]`) via `fillPackedRows`;
    // Flash (`bias_on_score == false`) uploads shifted `[T, E]` via `fillLogitShiftBias` (zero GPU `add` dispatch).
    // The router still computes output weights strictly from the unbiased original logits.
    fn routeTokens(self: *StreamEngine, lc: *LayerCache, logits: Arr, bias: Arr, eff_bias: f32, opts: moe_mod.RouteOpts) ![2]Arr {
        if (!(eff_bias > 0)) return moe_mod.router(logits, bias, opts);
        if (!self.bias_ctrl.engaged_logged) {
            if (self.bias_ctrl.label) |label| {
                log.info("[mistral5-stream] expert-bias engaged: {s} (target mean={d:.2})\n", .{ label, self.effectiveTargetDelta() });
            } else {
                log.info("[mistral5-stream] expert-bias engaged: bias={d:.2}\n", .{self.effectiveTargetDelta()});
            }
            self.bias_ctrl.engaged_logged = true;
        }
        const n: usize = self.num_experts;
        if (n > 512 or !std.mem.eql(c_int, api.getShape(bias), &.{self.num_experts}) or api.dtype(bias) != .float32) {
            return error.TensorShape;
        }
        const t: usize = @intCast(api.getShape(logits)[0]);
        const width = if (opts.bias_on_score) 2 * n else n;
        const total = t * width;
        var stack_buf: [2048]f32 = undefined;
        const buf = if (total <= stack_buf.len) stack_buf[0..total] else try self.allocator.alloc(f32, total);
        defer if (total > stack_buf.len) self.allocator.free(buf);
        if (api.core_mod.dryOn()) {
            @memset(buf, 0);
        } else {
            const base_bias = try self.ensureRouterBiasHost(lc, bias);
            const map = lc.cache.expert_to_slot[0..n];
            var deltas_buf: [decode_bias_max_rows]f32 = undefined;
            const deltas = deltas_buf[0..t];
            self.bias_ctrl.rowDeltas(eff_bias, deltas);
            if (opts.bias_on_score) {
                expert_bias_math.fillPackedRows(map, base_bias, lc.router_bias_b0, deltas, buf);
            } else for (deltas, 0..) |delta, r| {
                expert_bias_math.fillLogitShiftBias(map, base_bias, delta, buf[r * n ..][0..n]);
            }
        }
        const row_bias = try api.newData(buf.ptr, &.{ @intCast(t), @intCast(width) }, .float32);
        defer api.free(row_bias);
        return moe_mod.router(logits, row_bias, opts);
    }

    fn singleWavePartial(_: *const StreamEngine, lc: *const LayerCache, latent: Arr, remapped: Arr, weights: Arr, clamp_scale: f32, dense_use_nax: bool) !Arr {
        const topk_i = api.getShape(remapped)[1];
        return switch (lc.bank) {
            .pair1 => |b| try pair1_moe.forwardPair1Moe(latent, remapped, weights, b.asBank(), topk_i),
            .ragged => |b| try lossless.forwardRagged(latent, remapped, weights, b.bank, clamp_scale),
            .dense => |b| if (dense_use_nax)
                try mxfp4_nax.forwardRoutedNax(latent, remapped, weights, b.w1, b.w1_scale, b.w2, b.w2_scale, clamp_scale)
            else blk: {
                const x = try api.astype(latent, .float32);
                defer api.free(x);
                const pairs = try moe_mod.expertPairs(x, b.w1, b.w1_scale, b.w2, b.w2_scale, remapped, @intCast(lc.slots), topk_i, clamp_scale);
                defer api.free(pairs);
                break :blk try mxfp4_nax.mixPairs(lossless.specs[5], pairs, weights);
            },
        };
    }

    fn singleWave(self: *const StreamEngine, lc: *const LayerCache, latent: Arr, remapped: Arr, weights: Arr, norm: Arr, eps: f32, clamp_scale: f32, dense_use_nax: bool) !Arr {
        const topk_i = api.getShape(remapped)[1];
        const latent_dim: c_int = @intCast(self.latent_dim);
        const values = switch (lc.bank) {
            .pair1 => |b| try pair1_moe.forwardPair1Moe(latent, remapped, weights, b.asBank(), topk_i),
            .ragged => |b| try lossless.forwardRagged(latent, remapped, weights, b.bank, clamp_scale),
            .dense => |b| if (dense_use_nax)
                try mxfp4_nax.forwardRoutedNax(latent, remapped, weights, b.w1, b.w1_scale, b.w2, b.w2_scale, clamp_scale)
            else blk: {
                const x = try api.astype(latent, .float32);
                defer api.free(x);
                break :blk try moe_mod.expertPairs(x, b.w1, b.w1_scale, b.w2, b.w2_scale, remapped, @intCast(lc.slots), topk_i, clamp_scale);
            },
        };
        defer api.free(values);
        return moe_mod.mixNorm(values, weights, norm, eps, latent_dim, if (self.layout != .dense or dense_use_nax) 0 else topk_i);
    }

    fn runWave(
        self: *StreamEngine,
        lc: *const LayerCache,
        latent: Arr,
        tokens: []const u32,
        slots: []const CacheSlotId,
        pair_weights: Arr,
        clamp_scale: f32,
        dense_use_nax: bool,
        dense_allow_mma: bool,
        ragged_want_sorted: bool,
        has_nax: bool,
    ) !Arr {
        const p = tokens.len;
        const tok_idx = try api.newData(tokens.ptr, &.{@intCast(p)}, .uint32);
        defer api.free(tok_idx);
        const wave_latent = api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(latent), api.core_mod.of(tok_idx), 0));
        defer api.free(wave_latent);

        switch (lc.bank) {
            .pair1 => unreachable,
            .dense => |b| {
                const raw_slots: []const u32 = @ptrCast(slots);
                const wave_ids = try api.newData(raw_slots.ptr, &.{ @intCast(p), 1 }, .uint32);
                defer api.free(wave_ids);
                if (dense_use_nax) {
                    const wave_w = try api.slice(pair_weights, &.{ 0, 0 }, &.{ @intCast(p), 1 }, &.{ 1, 1 });
                    defer api.free(wave_w);
                    return mxfp4_nax.forwardRoutedNax(wave_latent, wave_ids, wave_w, b.w1, b.w1_scale, b.w2, b.w2_scale, clamp_scale);
                }
                const x_f32 = try api.astype(wave_latent, .float32);
                defer api.free(x_f32);
                return moe_mod.expertPairsEx(x_f32, b.w1, b.w1_scale, b.w2, b.w2_scale, wave_ids, @intCast(lc.slots), 1, clamp_scale, dense_allow_mma);
            },
            .ragged => |b| {
                // Wave pair counts can cross the original token batch’s sort threshold in either direction.
                const nax_rows: usize = @intCast(lossless.naxMinRows());
                if (ragged_want_sorted and has_nax and p < nax_rows) return shortNaxPairs(wave_latent, slots, b.bank, clamp_scale);
                if (!ragged_want_sorted and p >= nax_rows) {
                    const max_chunk: usize = @min(@as(usize, 8), @max(@as(usize, 1), nax_rows - 1));
                    const n_chunks = (p + max_chunk - 1) / max_chunk;
                    const parts = try self.allocator.alloc(Arr, n_chunks);
                    @memset(parts, api.none);
                    defer {
                        freeAll(parts);
                        self.allocator.free(parts);
                    }
                    for (0..n_chunks) |ci| {
                        const lo = ci * max_chunk;
                        const hi = @min(lo + max_chunk, p);
                        const sub_x = try api.slice(wave_latent, &.{ @intCast(lo), 0 }, &.{ @intCast(hi), @intCast(self.latent_dim) }, &.{ 1, 1 });
                        defer api.free(sub_x);
                        parts[ci] = try runRaggedChunk(sub_x, slots[lo..hi], pair_weights, b.bank, clamp_scale);
                    }
                    return api.concat(parts, 0);
                }
                return runRaggedChunk(wave_latent, slots, pair_weights, b.bank, clamp_scale);
            },
        }
    }

    fn resolveAndFillWave(self: *StreamEngine, moe_idx: usize, wave_experts: []const LocalExpertId, comptime warming: bool) !u64 {
        return self.resolveAndFillWavePinned(moe_idx, wave_experts, &.{}, warming);
    }

    fn resolveAndFillWavePinned(self: *StreamEngine, moe_idx: usize, wave_experts: []const LocalExpertId, pinned: []const LocalExpertId, comptime warming: bool) !u64 {
        const lc = &self.layers[moe_idx];
        std.debug.assert(wave_experts.len <= lc.slots);
        try self.route_scratch.begin(self.allocator, wave_experts.len, self.num_experts);
        defer self.route_scratch.end();

        var raw_wave: [512]u16 = undefined;
        for (wave_experts, raw_wave[0..wave_experts.len]) |e, *dst| dst.* = e.asU16();
        var raw_pin: [512]u16 = undefined;
        for (pinned, raw_pin[0..pinned.len]) |e, *dst| dst.* = e.asU16();
        const res = try lc.cache.resolveIntoPinned(&self.route_scratch, raw_wave[0..wave_experts.len], raw_pin[0..pinned.len], false);
        std.debug.assert(!res.workspace);
        if (!warming) {
            lc.prefer_early = res.misses > 0;
            lc.hits_total += res.hits;
            lc.misses_total += res.misses;
            lc.evictions_total += res.evictions;
            self.fwd_routes += wave_experts.len;
            self.fwd_hits += res.hits;
            self.total_routes += wave_experts.len;
            self.total_hits += res.hits;
            self.total_misses += res.misses;
            self.total_evictions += res.evictions;
        }
        if (res.misses == 0) return 0;

        var miss_buf: [512]MissEntry = undefined;
        var n_miss: usize = 0;
        for (res.bindings) |b| {
            if (b.hit) continue;
            miss_buf[n_miss] = .{
                .expert = LocalExpertId.fromU16(b.expert),
                .slot = CacheSlotId.fromU16(b.slot.?),
            };
            n_miss += 1;
        }
        defer lc.refreshSpec();
        errdefer lc.cache.invalidateUnready();
        const t0 = timeline.nowNs();
        const bytes = try self.fillMisses(moe_idx, miss_buf[0..n_miss], warming);
        const dur_ns = timeline.nowNs() -| t0;
        for (miss_buf[0..n_miss]) |m_entry| lc.cache.markReady(m_entry.slot.asU16());
        if (warming) return bytes;
        self.fwd_fill_bytes += bytes;
        self.fwd_fill_ns += dur_ns;
        self.total_fill_bytes += bytes;
        self.total_fill_ns += dur_ns;
        timeline.recordSlabWaitHits(@intCast(moe_idx), dur_ns, bytes, res.hits, res.misses);
        timeline.recordSsdSpan("m5_expert_fill", dur_ns, @intCast(moe_idx), bytes);
        return bytes;
    }

    fn fillMisses(self: *StreamEngine, moe_idx: usize, misses: []const MissEntry, comptime warming: bool) !u64 {
        const gov = ssd_io_governor.global();
        if (!warming) {
            gov.enterP0();
            gov.enterExpertRead();
        }
        defer if (!warming) {
            gov.exitExpertRead();
            gov.exitP0();
        };
        const lc = &self.layers[moe_idx];
        const slab_bytes = lc.slab.bytes();
        switch (lc.bank) {
            .pair1 => |b| {
                const ops = try self.allocator.alloc(expert_io.ReadOp, misses.len * 6);
                defer self.allocator.free(ops);
                return b.fill(slab_bytes, self.pair1_spans[moe_idx * self.num_experts ..][0..self.num_experts], misses, self.fds, &self.io_pool, ops);
            },
            .dense => |b| {
                const ops = try self.allocator.alloc(expert_io.ReadOp, misses.len * 4);
                defer self.allocator.free(ops);
                var n_ops: usize = 0;
                var total_bytes: u64 = 0;
                for (misses) |m_entry| {
                    const span = self.dense_spans[self.spanIndex(moe_idx, m_entry.expert)];
                    const s = m_entry.slot.index();
                    const parts = [_]struct { sp: FileSpan, off: usize, stride: usize }{
                        .{ .sp = span.w1, .off = b.off_w1, .stride = b.slot_w1 },
                        .{ .sp = span.ws1, .off = b.off_ws1, .stride = b.slot_ws1 },
                        .{ .sp = span.w2, .off = b.off_w2, .stride = b.slot_w2 },
                        .{ .sp = span.ws2, .off = b.off_ws2, .stride = b.slot_ws2 },
                    };
                    for (parts) |p| {
                        const dst = slab_bytes[p.off + s * p.stride ..][0..@intCast(p.sp.len)];
                        ops[n_ops] = .{ .fd = self.fds[p.sp.file_idx], .offset = p.sp.offset, .dst = dst };
                        n_ops += 1;
                        total_bytes += p.sp.len;
                    }
                }
                sortReadOps(ops[0..n_ops]);
                try self.io_pool.readBatch(ops[0..n_ops]);
                return total_bytes;
            },
            .ragged => |b| {
                // Chunk ragged misses so all parallel reads fit inside `self.ragged_bounce`.
                // Weights read straight into their slot slabs; only the small scale regions use bounce.
                const chunk_max: usize = 128;
                var total_bytes: u64 = 0;
                var i: usize = 0;
                var ops: [chunk_max * 4]expert_io.ReadOp = undefined;
                var bounce_offs: [chunk_max]usize = undefined;
                var ws1_runs: [chunk_max]ScaleRun = undefined;
                var ws2_runs: [chunk_max]ScaleRun = undefined;
                const expert_h_slice = std.mem.bytesAsSlice(u32, slab_bytes[b.off_expert_h..][0 .. @as(usize, lc.slots) * 4]);
                const l_dim: usize = self.latent_dim;

                while (i < misses.len) {
                    var chunk_end = i;
                    var bounce_pos: usize = 0;
                    while (chunk_end < misses.len) {
                        const ci = chunk_end - i;
                        if (ci >= chunk_max) break;
                        const span = self.ragged_spans[self.spanIndex(moe_idx, misses[chunk_end].expert)];
                        const r1: ScaleRun = if (span.h == 0) .{ .lo = 0, .len = 0 } else try raggedScaleRun(span.ws1);
                        const r2: ScaleRun = if (span.h == 0) .{ .lo = 0, .len = 0 } else try raggedScaleRun(span.ws2);
                        const need = std.math.add(usize, @as(usize, r1.len), @as(usize, r2.len)) catch return error.InvalidScale;
                        if (need > self.ragged_bounce.len -| bounce_pos and chunk_end > i) break;
                        if (need > self.ragged_bounce.len -| bounce_pos) {
                            // Grow bounce if a single expert somehow exceeded initial cap.
                            const grown = try self.allocator.realloc(self.ragged_bounce, need);
                            self.ragged_bounce = grown;
                        }
                        bounce_offs[ci] = bounce_pos;
                        ws1_runs[ci] = r1;
                        ws2_runs[ci] = r2;
                        bounce_pos += need;
                        chunk_end += 1;
                    }

                    var n_ops: usize = 0;
                    for (misses[i..chunk_end], 0..) |m_entry, ci| {
                        const s = m_entry.slot.index();
                        const span = self.ragged_spans[self.spanIndex(moe_idx, m_entry.expert)];
                        const w1_dst = slab_bytes[b.off_w1 + s * b.slot_w1 ..][0..b.slot_w1];
                        const w2_dst = slab_bytes[b.off_w2 + s * b.slot_w2 ..][0..b.slot_w2];
                        if (span.h == 0) {
                            const ws1_dst = slab_bytes[b.off_ws1 + s * b.slot_ws1 ..][0..b.slot_ws1];
                            const ws2_dst = slab_bytes[b.off_ws2 + s * b.slot_ws2 ..][0..b.slot_ws2];
                            expert_h_slice[s] = 32;
                            @memset(w1_dst[0 .. 32 * (l_dim / 2)], 0);
                            @memset(ws1_dst[0 .. 32 * (l_dim / 32)], 127);
                            @memset(w2_dst[0 .. l_dim * 16], 0);
                            @memset(ws2_dst[0..l_dim], 127);
                            continue;
                        }
                        if (span.w1_len > w1_dst.len or span.w2_len > w2_dst.len) return error.InvalidWeightShape;
                        if (span.w1_len > 0) {
                            ops[n_ops] = .{ .fd = self.fds[span.file_idx], .offset = span.start + span.w1_rel, .dst = w1_dst[0..span.w1_len] };
                            n_ops += 1;
                            total_bytes += span.w1_len;
                        }
                        if (span.w2_len > 0) {
                            ops[n_ops] = .{ .fd = self.fds[span.file_idx], .offset = span.start + span.w2_rel, .dst = w2_dst[0..span.w2_len] };
                            n_ops += 1;
                            total_bytes += span.w2_len;
                        }
                        const r1 = ws1_runs[ci];
                        if (r1.len > 0) {
                            ops[n_ops] = .{ .fd = self.fds[span.file_idx], .offset = span.start + r1.lo, .dst = self.ragged_bounce[bounce_offs[ci]..][0..r1.len] };
                            n_ops += 1;
                            total_bytes += r1.len;
                        }
                        const r2 = ws2_runs[ci];
                        if (r2.len > 0) {
                            ops[n_ops] = .{ .fd = self.fds[span.file_idx], .offset = span.start + r2.lo, .dst = self.ragged_bounce[bounce_offs[ci] + r1.len ..][0..r2.len] };
                            n_ops += 1;
                            total_bytes += r2.len;
                        }
                    }
                    if (n_ops > 0) {
                        sortReadOps(ops[0..n_ops]);
                        try self.io_pool.readBatch(ops[0..n_ops]);
                    }

                    // Losslessly decode Mode 0/1/2 scales into Mode-0 slot storage.
                    for (misses[i..chunk_end], 0..) |m_entry, ci| {
                        const s = m_entry.slot.index();
                        const span = self.ragged_spans[self.spanIndex(moe_idx, m_entry.expert)];
                        if (span.h == 0) continue;
                        const ws1_dst = slab_bytes[b.off_ws1 + s * b.slot_ws1 ..][0..b.slot_ws1];
                        const ws2_dst = slab_bytes[b.off_ws2 + s * b.slot_ws2 ..][0..b.slot_ws2];
                        expert_h_slice[s] = span.h;
                        const h: usize = span.h;
                        const r1 = ws1_runs[ci];
                        const r2 = ws2_runs[ci];
                        try unpackRaggedScaleRun(self.ragged_bounce[bounce_offs[ci]..][0..r1.len], span.ws1, r1.lo, h, l_dim / 32, ws1_dst);
                        try unpackRaggedScaleRun(self.ragged_bounce[bounce_offs[ci] + r1.len ..][0..r2.len], span.ws2, r2.lo, l_dim, h / 32, ws2_dst);
                    }
                    i = chunk_end;
                }
                return total_bytes;
            },
        }
    }
};

fn runRaggedChunk(x: Arr, slots: []const CacheSlotId, pair_weights: Arr, bank: lossless.RaggedBank, clamp_scale: f32) !Arr {
    const len: c_int = @intCast(slots.len);
    const raw_slots: []const u32 = @ptrCast(slots);
    const ids = try api.newData(raw_slots.ptr, &.{ len, 1 }, .uint32);
    defer api.free(ids);
    const w = try api.slice(pair_weights, &.{ 0, 0 }, &.{ len, 1 }, &.{ 1, 1 });
    defer api.free(w);
    return lossless.forwardRaggedPairs(x, ids, w, bank, clamp_scale);
}

fn checkExpertPart(p: anytype, expected_fd: std.c.fd_t, start_rel: u64, end_rel: u64) !void {
    if (p.fd != expected_fd or p.entry.offset < start_rel or p.entry.offset + p.entry.nbytes > end_rel)
        return error.InvalidExpertOffset;
}

// Resident G17 prefill quantizes both projections. Group the short wave on the
// host so it keeps that arithmetic without a sort dispatch or dummy pairs.
fn shortNaxPairs(x: Arr, slots: []const CacheSlotId, bank: lossless.RaggedBank, limit: f32) !Arr {
    const kernel = @import("mistral5_mlp.zig").kernel;
    const dims = api.getShape(x);
    const e = api.size(bank.expert_h);
    if (slots.len == 0 or slots.len >= @as(usize, @intCast(lossless.naxMinRows())) or dims.len != 2 or dims[0] != slots.len or api.dtype(x) != .bfloat16) return error.TensorShape;
    const rows = dims[0];
    const l = dims[1];
    if (e == 0 or e > 512 or l <= 0 or l > 2048 or @rem(l, 32) != 0 or !(limit > 0) or !std.math.isFinite(limit)) return error.TensorShape;
    if (bank.max_h < 32 or bank.max_h > 7168 or @rem(bank.max_h, 32) != 0) return error.TensorShape;
    for ([_]Arr{ bank.expert_h, bank.w1_offs16, bank.w2_offs16, bank.ws1_offs, bank.ws2_offs }) |a| {
        if (api.dtype(a) != .uint32 or api.size(a) != e) return error.TensorShape;
    }
    for ([_]Arr{ bank.w1_data, bank.w2_data }) |a| {
        if (api.dtype(a) != .uint8 or api.size(a) < e * @as(usize, @intCast(l)) * 16 or api.size(a) % 16 != 0) return error.TensorShape;
    }
    for ([_]lossless.Scales{ bank.ws1, bank.ws2 }) |s| {
        if (api.size(s.scale_mode) != e or api.size(s.lut) != 4 * e or api.size(s.row_off) != e or api.size(s.esc_off) != e + 1 or api.size(s.esc_idx) != api.size(s.esc_val)) return error.TensorShape;
        for ([_]Arr{ s.row_off, s.esc_off, s.esc_idx }) |a| {
            if (api.dtype(a) != .uint32) return error.TensorShape;
        }
        for ([_]Arr{ s.scale_mode, s.lut, s.raw, s.codes, s.row_base, s.esc_val }) |a| {
            if (api.dtype(a) != .uint8 or api.size(a) == 0) return error.TensorShape;
        }
    }

    var order: [63]u32 = undefined;
    var windows: [63][3]u32 = undefined;
    var count: usize = 0;
    var cursor: usize = 0;
    for (slots, 0..) |slot, i| {
        if (slot == .inactive or slot.raw() >= e) return error.ExpertOutOfRange;
        if (std.mem.indexOfScalar(CacheSlotId, slots[0..i], slot) != null) continue;
        const start = cursor;
        for (slots[i..], i..) |other, j| {
            if (other != slot) continue;
            order[cursor] = @intCast(j);
            cursor += 1;
        }
        windows[count] = .{ slot.raw(), @intCast(start), @intCast(cursor - start) };
        count += 1;
    }
    std.debug.assert(cursor == slots.len);
    const ids = try api.newData(&order, &.{ rows, 1 }, .uint32);
    defer api.free(ids);
    const win = try api.newData(&windows, &.{ @intCast(count), 3 }, .uint32);
    defer api.free(win);
    var quant: api.KernelConfig = .{ .grid = .{ rows * l, 1, 1 }, .group = .{ @min(rows * l, 256), 1, 1 } };
    try quant.addOutput(dims, .int8);
    try quant.addOutput(&.{ rows, @divExact(l, 32) }, .float32);
    var q = try api.launch2(try kernel(lossless.specs[3]), &.{x}, &quant);
    defer for (q) |a| api.free(a);
    inline for (.{ true, false }) |up| {
        const n: c_int = if (up) bank.max_h else l;
        const s = if (up) bank.ws1 else bank.ws2;
        var config = try lossless.naxGemmConfig(up, l, bank.max_h, n, n, rows, @intCast(count), 1, limit);
        const out = try api.launch3(try kernel(lossless.specs[1]), &.{
            bank.expert_h, if (up) bank.w1_data else bank.w2_data, if (up) bank.w1_offs16 else bank.w2_offs16, if (up) bank.ws1_offs else bank.ws2_offs,
            s.raw,         s.codes,                                s.scale_mode,                               s.lut,
            s.row_base,    s.row_off,                              s.esc_off,                                  s.esc_idx,
            s.esc_val,     q[0],                                   q[1],                                       ids,
            win,
        }, &config);
        if (up) {
            for (q) |a| api.free(a);
            q = .{ out[0], out[1] };
            api.free(out[2]);
        } else {
            api.free(out[0]);
            api.free(out[1]);
            return out[2];
        }
    }
}

const ScaleRun = struct { lo: u32, len: u32 };

fn raggedScaleRun(meta: RaggedScaleMeta) error{InvalidScale}!ScaleRun {
    var lo: u64 = meta.mode_rel;
    var hi: u64 = @as(u64, meta.mode_rel) + 1;
    const esc_idx_len: u64 = @as(u64, meta.esc_count) * 4;
    inline for (.{
        .{ @as(u64, meta.data_rel), @as(u64, meta.data_len) },
        .{ @as(u64, meta.aux_rel), @as(u64, meta.aux_len) },
        .{ @as(u64, meta.esc_idx_rel), esc_idx_len },
        .{ @as(u64, meta.esc_val_rel), @as(u64, meta.esc_count) },
    }) |p| {
        if (p[1] > 0) {
            lo = @min(lo, p[0]);
            hi = @max(hi, p[0] + p[1]);
        }
    }
    if (hi > std.math.maxInt(u32)) return error.InvalidScale;
    return .{ .lo = @intCast(lo), .len = @intCast(hi - lo) };
}

fn scaleRunSlice(run: []const u8, run_lo: u32, rel: u32, len: usize) error{InvalidScale}![]const u8 {
    if (len == 0) return &[_]u8{};
    if (rel < run_lo) return error.InvalidScale;
    const off: usize = @intCast(rel - run_lo);
    const end = std.math.add(usize, off, len) catch return error.InvalidScale;
    if (end > run.len) return error.InvalidScale;
    return run[off..end];
}

fn unpackRaggedScaleRun(run: []const u8, meta: RaggedScaleMeta, run_lo: u32, rows: usize, cols: usize, out: []u8) !void {
    const mode_slice = try scaleRunSlice(run, run_lo, meta.mode_rel, 1);
    if (mode_slice[0] != meta.mode) return error.InvalidScale;
    const esc_idx_len = std.math.mul(usize, @as(usize, meta.esc_count), 4) catch return error.InvalidScale;
    const data = try scaleRunSlice(run, run_lo, meta.data_rel, meta.data_len);
    const aux = try scaleRunSlice(run, run_lo, meta.aux_rel, meta.aux_len);
    const esc_idx = try scaleRunSlice(run, run_lo, meta.esc_idx_rel, esc_idx_len);
    const esc_val = try scaleRunSlice(run, run_lo, meta.esc_val_rel, meta.esc_count);
    try decodeRaggedScales(meta.mode, data, aux, esc_idx, esc_val, rows, cols, out);
}

fn inspectRaggedScale(
    src: *const store.Source,
    sublayer: u16,
    expert: GlobalExpertId,
    which: usize,
    expected_fd: std.c.fd_t,
    start_rel: u64,
    end_rel: u64,
) !RaggedScaleMeta {
    var buf: [192]u8 = undefined;
    const e_raw = expert.raw();
    const mode_p = src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.mode", .{ sublayer, e_raw, which })) orelse return error.MissingWeight;
    try checkExpertPart(mode_p, expected_fd, start_rel, end_rel);
    if (mode_p.entry.nbytes != 1) return error.InvalidScale;
    var meta: RaggedScaleMeta = .{ .mode_rel = @intCast(mode_p.entry.offset - start_rel) };

    if (src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale", .{ sublayer, e_raw, which }))) |raw_p| {
        try checkExpertPart(raw_p, expected_fd, start_rel, end_rel);
        meta.mode = 0;
        meta.data_rel = @intCast(raw_p.entry.offset - start_rel);
        meta.data_len = @intCast(raw_p.entry.nbytes);
        return meta;
    }

    if (src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.lut", .{ sublayer, e_raw, which }))) |lut_p| {
        try checkExpertPart(lut_p, expected_fd, start_rel, end_rel);
        meta.mode = 1;
        meta.aux_rel = @intCast(lut_p.entry.offset - start_rel);
        meta.aux_len = @intCast(lut_p.entry.nbytes);
    } else if (src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.row_base", .{ sublayer, e_raw, which }))) |row_p| {
        try checkExpertPart(row_p, expected_fd, start_rel, end_rel);
        meta.mode = 2;
        meta.aux_rel = @intCast(row_p.entry.offset - start_rel);
        meta.aux_len = @intCast(row_p.entry.nbytes);
    } else return error.MissingWeight;

    const codes_p = src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.codes", .{ sublayer, e_raw, which })) orelse return error.MissingWeight;
    const esc_idx_p = src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.esc_idx", .{ sublayer, e_raw, which })) orelse return error.MissingWeight;
    const esc_val_p = src.entries.get(try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w{d}.weight_scale.esc_val", .{ sublayer, e_raw, which })) orelse return error.MissingWeight;
    for ([_]*const @TypeOf(codes_p){ &codes_p, &esc_idx_p, &esc_val_p }) |p| try checkExpertPart(p.*, expected_fd, start_rel, end_rel);
    if (esc_idx_p.entry.nbytes != esc_val_p.entry.nbytes * 4) return error.InvalidScale;
    meta.data_rel = @intCast(codes_p.entry.offset - start_rel);
    meta.data_len = @intCast(codes_p.entry.nbytes);
    meta.esc_idx_rel = @intCast(esc_idx_p.entry.offset - start_rel);
    meta.esc_val_rel = @intCast(esc_val_p.entry.offset - start_rel);
    meta.esc_count = @intCast(esc_val_p.entry.nbytes);
    return meta;
}

const empty_scales: lossless.Scales = .{
    .raw = api.none,
    .codes = api.none,
    .scale_mode = api.none,
    .lut = api.none,
    .row_base = api.none,
    .row_off = api.none,
    .esc_off = api.none,
    .esc_idx = api.none,
    .esc_val = api.none,
};

fn finishLayerCache(
    cache: GroupCache,
    slots: u16,
    num_experts: u16,
    slab: *api.ExternalSlab,
    spec_offset: usize,
    bank: SlotBank,
    max_h: u32,
) !LayerCache {
    const gpu = std.mem.bytesAsSlice(u32, slab.bytes()[spec_offset..][0 .. (@as(usize, num_experts) + 1) * 4]);
    gpu[num_experts] = slots;
    return .{
        .cache = cache,
        .slots = slots,
        .spec_offset = spec_offset,
        .spec_map = try api.wrapExternalSlab(slab, spec_offset, &.{@as(c_int, num_experts) + 1}, .uint32),
        .slab = slab,
        .bank = bank,
        .max_h = max_h,
    };
}

fn initLayerCache(
    allocator: Allocator,
    layout: LayoutKind,
    slots: u16,
    num_experts: u16,
    latent_dim: u32,
    max_h: u32,
    strides: SlotLayout,
    policy: cache_mod.EvictionPolicy,
) !LayerCache {
    var cache = try GroupCache.initWithPolicy(allocator, slots, num_experts, policy);
    errdefer cache.deinit();

    if (layout == .pair1) {
        const total = strides.slabBytes(slots, num_experts);
        const slab = try api.allocExternalSlab(total);
        errdefer api.freeExternalSlab(slab);
        if (slab.allocated_bytes > total) return error.ExpertCacheTooSmall;
        var b = Pair1SlotBank{ .layout = strides, .slots = slots };
        errdefer b.deinit();
        b.reset(slab.bytes());
        for (&b.fields, 0..) |*field, col| {
            const len: c_int = @intCast(slots * strides.strides[col] / 2);
            field.* = try api.wrapExternalSlab(slab, strides.offset(slots, col), &.{len}, if (col % 3 == 0) .uint16 else .float16);
        }
        b.meta = try api.wrapExternalSlab(slab, strides.offset(slots, 6), &.{ slots, 3 }, .uint32);
        return finishLayerCache(cache, slots, num_experts, slab, strides.specOffset(slots), .{ .pair1 = b }, max_h);
    }

    const s_u: usize = slots;
    const l_u: usize = latent_dim;
    const h_u: usize = max_h;
    const slot_w1 = h_u * (l_u / 2);
    const slot_ws1 = h_u * (l_u / 32);
    const slot_w2 = l_u * (h_u / 2);
    const slot_ws2 = l_u * (h_u / 32);
    const s_i: c_int = @intCast(slots);
    var cur: SlabCursor = .{};

    if (layout == .dense) {
        const off_w1 = cur.next(s_u * slot_w1);
        const off_ws1 = cur.next(s_u * slot_ws1);
        const off_w2 = cur.next(s_u * slot_w2);
        const off_ws2 = cur.next(s_u * slot_ws2);
        const spec_offset = cur.pos;
        const slab = try api.allocExternalSlab(alignUp(spec_offset + (@as(usize, num_experts) + 1) * 4, page_align));
        errdefer api.freeExternalSlab(slab);
        @memset(slab.bytes(), 0);

        const h_i: c_int = @intCast(max_h);
        const l_i: c_int = @intCast(latent_dim);
        var b = DenseSlotBank{
            .off_w1 = off_w1,
            .off_ws1 = off_ws1,
            .off_w2 = off_w2,
            .off_ws2 = off_ws2,
            .slot_w1 = slot_w1,
            .slot_ws1 = slot_ws1,
            .slot_w2 = slot_w2,
            .slot_ws2 = slot_ws2,
        };
        errdefer b.deinit();
        b.w1 = try api.wrapExternalSlab(slab, off_w1, &.{ s_i, h_i, @divExact(l_i, 2) }, .uint8);
        b.w1_scale = try api.wrapExternalSlab(slab, off_ws1, &.{ s_i, h_i, @divExact(l_i, 32) }, .uint8);
        b.w2 = try api.wrapExternalSlab(slab, off_w2, &.{ s_i, l_i, @divExact(h_i, 2) }, .uint8);
        b.w2_scale = try api.wrapExternalSlab(slab, off_ws2, &.{ s_i, l_i, @divExact(h_i, 32) }, .uint8);
        return finishLayerCache(cache, slots, num_experts, slab, spec_offset, .{ .dense = b }, max_h);
    }

    // Compacted ragged slot bank (Mode 0 decoded scales in slab; fixed per-slot stride).
    const off_w1 = cur.next(s_u * slot_w1);
    const off_w2 = cur.next(s_u * slot_w2);
    const off_ws1 = cur.next(s_u * slot_ws1);
    const off_ws2 = cur.next(s_u * slot_ws2);
    const off_expert_h = cur.next(s_u * 4);
    const off_w1_offs = cur.next(s_u * 4);
    const off_w2_offs = cur.next(s_u * 4);
    const off_ws1_offs = cur.next(s_u * 4);
    const off_ws2_offs = cur.next(s_u * 4);
    const off_mode = cur.next(s_u);
    const off_lut = cur.next(s_u * 4);
    const off_row_off = cur.next(s_u * 4);
    const off_esc_off = cur.next((s_u + 1) * 4);
    const off_dummy_u32 = cur.next(4);
    const off_dummy_u8 = cur.next(16);
    const spec_offset = cur.pos;

    const slab = try api.allocExternalSlab(alignUp(spec_offset + (@as(usize, num_experts) + 1) * 4, page_align));
    errdefer api.freeExternalSlab(slab);
    const bytes = slab.bytes();
    @memset(bytes, 0);

    // Initialize fixed slot tables once.
    const expert_h_host = std.mem.bytesAsSlice(u32, bytes[off_expert_h..][0 .. s_u * 4]);
    const w1_offs_host = std.mem.bytesAsSlice(u32, bytes[off_w1_offs..][0 .. s_u * 4]);
    const w2_offs_host = std.mem.bytesAsSlice(u32, bytes[off_w2_offs..][0 .. s_u * 4]);
    const ws1_offs_host = std.mem.bytesAsSlice(u32, bytes[off_ws1_offs..][0 .. s_u * 4]);
    const ws2_offs_host = std.mem.bytesAsSlice(u32, bytes[off_ws2_offs..][0 .. s_u * 4]);
    for (0..s_u) |s| {
        expert_h_host[s] = 32;
        w1_offs_host[s] = @intCast(s * (slot_w1 / 16));
        w2_offs_host[s] = @intCast(s * (slot_w2 / 16));
        ws1_offs_host[s] = @intCast(s * slot_ws1);
        ws2_offs_host[s] = @intCast(s * slot_ws2);
    }

    var rb = RaggedSlotBank{
        .max_h = max_h,
        .off_w1 = off_w1,
        .off_w2 = off_w2,
        .off_ws1 = off_ws1,
        .off_ws2 = off_ws2,
        .off_expert_h = off_expert_h,
        .slot_w1 = slot_w1,
        .slot_w2 = slot_w2,
        .slot_ws1 = slot_ws1,
        .slot_ws2 = slot_ws2,
        .bank = .{
            .max_h = @intCast(max_h),
            .expert_h = api.none,
            .w1_data = api.none,
            .w2_data = api.none,
            .w1_offs16 = api.none,
            .w2_offs16 = api.none,
            .ws1_offs = api.none,
            .ws2_offs = api.none,
            .ws1 = empty_scales,
            .ws2 = empty_scales,
        },
        .initialized = true,
    };
    errdefer rb.deinit();

    rb.bank.expert_h = try api.wrapExternalSlab(slab, off_expert_h, &.{s_i}, .uint32);
    rb.bank.w1_data = try api.wrapExternalSlab(slab, off_w1, &.{ s_i, @intCast(slot_w1) }, .uint8);
    rb.bank.w2_data = try api.wrapExternalSlab(slab, off_w2, &.{ s_i, @intCast(slot_w2) }, .uint8);
    rb.bank.w1_offs16 = try api.wrapExternalSlab(slab, off_w1_offs, &.{s_i}, .uint32);
    rb.bank.w2_offs16 = try api.wrapExternalSlab(slab, off_w2_offs, &.{s_i}, .uint32);
    rb.bank.ws1_offs = try api.wrapExternalSlab(slab, off_ws1_offs, &.{s_i}, .uint32);
    rb.bank.ws2_offs = try api.wrapExternalSlab(slab, off_ws2_offs, &.{s_i}, .uint32);

    inline for (.{ .{ &rb.bank.ws1, off_ws1, s_u * slot_ws1 }, .{ &rb.bank.ws2, off_ws2, s_u * slot_ws2 } }) |pair| {
        pair[0].raw = try api.wrapExternalSlab(slab, pair[1], &.{@intCast(pair[2])}, .uint8);
        pair[0].codes = try api.wrapExternalSlab(slab, off_dummy_u8, &.{1}, .uint8);
        pair[0].scale_mode = try api.wrapExternalSlab(slab, off_mode, &.{s_i}, .uint8);
        pair[0].lut = try api.wrapExternalSlab(slab, off_lut, &.{ s_i, 4 }, .uint8);
        pair[0].row_base = try api.wrapExternalSlab(slab, off_dummy_u8, &.{1}, .uint8);
        pair[0].row_off = try api.wrapExternalSlab(slab, off_row_off, &.{s_i}, .uint32);
        pair[0].esc_off = try api.wrapExternalSlab(slab, off_esc_off, &.{s_i + 1}, .uint32);
        pair[0].esc_idx = try api.wrapExternalSlab(slab, off_dummy_u32, &.{1}, .uint32);
        pair[0].esc_val = try api.wrapExternalSlab(slab, off_dummy_u8, &.{1}, .uint8);
    }

    return finishLayerCache(cache, slots, num_experts, slab, spec_offset, .{ .ragged = rb }, max_h);
}

// ── Unit & Synthetic End-to-End Parity Tests ──

test "mistral5_stream: decodeRaggedScales matches Mode 0, Mode 1 LUT, and Mode 2 FoR with escapes" {
    const t = std.testing;
    // Mode 0: raw passthrough
    var out: [16]u8 = undefined;
    const raw_in = [_]u8{ 120, 121, 122, 123, 124, 125, 126, 127 };
    try decodeRaggedScales(0, &raw_in, &.{}, &.{}, &.{}, 2, 4, out[0..8]);
    try t.expectEqualSlices(u8, &raw_in, out[0..8]);

    // Mode 1: LUT [120, 127, 134, 0] + 2-bit codes + escapes at flat indices 0, 3, 7
    const lut = [_]u8{ 120, 127, 134, 0 };
    const m1_codes = [_]u8{ 0b11_10_01_11, 0b11_01_00_10 };
    const m1_esc_idx = [_]u32{ 0, 3, 7 };
    const m1_esc_val = [_]u8{ 254, 5, 131 };
    try decodeRaggedScales(1, &m1_codes, &lut, std.mem.sliceAsBytes(&m1_esc_idx), &m1_esc_val, 2, 4, out[0..8]);
    try t.expectEqualSlices(u8, &.{ 254, 127, 134, 5, 134, 120, 127, 131 }, out[0..8]);

    // Mode 2: Row FoR with cols=3 (non-multiple of 4 -> byte-padded rows) and escapes
    const row_base = [_]u8{ 0, 252 };
    const m2_codes = [_]u8{ 0b00_10_01_11, 0b00_01_00_11 };
    const m2_esc_idx = [_]u32{ 0, 3 };
    const m2_esc_val = [_]u8{ 200, 77 };
    try decodeRaggedScales(2, &m2_codes, &row_base, std.mem.sliceAsBytes(&m2_esc_idx), &m2_esc_val, 2, 3, out[0..6]);
    try t.expectEqualSlices(u8, &.{ 200, 1, 2, 77, 252, 253 }, out[0..6]);

    // Rejects unsorted / mismatched escape index
    const bad_idx = [_]u32{ 1, 3 };
    try expectError(error.InvalidScale, decodeRaggedScales(2, &m2_codes, &row_base, std.mem.sliceAsBytes(&bad_idx), &m2_esc_val, 2, 3, out[0..6]));
}

test "mistral5_stream: collectHitsFirst places cached experts before misses in deterministic order" {
    const t = std.testing;
    const ids = [_]u32{ 7, 2, 5, 2, 9, 1, 5, 7 };
    var cached: [16]bool = @splat(false);
    cached[2] = true;
    cached[1] = true;
    var seen: [16]bool = @splat(false);
    var out: [16]u16 = undefined;
    const n = try collectHitsFirst(&ids, 16, &cached, &seen, &out);
    try t.expectEqual(@as(usize, 5), n);
    // Hits first (2, 1), then misses in first-seen order (7, 5, 9).
    try t.expectEqualSlices(u16, &.{ 2, 1, 7, 5, 9 }, out[0..n]);
}

const SynthShard = struct {
    const Entry = struct {
        key: []const u8,
        dtype: []const u8,
        shape: []const usize,
        start: usize,
        end: usize,
    };

    allocator: Allocator,
    entries: std.ArrayList(Entry) = .empty,
    data: std.ArrayList(u8) = .empty,

    fn deinit(self: *SynthShard) void {
        for (self.entries.items) |e| {
            self.allocator.free(e.key);
            self.allocator.free(e.shape);
        }
        self.entries.deinit(self.allocator);
        self.data.deinit(self.allocator);
    }

    fn add(self: *SynthShard, key: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !void {
        const owned_key = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(owned_key);
        const owned_shape = try self.allocator.dupe(usize, shape);
        errdefer self.allocator.free(owned_shape);
        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const start = self.data.items.len;
        try self.data.appendSlice(self.allocator, bytes);
        const end = self.data.items.len;
        self.entries.appendAssumeCapacity(.{
            .key = owned_key,
            .dtype = dtype,
            .shape = owned_shape,
            .start = start,
            .end = end,
        });
    }

    fn write(self: *const SynthShard, io: std.Io, dir: std.Io.Dir, shard_name: []const u8) !void {
        const a = self.allocator;
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(a);
        var idx: std.ArrayList(u8) = .empty;
        defer idx.deinit(a);

        try hdr.append(a, '{');
        try idx.appendSlice(a, "{\"weight_map\":{");
        for (self.entries.items, 0..) |e, i| {
            if (i > 0) {
                try hdr.append(a, ',');
                try idx.append(a, ',');
            }
            try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.key, e.dtype });
            for (e.shape, 0..) |dim, di| {
                if (di > 0) try hdr.append(a, ',');
                try hdr.print(a, "{d}", .{dim});
            }
            try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ e.start, e.end });
            try idx.print(a, "\"{s}\":\"{s}\"", .{ e.key, shard_name });
        }
        try hdr.append(a, '}');
        try idx.appendSlice(a, "}}");

        var file_bytes: std.ArrayList(u8) = .empty;
        defer file_bytes.deinit(a);
        var hdr_len: [8]u8 = undefined;
        std.mem.writeInt(u64, &hdr_len, hdr.items.len, .little);
        try file_bytes.appendSlice(a, &hdr_len);
        try file_bytes.appendSlice(a, hdr.items);
        try file_bytes.appendSlice(a, self.data.items);
        try dir.writeFile(io, .{ .sub_path = shard_name, .data = file_bytes.items });
        try dir.writeFile(io, .{ .sub_path = store.index_name, .data = idx.items });
    }
};

fn synthConfig(num_experts: u32, top_k: u32, latent_dim: u32, hidden_dim: u32, ragged: bool) cfg.Config {
    var c = cfg.Config{
        .dim = latent_dim,
        .n_sublayers = 1,
        .n_blocks = 1,
        .head_dim = 256,
        .hidden_dim = hidden_dim,
        .n_heads = 4,
        .n_kv_heads = 1,
        .norm_eps = 1e-5,
        .vocab_size = 64,
        .max_pos = 1024,
        .clamp_scale = 16.0,
        .unemb_fp32 = true,
        .wide_res = .{},
        .gdp = .{},
        .dsa = .{},
        .moe = .{
            .num_experts = num_experts,
            .top_k = top_k,
            .expert_hidden_dim = hidden_dim,
            .latent_dim = latent_dim,
        },
        .mtp = null,
        .pack = if (ragged) .{} else null,
        .num_dsa_blocks = 1,
        .num_moe_blocks = 1,
    };
    c.layers_buf[0] = .{
        .block_idx = 0,
        .mixer = .full_attention,
        .ffn = .moe,
        .has_indexer = true,
        .mixer_sublayer = 0,
        .ffn_sublayer = 0,
    };
    return c;
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn maxAbsDiffBf16(a: Arr, b: Arr) !f32 {
    try api.eval(a);
    try api.eval(b);
    const da = try api.data(u16, a);
    const db = try api.data(u16, b);
    try std.testing.expectEqual(da.len, db.len);
    var worst: f32 = 0;
    for (da, db) |xa, xb| {
        const va = f32FromBf16(xa);
        const vb = f32FromBf16(xb);
        try std.testing.expect(std.math.isFinite(va) and std.math.isFinite(vb));
        worst = @max(worst, @abs(va - vb));
    }
    return worst;
}

const SynthInputs = struct {
    latent: Arr,
    logits: Arr,
    bias: Arr,
    norm: Arr,

    fn deinit(self: SynthInputs) void {
        freeAll(&.{ self.latent, self.logits, self.bias, self.norm });
    }
};

fn synthInputs(
    allocator: Allocator,
    rng: std.Random,
    t_rows: usize,
    latent_dim: usize,
    num_experts: usize,
    forced_top: ?[]const usize,
) !SynthInputs {
    const lat = try allocator.alloc(u16, t_rows * latent_dim);
    defer allocator.free(lat);
    for (lat) |*v| v.* = bf16FromF32(rng.float(f32) * 1.5 - 0.75);

    const log_v = try allocator.alloc(f32, t_rows * num_experts);
    defer allocator.free(log_v);
    for (log_v) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    if (forced_top) |top| {
        for (0..t_rows) |row| {
            for (top, 0..) |e, rank| {
                log_v[row * num_experts + e] = 10.0 - @as(f32, @floatFromInt(rank));
            }
        }
    }

    const bias_v = try allocator.alloc(f32, num_experts);
    defer allocator.free(bias_v);
    for (bias_v) |*v| v.* = rng.float(f32) * 0.2 - 0.1;

    const norm_v = try allocator.alloc(u16, latent_dim);
    defer allocator.free(norm_v);
    for (norm_v) |*v| v.* = bf16FromF32(0.75 + rng.float(f32) * 0.5);

    const latent = try api.newData(lat.ptr, &.{ @intCast(t_rows), @intCast(latent_dim) }, .bfloat16);
    errdefer api.free(latent);
    const logits = try api.newData(log_v.ptr, &.{ @intCast(t_rows), @intCast(num_experts) }, .float32);
    errdefer api.free(logits);
    const bias = try api.newData(bias_v.ptr, &.{@intCast(num_experts)}, .float32);
    errdefer api.free(bias);
    const norm = try api.newData(norm_v.ptr, &.{@intCast(latent_dim)}, .bfloat16);
    return .{ .latent = latent, .logits = logits, .bias = bias, .norm = norm };
}

fn encodeMode1Scale(allocator: Allocator, raw: []const u8, lut: [4]u8) !struct { codes: []u8, esc_idx: []u32, esc_val: []u8 } {
    const codes = try allocator.alloc(u8, (raw.len + 3) / 4);
    @memset(codes, 0);
    var esc_idx: std.ArrayList(u32) = .empty;
    var esc_val: std.ArrayList(u8) = .empty;
    for (raw, 0..) |v, i| {
        var code: u8 = 3;
        for (0..3) |ci| {
            if (lut[ci] == v) {
                code = @intCast(ci);
                break;
            }
        }
        codes[i >> 2] |= code << @intCast(2 * (i & 3));
        if (code == 3) {
            try esc_idx.append(allocator, @intCast(i));
            try esc_val.append(allocator, v);
        }
    }
    return .{
        .codes = codes,
        .esc_idx = try esc_idx.toOwnedSlice(allocator),
        .esc_val = try esc_val.toOwnedSlice(allocator),
    };
}

fn encodeMode2Scale(allocator: Allocator, raw: []const u8, rows: usize, cols: usize) !struct { row_base: []u8, codes: []u8, esc_idx: []u32, esc_val: []u8 } {
    const row_base = try allocator.alloc(u8, rows);
    const row_stride = (cols + 3) / 4;
    const codes = try allocator.alloc(u8, rows * row_stride);
    @memset(codes, 0);
    var esc_idx: std.ArrayList(u32) = .empty;
    var esc_val: std.ArrayList(u8) = .empty;
    for (0..rows) |r| {
        const base = raw[r * cols];
        row_base[r] = base;
        for (0..cols) |c| {
            const idx = r * cols + c;
            const v = raw[idx];
            const diff = v -% base;
            const code: u8 = if (diff < 3) diff else 3;
            codes[r * row_stride + (c >> 2)] |= code << @intCast(2 * (c & 3));
            if (code == 3) {
                try esc_idx.append(allocator, @intCast(idx));
                try esc_val.append(allocator, v);
            }
        }
    }
    return .{
        .row_base = row_base,
        .codes = codes,
        .esc_idx = try esc_idx.toOwnedSlice(allocator),
        .esc_val = try esc_val.toOwnedSlice(allocator),
    };
}

test "mistral5_stream: dense MXFP4 end-to-end parity vs resident under forced cache eviction (T=1, T=3, T=20)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const E: usize = 16;
    const L: usize = 64;
    const H: usize = 64;
    const top_k: usize = 4;
    const opts = moe_mod.RouteOpts{ .bias_on_score = true, .routed_scale = 2.5, .top_k = top_k, .clamp_scale = 16.0 };

    var prng = std.Random.DefaultPrng.init(0x5150_D3E5);
    const rng = prng.random();

    // Create synthetic dense MXFP4 checkpoint on disk AND stacked resident arrays in memory.
    var shard = SynthShard{ .allocator = allocator };
    defer shard.deinit();

    const all_w1 = try allocator.alloc(u8, E * H * (L / 2));
    defer allocator.free(all_w1);
    const all_ws1 = try allocator.alloc(u8, E * H * (L / 32));
    defer allocator.free(all_ws1);
    const all_w2 = try allocator.alloc(u8, E * L * (H / 2));
    defer allocator.free(all_w2);
    const all_ws2 = try allocator.alloc(u8, E * L * (H / 32));
    defer allocator.free(all_ws2);

    rng.bytes(all_w1);
    rng.bytes(all_w2);
    for (all_ws1) |*s| s.* = 124 + (rng.int(u8) % 5);
    for (all_ws2) |*s| s.* = 124 + (rng.int(u8) % 5);

    var key_buf: [128]u8 = undefined;
    for (0..E) |e| {
        const w1_slice = all_w1[e * H * (L / 2) ..][0 .. H * (L / 2)];
        const ws1_slice = all_ws1[e * H * (L / 32) ..][0 .. H * (L / 32)];
        const w2_slice = all_w2[e * L * (H / 2) ..][0 .. L * (H / 2)];
        const ws2_slice = all_ws2[e * L * (H / 32) ..][0 .. L * (H / 32)];
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight", .{e}), "U8", &.{ H, L / 2 }, w1_slice);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight_scale", .{e}), "U8", &.{ H, L / 32 }, ws1_slice);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight", .{e}), "U8", &.{ L, H / 2 }, w2_slice);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight_scale", .{e}), "U8", &.{ L, H / 32 }, ws2_slice);
    }
    try shard.write(io, tmp.dir, "dense-00001.safetensors");

    const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(model_dir);

    const res_w1 = try api.newData(all_w1.ptr, &.{ @intCast(E), @intCast(H), @intCast(L / 2) }, .uint8);
    defer api.free(res_w1);
    const res_ws1 = try api.newData(all_ws1.ptr, &.{ @intCast(E), @intCast(H), @intCast(L / 32) }, .uint8);
    defer api.free(res_ws1);
    const res_w2 = try api.newData(all_w2.ptr, &.{ @intCast(E), @intCast(L), @intCast(H / 2) }, .uint8);
    defer api.free(res_w2);
    const res_ws2 = try api.newData(all_ws2.ptr, &.{ @intCast(E), @intCast(L), @intCast(H / 32) }, .uint8);
    defer api.free(res_ws2);
    const res_bank = moe_mod.Bank{ .dense = .{ .w1 = res_w1, .w1_scale = res_ws1, .w2 = res_w2, .w2_scale = res_ws2 } };

    const c = synthConfig(E, top_k, L, H, false);
    for ([_]u16{ 4, 2, 10, E }) |cache_slots| {
        const engine = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
        defer engine.deinit();

        for (0..cache_slots) |e| try std.testing.expect(engine.layers[0].cache.expert_to_slot[e] >= 0);

        if (cache_slots == E) {
            engine.layers[0].cache.reset();
            engine.layers[0].refreshSpec();
            try engine.pinLayer(0);
            try std.testing.expectEqual(E, engine.layers[0].spec_ready);
            try std.testing.expect(engine.layers[0].pinned);
        }
        const cases = [_]struct { t: usize, forced: ?[]const usize }{
            .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
            .{ .t = 1, .forced = &.{ 0, 3, 7, 11 } },
            .{ .t = 1, .forced = &.{ 0, 3, 7, 11 } },
            .{ .t = 1, .forced = &.{ 2, 5, 9, 14 } },
            .{ .t = 3, .forced = null },
            .{ .t = 20, .forced = null },
        };
        for (cases, 0..) |tc, ci| {
            const inp = try synthInputs(allocator, rng, tc.t, L, E, tc.forced);
            defer inp.deinit();

            if (cache_slots == top_k and ci == 1) {
                try engine.pinLayer(0);
                try expectError(error.PinnedLayerMiss, engine.routedLatent(0, inp.latent, inp.logits, inp.bias, inp.norm, 1e-5, opts));
                engine.unpinLayer(0);
                try std.testing.expectEqual(0, engine.stats().evictions);
            }
            const misses_before = engine.stats().misses;
            engine.beginForward();
            const got = blk: {
                var rec = @import("../tensor/plan/plan_api.zig").Recorder.begin(allocator);
                defer rec.deinit();
                const check_reads = ci == 0 and cache_slots >= top_k;
                if (check_reads) try api.core_mod.beginRecording(.real, &rec);
                defer if (check_reads) api.core_mod.endRecording() catch {};
                const out = try engine.routedLatent(0, inp.latent, inp.logits, inp.bias, inp.norm, 1e-5, opts);
                errdefer api.free(out);
                if (check_reads) try std.testing.expectEqual(@as(u32, if (cache_slots == E) 0 else 1), api.core_mod.recordingReadbacks().all);
                break :blk out;
            };
            defer api.free(got);
            const ref = try moe_mod.routedLatent(inp.latent, inp.logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
            defer api.free(ref);
            const diff = try maxAbsDiffBf16(ref, got);
            engine.finishForward();

            try std.testing.expect(diff < 1e-4);
            if (cache_slots == top_k and ci <= 2) {
                try std.testing.expectEqual(@as(u64, if (ci == 2) 2 else 1), engine.spec_hits);
                try std.testing.expectEqual(@as(u64, if (ci == 0) 0 else 1), engine.spec_redos);
            }
            if (cache_slots == 4 and ci == 1) {
                try std.testing.expectEqual(@as(u64, 2), engine.fwd_hits);
                try std.testing.expectEqual(@as(u64, 3), engine.total_waves);
            }
            if (cache_slots == 4 and (ci == 0 or ci == 2)) {
                try std.testing.expectEqual(misses_before, engine.stats().misses);
            }
        }
        if (cache_slots == E) {
            try std.testing.expectEqual(cases.len, engine.spec_hits);
            try std.testing.expectEqual(0, engine.spec_redos);
            try std.testing.expectEqual(0, engine.stats().fill_bytes);
            try std.testing.expectEqual(0, engine.stats().evictions);
            engine.unpinLayer(0);
            try std.testing.expect(!engine.layers[0].pinned);
            continue;
        }
        if (cache_slots == top_k) {
            const inp = try synthInputs(allocator, rng, 1, L, E, null);
            defer inp.deinit();
            var scores: [E]f32 = undefined;
            for (&scores, engine.layers[0].cache.expert_to_slot) |*v, slot| v.* = if (slot >= 0) 0 else 0.5;
            const logits = try api.newData(&scores, &.{ 1, E }, .float32);
            defer api.free(logits);
            for ([_]f32{ 1.0, 0 }) |penalty| {
                engine.bias_ctrl.target_delta = penalty;
                engine.beginForward();
                const got = try engine.routedLatent(0, inp.latent, logits, inp.bias, inp.norm, 1e-5, opts);
                defer api.free(got);
                try api.eval(got);
                engine.finishForward();
                try std.testing.expectEqual(@as(u64, if (penalty > 0) top_k else 0), engine.fwd_hits);
                try std.testing.expectEqualSlices(c_int, &.{ 1, L }, api.getShape(got));
                if (penalty == 0) {
                    const ref = try moe_mod.routedLatent(inp.latent, logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
                    defer api.free(ref);
                    try api.eval(ref);
                    try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
                }
            }
        }
        const st = engine.stats();
        try std.testing.expect(st.evictions > 0);
        try std.testing.expect(st.fill_bytes > 0);
        try std.testing.expect(st.hits > 0);
        try std.testing.expect(st.misses > 0);
        if (cache_slots == 4 or cache_slots == 2 or cache_slots == 10) {
            const host_engine = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
            defer host_engine.deinit();
            for ([_]struct { t: usize, forced: ?[]const usize }{
                .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
                .{ .t = 1, .forced = &.{ 0, 3, 7, 11 } },
                .{ .t = 3, .forced = null },
                .{ .t = 20, .forced = null },
            }) |tc| {
                const inp = try synthInputs(allocator, rng, tc.t, L, E, tc.forced);
                defer inp.deinit();
                const want_early = tc.t > 7 or cache_slots < top_k or host_engine.layers[0].prefer_early;
                try std.testing.expectEqual(want_early, host_engine.earlyRoutes(0, tc.t, top_k));
                var pending = try host_engine.beginRouteHost(0, inp.logits, inp.bias, opts);
                defer StreamEngine.freePendingRoutes(&pending);
                try api.asyncEval(&.{ pending.ids, pending.weights });
                var routes = try host_engine.finishRouteHost(&pending);
                defer host_engine.freeHostRoutes(&routes);
                const got = try host_engine.routedLatentFromHost(0, inp.latent, routes.ids, routes.weights, inp.norm, 1e-5, opts);
                defer api.free(got);
                const ref = try moe_mod.routedLatent(inp.latent, inp.logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
                defer api.free(ref);
                try std.testing.expect(try maxAbsDiffBf16(ref, got) < 1e-4);
                try std.testing.expectEqual(tc.t > 7 or cache_slots < top_k or host_engine.layers[0].prefer_early, host_engine.earlyRoutes(0, tc.t, top_k));
            }
        }
    }
}

fn addSynthRaggedMatrix(
    allocator: Allocator,
    rng: std.Random,
    shard: *SynthShard,
    e: usize,
    which: usize,
    rows: usize,
    cols_in: usize,
    mode: u8,
) !void {
    var key_buf: [160]u8 = undefined;
    const w = try allocator.alloc(u8, rows * (cols_in / 2));
    defer allocator.free(w);
    rng.bytes(w);
    try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight", .{ e, which }), "U8", &.{ rows, cols_in / 2 }, w);
    try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.mode", .{ e, which }), "U8", &.{1}, &.{mode});

    const cols = cols_in / 32;
    const ws_raw = try allocator.alloc(u8, rows * cols);
    defer allocator.free(ws_raw);
    for (ws_raw) |*v| v.* = if (rng.int(u8) % 9 == 0) 131 else (125 + (rng.int(u8) % 3));
    if (mode == 0) {
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale", .{ e, which }), "U8", &.{ rows, cols }, ws_raw);
    } else if (mode == 1) {
        const lut = [4]u8{ 125, 126, 127, 0 };
        const enc = try encodeMode1Scale(allocator, ws_raw, lut);
        defer allocator.free(enc.codes);
        defer allocator.free(enc.esc_idx);
        defer allocator.free(enc.esc_val);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.lut", .{ e, which }), "U8", &.{4}, &lut);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.codes", .{ e, which }), "U8", &.{enc.codes.len}, enc.codes);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.esc_idx", .{ e, which }), "U32", &.{enc.esc_idx.len}, std.mem.sliceAsBytes(enc.esc_idx));
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.esc_val", .{ e, which }), "U8", &.{enc.esc_val.len}, enc.esc_val);
    } else {
        const enc = try encodeMode2Scale(allocator, ws_raw, rows, cols);
        defer allocator.free(enc.row_base);
        defer allocator.free(enc.codes);
        defer allocator.free(enc.esc_idx);
        defer allocator.free(enc.esc_val);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.row_base", .{ e, which }), "U8", &.{rows}, enc.row_base);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.codes", .{ e, which }), "U8", &.{ rows, (cols + 3) / 4 }, enc.codes);
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.esc_idx", .{ e, which }), "U32", &.{enc.esc_idx.len}, std.mem.sliceAsBytes(enc.esc_idx));
        try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w{d}.weight_scale.esc_val", .{ e, which }), "U8", &.{enc.esc_val.len}, enc.esc_val);
    }
}

test "mistral5_stream: compacted ragged MXFP4 parity vs resident (Mode 0/1/2, dead expert, T=1, T=3, T=12, T=20)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const E: usize = 16;
    const L: usize = 64;
    const max_H: usize = 128;
    const top_k: usize = 4;
    const opts = moe_mod.RouteOpts{ .bias_on_score = false, .routed_scale = 3.16, .top_k = top_k, .clamp_scale = 16.0 };

    // Mix dead (0) and varying live heights including 96 (cols=3 -> non-mul-4 Mode 2 padding!).
    const heights = [E]u32{ 0, 32, 64, 96, 128, 32, 96, 64, 128, 32, 64, 96, 128, 32, 64, 96 };
    var prng = std.Random.DefaultPrng.init(0x5150_A66D);
    const rng = prng.random();

    var shard = SynthShard{ .allocator = allocator };
    defer shard.deinit();

    var offsets: [E + 1]u64 = undefined;
    for (0..E) |e| {
        offsets[e] = shard.data.items.len;
        const h: usize = heights[e];
        const mode: u8 = if (h == 0) 0 else @intCast(e % 3);
        try addSynthRaggedMatrix(allocator, rng, &shard, e, 1, h, L, mode);
        try addSynthRaggedMatrix(allocator, rng, &shard, e, 2, L, h, mode);
    }
    offsets[E] = shard.data.items.len;
    try shard.add("layers.0.experts.expert_h", "U32", &.{E}, std.mem.sliceAsBytes(&heights));
    try shard.add("layers.0.experts.offsets", "U64", &.{E + 1}, std.mem.sliceAsBytes(&offsets));
    try shard.write(io, tmp.dir, "ragged-00001.safetensors");

    const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(model_dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "expert_usage.json", .data =
        \\{"version":1,"layers":[[99,0,0,0,7,0,9,0,6,0,0,8,0,0,0,0]]}
    });
    // Load the resident RaggedBank via the real `mistral5_store.Plan.bank` loader!
    const c = synthConfig(E, top_k, L, max_H, true);
    var src = try store.Source.open(io, allocator, tmp.dir);
    defer src.deinit();
    var plan = store.Plan{ .src = &src };
    _ = try plan.bank("layers.0.", c.moe);
    var res_storage = try plan.load(allocator);
    defer res_storage.deinit();
    const res_bank_val = try @import("mistral5_weights.zig").bindRaggedBankForTest(&res_storage, "layers.0.", c.moe);
    const res_bank = moe_mod.Bank{ .ragged = res_bank_val };

    for ([_]u16{ 4, 2, 10 }) |cache_slots| {
        const engine = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
        defer engine.deinit();

        try std.testing.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[0]);
        for ([_]u16{ 6, 11, 4, 8 }, 0..) |e, i| {
            try std.testing.expectEqual(i < cache_slots, engine.layers[0].cache.expert_to_slot[e] >= 0);
        }
        // Include dead expert 0 + Mode 0/1/2 experts, cache hit repeat, eviction, T=3, T=12, T=20 and the NAX threshold on G17.
        const cases = [_]struct { t: usize, forced: ?[]const usize }{
            .{ .t = 1, .forced = &.{ 4, 6, 8, 11 } },
            .{ .t = 1, .forced = &.{ 0, 6, 2, 11 } },
            .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
            .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
            .{ .t = 1, .forced = &.{ 4, 6, 8, 11 } },
            .{ .t = 3, .forced = null },
            .{ .t = 12, .forced = null },
            .{ .t = 20, .forced = null },
            .{ .t = @intCast(lossless.naxMinRows()), .forced = null },
        };
        for (cases, 0..) |tc, ci| {
            const inp = try synthInputs(allocator, rng, tc.t, L, E, tc.forced);
            defer inp.deinit();

            const misses_before = engine.stats().misses;
            engine.beginForward();
            const got = try engine.routedLatent(0, inp.latent, inp.logits, inp.bias, inp.norm, 1e-5, opts);
            defer api.free(got);
            const ref = try moe_mod.routedLatent(inp.latent, inp.logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
            defer api.free(ref);
            const diff = try maxAbsDiffBf16(ref, got);
            engine.finishForward();

            try std.testing.expect(diff < 1e-4);
            if (cache_slots == 4 and ci == 1) {
                try std.testing.expectEqual(@as(u64, 2), engine.fwd_hits);
                try std.testing.expectEqual(@as(u64, 3), engine.total_waves);
            }
            if (cache_slots == 4 and (ci == 0 or ci == 3)) {
                try std.testing.expectEqual(misses_before, engine.stats().misses);
            }
        }
        if (cache_slots == 4) {
            // A single repeated miss at the tail of a joined batch, including the last token.
            const hit: usize = @intCast(engine.layers[0].cache.slot_to_expert[0]);
            var miss: usize = 1;
            while (engine.layers[0].cache.expert_to_slot[miss] >= 0) miss += 1;
            const inp = try synthInputs(allocator, rng, 16, L, E, null);
            defer inp.deinit();
            const tail = try api.slice(inp.latent, &.{ 13, 0 }, &.{ 16, L }, &.{ 1, 1 });
            defer api.free(tail);
            const bank = engine.layers[0].bank.ragged.bank;
            try expectError(error.TensorShape, shortNaxPairs(tail, &.{ CacheSlotId.fromIndex(0), CacheSlotId.fromIndex(0) }, bank, opts.clamp_scale));
            try expectError(error.ExpertOutOfRange, shortNaxPairs(tail, &.{ CacheSlotId.fromIndex(0), CacheSlotId.fromIndex(0), CacheSlotId.fromU16(cache_slots) }, bank, opts.clamp_scale));
            try expectError(error.ExpertOutOfRange, shortNaxPairs(tail, &.{ CacheSlotId.fromIndex(0), CacheSlotId.fromIndex(0), .inactive }, bank, opts.clamp_scale));
            var scores: [16][E]f32 = @splat(@splat(-10));
            for (&scores, 0..) |*row, i| row[if (i < 13) hit else miss] = 10;
            const logits = try api.newData(&scores, &.{ 16, E }, .float32);
            defer api.free(logits);
            var one = opts;
            one.top_k = 1;
            const before = engine.total_misses;
            engine.beginForward();
            const got = try engine.routedLatent(0, inp.latent, logits, inp.bias, inp.norm, 1e-5, one);
            defer api.free(got);
            const ref = try moe_mod.routedLatent(inp.latent, logits, inp.bias, res_bank, inp.norm, 1e-5, one);
            defer api.free(ref);
            try api.eval(got);
            try api.eval(ref);
            engine.finishForward();
            try std.testing.expectEqual(before + 1, engine.total_misses);
            try std.testing.expectEqual(2, engine.fwd_routes);
            try std.testing.expectEqual(16 * L, api.size(got));
            try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
        }
        const st = engine.stats();
        try std.testing.expect(st.evictions > 0);
        try std.testing.expect(st.fill_bytes > 0);
        try std.testing.expect(st.hits > 0);
        try std.testing.expect(st.misses > 0);

        // Exercise ragged beginRouteHost -> asyncEval -> finishRouteHost -> routedLatentFromHost
        // (covers dead expert, Mode 0/1/2 scales, split partial-hit overlap, multi-wave, and NAX threshold).
        const host_engine = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
        defer host_engine.deinit();
        for ([_]struct { t: usize, forced: ?[]const usize }{
            .{ .t = 1, .forced = &.{ 4, 6, 8, 11 } },
            .{ .t = 1, .forced = &.{ 0, 6, 2, 11 } },
            .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
            .{ .t = 3, .forced = null },
            .{ .t = 20, .forced = null },
            .{ .t = @intCast(lossless.naxMinRows()), .forced = null },
        }) |tc| {
            const inp = try synthInputs(allocator, rng, tc.t, L, E, tc.forced);
            defer inp.deinit();
            var pending = try host_engine.beginRouteHost(0, inp.logits, inp.bias, opts);
            defer StreamEngine.freePendingRoutes(&pending);
            try api.asyncEval(&.{ pending.ids, pending.weights });
            var routes = try host_engine.finishRouteHost(&pending);
            defer host_engine.freeHostRoutes(&routes);
            const got = try host_engine.routedLatentFromHost(0, inp.latent, routes.ids, routes.weights, inp.norm, 1e-5, opts);
            defer api.free(got);
            const ref = try moe_mod.routedLatent(inp.latent, inp.logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
            defer api.free(ref);
            try std.testing.expect(try maxAbsDiffBf16(ref, got) < 1e-4);
        }
        if (cache_slots == 10) {
            // Overflow overlap (slots < unique < 2*slots) must stay byte-identical to the
            // resident route: wave A/B split the first block while wave C refills A's slots.
            const probe = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
            defer probe.deinit();
            var cached: [E]usize = undefined;
            var ncached: usize = 0;
            var misses: [E]usize = undefined;
            var nmiss: usize = 0;
            for (0..E) |e| {
                if (probe.layers[0].cache.expert_to_slot[e] >= 0) {
                    cached[ncached] = e;
                    ncached += 1;
                } else if (e != 0) {
                    misses[nmiss] = e;
                    nmiss += 1;
                }
            }
            misses[nmiss] = 0; // dead expert is a miss too
            nmiss += 1;
            var partial: [E]usize = undefined;
            const n_partial = 7 + nmiss;
            @memcpy(partial[0..7], cached[0..7]);
            @memcpy(partial[7..n_partial], misses[0..nmiss]);
            const overflow_cases = [_]struct { t: usize, chosen: []const usize }{
                .{ .t = 20, .chosen = &[_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 } },
                .{ .t = 25, .chosen = &[_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 } },
                .{ .t = 25, .chosen = partial[0..n_partial] },
            };
            for (overflow_cases) |tc| {
                var inp = try synthInputs(allocator, rng, tc.t, L, E, null);
                defer inp.deinit();
                api.free(inp.logits);
                const lv = try allocator.alloc(f32, tc.t * E);
                defer allocator.free(lv);
                for (0..tc.t) |r| {
                    for (0..E) |e| lv[r * E + e] = -10.0;
                    for (0..top_k) |k| {
                        const e = tc.chosen[(r * top_k + k) % tc.chosen.len];
                        lv[r * E + e] = 10.0 - @as(f32, @floatFromInt(k));
                    }
                }
                inp.logits = try api.newData(lv.ptr, &.{ @intCast(tc.t), @intCast(E) }, .float32);
                const eng = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
                defer eng.deinit();
                var pending = try eng.beginRouteHost(0, inp.logits, inp.bias, opts);
                defer StreamEngine.freePendingRoutes(&pending);
                try api.asyncEval(&.{ pending.ids, pending.weights });
                var routes = try eng.finishRouteHost(&pending);
                defer eng.freeHostRoutes(&routes);
                const got = try eng.routedLatentFromHost(0, inp.latent, routes.ids, routes.weights, inp.norm, 1e-5, opts);
                defer api.free(got);
                const ref = try moe_mod.routedLatent(inp.latent, inp.logits, inp.bias, res_bank, inp.norm, 1e-5, opts);
                defer api.free(ref);
                try api.eval(got);
                try api.eval(ref);
                try std.testing.expectEqualSlices(u16, try api.data(u16, ref), try api.data(u16, got));
                if (tc.t == 20 or (tc.chosen.len == E and tc.t == 25)) {
                    try std.testing.expectEqual(@as(u64, 3), eng.total_waves);
                }
            }
        }
    }
}

pub fn testPair1Slots(src: *store.Source, dir: []const u8, m: cfg.MoeConfig, expected: u64) !void {
    const t = std.testing;
    var lookup = ShardLookup{ .allocator = t.allocator, .dir = dir, .src = src };
    defer lookup.deinit();
    var spans: [10]Pair1ExpertSpan = undefined;
    const layout = try pair1Spans(src, "layers.0.", m, 0, m.num_experts, &spans, &lookup);
    const b = Pair1SlotBank{ .layout = layout, .slots = 2 };
    try t.expectEqual(expected, layout.slabBytes(2, 10));
    const bank = b.asBank();
    try t.expectEqual(2, bank.experts);
    try t.expectEqual(256, bank.max_h);
    try t.expectEqual(128, bank.width);
    const bytes = try t.allocator.alloc(u8, expected);
    defer t.allocator.free(bytes);
    b.reset(bytes);
    const meta = std.mem.bytesAsSlice(u32, bytes[layout.offset(2, 6)..][0..24]);
    try t.expectEqualSlices(u32, &.{ 512, 11, 11 }, @alignCast(meta[0..3]));
    try t.expectEqual(1 | 512 | (2 << 15), meta[3]);
    try t.expect(std.mem.allEqual(u8, bytes[0..layout.offset(2, 6)], 0));
    for (@import("../pair1_slots.zig").columns, 0..) |suffix, col| {
        try t.expectEqual(0, layout.strides[col] % 256);
        var buf: [96]u8 = undefined;
        for ([_]usize{ 3, 9 }, 0..) |e, g| {
            const key = try std.fmt.bufPrint(&buf, "layers.0.experts.g{d}.{s}", .{ g, suffix });
            const part = src.entries.get(key).?;
            const span = spans[e].parts[col];
            try t.expectEqual(part.offset + part.entry.nbytes, span.offset + span.len);
            try t.expectEqual(part.entry.nbytes / (if (g == 0) @as(usize, 4) else 6), span.len);
        }
    }
    var pool = expert_io.IoPool.init(t.allocator, 2);
    defer pool.deinit();
    var ops: [12]expert_io.ReadOp = undefined;
    _ = try b.fill(bytes, &spans, &.{ .{ .expert = LocalExpertId.fromIndex(3), .slot = CacheSlotId.fromIndex(0) }, .{ .expert = LocalExpertId.fromIndex(9), .slot = CacheSlotId.fromIndex(1) } }, lookup.files.items, &pool, &ops);
    for ([_]usize{ 3, 9 }, 0..) |e, slot| {
        for (spans[e].parts, 0..) |part, col| {
            const off = layout.offset(2, col) + slot * layout.strides[col];
            try t.expectEqual(@as(u8, @truncate(part.offset / 256)), bytes[off]);
            try t.expectEqual(@as(u8, @truncate((part.offset + part.len - 1) / 256)), bytes[off + part.len - 1]);
        }
    }
    try t.expectEqual(1 | (2 << 9) | (2 << 15), meta[3]);
    try t.expectEqual(layout.strides[0] / 4, meta[4] & ~@as(u32, 31));
    try t.expectEqual(layout.strides[3] / 4, meta[5] & ~@as(u32, 31));
    try t.expectEqual(spans[9].n1, ((meta[4] & 31) + 1) * 2);
    try t.expectEqual(spans[9].n2, ((meta[5] & 31) + 1) * 2);
    _ = try b.fill(bytes, &spans, &.{.{ .expert = LocalExpertId.fromIndex(3), .slot = CacheSlotId.fromIndex(1) }}, lookup.files.items, &pool, ops[0..6]);
    try t.expectEqual(1 | 512 | (2 << 15), meta[3]);
    try t.expectEqual(spans[3].n2, ((meta[5] & 31) + 1) * 2);
}

pub fn testPair1Waves() !void {
    const t = std.testing;
    const ids = [_]u32{ 2, 0, 1, 1, 2, 0 };
    var seen: [3]bool = undefined;
    var unique: [3]LocalExpertId = undefined;
    try t.expectEqual(3, try collectLocalHitsFirst(&ids, 3, &.{ false, true, false }, &seen, &unique, false));
    var out: [6]u32 = undefined;
    remapPair1Wave(&ids, unique[0..2], &.{ -1, 1, 0 }, 2, &out);
    try t.expectEqualSlices(u32, &.{ 0, 2, 1, 1, 0, 2 }, &out);
    remapPair1Wave(&ids, unique[2..], &.{ 1, -1, 0 }, 2, &out);
    try t.expectEqualSlices(u32, &.{ 2, 1, 2, 2, 2, 1 }, &out);
    var unique_u16: [3]u16 = undefined;
    try t.expectError(error.ExpertOutOfRange, collectHitsFirst(&.{3}, 3, &.{ false, false, false }, &seen, &unique_u16));
    const slots = @import("../pair1_slots.zig");
    const a = SlotLayout{ .strides = .{ 3072, 256, 256, 3072, 256, 256 } };
    const b = SlotLayout{ .strides = .{ 22528, 256, 512, 14336, 512, 256 } };
    var slabs: slots.Slabs = .{};
    try slabs.add(a);
    try slabs.add(b);
    for ([_]usize{ 2, 23, 511 }) |n|
        try t.expectEqual(a.slabBytes(n, 512) + b.slabBytes(n, 512), slabs.bytesFor(n, 512));
    var flash = pair1_moe.Layout{ .width = 1536 };
    try flash.append(512, 7168, 64, 64);
    try t.expectEqual(704643072, flash.up_words);
    try t.expectEqual(flash.up_words, flash.down_words);
    try t.expectEqual(28672, flash.signs / 128);
}

test "mistral5_stream: decode-only cache bias guard and zero-recalibration preset rescaling" {
    const t = std.testing;
    const a = t.allocator;
    var layers: [4]LayerCache = undefined;
    var eng: StreamEngine = .{
        .allocator = a,
        .layout = .pair1,
        .num_experts = 64,
        .latent_dim = 128,
        .max_hidden_dim = 256,
        .slots_per_layer = 16,
        .cache_bytes = 0,
        .bias_ctrl = expert_bias_ctrl.BiasController.init(a, .{
            .layers = 4,
            .experts = 64,
            .score_kind = .positive_score_with_bias,
            .scale = expert_bias_preset.CacheBiasScale.unified,
            .auto_key = 0xdead_beef_cafe_5678,
            .load_env_profile = false,
            .use_disk_cache = false,
        }),
        .fds = &.{},
        .io_pool = undefined,
        .layers = &layers,
    };
    defer eng.bias_ctrl.deinit();
    const ratios = try a.dupe(f32, &.{ 0.5, 1.0, 1.5, 2.0 });
    eng.bias_ctrl.ratios = ratios;

    // Switching presets rescales from cached ratios without recalibrating.
    try t.expect(eng.configureCacheBias(0.70, "medium", true, false));
    try t.expect(eng.bias_ctrl.calibrator == null);
    const first_prof = eng.bias_ctrl.per_layer.?;
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.40), eng.layerBias(3), 1e-6);
    // Decode-width rows (`t <= 16`) get per-layer bias; wide prefill chunks stay exact (0).
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBiasForRows(0, 1), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBiasForRows(0, decode_bias_max_rows), 1e-6);
    try t.expectEqual(@as(f32, 0), eng.layerBiasForRows(0, decode_bias_max_rows + 1));

    // Rescale to `max` (2.0): zero recalibration, identical ratios AND in-place reused profile slice pointer.
    try t.expect(eng.configureCacheBias(2.0, "max", true, false));
    try t.expectEqual(@as(?[]f32, ratios), eng.bias_ctrl.ratios);
    try t.expectEqual(@as(?[]f32, first_prof), eng.bias_ctrl.per_layer);
    try t.expectApproxEqAbs(@as(f32, 1.0), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 4.0), eng.layerBias(3), 1e-6);

    // pick_tolerance > 0 suppresses cache bias cleanly.
    const saved_pick = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = saved_pick;
    expert_plan.shared().pick_tolerance = 0.25;
    try t.expectEqual(@as(f32, 0), eng.layerBias(0));
    try t.expectEqual(@as(f32, 0), eng.layerBiasForRows(0, 1));
    expert_plan.shared().pick_tolerance = 0;

    // Explicit raw override disables per-layer profile while preserving cached ratios in memory.
    try t.expect(eng.configureCacheBias(0.42, null, false, false));
    try t.expect(eng.bias_ctrl.per_layer == null);
    try t.expectEqual(@as(?[]f32, ratios), eng.bias_ctrl.ratios);
    try t.expectApproxEqAbs(@as(f32, 0.42), eng.layerBias(0), 1e-6);
    try t.expectEqual(@as(f32, 0), eng.layerBiasForRows(0, decode_bias_max_rows + 1));

    // Initial allocation failure on returning to auto must not mutate bias or label.
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    eng.bias_ctrl.allocator = failing.allocator();
    try t.expect(!eng.configureCacheBias(0.20, "verylow", true, false));
    try t.expect(eng.bias_ctrl.per_layer == null);
    try t.expectApproxEqAbs(@as(f32, 0.42), eng.bias_ctrl.target_delta, 1e-6);
    try t.expect(eng.bias_ctrl.label == null);
    eng.bias_ctrl.allocator = a;

    // Back to `verylow` (0.20): clamps relative to [0.05, 0.60].
    try t.expect(eng.configureCacheBias(0.20, "verylow", true, false));
    try t.expectApproxEqAbs(@as(f32, 0.10), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.40), eng.layerBias(3), 1e-6);

    // Cold calibration OOM (no cached ratios yet) must fail transactionally without mutating live bias/label.
    a.free(eng.bias_ctrl.ratios.?);
    eng.bias_ctrl.ratios = null;
    try t.expect(eng.configureCacheBias(0.30, null, false, false));
    {
        var cold_failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        eng.bias_ctrl.allocator = cold_failing.allocator();
        try t.expect(!eng.configureCacheBias(0.70, "medium", true, false));
        eng.bias_ctrl.allocator = a;
        try t.expect(eng.bias_ctrl.calibrator == null);
        try t.expect(eng.bias_ctrl.per_layer == null);
        try t.expectApproxEqAbs(@as(f32, 0.30), eng.bias_ctrl.target_delta, 1e-6);
        try t.expect(eng.bias_ctrl.label == null);
    }

    // `auto` arms the live controller strictly inside [verylow=0.20, high=1.20] starting at medium=0.70,
    // feeds only decode-width forwards from `finishForward`, rescales `per_layer` in place on adjustment,
    // and `resetBiasAdaptive()` restores the starting target.
    eng.bias_ctrl.ratios = try a.dupe(f32, &.{ 0.5, 1.0, 1.0, 2.0 });
    try t.expect(eng.configureCacheBias(0.70, "auto", true, true));
    try t.expect(eng.bias_ctrl.adaptive != null);
    try t.expect(eng.bias_ctrl.per_layer != null);
    const adaptive_prof_ptr = eng.bias_ctrl.per_layer.?.ptr;
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.bias_ctrl.adaptive.?.target, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.20), eng.bias_ctrl.adaptive.?.floor, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.20), eng.bias_ctrl.adaptive.?.ceiling, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.40), eng.layerBias(3), 1e-6);
    eng.beginForward();
    eng.fwd_rows = 1;
    eng.fwd_routes = 10;
    eng.fwd_hits = 5;
    eng.finishForward();
    try t.expectApproxEqAbs(@as(f64, 0.5), eng.bias_ctrl.adaptive.?.ema, 1e-12);
    try t.expectEqual(@as(u64, 1), eng.bias_ctrl.adaptive.?.forwards);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.bias_ctrl.target_delta, 1e-6);
    // Wide prefill rows never feed the controller.
    eng.beginForward();
    eng.fwd_rows = decode_bias_max_rows + 1;
    eng.fwd_routes = 10;
    eng.fwd_hits = 5;
    eng.finishForward();
    try t.expectEqual(@as(u64, 1), eng.bias_ctrl.adaptive.?.forwards);
    // A served-warm forward never feeds the controller.
    eng.setBiasWarmup(true);
    eng.beginForward();
    eng.fwd_rows = 1;
    eng.fwd_routes = 10;
    eng.fwd_hits = 10;
    eng.finishForward();
    try t.expectEqual(@as(u64, 1), eng.bias_ctrl.adaptive.?.forwards);
    eng.bias_ctrl.warming = false;
    // Completing the remaining 63 decode forwards triggers `ad.feed` and rescales `per_layer` in place.
    for (0..bias_auto_mod.Adaptive.adjust_every - 1) |_| {
        eng.beginForward();
        eng.fwd_rows = 1;
        eng.fwd_routes = 10;
        eng.fwd_hits = 5;
        eng.finishForward();
    }
    const want_up: f32 = 0.70 * bias_auto_mod.Adaptive.up_mult;
    try t.expectEqual(@as(u64, bias_auto_mod.Adaptive.adjust_every), eng.bias_ctrl.adaptive.?.forwards);
    try t.expectEqual(adaptive_prof_ptr, eng.bias_ctrl.per_layer.?.ptr);
    try t.expectApproxEqAbs(want_up, eng.bias_ctrl.adaptive.?.target, 1e-6);
    try t.expectApproxEqAbs(want_up, eng.bias_ctrl.target_delta, 1e-6);
    try t.expectApproxEqAbs(want_up * 0.5, eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(want_up * 2.0, eng.layerBias(3), 1e-6);
    // `resetBiasAdaptive()` restores the starting target and rescales `per_layer` back to start.
    eng.resetBiasAdaptive();
    try t.expectEqual(@as(u64, 0), eng.bias_ctrl.adaptive.?.forwards);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.bias_ctrl.adaptive.?.target, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.bias_ctrl.target_delta, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.40), eng.layerBias(3), 1e-6);
    // Leaving the preset disarms the controller.
    try t.expect(eng.configureCacheBias(0.70, "medium", true, false));
    try t.expect(eng.bias_ctrl.adaptive == null);

    // Env-locked (`SUSHI_BIAS_PROFILE`) refuses live `configureCacheBias` without mutating state,
    // while `isBiasEnvLocked()` lets load-time boot keep the locked profile and `effectiveTargetDelta()` stays > 0.
    const locked_prof = try a.dupe(f32, &.{ 0.25, 0.50, 0.75, 1.00 });
    if (eng.bias_ctrl.per_layer) |old| a.free(old);
    eng.bias_ctrl.per_layer = locked_prof;
    eng.bias_ctrl.env_profile_locked = true;
    eng.bias_ctrl.target_delta = 0;
    try t.expect(eng.isBiasEnvLocked());
    try t.expect(!eng.configureCacheBias(0.40, "low", true, false));
    try t.expectEqual(@as(?[]f32, locked_prof), eng.bias_ctrl.per_layer);
    try t.expectApproxEqAbs(@as(f32, 1.00), eng.effectiveTargetDelta(), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.25), eng.layerBiasForRows(0, decode_bias_max_rows), 1e-6);
    try t.expectEqual(@as(f32, 0.0), eng.layerBiasForRows(0, decode_bias_max_rows + 1));
    eng.bias_ctrl.env_profile_locked = false;
}

test "Slabs bins layers by 256 bytes and matches Layer.slabBytes" {
    const slots = @import("../pair1_slots.zig");
    var layer = slots.Layer{};
    layer.include(0, 16384 + 256);
    var slabs = slots.Slabs{};
    try slabs.add(layer);
    try std.testing.expectEqual(@as(u64, layer.slabBytes(3, 64)), slabs.bytesFor(3, 64));
    try std.testing.expectEqual(@as(u8, 1), slabs.counts[1]);
    var bad = slots.Layer{};
    bad.include(0, 128);
    try expectError(error.InvalidExpertGeometry, slabs.add(bad));
}

test "StreamEngine biasAutoActive skips full layers and biasAutoKey separates Nano vs Flash v4" {
    const t = std.testing;
    const cal = try bias_auto_mod.Calibrator.init(t.allocator, 2, 4);
    cal.counts[0] = bias_auto_mod.samples_per_layer;
    var eng = StreamEngine{
        .allocator = t.allocator,
        .layout = .dense,
        .num_experts = 4,
        .latent_dim = 8,
        .max_hidden_dim = 8,
        .slots_per_layer = 2,
        .cache_bytes = 0,
        .bias_ctrl = blk: {
            var ctrl = expert_bias_ctrl.BiasController.init(t.allocator, .{
                .layers = 2,
                .experts = 4,
                .score_kind = .positive_score_with_bias,
                .load_env_profile = false,
                .use_disk_cache = false,
            });
            ctrl.calibrator = cal;
            break :blk ctrl;
        },
        .fds = &.{},
        .io_pool = expert_io.IoPool.init(t.allocator, 1),
        .layers = &.{},
        .pair1_spans = &.{},
        .dense_spans = &.{},
        .ragged_spans = &.{},
        .ragged_bounce = &.{},
    };
    defer eng.bias_ctrl.deinit();
    defer eng.io_pool.deinit();
    const limit = bias_auto_mod.stallLimit(2);
    for (0..limit + 10) |_| try t.expect(!eng.bias_ctrl.shouldSample(0, false));
    try t.expectEqual(@as(u64, 0), eng.bias_ctrl.auto_tick);
    try t.expect(eng.bias_ctrl.calibrator != null);
    const k_nano = StreamEngine.biasAutoKey("/nonexistent/sushi-model", .positive_score_with_bias, 2, 4, 128);
    const k_nano_slash = StreamEngine.biasAutoKey("/nonexistent/sushi-model///", .positive_score_with_bias, 2, 4, 128);
    const k_flash = StreamEngine.biasAutoKey("/nonexistent/sushi-model", .signed_logit_with_bias, 2, 4, 128);
    try t.expectEqual(k_nano, k_nano_slash);
    try t.expect(k_nano != k_flash);
}

test "mistral5_stream: initLayerCache honors explicit LRU vs SLRU eviction policy" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const t = std.testing;

    var slru_lc = try initLayerCache(t.allocator, .dense, 8, 32, 64, 64, .{}, .slru);
    defer {
        slru_lc.deinitViews();
        api.freeExternalSlab(slru_lc.slab);
        slru_lc.cache.deinit();
    }
    try t.expectEqual(cache_mod.EvictionPolicy.slru, slru_lc.cache.policy);
    try t.expectEqual(@as(u16, 6), slru_lc.cache.protected_cap);

    var lru_lc = try initLayerCache(t.allocator, .dense, 8, 32, 64, 64, .{}, .lru);
    defer {
        lru_lc.deinitViews();
        api.freeExternalSlab(lru_lc.slab);
        lru_lc.cache.deinit();
    }
    try t.expectEqual(cache_mod.EvictionPolicy.lru, lru_lc.cache.policy);
    try t.expectEqual(@as(u16, 0), lru_lc.cache.protected_cap);
}

test "mistral5_stream: decodeRaggedScales mode 2 rejects wrapping base+code" {
    var out: [4]u8 = @splat(0);
    // Overflow: base=255 + code=1 wraps u8 -> must reject with error.InvalidScale.
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{0x01}, &.{255}, &.{}, &.{}, 1, 1, out[0..1]));
    // Overflow: base=254 + code=2 wraps u8 -> must reject with error.InvalidScale.
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{0x02}, &.{254}, &.{}, &.{}, 1, 1, out[0..1]));
    // Boundary: base=254 + code=1 = 255 succeeds; base=255 + code=0 = 255 succeeds; code=3 escape with base=255 succeeds.
    try decodeRaggedScales(2, &.{0x01}, &.{254}, &.{}, &.{}, 1, 1, out[0..1]);
    try std.testing.expectEqual(@as(u8, 255), out[0]);
    const esc_idx = std.mem.toBytes(@as(u32, 1));
    // col 0: code=0 (255+0=255), col 1: code=3 (escape -> 42). Packed byte: 0b00_00_11_00 = 0x0C.
    try decodeRaggedScales(2, &.{0x0C}, &.{255}, &esc_idx, &.{42}, 1, 2, out[0..2]);
    try std.testing.expectEqualSlices(u8, &.{ 255, 42 }, out[0..2]);
}

test "mistral5_stream: branded GlobalExpertId, LocalExpertId, and CacheSlotId enforce shard & slot boundaries" {
    const t = std.testing;
    // Distinct types prevent accidental global/local/slot swaps at compile time.
    try t.expect(GlobalExpertId != LocalExpertId);
    try t.expect(LocalExpertId != CacheSlotId);
    try t.expect(GlobalExpertId != CacheSlotId);

    // TP2 rank 1 shard [256..512): global <-> local round-trip & out-of-shard rejection.
    const g_in = GlobalExpertId.fromIndex(300);
    const local = g_in.toLocal(256, 256).?;
    try t.expectEqual(@as(u32, 44), local.raw());
    try t.expectEqual(g_in, local.toGlobal(256));
    try t.expectEqual(@as(?LocalExpertId, null), GlobalExpertId.fromIndex(255).toLocal(256, 256));
    try t.expectEqual(@as(?LocalExpertId, null), GlobalExpertId.fromIndex(512).toLocal(256, 256));

    // GPU route decoding handles in-range, TP sentinel (== num_experts), and OOB.
    try t.expectEqual(@as(?LocalExpertId, LocalExpertId.fromIndex(7)), try LocalExpertId.decodeRoute(7, 256, true));
    try t.expectEqual(@as(?LocalExpertId, null), try LocalExpertId.decodeRoute(256, 256, true));
    try expectError(error.ExpertOutOfRange, LocalExpertId.decodeRoute(256, 256, false));
    try expectError(error.ExpertOutOfRange, LocalExpertId.decodeRoute(257, 256, true));

    // CacheSlotId mapping & GPU sentinel encoding.
    try t.expectEqual(CacheSlotId.inactive, CacheSlotId.fromCacheMapping(-1));
    try t.expectEqual(@as(u32, 64), CacheSlotId.inactive.toGpuU32(64));
    const active = CacheSlotId.fromCacheMapping(19);
    try t.expectEqual(@as(u32, 19), active.raw());
    try t.expectEqual(@as(u32, 19), active.toGpuU32(64));

    // Public collectHitsFirst accepts oversized caller scratch slices (> 512) without panicking.
    var cached = [_]bool{ false, true, false, true };
    var seen = [_]bool{ false, false, false, false };
    var big_out: [600]u16 = undefined;
    const n_uniq = try collectHitsFirst(&.{ 2, 3, 0, 1, 2 }, 4, &cached, &seen, &big_out);
    try t.expectEqualSlices(u16, &.{ 3, 1, 2, 0 }, big_out[0..n_uniq]);
}

test "mistral5_stream: decodeRaggedScales Mode 1 LUT fast path, 0xFF sentinel fallback, escapes, and odd tails" {
    const t = std.testing;
    var out: [16]u8 = undefined;

    // Fast path (no escapes) + odd tail (total=7, ignoring 0b11 padding in top bits of byte 1).
    const lut = [_]u8{ 10, 20, 30, 0xAA };
    const fast_codes = [_]u8{ 0b01_10_01_00, 0b11_01_00_10 };
    try decodeRaggedScales(1, &fast_codes, &lut, &.{}, &.{}, 1, 7, out[0..7]);
    try t.expectEqualSlices(u8, &.{ 10, 20, 30, 20, 30, 10, 20 }, out[0..7]);

    // All-0xFF LUT collides with 0xFFFF_FFFF fast-table sentinel: byte 0 has zero escapes and must
    // fall through cleanly to scalar decode; byte 1 mixes 0xFF with an escape; byte 2 tests tail escape.
    const ff_lut = [_]u8{ 0xFF, 0xFF, 0xFF, 0 };
    const ff_codes = [_]u8{ 0b10_01_00_01, 0b01_11_00_10, 0b11_11_11_11 };
    const ff_esc_idx = [_]u32{ 6, 8 };
    const ff_esc_val = [_]u8{ 77, 88 };
    try decodeRaggedScales(1, &ff_codes, &ff_lut, std.mem.sliceAsBytes(&ff_esc_idx), &ff_esc_val, 1, 9, out[0..9]);
    try t.expectEqualSlices(u8, &.{ 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 77, 0xFF, 88 }, out[0..9]);

    // Reject trailing extra escape, unsorted escape indices, and missing escape.
    const extra_idx = [_]u32{ 6, 8, 9 };
    const extra_val = [_]u8{ 77, 88, 99 };
    try expectError(error.InvalidScale, decodeRaggedScales(1, &ff_codes, &ff_lut, std.mem.sliceAsBytes(&extra_idx), &extra_val, 1, 9, out[0..9]));
    const swapped_idx = [_]u32{ 8, 6 };
    try expectError(error.InvalidScale, decodeRaggedScales(1, &ff_codes, &ff_lut, std.mem.sliceAsBytes(&swapped_idx), &ff_esc_val, 1, 9, out[0..9]));
    try expectError(error.InvalidScale, decodeRaggedScales(1, &ff_codes, &ff_lut, std.mem.sliceAsBytes(ff_esc_idx[0..1]), ff_esc_val[0..1], 1, 9, out[0..9]));

    // Empty edge cases: valid zero-size payload succeeds, bad mode or non-empty data fails.
    try decodeRaggedScales(0, &.{}, &.{}, &.{}, &.{}, 0, 4, out[0..0]);
    try expectError(error.InvalidScale, decodeRaggedScales(3, &.{}, &.{}, &.{}, &.{}, 0, 0, out[0..0]));
    try expectError(error.InvalidScale, decodeRaggedScales(0, &.{1}, &.{}, &.{}, &.{}, 0, 4, out[0..0]));
}

test "mistral5_stream: decodeRaggedScales Mode 2 LUT fast path, base 252..255 boundaries, escapes, and odd tails" {
    const t = std.testing;
    var out: [16]u8 = undefined;

    // 3 rows x 5 cols (cols % 4 == 1):
    // row 0 (base=100): fast path + odd tail ignoring 0b11 padding bits
    // row 1 (base=252): fast-path boundary with escapes in both full chunk and tail
    // row 2 (base=253): scalar fallback where 253+2=255 succeeds across 4 cols + tail escape
    const bases = [_]u8{ 100, 252, 253 };
    const codes = [_]u8{
        0b00_10_01_00, 0b11_11_11_10,
        0b10_11_01_00, 0b11_00_00_11,
        0b10_01_00_10, 0b00_00_00_11,
    };
    const esc_idx = [_]u32{ 7, 9, 14 };
    const esc_val = [_]u8{ 11, 22, 33 };
    try decodeRaggedScales(2, &codes, &bases, std.mem.sliceAsBytes(&esc_idx), &esc_val, 3, 5, out[0..15]);
    try t.expectEqualSlices(u8, &.{
        100, 101, 102, 100, 102,
        252, 253, 11,  254, 22,
        255, 253, 254, 255, 33,
    }, out[0..15]);

    // base=254 across cols=5: code 0/1 + escape succeed; code 2 overflows in either full chunk or tail.
    const idx4 = [_]u32{4};
    try decodeRaggedScales(2, &.{ 0b01_00_01_00, 0b00_00_00_11 }, &.{254}, std.mem.sliceAsBytes(&idx4), &.{55}, 1, 5, out[0..5]);
    try t.expectEqualSlices(u8, &.{ 254, 255, 254, 255, 55 }, out[0..5]);
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{ 0b00_10_00_00, 0x00 }, &.{254}, &.{}, &.{}, 1, 5, out[0..5]));
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{ 0x00, 0x02 }, &.{254}, &.{}, &.{}, 1, 5, out[0..5]));

    // base=255 across cols=5: code 0 + escape succeed; code 1 overflows; trailing extra escape rejected.
    const idx2 = [_]u32{2};
    try decodeRaggedScales(2, &.{ 0b00_11_00_00, 0x00 }, &.{255}, std.mem.sliceAsBytes(&idx2), &.{66}, 1, 5, out[0..5]);
    try t.expectEqualSlices(u8, &.{ 255, 255, 66, 255, 255 }, out[0..5]);
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{ 0b01_00_00_00, 0x00 }, &.{255}, &.{}, &.{}, 1, 5, out[0..5]));
    const extra_m2_idx = [_]u32{ 2, 4 };
    try expectError(error.InvalidScale, decodeRaggedScales(2, &.{ 0b00_11_00_00, 0x00 }, &.{255}, std.mem.sliceAsBytes(&extra_m2_idx), &.{ 66, 77 }, 1, 5, out[0..5]));
}

test "mistral5_stream: raggedScaleRun and unpackRaggedScaleRun handle reordered offsets and reject overflow or OOB" {
    const t = std.testing;
    var buf: [128]u8 = @splat(0xEE);
    var out: [8]u8 = undefined;

    // Non-contiguous, out-of-order Mode 1 layout with gaps between fields:
    // esc_val@16, mode@32, lut@40, codes@64, esc_idx@80.
    buf[16] = 201;
    buf[32] = 1;
    @memcpy(buf[40..44], &[_]u8{ 120, 121, 122, 0 });
    @memcpy(buf[64..66], &[_]u8{ 0b00_10_01_00, 0b00_00_00_11 });
    std.mem.writeInt(u32, buf[80..84], 4, .little);

    const meta = RaggedScaleMeta{
        .mode = 1,
        .mode_rel = 32,
        .data_rel = 64,
        .data_len = 2,
        .aux_rel = 40,
        .aux_len = 4,
        .esc_idx_rel = 80,
        .esc_val_rel = 16,
        .esc_count = 1,
    };
    const run = try raggedScaleRun(meta);
    try t.expectEqual(@as(u32, 16), run.lo);
    try t.expectEqual(@as(u32, 68), run.len);
    try unpackRaggedScaleRun(buf[run.lo..][0..run.len], meta, run.lo, 1, 5, out[0..5]);
    try t.expectEqualSlices(u8, &.{ 120, 121, 122, 120, 201 }, out[0..5]);

    // Zero-length data with data_rel < run_lo must not underflow.
    buf[20] = 0;
    const empty_meta = RaggedScaleMeta{ .mode = 0, .mode_rel = 20, .data_rel = 0, .data_len = 0 };
    const empty_run = try raggedScaleRun(empty_meta);
    try t.expectEqual(@as(u32, 20), empty_run.lo);
    try t.expectEqual(@as(u32, 1), empty_run.len);
    try unpackRaggedScaleRun(buf[empty_run.lo..][0..empty_run.len], empty_meta, empty_run.lo, 0, 0, out[0..0]);

    // Overflow rejection in raggedScaleRun.
    try expectError(error.InvalidScale, raggedScaleRun(.{ .mode = 1, .mode_rel = 0, .esc_idx_rel = 4, .esc_val_rel = 4, .esc_count = 0x4000_0000 }));
    try expectError(error.InvalidScale, raggedScaleRun(.{ .mode = 0, .mode_rel = 10, .data_rel = std.math.maxInt(u32) - 2, .data_len = 8 }));
    try expectError(error.InvalidScale, raggedScaleRun(.{ .mode = 0, .mode_rel = std.math.maxInt(u32) }));

    // Bounds & corruption rejection in unpackRaggedScaleRun (error.InvalidScale, never panic).
    try expectError(error.InvalidScale, unpackRaggedScaleRun(buf[run.lo..][0 .. run.len - 1], meta, run.lo, 1, 5, out[0..5]));
    try expectError(error.InvalidScale, unpackRaggedScaleRun(buf[run.lo + 1 ..][0 .. run.len - 1], meta, run.lo + 1, 1, 5, out[0..5]));
    try expectError(error.InvalidScale, unpackRaggedScaleRun(&.{}, meta, run.lo, 1, 5, out[0..5]));
    var bad_data = meta;
    bad_data.data_rel = 0;
    try expectError(error.InvalidScale, unpackRaggedScaleRun(buf[run.lo..][0..run.len], bad_data, run.lo, 1, 5, out[0..5]));
    var bad_aux = meta;
    bad_aux.aux_rel = run.lo + run.len - 2;
    try expectError(error.InvalidScale, unpackRaggedScaleRun(buf[run.lo..][0..run.len], bad_aux, run.lo, 1, 5, out[0..5]));
    buf[32] = 2;
    try expectError(error.InvalidScale, unpackRaggedScaleRun(buf[run.lo..][0..run.len], meta, run.lo, 1, 5, out[0..5]));
}

test "mistral5_stream: PAIR1 beginRouteHost/finishRouteHost/routedLatentFromHost matches routedLatent across single and multi-wave" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const p1_E: usize = 10;
    const p1_L: usize = 128;
    const p1_max_H: usize = 256;
    const top_k: usize = 4;
    const opts = moe_mod.RouteOpts{ .bias_on_score = true, .routed_scale = 2.0, .top_k = top_k, .clamp_scale = 16.0 };

    var prng = std.Random.DefaultPrng.init(0x5150_9A12);
    const rng = prng.random();

    const p1_cols = @import("../pair1_slots.zig").columns;
    const meta_words = [_]u32{ 4, 128, 32, 32, 6, 256, 36, 28 };
    var shard = SynthShard{ .allocator = allocator };
    defer shard.deinit();
    try shard.add("layers.0.experts.pair1_meta", "U32", &.{ 2, 4 }, std.mem.sliceAsBytes(&meta_words));

    var key_buf: [128]u8 = undefined;
    const groups = [_]struct { count: usize, h: usize, n1: usize, n2: usize }{
        .{ .count = 4, .h = 128, .n1 = 32, .n2 = 32 },
        .{ .count = 6, .h = 256, .n1 = 36, .n2 = 28 },
    };
    for (groups, 0..) |g, gi| {
        const rates = [_]usize{ g.n1, g.n2 };
        for (rates, 0..) |rate, side| {
            const k_dim = if (side == 0) p1_L else g.h;
            const n_dim = if (side == 0) g.h else p1_L;
            const pm_n = g.count * (n_dim / 32) * (k_dim / 16) * 2 * rate;
            const pm = try allocator.alloc(u16, pm_n);
            defer allocator.free(pm);
            rng.bytes(std.mem.sliceAsBytes(pm));
            try shard.add(
                try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side] }),
                "U16",
                &.{ g.count, n_dim / 32, k_dim / 16, 2, rate },
                std.mem.sliceAsBytes(pm),
            );
            const suh = try allocator.alloc(u16, g.count * k_dim);
            defer allocator.free(suh);
            for (suh) |*v| v.* = if (rng.boolean()) 0x3800 else 0xB800;
            try shard.add(
                try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side + 1] }),
                "F16",
                &.{ g.count, k_dim },
                std.mem.sliceAsBytes(suh),
            );
            const svh = try allocator.alloc(u16, g.count * n_dim);
            defer allocator.free(svh);
            for (svh) |*v| v.* = if (rng.boolean()) 0x3800 else 0xB800;
            try shard.add(
                try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side + 2] }),
                "F16",
                &.{ g.count, n_dim },
                std.mem.sliceAsBytes(svh),
            );
        }
    }
    try shard.write(io, tmp.dir, "pair1-00001.safetensors");
    const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(model_dir);

    var c = synthConfig(p1_E, top_k, p1_L, p1_max_H, false);
    c.pack = .{ .expert_format = .pair1 };

    for ([_]u16{ 4, 2 }) |cache_slots| {
        const ref_eng = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
        defer ref_eng.deinit();
        const host_eng = try StreamEngine.init(allocator, io, model_dir, &c, cache_slots, 0);
        defer host_eng.deinit();
        for ([_]struct { t: usize, forced: ?[]const usize }{
            .{ .t = 1, .forced = &.{ 0, 1, 2, 3 } },
            .{ .t = 1, .forced = &.{ 2, 5, 7, 9 } },
            .{ .t = 3, .forced = null },
            .{ .t = 12, .forced = null },
        }) |tc| {
            const inp = try synthInputs(allocator, rng, tc.t, p1_L, p1_E, tc.forced);
            defer inp.deinit();
            var pending = try host_eng.beginRouteHost(0, inp.logits, inp.bias, opts);
            defer StreamEngine.freePendingRoutes(&pending);
            try api.asyncEval(&.{ pending.ids, pending.weights });
            var routes = try host_eng.finishRouteHost(&pending);
            defer host_eng.freeHostRoutes(&routes);
            const got = try host_eng.routedLatentFromHost(0, inp.latent, routes.ids, routes.weights, inp.norm, 1e-5, opts);
            defer api.free(got);
            const ref = try ref_eng.routedLatent(0, inp.latent, inp.logits, inp.bias, inp.norm, 1e-5, opts);
            defer api.free(ref);
            try std.testing.expect(try maxAbsDiffBf16(ref, got) < 1e-4);
        }
    }
}

test "mistral5_stream: each armed row is routed at its own delta, on scores (Nano) and on logits (Flash)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;
    const n = 64;
    const k = 16;
    const delta = 0.3;
    var lc: LayerCache = .{ .cache = try GroupCache.init(t.allocator, k, n), .slots = k, .slab = undefined, .bank = .{ .dense = .{} }, .max_h = 64, .spec_offset = 0 };
    defer lc.cache.deinit();
    defer if (lc.router_bias_host) |b| t.allocator.free(b);
    for (0..k) |e| lc.cache.expert_to_slot[e] = @intCast(e);
    var eng: StreamEngine = .{
        .allocator = t.allocator,
        .layout = .dense,
        .num_experts = n,
        .latent_dim = 64,
        .max_hidden_dim = 64,
        .slots_per_layer = k,
        .cache_bytes = 0,
        .bias_ctrl = expert_bias_ctrl.BiasController.init(t.allocator, .{ .layers = 1, .experts = n, .score_kind = .positive_score_with_bias, .load_env_profile = false, .use_disk_cache = false }),
        .fds = &.{},
        .io_pool = undefined,
        .layers = &.{},
    };
    defer eng.bias_ctrl.deinit();
    eng.bias_ctrl.armRows(2, &.{ 1.0, 0.0 });
    const bias = try api.newData(&@as([n]f32, @splat(0.0)), &.{n}, .float32);
    defer api.free(bias);
    // The cached experts trail the best ones by more than the layer's delta and by less than the sure row's.
    for ([_]bool{ true, false }, [_]f32{ 2.05, 0.795 }) |on_score, best| {
        var logits: [2 * n]f32 = @splat(-10.0);
        for (0..2) |r| {
            @memset(logits[r * n ..][0..k], 0.405);
            @memset(logits[r * n + k ..][0..k], best);
        }
        const x = try api.newData(&logits, &.{ 2, n }, .float32);
        defer api.free(x);
        const routes = try eng.routeTokens(&lc, x, bias, delta, .{ .bias_on_score = on_score, .top_k = k });
        defer for (routes) |a| api.free(a);
        const ids = try api.data(u32, routes[0]);
        for (ids[0..k], ids[k..][0..k]) |sure, open| try t.expect(sure < k and open >= k);
    }
}

test "mistral5_stream: earlyRoutes gates and freePendingRoutes/freeHostRoutes idempotency" {
    const t = std.testing;
    const a = t.allocator;
    var layers: [1]LayerCache = .{.{
        .cache = undefined,
        .slots = 4,
        .slab = undefined,
        .bank = .{ .dense = .{} },
        .max_h = 64,
        .spec_offset = 0,
        .spec_ready = 4,
        .prefer_early = false,
    }};
    var eng: StreamEngine = .{
        .allocator = a,
        .layout = .dense,
        .num_experts = 16,
        .latent_dim = 64,
        .max_hidden_dim = 64,
        .slots_per_layer = 4,
        .cache_bytes = 0,
        .bias_ctrl = expert_bias_ctrl.BiasController.init(a, .{
            .layers = 1,
            .experts = 16,
            .score_kind = .positive_score_with_bias,
            .load_env_profile = false,
            .use_disk_cache = false,
        }),
        .fds = &.{},
        .io_pool = undefined,
        .layers = &layers,
    };
    defer eng.bias_ctrl.deinit();

    // OOB layer returns false.
    try t.expect(!eng.earlyRoutes(1, 16, 4));
    // Partial cache, unbiased, narrow decode, not miss-heavy -> false (keeps speculative path).
    try t.expect(!eng.earlyRoutes(0, 1, 4));
    try t.expect(!eng.earlyRoutes(0, 7, 4));
    // Wide rows (> 7) -> true.
    try t.expect(eng.earlyRoutes(0, 8, 4));
    // Miss-heavy -> true on narrow decode.
    layers[0].prefer_early = true;
    try t.expect(eng.earlyRoutes(0, 1, 4));
    layers[0].prefer_early = false;
    // route_spec disabled -> true.
    eng.route_spec = false;
    try t.expect(eng.earlyRoutes(0, 1, 4));
    eng.route_spec = true;
    // Underfilled spec_ready < top_k -> true.
    layers[0].spec_ready = 3;
    try t.expect(eng.earlyRoutes(0, 1, 4));
    layers[0].spec_ready = 4;
    // Cache-biased narrow decode never speculates -> true; wide prefill already true.
    eng.bias_ctrl.target_delta = 0.5;
    try t.expect(eng.earlyRoutes(0, 1, 4));
    try t.expect(eng.earlyRoutes(0, 7, 4));
    eng.bias_ctrl.target_delta = 0;
    try t.expect(!eng.earlyRoutes(0, 1, 4));
    // Full resident layer (`spec_ready >= num_experts`) -> always false (zero-readback path).
    layers[0].spec_ready = 16;
    layers[0].prefer_early = true;
    eng.bias_ctrl.target_delta = 0.5;
    try t.expect(!eng.earlyRoutes(0, 1, 4));
    try t.expect(!eng.earlyRoutes(0, 20, 4));

    // freePendingRoutes and freeHostRoutes are idempotent when called twice.
    var p: StreamEngine.PendingRoutes = .{ .ids = api.none, .weights = api.none, .t = 1, .topk = 4 };
    StreamEngine.freePendingRoutes(&p);
    StreamEngine.freePendingRoutes(&p);
    var hr: StreamEngine.HostRoutes = .{ .ids = try a.alloc(u32, 4), .weights = api.none };
    eng.freeHostRoutes(&hr);
    eng.freeHostRoutes(&hr);
    try t.expectEqual(@as(usize, 0), hr.ids.len);
}

test "mistral5_stream: ragged short NAX rows match permuted co-batches" {
    if (!@import("sushi_device").current().has(.matrix_g17)) return;
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const E: usize = 12;
    const L: usize = 128;
    const max_H: usize = 160;
    const heights = [E]u32{ 32, 64, 96, 128, 160, 64, 32, 96, 128, 160, 64, 96 };

    var shard = SynthShard{ .allocator = allocator };
    defer shard.deinit();
    var prng = std.Random.DefaultPrng.init(0x7DAD570001);
    const rng = prng.random();
    var offsets: [E + 1]u64 = undefined;
    for (0..E) |e| {
        offsets[e] = shard.data.items.len;
        const h: usize = heights[e];
        const mode: u8 = @intCast(e % 3);
        try addSynthRaggedMatrix(allocator, rng, &shard, e, 1, h, L, mode);
        try addSynthRaggedMatrix(allocator, rng, &shard, e, 2, L, h, mode);
    }
    offsets[E] = shard.data.items.len;
    try shard.add("layers.0.experts.expert_h", "U32", &.{E}, std.mem.sliceAsBytes(&heights));
    try shard.add("layers.0.experts.offsets", "U64", &.{E + 1}, std.mem.sliceAsBytes(&offsets));
    try shard.write(io, tmp.dir, "ragged-00001.safetensors");

    const c = synthConfig(E, 4, L, max_H, true);
    var src = try store.Source.open(io, allocator, tmp.dir);
    defer src.deinit();
    var plan = store.Plan{ .src = &src };
    _ = try plan.bank("layers.0.", c.moe);
    var res_storage = try plan.load(allocator);
    defer res_storage.deinit();
    const bank = try @import("mistral5_weights.zig").bindRaggedBankForTest(&res_storage, "layers.0.", c.moe);

    const nax_cap: usize = @intCast(lossless.naxMinRows());
    const want = [3]usize{ nax_cap * 4 / 10, nax_cap * 7 / 10, nax_cap -| 1 };
    for (want) |arc_raw| {
        const arc = if (arc_raw > 60) 60 else arc_raw;
        const rows = if (arc >= nax_cap) nax_cap -| 1 else arc;
        if (rows < 2 or rows >= nax_cap) continue;

        var xf: [64][L]f32 = undefined;
        for (0..64) |r| {
            for (0..L) |j| {
                xf[r][j] = @as(f32, @floatFromInt(@as(i32, @intCast((r * 41 + j * 23 + 11) % 101)) - 50)) / 32.0;
            }
        }
        const x_row = try api.newData(&xf, &.{ 64, L }, .float32);
        defer api.free(x_row);
        const x_bf = try api.astype(x_row, .bfloat16);
        defer api.free(x_bf);
        var sub_x: [64 * L]u16 = undefined;
        const Xmlen = L * 64;
        const bf_all: []const u16 = try api.data(u16, x_bf);
        if (bf_all.len != Xmlen) return error.TestUnexpectedResult;
        for (0..rows) |r| {
            for (0..L) |j| sub_x[r * L + j] = bf_all[r * L + j];
        }

        var slots_a: [64]CacheSlotId = undefined;
        for (0..64) |r| {
            slots_a[r] = CacheSlotId.fromIndex((r * 7 + arc) % E);
        }

        const xa_arr = try api.newData(&sub_x, &.{ @intCast(rows), L }, .bfloat16);
        defer api.free(xa_arr);
        const out_a = try shortNaxPairs(xa_arr, slots_a[0..rows], bank, 16.0);
        defer api.free(out_a);

        var perm: [64]usize = undefined;
        for (0..64) |r| perm[r] = r;
        var prng_b = std.Random.DefaultPrng.init(0x77_1234_0000 + @as(u64, @intCast(rows)));
        const rnd = prng_b.random();
        var n: usize = rows;
        while (n > 1) {
            n -= 1;
            const j = rnd.uintLessThan(usize, n + 1);
            std.mem.swap(usize, &perm[n], &perm[j]);
        }

        var sub_b: [64 * L]u16 = undefined;
        var slots_b: [64]CacheSlotId = undefined;
        for (0..rows) |r| {
            for (0..L) |j| sub_b[r * L + j] = sub_x[perm[r] * L + j];
            slots_b[r] = slots_a[perm[r]];
        }

        const xb_arr = try api.newData(&sub_b, &.{ @intCast(rows), L }, .bfloat16);
        defer api.free(xb_arr);
        const out_b = try shortNaxPairs(xb_arr, slots_b[0..rows], bank, 16.0);
        defer api.free(out_b);

        const va = try api.data(f32, out_a);
        const vb = try api.data(f32, out_b);
        for (0..rows) |r| {
            try std.testing.expectEqualSlices(f32, va[perm[r] * L .. perm[r] * L + L], vb[r * L .. (r + 1) * L]);
        }
    }
}
