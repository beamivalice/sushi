//! Zero-overhead client facade for `expert_stream` and its submodules (`cache`, `metrics`,
//! `bias_auto`, `slabs`, `prefetch`, `store`, `spec`, `decode_overlap`, `borrow`, `prefetch_ctl`).
//!
//! Layout-verified mirrors (`assertIdenticalLayout` in `expert_io_tp_exports.zig`) keep hot
//! header fields (`Engine.plan.resident`, `borrow_from`, `layers`, `Prepared.gate/up/down/
//! remapped/quant_raw/ragged`, `Clock`, `RouteDetail`, `Adaptive`, `specMatches`, `specPickHeld`,
//! `refreshSpecMap`) 0-ns inline, while dispatching heavy methods through `expert_io_tp_call.zig`.
const std = @import("std");
const cells = @import("expert_io_tp_cells.zig");
const tensor_types = @import("tensor/types.zig");
const err_name = @import("err_name.zig");
const sushi_trellis = @import("sushi_trellis");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const io_types = @import("expert_io_types.zig");
const expert_bias_math = @import("expert_bias/math.zig");
const expert_bias_preset = @import("expert_bias/preset.zig");
const expert_bias_ctrl = @import("expert_bias/controller.zig");
pub const quant = @import("expert_quant.zig");

/// Per-group overflow counts for a dry ranged split bank (`Ragged.initSplit`): gives every spillable rate group
/// (`kept[g] > slots[g]`) its exact upper-bound spill `kept[g] -| slots[g]` so `sum(slots[g] + overflow[g]) ==
/// sum(max(slots[g], kept[g])) <= PREFILL_MAX_EXPERTS` for models up to `PREFILL_MAX_EXPERTS` experts (e.g. 384-expert
/// DeepSeek-V4.1), matching live `Engine.prepareSplit` pool-for-pool without starving trailing rate groups.
/// If a model ever exceeds `max_experts`, reserves 1 spill slot per spillable group first before distributing the rest.
pub fn drySplitOverflow(
    kept: []const u32,
    slots: []const u32,
    max_experts: u32,
    out: *[quant.rate_group_limit]u32,
) []const u32 {
    const count = kept.len;
    std.debug.assert(count == slots.len and count <= quant.rate_group_limit);
    out.* = @splat(0);
    var cache_total: u32 = 0;
    var want: [quant.rate_group_limit]u32 = @splat(0);
    var want_total: u64 = 0;
    for (0..count) |g| {
        cache_total +|= slots[g];
        want[g] = kept[g] -| slots[g];
        want_total += want[g];
    }
    var room: u32 = max_experts -| cache_total;
    if (want_total <= room) {
        @memcpy(out[0..count], want[0..count]);
        return out[0..count];
    }
    for (0..count) |g| {
        if (want[g] > 0 and room > 0) {
            out[g] = 1;
            room -= 1;
        }
    }
    for (0..count) |g| {
        const extra = @min(want[g] -| out[g], room);
        out[g] += extra;
        room -= extra;
    }
    return out[0..count];
}
const plan_types = @import("expert_plan_types.zig");
const call_mod = @import("expert_io_tp_call.zig");
const split = @import("unit_split.zig");

const Arr = tensor_types.Array;
const Stream = tensor_types.Stream;
const DType = tensor_types.Dtype;
const Ragged = sushi_trellis.Ragged;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

pub const PrefetchCredit = prefetch_plan.PrefetchCredit;
pub const Geometry = quant.Geometry;
pub const ExpertStore = @import("expert_store_types.zig").ExpertStore;

pub const FillWaitHook = cells.FillWaitHook;
pub const FillWaitGuard = cells.FillWaitGuard;
pub const active_fill_wait_hook_tls = cells.expert_stream_fill_wait_hook_tls;

pub fn armFillWaitHook(hook: FillWaitHook) FillWaitGuard {
    const slot = active_fill_wait_hook_tls.get();
    const prev = slot.*;
    slot.* = hook;
    return .{ .prev = prev };
}

pub fn activeFillWaitHook() ?FillWaitHook {
    return active_fill_wait_hook_tls.get().*;
}

pub const SharedState = cells.ExpertStreamSharedState;
pub const state_cell = cells.expert_stream_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const HELD_MAX: usize = 2 * quant.component_count;
pub const PENDING_READERS_MAX: usize = 2 * HELD_MAX;
pub const BREAKDOWN_EVERY: u64 = 64;

// ── Metrics (`expert_stream/metrics.zig`) ──────────────────────────────────

pub const RouteDetailClient = struct {
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    pub fn totalNs(self: RouteDetailClient) u64 {
        return self.build_ns +| self.x_wait_ns +| self.ids_wait_ns +| self.read_ns;
    }
};

pub const RouteClass = struct {
    layers: u32 = 0,
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    pub fn add(self: *RouteClass, detail: RouteDetailClient) void {
        self.layers += 1;
        self.build_ns +|= detail.build_ns;
        self.x_wait_ns +|= detail.x_wait_ns;
        self.ids_wait_ns +|= detail.ids_wait_ns;
        self.read_ns +|= detail.read_ns;
    }
};

pub const BreakdownClient = struct {
    forward: u64 = 0,
    rows: usize = 0,
    wall_ns: u64 = 0,
    route_ns: u64 = 0,
    fill_ns: u64 = 0,
    compute_ns: u64 = 0,
    fill_bytes: u64 = 0,
    hits: u64 = 0,
    union_members: u64 = 0,
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hosted_ns: u64 = 0,
    pf_hit: u64 = 0,
    pf_wasted: u64 = 0,
    pf_late: u64 = 0,
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    probe: bool = false,

    pub fn otherNs(self: BreakdownClient) u64 {
        const accounted = self.route_ns +| self.fill_ns +| self.compute_ns +| self.copy_ns;
        return if (self.wall_ns > accounted) self.wall_ns - accounted else 0;
    }
};

pub const LayerStatsClient = struct {
    groups: u64 = 0,
    union_members: u64 = 0,
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    fill_bytes: u64 = 0,
    host_sync_ns: u64 = 0,
    host_routes: u64 = 0,
    fill_ns: u64 = 0,
    fill_wait_ns: u64 = 0,
    compute_ns: u64 = 0,
    hosted_ns: u64 = 0,
    pf_hit: u64 = 0,
    pf_wasted: u64 = 0,
    pf_late: u64 = 0,
};

pub const ClockClient = struct {
    io: std.Io,
    start: std.Io.Timestamp,
    mark_ns: u64 = 0,

    pub fn init() ClockClient {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .start = std.Io.Timestamp.now(io, .boot) };
    }

    pub fn lap(self: *ClockClient) u64 {
        const cumulative: u64 = @intCast(self.start.untilNow(self.io, .boot).nanoseconds);
        const delta = cumulative - self.mark_ns;
        self.mark_ns = cumulative;
        return delta;
    }
};

// ── Cache (`expert_stream/cache.zig`) ──────────────────────────────────────

pub const Binding = struct {
    expert: u16,
    slot: ?u16,
    hit: bool,
};

pub const GroupResolution = struct {
    union_ids: []u16,
    remapped: []u16,
    bindings: []Binding,
    hits: usize,
    misses: usize,
    declined: usize,
    evictions: usize = 0,
    workspace: bool,

    pub fn deinit(self: *GroupResolution, allocator: std.mem.Allocator) void {
        allocator.free(self.union_ids);
        allocator.free(self.remapped);
        allocator.free(self.bindings);
        self.* = undefined;
    }
};

pub const EvictionPolicyClient = enum(u8) {
    lru,
    slru,
};

pub const EnvPolicy = struct {
    policy: EvictionPolicy,
    explicit: bool,
    unknown: ?[]const u8 = null,
};

/// Parses `SUSHI_EXPERT_CACHE_POLICY` (`""` or `"slru"` -> `.slru`, `"lru"` -> `.lru`; `null` if unknown).
pub fn parseEvictionPolicy(raw: []const u8) ?EvictionPolicy {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "slru")) return .slru;
    if (std.ascii.eqlIgnoreCase(s, "lru")) return .lru;
    return null;
}

/// Reads `SUSHI_EXPERT_CACHE_POLICY` (`lru` or `slru`; default `slru`).
pub fn policyFromEnv() EnvPolicy {
    const raw = std.c.getenv("SUSHI_EXPERT_CACHE_POLICY") orelse return .{ .policy = .slru, .explicit = false };
    const s = std.mem.span(raw);
    if (parseEvictionPolicy(s)) |p| return .{ .policy = p, .explicit = true };
    return .{ .policy = .slru, .explicit = true, .unknown = s };
}

pub const CacheSnapshot = struct {
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    prefetch_seq: []u64,
    segments: []u8,
    tick: u64,
    next_prefetch_seq: u64,
    protected_count: u16,
};

pub const AgedSlot = struct { slot: u16, seg: u8 = 0, age: u64 };

pub const CacheUndo = union(enum) {
    touched: struct { tick: u64, protected_count: u16, first: usize, end: usize },
    full: CacheSnapshot,
};

pub const RouteScratchClient = struct {
    last: []usize = &.{},
    counts: []u32 = &.{},
    union_slots: []u16 = &.{},
    position: []i32 = &.{},
    to_slot: []u16 = &.{},
    local: std.ArrayList(u16) = .empty,
    order: std.ArrayList(usize) = .empty,
    union_ids: std.ArrayList(u16) = .empty,
    bindings: std.ArrayList(Binding) = .empty,
    remapped: std.ArrayList(u16) = .empty,
    in_route: bool = false,

    pub fn begin(self: *RouteScratchClient, allocator: std.mem.Allocator, picks: usize, max_experts: usize) !void {
        return call_mod.call("es_rsBegin", .{ @as(*anyopaque, @ptrCast(self)), allocator, picks, max_experts });
    }

    pub fn end(self: *RouteScratchClient) void {
        call_mod.call("es_rsEnd", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn deinit(self: *RouteScratchClient, allocator: std.mem.Allocator) void {
        call_mod.call("es_rsDeinit", .{ @as(*anyopaque, @ptrCast(self)), allocator });
    }
};

pub const GroupCacheClient = struct {
    allocator: std.mem.Allocator,
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    prefetch_seq: []u64,
    segments: []u8,
    swap_starved: []u8,
    tick: u64 = 0,
    next_prefetch_seq: u64 = 0,
    protected_cap: u16 = 0,
    protected_count: u16 = 0,
    policy: EvictionPolicyClient = .slru,

    pub fn empty(allocator: std.mem.Allocator) GroupCacheClient {
        return .{
            .allocator = allocator,
            .expert_to_slot = &.{},
            .slot_to_expert = &.{},
            .ages = &.{},
            .ready = &.{},
            .prefetch_seq = &.{},
            .segments = &.{},
            .swap_starved = &.{},
        };
    }

    pub fn init(allocator: std.mem.Allocator, capacity: u16, expert_count: u16) !GroupCacheClient {
        var out: GroupCacheClient = undefined;
        try call_mod.call("es_gcInit", .{ allocator, capacity, expert_count, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn initWithPolicy(allocator: std.mem.Allocator, capacity: u16, expert_count: u16, policy: EvictionPolicyClient) !GroupCacheClient {
        var out: GroupCacheClient = undefined;
        try call_mod.call("es_gcInitWithPolicy", .{ allocator, capacity, expert_count, @as(u8, @backingInt(policy)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *GroupCacheClient) void {
        call_mod.call("es_gcDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn reset(self: *GroupCacheClient) void {
        call_mod.call("es_gcReset", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn resolveInto(self: *GroupCacheClient, scratch: *RouteScratchClient, experts: []const u16, comptime write_remapped: bool) !GroupResolution {
        var out: GroupResolution = undefined;
        try call_mod.call("es_gcResolveInto", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(scratch)), experts, write_remapped, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn resolveIntoPinned(self: *GroupCacheClient, scratch: *RouteScratchClient, experts: []const u16, pinned: []const u16, comptime write_remapped: bool) !GroupResolution {
        var out: GroupResolution = undefined;
        try call_mod.call("es_gcResolveIntoPinned", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(scratch)), experts, pinned, write_remapped, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn markReady(self: *GroupCacheClient, slot: u16) void {
        call_mod.call("es_gcMarkReady", .{ @as(*anyopaque, @ptrCast(self)), slot });
    }

    pub fn invalidateUnready(self: *GroupCacheClient) void {
        call_mod.call("es_gcInvalidateUnready", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn touchHit(self: *GroupCacheClient, slot: u16) void {
        call_mod.call("es_gcTouchHit", .{ @as(*anyopaque, @ptrCast(self)), slot });
    }

    pub fn cachedMask(self: *const GroupCacheClient, out: []bool) void {
        call_mod.call("es_gcCachedMask", .{ @as(*const anyopaque, @ptrCast(self)), out });
    }

    pub fn collectReady(self: *const GroupCacheClient, out: []u16) []u16 {
        const n = call_mod.call("es_gcCollectReady", .{ @as(*const anyopaque, @ptrCast(self)), out });
        return out[0..n];
    }
};

pub fn refreshSpecMap(expert_to_slot: []const i32, ready: []const bool, out: []i32) bool {
    var changed = false;
    for (out, expert_to_slot) |*cached, raw| {
        const now: i32 = if (raw >= 0 and ready[@intCast(raw)]) raw else -1;
        if (cached.* != now) {
            cached.* = now;
            changed = true;
        }
    }
    return changed;
}

pub fn specPickHeld(map: []const i32, expert: u16, slot: u16) bool {
    return expert < map.len and map[expert] >= 0 and map[expert] == slot;
}

pub fn specMatches(map: []const i32, ids: []const u16, remapped: []const u16, workspace: bool) bool {
    if (workspace or ids.len != remapped.len) return false;
    for (ids, remapped) |expert, slot| if (!specPickHeld(map, expert, slot)) return false;
    return true;
}

// ── BiasAuto (`expert_stream/bias_auto.zig`) ───────────────────────────────

pub const bias_auto = struct {
    pub const samples_per_layer = 512;
    pub const min_ratio_mult: f32 = 0.25;
    pub const max_ratio_mult: f32 = 3.0;
    pub const sample_stride: u64 = 8;

    pub fn stallLimit(layers: usize) u64 {
        return @as(u64, layers) * samples_per_layer * sample_stride * 4;
    }

    pub fn key(model_dir: []const u8, layers: u16, experts: u16, per_expert_bytes: u64) u64 {
        var h = std.hash.Wyhash.init(0x5a51);
        h.update(model_dir);
        h.update(std.mem.asBytes(&layers));
        h.update(std.mem.asBytes(&experts));
        h.update(std.mem.asBytes(&per_expert_bytes));
        return h.final();
    }

    pub const Calibrator = if (split.call_expert_io_tp_extern) CalibratorClient else @import("module_root").expert_io_tp_backend.es_bias_auto.Calibrator;
    pub const CalibratorClient = struct {
        allocator: std.mem.Allocator,
        layers: usize,
        experts: usize,
        samples: []f32,
        counts: []u32,
        seen: []u32,
        total: u64 = 0,

        pub fn init(allocator: std.mem.Allocator, layers: usize, experts: usize) !*CalibratorClient {
            const raw = try call_mod.call("es_calInit", .{ allocator, layers, experts });
            return @ptrCast(@alignCast(raw));
        }

        pub fn deinit(self: *CalibratorClient) void {
            call_mod.call("es_calDeinit", .{@as(*anyopaque, @ptrCast(self))});
        }

        pub fn shouldSample(self: *CalibratorClient, layer: usize) bool {
            return call_mod.call("es_calShouldSample", .{ @as(*anyopaque, @ptrCast(self)), layer });
        }

        pub fn addGaps(self: *CalibratorClient, layer: usize, values: []const f32, experts: usize) void {
            call_mod.call("es_calAddGaps", .{ @as(*anyopaque, @ptrCast(self)), layer, values, experts });
        }

        pub fn complete(self: *const CalibratorClient) bool {
            return call_mod.call("es_calComplete", .{@as(*const anyopaque, @ptrCast(self))});
        }

        pub fn buildRatios(self: *CalibratorClient) !?[]f32 {
            return call_mod.call("es_calBuildRatios", .{@as(*anyopaque, @ptrCast(self))});
        }
    };

    pub const Adaptive = if (split.call_expert_io_tp_extern) AdaptiveClient else @import("module_root").expert_io_tp_backend.es_bias_auto.Adaptive;
    pub const AdaptiveClient = struct {
        start: f32,
        target: f32,
        floor: f32,
        ceiling: f32,
        ema: f64 = -1,
        forwards: u64 = 0,
        since_adjust: u64 = 0,

        pub const ema_shift = 5;
        pub const adjust_every = 64;
        pub const band_lo = 0.97;
        pub const band_hi = 0.99;
        pub const up_mult = 1.25;
        pub const down_mult = 0.875;
        pub const floor_mult = 0.5;
        pub const ceiling_mult = 2.0;

        pub fn init(start: f32) AdaptiveClient {
            const t = if (start > 0 and std.math.isFinite(start)) start else 0;
            return .{ .start = t, .target = t, .floor = t * floor_mult, .ceiling = t * ceiling_mult };
        }

        pub fn reset(self: *AdaptiveClient) void {
            self.target = self.start;
            self.ema = -1;
            self.forwards = 0;
            self.since_adjust = 0;
        }

        pub fn feed(self: *AdaptiveClient, hits: u64, total: u64) ?f32 {
            if (total == 0 or hits > total) return null;
            const rate = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
            const sample = self.forwards +| 1;
            const div: f64 = @floatFromInt(if (sample < (1 << ema_shift)) sample else 1 << ema_shift);
            if (self.ema < 0) {
                self.ema = rate;
            } else {
                self.ema += (rate - self.ema) / div;
            }
            self.forwards += 1;
            self.since_adjust += 1;
            if (self.since_adjust < adjust_every) return null;
            var next = self.target;
            if (self.ema < band_lo) {
                next = @min(self.target * up_mult, self.ceiling);
            } else if (self.ema > band_hi) {
                next = @max(self.target * down_mult, self.floor);
            }
            if (!std.math.isFinite(next)) return null;
            if (next == self.target) {
                self.since_adjust = adjust_every;
                return null;
            }
            self.target = next;
            self.since_adjust = 0;
            return next;
        }
    };

    pub fn loadProfile(allocator: std.mem.Allocator, k: u64, layers: usize, experts: usize) ?[]f32 {
        return call_mod.call("es_biasLoadProfile", .{ allocator, k, layers, experts });
    }

    pub fn saveProfile(profile: []const f32, layers: usize, experts: usize, k: u64) void {
        call_mod.call("es_biasSaveProfile", .{ profile, layers, experts, k });
    }

    pub fn scaleProfile(allocator: std.mem.Allocator, ratios: []const f32, target_mean: f32) ![]f32 {
        return call_mod.call("es_biasScaleProfile", .{ allocator, ratios, target_mean });
    }

    pub fn scaleProfileInto(out: []f32, ratios: []const f32, target_mean: f32) void {
        call_mod.call("es_biasScaleProfileInto", .{ out, ratios, target_mean });
    }
};

// ── Slabs & Txn Mirrors (`expert_stream/{slabs,txn}.zig`) ──────────────────

pub const SlabOperand = struct {
    present: bool = false,
    slab: ?*io_types.PageSlab = null,
    payload: ?*anyopaque = null,
    array: Arr = .{ .ctx = null },
    stride: usize,
    count: u32,
};

pub const HeldLease = struct {
    slab: *io_types.PageSlab,
    lease: io_types.Lease,
};

pub const ScaleRead = struct { expert: u16, dst: [quant.component_count][]u8 = @splat(&.{}) };

pub const KeptScales = struct {
    entries: []?[]u8,
    experts: usize,
    bytes: u64 = 0,
    read: u64 = 0,
    served: u64 = 0,
};

pub const FillScratch = struct {
    spans: std.ArrayList(io_types.FillSpan) = .empty,
    scale_reads: std.ArrayList(ScaleRead) = .empty,
};

pub const FillTxn = struct {
    pub const max_sets = 2;
    pub const BeginMode = enum { all, present_only };
    pub const State = enum { active, committed, rolled_back };

    const SlabSet = struct {
        slabs: []SlabOperand = &.{},
        begun: usize = 0,
        skip_absent: bool = false,
        retired: bool = false,
        leased: bool = false,
    };

    const CacheSlot = struct {
        cache: *GroupCacheClient,
        undo: CacheUndo,
    };

    allocator: std.mem.Allocator,
    age_log: ?*std.ArrayList(AgedSlot) = null,
    caches: [quant.rate_group_limit]CacheSlot = undefined,
    cache_count: usize = 0,
    sets: [max_sets]SlabSet = @splat(.{}),
    set_count: usize = 0,
    held: [HELD_MAX]?HeldLease = @splat(null),
    held_count: usize = 0,
    marks: std.ArrayList(usize) = .empty,
    io_started: bool = false,
    state: State = .active,
};

pub const GroupedLayerClient = struct {
    groups: quant.LayerGroups,
    hidden: u32,
    inter: u32,
    slots: [quant.rate_group_limit]u32 = @splat(0),
    slot_base: [quant.rate_group_limit]u32 = @splat(0),
    union_base: [quant.rate_group_limit]u32 = @splat(0),
    cache_slots: u32 = 0,
    cache_off: [quant.rate_group_limit][3]u64 = @splat(@splat(0)),
    union_off: [quant.rate_group_limit][3]u64 = @splat(@splat(0)),
    caches: [quant.rate_group_limit]GroupCacheClient = undefined,
    caches_made: usize = 0,
    cache_ragged: Ragged = .{},
    union_ragged: Ragged = .{},
    tile_major: bool = false,
    source_tile_major: bool = false,
    policy: EvictionPolicyClient = .slru,

    pub fn expertCount(self: *const GroupedLayerClient) usize {
        const last = self.groups.count - 1;
        return @as(usize, self.groups.base[last]) + self.groups.experts[last];
    }
};

pub const LayerStateClient = struct {
    cache: GroupCacheClient,
    grouped: ?*GroupedLayerClient = null,
    active: bool = false,
    borrowed: bool = false,
    aliased: bool = false,
    alias_slices: [][]align(io_types.align_bytes) u8 = &.{},
    saved: []u16 = &.{},
    lent: u64 = 0,
    lent_read: i64 = 0,
    resident_map: Arr = .{ .ctx = null },
    starved: []u8 = &.{},
    slabs: []SlabOperand = &.{},
    stats: LayerStatsClient = .{},
    route_trace: RouteTraceAcc = .{},
    spec_host: []i32 = &.{},
    spec_slots: Arr = .{ .ctx = null },
    spec_raw: Arr = .{ .ctx = null },
    spec_slots_idle: Arr = .{ .ctx = null },
    spec_raw_idle: Arr = .{ .ctx = null },
    spec_pen: Arr = .{ .ctx = null },
    spec_pen_idle: Arr = .{ .ctx = null },
    spec_fixed: bool = false,
    spec_dirty: bool = false,
    spec_bias: f32 = -1,

    pub const RouteTraceAcc = struct {
        flips: u64 = 0,
        dlogit_sum: f64 = 0,
        starved: u64 = 0,
        pf_hit: u64 = 0,
        pf_wasted: u64 = 0,
        pf_late: u64 = 0,

        pub fn take(self: *RouteTraceAcc) RouteTraceAcc {
            const out = self.*;
            self.* = .{};
            return out;
        }
    };

    pub fn refreshSpec(self: *LayerStateClient, allocator: std.mem.Allocator, s: Stream, cache_bias: f32) !void {
        return call_mod.call("es_layerRefreshSpec", .{ @as(*anyopaque, @ptrCast(self)), allocator, s, cache_bias });
    }
};

// ── Prefetch & Spec / Borrow / DecodeOverlap Mirrors ───────────────────────

pub const ProbeReadingClient = struct { bps: [3]f64, max_bps: f64 };
pub const AsyncKind = enum { resident, warm_cache };
pub const AsyncTask = if (split.call_expert_io_tp_extern) AsyncTaskClient else @import("module_root").expert_io_tp_backend.es_prefetch_mod.AsyncTask;
pub const AsyncTaskClient = struct {
    thread: std.Thread,
    kind: AsyncKind,
    err: err_name.Result(void) = .of({}),
    handled: bool = false,
    bytes: u64 = 0,
    elapsed_ns: u64 = 0,
};

pub const PickScore = enum {
    sigmoid,
    sqrt_softplus,
};

pub const RouterScoreKind = expert_bias_math.RouterScoreKind;
pub const CacheBiasScale = expert_bias_preset.CacheBiasScale;
pub const BiasController = expert_bias_ctrl.BiasController;
pub const BiasReconfigureOptions = expert_bias_ctrl.ReconfigureOptions;

pub fn rankPicks(
    comptime mode: PickScore,
    logits: []const f32,
    bias: []const f32,
    penalty: ?[]const f32,
    out: []u16,
    best: []f32,
) void {
    call_mod.call("es_rankPicks", .{ @as(u8, @backingInt(mode)), logits, bias, penalty, out, best });
}

pub fn rankPicksBiased(
    comptime mode: PickScore,
    logits: []const f32,
    bias: []const f32,
    cached_map: ?[]const i32,
    delta: f32,
    b0: f32,
    out: []u16,
    best: []f32,
) void {
    call_mod.call("es_rankPicksBiased", .{ @as(u8, @backingInt(mode)), logits, bias, cached_map, delta, b0, out, best });
}

pub const Prefetcher = struct {
    pub const rows_max = 16;
    pub const cand_max = 12;
    pub const jobs_max = 32;
};

pub const VisitSpecCache = struct {
    pub const Entry = struct {
        layer: u16 = 0,
        rows: u8 = 0,
        n: u8 = 0,
        cand: [prefetch_plan.candidates_max]u16 = @splat(0),
        score: [prefetch_plan.candidates_max]f32 = @splat(0),
    };
    entries: []Entry = &.{},
};

pub const BiasSourceClient = union(enum) {
    skip,
    tensor: Arr,
    zeros: usize,
};

pub fn initPrefetchBiases(gpa: std.mem.Allocator, s: Stream, sources: []const BiasSource, out: []?[]f32) !void {
    return call_mod.call("es_initPrefetchBiases", .{ gpa, s, @as(*const anyopaque, @ptrCast(sources.ptr)), sources.len, out });
}

pub fn initPrefetchBiasesWithAnchors(gpa: std.mem.Allocator, s: Stream, sources: []const BiasSource, out: []?[]f32, out_b0: ?[]f32) !void {
    return call_mod.call("es_initPrefetchBiasesWithAnchors", .{ gpa, s, @as(*const anyopaque, @ptrCast(sources.ptr)), sources.len, out, out_b0 });
}

pub fn freePrefetchBiases(gpa: std.mem.Allocator, biases: []?[]f32) void {
    call_mod.call("es_freePrefetchBiases", .{ gpa, biases });
}

pub const SpecRouteClient = struct {
    slots: Arr,
    raw: Arr,
    starved: []const u8,
    host: []const i32,
    operands: [quant.component_count]Arr,
};

pub const GroupedSpecClient = struct {
    slots: Arr,
    host: []const i32,
    bank: *const Ragged,
};

pub const LayerPoolsClient = struct {
    groups: quant.LayerGroups = .{},
    slots: [quant.rate_group_limit]u32 = @splat(0),

    pub fn groupCount(self: *const LayerPoolsClient) usize {
        return self.groups.count;
    }

    pub fn groupOf(self: *const LayerPoolsClient, expert: u16) u8 {
        return if (self.groups.count <= 1) 0 else self.groups.groupOf(expert);
    }

    pub fn slotsOf(self: *const LayerPoolsClient, g: usize) u32 {
        return self.slots[g];
    }

    pub fn keptOf(self: *const LayerPoolsClient, g: usize) u16 {
        return self.groups.keptOf(g);
    }

    pub fn minSlots(self: *const LayerPoolsClient) u32 {
        var m: u32 = std.math.maxInt(u32);
        for (0..self.groups.count) |g| m = @min(m, self.slots[g]);
        return if (m == std.math.maxInt(u32)) 0 else m;
    }
};

pub const ResidentRouteClient = struct { map: Arr, bank: *const Ragged };

pub const AliasPlanClient = struct {
    borrow_from: u16,
    layer_count: u16,
    total_bytes: u64,
};

pub const DecodeOverlapClient = struct {
    pub const max_picks: usize = 256;

    const AdmittedMiss = struct {
        g: u8,
        cache_slot: u16,
        union_pos: u16,
    };

    layer_index: u16,
    gl: *GroupedLayerClient,
    txn: FillTxn,
    union_set_idx: usize = 0,
    task: *anyopaque,
    joined: bool = true,
    hit_slots: [max_picks]u16 = undefined,
    union_slots: [max_picks]u16 = undefined,
    cache_slots: [max_picks]u16 = undefined,
    miss_positions: [max_picks]u32 = undefined,
    n_picks: usize = 0,
    n_miss_positions: usize = 0,
    admitted: [max_picks]AdmittedMiss = undefined,
    n_admitted: usize = 0,
    scale_reads: [max_picks]ScaleRead = undefined,
    n_scale_reads: usize = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_evictions: u64 = 0,
    total_union_members: u64 = 0,
    fill_bytes: u64 = 0,

    pub fn cacheBank(self: *const DecodeOverlapClient) *const Ragged {
        return &self.gl.cache_ragged;
    }

    pub fn hitSlots(self: *const DecodeOverlapClient) []const u16 {
        return self.hit_slots[0..self.n_picks];
    }

    pub fn cacheSlots(self: *const DecodeOverlapClient) []const u16 {
        return self.cache_slots[0..self.n_picks];
    }

    pub fn missPositions(self: *const DecodeOverlapClient) []const u32 {
        return self.miss_positions[0..self.n_miss_positions];
    }

    pub fn deinit(self: *DecodeOverlapClient) void {
        call_mod.call("es_decodeOverlapDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }
};

// ── Options, Prepared, Engine ──────────────────────────────────────────────

pub const OptionsClient = struct {
    io_workers: usize = 8,
    bounce_size: usize = 16 * 1024 * 1024,
    layout: quant.Layout = .bf16_fused,
    drop_owned: ?*expert_usage.Drop = null,
    tile_major: bool = false,
    cache_bias: f32 = 0,
    cache_bias_label: ?[]const u8 = null,
    defer_resident_load: bool = false,
    cache_bias_auto: bool = false,
    cache_bias_adaptive: bool = false,
    catalog: ?*const CheckpointCatalog = null,
    visit_layers: ?[]const u16 = null,
    score_kind: expert_bias_math.RouterScoreKind = .pre_softmax_logit,
    bias_scale: expert_bias_preset.CacheBiasScale = expert_bias_preset.CacheBiasScale.unified,
};

pub const PreparedClient = struct {
    allocator: std.mem.Allocator,
    gate: Arr = .{ .ctx = null },
    up: Arr = .{ .ctx = null },
    down: Arr = .{ .ctx = null },
    remapped: []u16,
    remapped_slot: ?u8 = null,
    remapped_owner: ?*EngineClient = null,
    raw_gate_up: Arr = .{ .ctx = null },
    raw_down: Arr = .{ .ctx = null },
    quant_raw: [quant.component_count]Arr = @splat(.{ .ctx = null }),
    quantized: bool = false,
    owns_quant_views: bool = false,
    workspace: bool = false,
    ragged: ?*const Ragged = null,
    held: [HELD_MAX]?HeldLease = @splat(null),
    defer_to: ?*EngineClient = null,
    split: ?*Ragged = null,
    staged: ?*anyopaque = null,

    pub inline fn quantOperand(self: *const PreparedClient, c: quant.Component) Arr {
        return self.quant_raw[@backingInt(c)];
    }

    pub fn deinitImmediate(self: *PreparedClient) void {
        call_mod.call("es_preparedDeinitImmediate", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn freeRemapped(self: *PreparedClient) void {
        call_mod.call("es_preparedFreeRemapped", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn deinit(self: *PreparedClient) void {
        call_mod.call("es_preparedDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }
};

const SelfMod = @This();

/// Layout-verified mirror of `expert_stream.Engine` (`assertIdenticalLayout` in `expert_io_tp_exports.zig`).
pub const EngineClient = struct {
    pub const remapped_inline_cap: usize = 32;
    pub const remapped_pool_slots: usize = 32;

    pub const SpecRoute = SelfMod.SpecRouteClient;
    pub const GroupedSpec = SelfMod.GroupedSpecClient;
    pub const LayerPools = SelfMod.LayerPoolsClient;
    pub const DecodeOverlap = SelfMod.DecodeOverlapClient;
    pub const ResidentRoute = SelfMod.ResidentRouteClient;
    pub const AliasPlan = SelfMod.AliasPlanClient;

    hosted_ticks_total: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),

    allocator: std.mem.Allocator align(std.atomic.cache_line),
    geometry: Geometry,
    kept: ?KeptScales = null,
    drop_owned: ?*expert_usage.Drop = null,
    drop_masks: []Arr = &.{},
    warm_usage: ?expert_usage.Usage = null,
    kept_scales_preloaded: bool = false,
    plan: plan_types.CachePlan,
    read_reported: u64 = 0,
    store: ExpertStore,
    layers: []LayerStateClient,
    visit_layers: ?[]u16 = null,
    visit_spec: VisitSpecCache = .{},
    s: Stream,
    forward_count: u64 = 0,
    io_pool: ?*anyopaque = null,
    prefetcher: ?*anyopaque = null,
    fds: []std.c.fd_t = &.{},
    union_slabs: []SlabOperand = &.{},
    grouped_union: []SlabOperand = &.{},
    union_elems: [3]usize = @splat(0),
    slab_imports: u64 = 0,
    fallback_imports: u64 = 0,
    fill_experts_total: u64 = 0,
    fill_bytes_total: u64 = 0,
    bulk_bytes_read: u64 = 0,
    fill_ns_total: u64 = 0,
    hosted_ns_forward: u64 = 0,
    hosted_overshoot_ns_forward: u64 = 0,
    hosted_ns_total: u64 = 0,
    cache_snapshots: u64 = 0,
    age_log: std.ArrayList(AgedSlot) = .empty,
    route_scratch: RouteScratchClient = .{},
    fill_scratch: FillScratch = .{},
    remapped_pool: [remapped_pool_slots][remapped_inline_cap]u16 = undefined,
    remapped_pool_free: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),
    copy_ns_total: u64 = 0,
    copy_bytes_total: u64 = 0,
    staged_routes: u64 = 0,
    pfq_last_total: u64 = 0,
    pfq_last_nowork: u64 = 0,
    pfq_last_fast: u64 = 0,
    pfq_last_inflight: u64 = 0,
    pfq_last_queued: u64 = 0,
    range_marks: bool = false,
    defer_split_bank: bool = false,
    warm_cache_only: bool = false,
    forward_clock: ClockClient,
    last: BreakdownClient = .{},
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    pending: [PENDING_READERS_MAX]?HeldLease = @splat(null),
    borrow_from: u16 = std.math.maxInt(u16),
    borrow_publish: ?*u64 = null,
    lent_publish: ?*u64 = null,
    lent_published: u64 = 0,
    swapped_ids: u64 = 0,
    swap_seen_ids: u64 = 0,
    swap_reported_at: u64 = 0,
    bias_ctrl: expert_bias_ctrl.BiasController = .{
        .allocator = std.heap.c_allocator,
        .layers = 0,
        .experts = 0,
        .score_kind = .pre_softmax_logit,
    },
    prefetch_b0_ptrs: []usize = &.{},
    prefetch_b0_vals: []f32 = &.{},
    bias_logged: bool = false,
    cache_bias: f32 = 0,
    cache_bias_label: ?[]const u8 = null,
    cache_bias_per_layer: ?[]f32 = null,
    bias_auto_ratios: ?[]f32 = null,
    bias_auto: ?*bias_auto.CalibratorClient = null,
    bias_auto_tick: u64 = 0,
    bias_adaptive: ?bias_auto.AdaptiveClient = null,
    warming: bool = false,
    bias_auto_key: u64 = 0,
    async_task: ?*AsyncTaskClient = null,
    resident_pending: bool = false,
    warm_done_async: bool = false,
    prefill_task: ?*anyopaque = null,
    prefill_prep: ?PreparedClient = null,
    prefill_spans: ?[]io_types.FillSpan = null,

    pub fn logPrefetchOn(tag: []const u8, pct: u8, auto: bool, probe: ProbeReadingClient, lead_rows: ?u8) void {
        call_mod.call("es_logPrefetchOn", .{ tag, pct, auto, @as(*const anyopaque, @ptrCast(&probe)), lead_rows });
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, requested_bytes: u64, s: Stream, opts: OptionsClient) !EngineClient {
        var out: EngineClient = undefined;
        try call_mod.call("es_initWithOptions", .{ allocator, model_dir, geometry, requested_bytes, s, @as(*const anyopaque, @ptrCast(&opts)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *EngineClient) void {
        call_mod.call("es_deinit", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn hostRoutes(self: *const EngineClient) u64 {
        var n: u64 = 0;
        for (self.layers) |*layer| n += layer.stats.host_routes;
        return n;
    }

    pub fn layerHits(self: *const EngineClient, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.hits else 0;
    }

    pub fn layerUnionMembers(self: *const EngineClient, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.union_members else 0;
    }

    pub fn unionBytes(self: *const EngineClient) u64 {
        return call_mod.call("es_unionBytes", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn setIoPoolJobHookForTest(self: *EngineClient, hook: ?*const anyopaque) void {
        comptime std.debug.assert(@import("build_options").test_seams);
        const f = @extern(*const fn (*anyopaque, ?*const anyopaque) callconv(.c) void, .{ .name = "sushi_expert_io_tp_test_set_io_pool_job_hook" });
        f(@ptrCast(self), hook);
    }

    pub fn attachTestFillPool(self: *EngineClient) !void {
        comptime std.debug.assert(@import("build_options").test_seams);
        const f = @extern(*const fn (*anyopaque) callconv(.c) bool, .{ .name = "sushi_expert_io_tp_test_attach_fill_pool" });
        if (!f(@ptrCast(self))) return error.OutOfMemory;
    }

    pub fn destroyTestFillPool(self: *EngineClient) void {
        comptime std.debug.assert(@import("build_options").test_seams);
        const f = @extern(*const fn (*anyopaque) callconv(.c) void, .{ .name = "sushi_expert_io_tp_test_destroy_fill_pool" });
        f(@ptrCast(self));
    }

    pub fn acquireAliasLease(self: *EngineClient) !void {
        return call_mod.call("es_acquireAliasLease", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn aliasPlan(self: *const EngineClient, borrow_from: u16, budget: ?u64) SelfMod.AliasPlanClient {
        var out: SelfMod.AliasPlanClient = undefined;
        call_mod.call("es_aliasPlan", .{ @as(*const anyopaque, @ptrCast(self)), borrow_from, budget, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn allResident(self: *const EngineClient) bool {
        return call_mod.call("es_allResident", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn applyBiasAuto(self: *EngineClient) void {
        call_mod.call("es_applyBiasAuto", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn awaitAsyncResidentLoad(self: *EngineClient) !void {
        return call_mod.call("es_awaitAsyncResidentLoad", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn awaitAsyncWarmCache(self: *EngineClient) !void {
        return call_mod.call("es_awaitAsyncWarmCache", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn beginDecodeOverlap(self: *EngineClient, layer_index: u16, occurrences: []const u16) !?SelfMod.DecodeOverlapClient {
        var out: SelfMod.DecodeOverlapClient = undefined;
        if (!try call_mod.call("es_beginDecodeOverlap", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }

    pub fn beginForward(self: *EngineClient) void {
        call_mod.call("es_beginForward", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn biasAutoActive(self: *EngineClient, layer: usize) bool {
        return call_mod.call("es_biasAutoActive", .{ @as(*anyopaque, @ptrCast(self)), layer });
    }

    pub fn biasAutoSample(self: *EngineClient, layer: usize, values: []const f32, experts: usize) void {
        call_mod.call("es_biasAutoSample", .{ @as(*anyopaque, @ptrCast(self)), layer, values, experts });
    }

    pub fn biasAutoSampleDelta(self: *EngineClient, layer: usize, scores: []const f32, bias: ?[]const f32, b0: f32, experts: usize) void {
        call_mod.call("es_biasAutoSampleDelta", .{ @as(*anyopaque, @ptrCast(self)), layer, scores, bias, b0, experts });
    }

    pub fn reconfigureCacheBias(self: *EngineClient, opts: BiasReconfigureOptions) anyerror!void {
        return call_mod.call("es_reconfigureCacheBias", .{ @as(*anyopaque, @ptrCast(self)), @as(*const anyopaque, @ptrCast(&opts)) });
    }

    pub fn cacheMapHost(self: *EngineClient, layer_index: u16) !?[]const i32 {
        return call_mod.call("es_cacheMapHost", .{ @as(*anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn fillPackedBiasHost(self: *EngineClient, layer_index: u16, base_bias: []const f32, b0: f32, out_packed: []f32) !bool {
        return call_mod.call("es_fillPackedBiasHost", .{ @as(*anyopaque, @ptrCast(self)), layer_index, base_bias, b0, out_packed });
    }

    pub fn borrowLayer(self: *EngineClient, li: u16) !u64 {
        return call_mod.call("es_borrowLayer", .{ @as(*anyopaque, @ptrCast(self)), li });
    }

    pub fn breakdown(self: *const EngineClient) BreakdownClient {
        var out: BreakdownClient = undefined;
        call_mod.call("es_breakdown", .{ @as(*const anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn cachePenalty(self: *EngineClient, layer_index: u16) !?Arr {
        return call_mod.call("es_cachePenalty", .{ @as(*anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn cachePenaltyHost(self: *EngineClient, layer_index: u16, out: []f32) !bool {
        return call_mod.call("es_cachePenaltyHost", .{ @as(*anyopaque, @ptrCast(self)), layer_index, out });
    }

    pub fn canBulkFillGrouped(self: *const EngineClient) bool {
        return call_mod.call("es_canBulkFillGrouped", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn canDecodeOverlap(self: *const EngineClient, layer_index: u16) bool {
        return call_mod.call("es_canDecodeOverlap", .{ @as(*const anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn canPrefetch(self: *const EngineClient, layer: u16) bool {
        return call_mod.call("es_canPrefetch", .{ @as(*const anyopaque, @ptrCast(self)), layer });
    }

    pub fn cancelPrefillSplit(self: *EngineClient) void {
        call_mod.call("es_cancelPrefillSplit", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn drainPendingReaders(self: *EngineClient) void {
        call_mod.call("es_drainPendingReaders", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn dropMask(self: *EngineClient, layer: u16, dtype: DType) !?Arr {
        return call_mod.call("es_dropMask", .{ @as(*anyopaque, @ptrCast(self)), layer, dtype });
    }

    pub fn fillStaged(self: *EngineClient, p: *PreparedClient, ctx: *anyopaque, ready: *const fn (ctx: *anyopaque, group: usize) anyerror!void) !void {
        const Wrap = struct {
            ctx: *anyopaque,
            ready: *const fn (*anyopaque, usize) anyerror!void,
            fn trampoline(raw: *anyopaque, group: usize) callconv(.c) err_name.CResult {
                const w: *@This() = @ptrCast(@alignCast(raw));
                return .from(w.ready(w.ctx, group));
            }
        };
        var wrap = Wrap{ .ctx = ctx, .ready = ready };
        return call_mod.call("es_fillStaged", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(p)), @as(*anyopaque, @ptrCast(&wrap)), &Wrap.trampoline });
    }

    pub fn fillStats(self: *const EngineClient) io_types.FillStats {
        var out: io_types.FillStats = undefined;
        call_mod.call("es_fillStats", .{ @as(*const anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn finishDecodeOverlap(self: *EngineClient, ov: *SelfMod.DecodeOverlapClient) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_finishDecodeOverlap", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(ov)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn finishForward(self: *EngineClient, rows: usize) void {
        call_mod.call("es_finishForward", .{ @as(*anyopaque, @ptrCast(self)), rows });
    }

    pub fn finishPrefillSplit(self: *EngineClient, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_finishPrefillSplit", .{ @as(*anyopaque, @ptrCast(self)), occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn finishPrefillSplitOn(self: *EngineClient, occurrences: []const u16, s: Stream) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_finishPrefillSplitOn", .{ @as(*anyopaque, @ptrCast(self)), occurrences, s, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn fixSpecMaps(self: *EngineClient) !void {
        return call_mod.call("es_fixSpecMaps", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn healReleased(self: *EngineClient) !void {
        return call_mod.call("es_healReleased", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn installAliasedLayers(self: *EngineClient, borrow_from: u16, tail: []align(io_types.align_bytes) u8) !usize {
        return call_mod.call("es_installAliasedLayers", .{ @as(*anyopaque, @ptrCast(self)), borrow_from, tail });
    }

    pub fn isBorrowed(self: *const EngineClient, li: u16) bool {
        return call_mod.call("es_isBorrowed", .{ @as(*const anyopaque, @ptrCast(self)), li });
    }

    pub fn isDropped(self: *const EngineClient, layer: u16, expert: u16) bool {
        return call_mod.call("es_isDropped", .{ @as(*const anyopaque, @ptrCast(self)), layer, expert });
    }

    pub fn issueRankedPrefetch(self: *EngineClient, comptime mode: PickScore, s: Stream, pred_layer: usize, pred_logits: Arr, bias: []const f32, top_k: usize, prefetch_n: u8, prefetch_m: u8) void {
        call_mod.call("es_issueRankedPrefetch", .{ @as(*anyopaque, @ptrCast(self)), @as(u8, @backingInt(mode)), s, pred_layer, pred_logits, bias, top_k, prefetch_n, prefetch_m });
    }

    pub fn keepScales(self: *EngineClient) !void {
        return call_mod.call("es_keepScales", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn layerBias(self: *const EngineClient, layer_index: usize) f32 {
        return call_mod.call("es_layerBias", .{ @as(*const anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn layerDelta(self: *const EngineClient, layer_index: usize) f32 {
        return call_mod.call("es_layerDelta", .{ @as(*const anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn layerPools(self: *const EngineClient, layer_index: u16) SelfMod.LayerPoolsClient {
        var out: SelfMod.LayerPoolsClient = undefined;
        call_mod.call("es_layerPools", .{ @as(*const anyopaque, @ptrCast(self)), layer_index, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn layerResident(self: *const EngineClient, li: u16) bool {
        return call_mod.call("es_layerResident", .{ @as(*const anyopaque, @ptrCast(self)), li });
    }

    pub fn lentBytes(self: *const EngineClient, li: u16) u64 {
        return call_mod.call("es_lentBytes", .{ @as(*const anyopaque, @ptrCast(self)), li });
    }

    pub fn noteExpertCompute(self: *EngineClient, layer: u16, nanoseconds: u64) void {
        call_mod.call("es_noteExpertCompute", .{ @as(*anyopaque, @ptrCast(self)), layer, nanoseconds });
    }

    pub fn noteRoute(self: *EngineClient, layer: u16, full_attn: bool, detail: RouteDetailClient) void {
        call_mod.call("es_noteRoute", .{ @as(*anyopaque, @ptrCast(self)), layer, full_attn, @as(*const anyopaque, @ptrCast(&detail)) });
    }

    pub fn pendingReaders(self: *const EngineClient) usize {
        return call_mod.call("es_pendingReaders", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn pickState(self: *EngineClient, layer: u16, cached_out: []bool) ?[]u8 {
        return call_mod.call("es_pickState", .{ @as(*anyopaque, @ptrCast(self)), layer, cached_out });
    }

    pub fn poolBytes(self: *const EngineClient, li: u16) u64 {
        return call_mod.call("es_poolBytes", .{ @as(*const anyopaque, @ptrCast(self)), li });
    }

    pub fn prefetch(self: *EngineClient, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        call_mod.call("es_prefetch", .{ @as(*anyopaque, @ptrCast(self)), layer, cand, score, rows, n, m });
    }

    pub fn prefetchDetachForEncode(self: *EngineClient, layer: u16) void {
        call_mod.call("es_prefetchDetachForEncode", .{ @as(*anyopaque, @ptrCast(self)), layer });
    }

    pub fn prefetchCacheMap(self: *EngineClient, layer_index: u16, delta_out: *f32) ?[]const i32 {
        return call_mod.call("es_prefetchCacheMap", .{ @as(*anyopaque, @ptrCast(self)), layer_index, delta_out });
    }

    pub fn prefetchPenalty(self: *EngineClient, layer_index: u16, out: []f32) bool {
        return call_mod.call("es_prefetchPenalty", .{ @as(*anyopaque, @ptrCast(self)), layer_index, out });
    }

    pub fn prefetchPending(self: *const EngineClient, layer: u16) bool {
        return call_mod.call("es_prefetchPending", .{ @as(*const anyopaque, @ptrCast(self)), layer });
    }

    pub fn prefetchQuiesce(self: *EngineClient) void {
        call_mod.call("es_prefetchQuiesce", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn prefetchTargets(self: *const EngineClient, lead: usize) usize {
        return call_mod.call("es_prefetchTargets", .{ @as(*const anyopaque, @ptrCast(self)), lead });
    }

    pub fn prefetchVisit(self: *EngineClient, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        call_mod.call("es_prefetchVisit", .{ @as(*anyopaque, @ptrCast(self)), visit, cand, score, rows, n, m });
    }

    pub fn prepareDry(self: *EngineClient, layer_index: u16, occurrences: []const u16, workspace: bool) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareDry", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, workspace, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn prepareDrySplit(self: *EngineClient, layer_index: u16, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareDrySplit", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn prepareHost(self: *EngineClient, layer_index: u16, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareHost", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn prepareHostStaged(self: *EngineClient, layer_index: u16, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareHostStaged", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn prepareHostStagedRanged(self: *EngineClient, layer_index: u16, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareHostStagedRanged", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn prepareHostWide(self: *EngineClient, layer_index: u16, occurrences: []const u16) !PreparedClient {
        var out: PreparedClient = undefined;
        try call_mod.call("es_prepareHostWide", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn probeReadRate(self: *EngineClient) !ProbeReadingClient {
        var out: ProbeReadingClient = undefined;
        try call_mod.call("es_probeReadRate", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn publishBorrowable(self: *EngineClient) void {
        call_mod.call("es_publishBorrowable", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn releaseAliasLease(self: *EngineClient) !void {
        return call_mod.call("es_releaseAliasLease", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn releaseAliasedLayers(self: *EngineClient) void {
        call_mod.call("es_releaseAliasedLayers", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn resetBiasAdaptive(self: *EngineClient) void {
        call_mod.call("es_resetBiasAdaptive", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn residentRoute(self: *const EngineClient, li: u16) ?SelfMod.ResidentRouteClient {
        var out: SelfMod.ResidentRouteClient = undefined;
        if (!call_mod.call("es_residentRoute", .{ @as(*const anyopaque, @ptrCast(self)), li, @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }

    pub fn restoreLayer(self: *EngineClient, li: u16) !void {
        return call_mod.call("es_restoreLayer", .{ @as(*anyopaque, @ptrCast(self)), li });
    }

    pub fn routeMayOverflow(self: *const EngineClient, layer_index: u16, picks: usize) bool {
        return call_mod.call("es_routeMayOverflow", .{ @as(*const anyopaque, @ptrCast(self)), layer_index, picks });
    }

    pub fn routeProbeActive(self: *const EngineClient) bool {
        return call_mod.call("es_routeProbeActive", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn setVisitSchedule(self: *EngineClient, visit_layers: ?[]const u16) !void {
        return call_mod.call("es_setVisitSchedule", .{ @as(*anyopaque, @ptrCast(self)), visit_layers });
    }

    pub fn setWarmCacheOnly(self: *EngineClient, on: bool) void {
        call_mod.call("es_setWarmCacheOnly", .{ @as(*anyopaque, @ptrCast(self)), on });
    }

    pub fn setWarming(self: *EngineClient, on: bool) void {
        call_mod.call("es_setWarming", .{ @as(*anyopaque, @ptrCast(self)), on });
    }

    pub fn setBiasWarmup(self: *EngineClient, on: bool) void {
        call_mod.call("es_setBiasWarmup", .{ @as(*anyopaque, @ptrCast(self)), on });
    }

    pub fn slotsPerLayer(self: *const EngineClient) u16 {
        return call_mod.call("es_slotsPerLayer", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn specGrouped(self: *EngineClient, layer_index: u16) !?SelfMod.GroupedSpecClient {
        var out: SelfMod.GroupedSpecClient = undefined;
        if (!try call_mod.call("es_specGrouped", .{ @as(*anyopaque, @ptrCast(self)), layer_index, @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }

    pub fn specRoute(self: *EngineClient, layer_index: u16) !?SelfMod.SpecRouteClient {
        var out: SelfMod.SpecRouteClient = undefined;
        if (!try call_mod.call("es_specRoute", .{ @as(*anyopaque, @ptrCast(self)), layer_index, @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }

    pub fn stageBank(self: *EngineClient, p: *PreparedClient) !*const Ragged {
        return call_mod.call("es_stageBank", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(p)) });
    }

    pub fn stageEnd(self: *EngineClient, p: *PreparedClient) !void {
        return call_mod.call("es_stageEnd", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(p)) });
    }

    pub fn stageGroup(self: *EngineClient, p: *PreparedClient, g: usize) !void {
        return call_mod.call("es_stageGroup", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(p)), g });
    }

    pub fn stageScales(self: *EngineClient, p: *PreparedClient) !void {
        return call_mod.call("es_stageScales", .{ @as(*anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(p)) });
    }

    pub fn startAsyncResidentLoad(self: *EngineClient) !void {
        return call_mod.call("es_startAsyncResidentLoad", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn startAsyncWarmCache(self: *EngineClient) !void {
        return call_mod.call("es_startAsyncWarmCache", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn startPrefetch(self: *EngineClient, credit: PrefetchCredit) !void {
        return call_mod.call("es_startPrefetch", .{ @as(*anyopaque, @ptrCast(self)), credit });
    }

    pub fn startPrefetchWithProbe(self: *EngineClient, tag: []const u8, pct: u8, auto: bool, lead_rows: u8, check_targets_zero: bool) ?ProbeReadingClient {
        var out: ProbeReadingClient = undefined;
        if (!call_mod.call("es_startPrefetchWithProbe", .{ @as(*anyopaque, @ptrCast(self)), tag, pct, auto, lead_rows, check_targets_zero, @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }

    pub fn startPrefillSplit(self: *EngineClient, layer_index: u16) !void {
        return call_mod.call("es_startPrefillSplit", .{ @as(*anyopaque, @ptrCast(self)), layer_index });
    }

    pub fn swapGroupedMisses(self: *EngineClient, li: u16, ids: []u16, scores: []const f32, tolerance: f32, k: usize) !u32 {
        return call_mod.call("es_swapGroupedMisses", .{ @as(*anyopaque, @ptrCast(self)), li, ids, scores, tolerance, k });
    }

    pub fn tryConfirmSpecHit(self: *EngineClient, layer_index: u16, occurrences: []const u16, map: []const i32) bool {
        return call_mod.call("es_tryConfirmSpecHit", .{ @as(*anyopaque, @ptrCast(self)), layer_index, occurrences, map });
    }

    pub fn unaliasToOwnedPools(self: *EngineClient) !void {
        return call_mod.call("es_unaliasToOwnedPools", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn unionPending(self: *const EngineClient) u64 {
        return call_mod.call("es_unionPending", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn visitCount(self: *const EngineClient) usize {
        return call_mod.call("es_visitCount", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn visitLayer(self: *const EngineClient, visit: usize) ?u16 {
        return call_mod.call("es_visitLayer", .{ @as(*const anyopaque, @ptrCast(self)), visit });
    }

    pub fn warmCache(self: *EngineClient) !void {
        return call_mod.call("es_warmCache", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn logPrefetchStats(self: *const EngineClient) void {
        call_mod.call("es_logPrefetchStats", .{@as(*const anyopaque, @ptrCast(self))});
    }

    pub fn stopPrefetcher(self: *EngineClient) void {
        call_mod.call("es_stopPrefetcher", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn setPrefetchCredit(self: *EngineClient, credit: PrefetchCredit) bool {
        return call_mod.call("es_setPrefetchCredit", .{ @as(*anyopaque, @ptrCast(self)), credit });
    }

    pub fn prefetchCredit(self: *const EngineClient) ?PrefetchCredit {
        var out: PrefetchCredit = undefined;
        if (!call_mod.call("es_prefetchCredit", .{ @as(*const anyopaque, @ptrCast(self)), @as(*anyopaque, @ptrCast(&out)) })) return null;
        return out;
    }
};

// Conditional type aliases: real impl structs when monolithic/test, layout-verified *Client mirrors under -Dunits=true.
pub const RouteDetail = if (split.call_expert_io_tp_extern) RouteDetailClient else @import("module_root").expert_io_tp_backend.es_metrics.RouteDetail;
pub const Breakdown = if (split.call_expert_io_tp_extern) BreakdownClient else @import("module_root").expert_io_tp_backend.es_metrics.Breakdown;
pub const LayerStats = if (split.call_expert_io_tp_extern) LayerStatsClient else @import("module_root").expert_io_tp_backend.es_metrics.LayerStats;
pub const Clock = if (split.call_expert_io_tp_extern) ClockClient else @import("module_root").expert_io_tp_backend.es_metrics.Clock;
pub const RouteScratch = if (split.call_expert_io_tp_extern) RouteScratchClient else @import("module_root").expert_io_tp_backend.es_cache.RouteScratch;
pub const EvictionPolicy = if (split.call_expert_io_tp_extern) EvictionPolicyClient else @import("module_root").expert_io_tp_backend.es_cache.EvictionPolicy;
pub const GroupCache = if (split.call_expert_io_tp_extern) GroupCacheClient else @import("module_root").expert_io_tp_backend.es_cache.GroupCache;
pub const GroupedLayer = if (split.call_expert_io_tp_extern) GroupedLayerClient else @import("module_root").expert_io_tp_backend.es_slabs.GroupedLayer;
pub const LayerState = if (split.call_expert_io_tp_extern) LayerStateClient else @import("module_root").expert_io_tp_backend.es_slabs.LayerState;
pub const ProbeReading = if (split.call_expert_io_tp_extern) ProbeReadingClient else @import("module_root").expert_io_tp_backend.es_prefetch_mod.ProbeReading;
pub const BiasSource = if (split.call_expert_io_tp_extern) BiasSourceClient else @import("module_root").expert_io_tp_backend.es_prefetch_ctl.BiasSource;
pub const SpecRoute = if (split.call_expert_io_tp_extern) SpecRouteClient else @import("module_root").expert_io_tp_backend.es_spec.SpecRoute;
pub const GroupedSpec = if (split.call_expert_io_tp_extern) GroupedSpecClient else @import("module_root").expert_io_tp_backend.es_spec.GroupedSpec;
pub const LayerPools = if (split.call_expert_io_tp_extern) LayerPoolsClient else @import("module_root").expert_io_tp_backend.es_spec.LayerPools;
pub const ResidentRoute = if (split.call_expert_io_tp_extern) ResidentRouteClient else @import("module_root").expert_io_tp_backend.es_spec.ResidentRoute;
pub const AliasPlan = if (split.call_expert_io_tp_extern) AliasPlanClient else @import("module_root").expert_io_tp_backend.es_borrow.AliasPlan;
pub const DecodeOverlap = if (split.call_expert_io_tp_extern) DecodeOverlapClient else @import("module_root").expert_io_tp_backend.es_decode_overlap.DecodeOverlap;
pub const Options = if (split.call_expert_io_tp_extern) OptionsClient else @import("module_root").expert_io_tp_backend.expert_stream.Options;
pub const Prepared = if (split.call_expert_io_tp_extern) PreparedClient else @import("module_root").expert_io_tp_backend.expert_stream.Prepared;
pub const Engine = if (split.call_expert_io_tp_extern) EngineClient else @import("module_root").expert_io_tp_backend.expert_stream.Engine;
