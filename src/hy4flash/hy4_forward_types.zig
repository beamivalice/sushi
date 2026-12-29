//! Pure-type leaf shared across the `hy4flash.o` / `hy4flash_forward.o` unit seam.
//!
//! Contains ZERO mutable globals and ZERO Metal kernel/forward implementations so both
//! compilation units can import the exact same structs, enums, and constants with zero
//! symbol duplication (`zig build units-check -Dunits=true`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const engram_mod = @import("../engram_types.zig");
const engram_store_types = @import("../engram_store_types.zig");
const expert_stream = @import("../expert_stream_types.zig");
const unit_call = @import("../unit_call.zig");
const hy4_config = @import("hy4_config.zig");
const trellis = @import("sushi_trellis");
const Arr = api.Arr;
const max_layers = hy4_config.max_layers;

// ── STQ type re-exports ──
pub const Bank = trellis.stq_bank.Bank;
pub const EmbedGather = trellis.stq_bank.EmbedGather;
pub const Lin = trellis.stq_bank.Lin;
pub const Quant = trellis.stq_bank.Quant;

// ── Shared geometry constants ──
pub const verify_rows_max: c_int = 8;
pub const default_widen_block_bytes: u64 = 64 << 20;
pub const batched_block: usize = 32768;
pub const group_size: u32 = 16;
pub const append_rows_max: c_int = 16;
pub const hc_rows_max: usize = 8;
pub const absorb_max_rows: c_int = 8;
pub const index_rows_max: usize = 16;
pub const gemv_horiz_max_rows: c_int = 8;
pub const wide_horiz_max_rows: c_int = 4;

pub const HorizPair = struct {
    a: Arr,
    b: Arr,
};

// ── hy4_latent types ──
pub const LatentPacked = struct {
    codes: Arr,
    scales: Arr,

    pub fn deinit(self: *LatentPacked) void {
        api.free(self.codes);
        api.free(self.scales);
    }
};

pub const RingWindowsOut = struct { c: Arr, pe: Arr };

// ── hy4_absorb types ──
pub const AbsorbGeometry = struct { heads: c_int, nope: c_int, v: c_int, latent: c_int };

// ── hy4_attn types ──
pub const AttnKeys = struct { c: Arr, k_pe: Arr };

// ── hy4_front types ──
pub const FrontInto = struct {
    c_dst: Arr,
    k_dst: Arr,
    s_dst: ?Arr = null,
    start_row: c_int,
    ring_len: c_int,

    pub fn isKv8(self: FrontInto) bool {
        return self.s_dst != null;
    }
};

// ── hy4_chain types ──
pub const DirectMode = enum(i32) { range = 0, ring = 1, picks = 2 };

pub const DirectKeys = struct {
    c: Arr,
    pe: Arr,
    scales: ?Arr = null,
    c_fresh: ?Arr = null,
    pe_fresh: ?Arr = null,
    scales_fresh: ?Arr = null,
    rows: ?Arr = null,
    mode: DirectMode,
    n: c_int,
    p0_mod: c_int = 0,
    window: c_int = 0,
    group_size: u32 = 16,

    pub fn isKv8(self: DirectKeys) bool {
        return self.scales != null;
    }
};

// ── hy4_forward types ──
pub const Mix = struct { fn_: Arr, base: Arr, scale: Arr };
pub const Mixed = struct { post: Arr, x: Arr };
pub const Expanded = struct { m: Arr, mixed: Mixed };

pub const TapKind = enum {
    attn_in,
    q_lora,
    kv_latent,
    o_in,
    ffn_in,
    expert_in,
    lat_up_in,
    shared_act,
    engram_in,
    head_in,
};

pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: Arr) anyerror!void,
    routes: *const fn (ctx: *anyopaque, layer: usize, picks: []const u32, weights: Arr) anyerror!void,
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: Arr, experts: []const u32) anyerror!void,
};

pub const At = struct {
    tap: *const Tap,
    layer: usize,

    pub fn input(at: ?At, kind: TapKind, x: Arr) !void {
        if (at) |a| try a.tap.input(a.tap.ctx, a.layer, kind, x);
    }
};

pub const Swiglu = struct { gate: Lin, up: Lin, down: Lin };
pub const Router = struct { weight: Arr, bias: Arr };
pub const Routed = struct { picks: Arr, weights: Arr };
pub const MappedRoute = struct { routed: Routed, slots: ?Arr };
pub const MoeOut = struct { y: Arr, routed: Routed };

pub const Moe = struct {
    router: Router,
    gate_up: Arr,
    down: Arr,
    lat_down: Lin,
    lat_up: Lin,
    shared: Swiglu,
    combine: Arr,
};

pub const MoeGeometry = struct { top_k: c_int, inter: c_int, scale: f32, swiglu_limit: f32, eps: f32 };
pub const NextMix = struct { mix: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr };
pub const Back = struct { h: Arr, post: Arr, next: ?NextMix = null };
pub const Fin = struct { y: Arr, expanded: bool, next: ?Mixed = null };
pub const ExpertTap = struct { at: At, experts: []const u32 };

pub const Attn = struct {
    q_a: Lin,
    q_a_norm: Arr,
    q_b: Lin,
    kv_a: Lin,
    kv_a_norm: Arr,
    kv_b: Arr,
    gate: Lin,
    o: Lin,
    post_norm: Arr,
    sinks: Arr,
};

/// Borrowed for the projection only. Physical KV offsets never include this delta.
pub const Rotary = struct {
    table: ?Arr = null,
    delta: i32 = 0,

    pub fn total(self: Rotary) i32 {
        return if (self.table) |a| api.getShape(a)[1] else 0;
    }
};

pub const AttnGeometry = struct {
    rotary: Rotary = .{},
    heads: c_int,
    nope: c_int,
    rope: c_int,
    v: c_int,
    latent: c_int,
    theta: f32,
    eps: f32,
};

pub const AttnOut = struct { y: Arr, q_resid: Arr };
pub const Projected = struct { q: Arr, c: Arr, k_pe: Arr, q_resid: Arr, q_raw: ?Arr = null, stored_into: bool = false };

pub const ProjectedJoined = struct {
    q_raw: ?Arr,
    q_pe_rows: ?Arr,
    q_full: ?Arr,
    c: Arr,
    k_pe: Arr,
    q_resid: Arr,
};

pub const GatedDst = struct { block: Arr, row: c_int, suh: ?Arr = null };
pub const IndexIn = struct { r0: c_int, qt: Arr, hw: Arr, k_rot: Arr };
pub const TokenKeysAndHw = struct { keys: Arr, hw: Arr };

pub const SpanIn = struct {
    gate: Arr,
    kv_b32: ?Arr = null,
    whole: bool = false,
    o_left: ?*OLeft = null,
    dst: ?GatedDst = null,
    index: ?IndexIn = null,
    hw_pre: ?Arr = null,
    rows_as: ?c_int = null,
    q_raw: ?Arr = null,
    hold: ?*Arr = null,
    tp_reduce: bool = true,
};

pub const OLeft = union(enum) { normed, parts: c_int, rows, unnormed };

pub const MaskSpec = union(enum) {
    array: Arr,
    causal: struct { p0: c_int, window: c_int, ring_p0: ?c_int = null, steel: bool = false },
};

pub const CoreRange = struct { keys: AttnKeys, p0: c_int, window: c_int };
pub const CorePicks = struct { keys: AttnKeys, rows: Arr, keep: Arr };

pub const CoreKeys = union(enum) {
    range: CoreRange,
    picks: CorePicks,
    straddle: struct { cut: c_int, range: CoreRange, picks: CorePicks },
};

pub const Indexer = struct {
    query: Arr,
    head_weight: Arr,
    token_key: Arr,
    token_key_norm: Arr,
    key_value: Arr,
    key_gate: Arr,
    ape: Arr,
    key_norm: Arr,
};

pub const IndexerGeometry = struct { rotary: Rotary = .{}, heads: c_int, dim: c_int, rope: c_int, ratio: c_int, group_topk: c_int, theta: f32, eps: f32 };
pub const Recall = struct { groups: Arr, logits: Arr };
pub const Recalled = struct { rows: Arr, keep: Arr };

pub const Engram = struct {
    /// Optional, host-owned [5,t,3072] f16 bits, copied by newData before returning.
    projected: ?[*]u16 = null,
    head_norms: []const Arr,
    key_w: []const Arr,
    key_b: []const Arr,
    norm_key: []const Arr,
    norm_query: []const Arr,
    scales: []const Arr,
    value_w: Arr,
    value_b: Arr,
    gamma: Arr,
};

// ── hy4_vision types ──
pub const VisionProj = struct {
    w: Arr,
    sc: Arr = api.none,
};

pub const VisionBlock = struct {
    norm1_w: Arr,
    norm1_b: Arr,
    q: VisionProj,
    q_b: Arr,
    k: VisionProj,
    k_b: Arr,
    v: VisionProj,
    v_b: Arr,
    o: VisionProj,
    o_b: Arr,
    norm2_w: Arr,
    norm2_b: Arr,
    fc1: VisionProj,
    fc1_b: Arr,
    fc2: VisionProj,
    fc2_b: Arr,
};

pub const VisionStages = struct {
    embed: ?Arr = null,
    blocks: []Arr = &.{},

    pub fn clear(self: *VisionStages) void {
        self.deinit();
    }

    pub fn deinit(self: *VisionStages) void {
        if (self.embed) |e| {
            if (e.ctx != null) api.free(e);
            self.embed = null;
        }
        for (self.blocks) |*slot| {
            if (slot.ctx != null) {
                api.free(slot.*);
                slot.* = api.empty();
            }
        }
    }
};

pub const VisionTower = struct {
    gpa: std.mem.Allocator,
    v: hy4_config.Vision,
    edge: u32,
    patch: Arr,
    patch_b: Arr,
    pos: Arr,
    blocks: []VisionBlock,
    merge_norm: Arr,
    merge: Arr,
    merge_b: Arr,
    out: Arr,
    out_b: Arr,
    newline: Arr,
    attn_rows: u32 = hy4_config.vision_attn_query_rows,

    pub fn init(gpa: std.mem.Allocator, v: hy4_config.Vision, w: *const model_weights.Weights) anyerror!VisionTower {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerInit", fn (std.mem.Allocator, hy4_config.Vision, *const model_weights.Weights) anyerror!VisionTower, .{ gpa, v, w });
    }

    pub fn deinit(self: *VisionTower) void {
        self.gpa.free(self.blocks);
    }

    pub fn rowsOf(self: *const VisionTower, grid_h: u32, grid_w: u32) u32 {
        return (grid_h / self.v.merge) * (grid_w / self.v.merge + 1);
    }

    pub fn forward(self: *const VisionTower, o: *Ops, patches: Arr, grid_h: u32, grid_w: u32, stages: ?*VisionStages) anyerror!Arr {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerForward", fn (*const VisionTower, *Ops, Arr, u32, u32, ?*VisionStages) anyerror!Arr, .{ self, o, patches, grid_h, grid_w, stages });
    }

    pub fn encodeHost(self: *const VisionTower, o: *Ops, pixels: []const u8, grid_h: u32, grid_w: u32) anyerror!Arr {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerEncodeHost", fn (*const VisionTower, *Ops, []const u8, u32, u32) anyerror!Arr, .{ self, o, pixels, grid_h, grid_w });
    }

    pub fn codecTag(self: *const VisionTower) []const u8 {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerCodecTag", fn (*const VisionTower) []const u8, .{self});
    }

    pub fn warmEngine(self: *const VisionTower) anyerror!void {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerWarmEngine", fn (*const VisionTower) anyerror!void, .{self});
    }

    pub fn warmEngineDynamic(self: *const VisionTower) anyerror!void {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerWarmEngineDynamic", fn (*const VisionTower) anyerror!void, .{self});
    }

    pub fn warmEngineDry(self: *const VisionTower) anyerror!void {
        return unit_call.callTyped("sushi_hy4flash_forward_visionTowerWarmEngineDry", fn (*const VisionTower) anyerror!void, .{self});
    }
};

// ── hy4_weights types ──
/// Pure-type per-rank Hy4.1-Flash TP shard bounds shared across `hy4flash.o` / `hy4flash_forward.o`.
pub const TpShard = struct {
    rank: u32,
    size: u32,
    sparse_heads_lo: u32,
    sparse_heads_hi: u32,
    sliding_heads_lo: u32,
    sliding_heads_hi: u32,
    dense_grain_lo: u32,
    dense_grain_hi: u32,
    moe_grain_lo: u32,
    moe_grain_hi: u32,
    expert_lo: u32,
    expert_hi: u32,

    pub fn isFollower(self: TpShard) bool {
        return self.size > 1 and self.rank > 0;
    }

    pub fn headsLo(self: TpShard, sparse: bool) usize {
        return if (sparse) self.sparse_heads_lo else self.sliding_heads_lo;
    }

    pub fn headsHi(self: TpShard, sparse: bool) usize {
        return if (sparse) self.sparse_heads_hi else self.sliding_heads_hi;
    }

    pub fn localHeads(self: TpShard, sparse: bool) u32 {
        return if (sparse) self.sparse_heads_hi - self.sparse_heads_lo else self.sliding_heads_hi - self.sliding_heads_lo;
    }

    pub fn localExperts(self: TpShard) u32 {
        return self.expert_hi - self.expert_lo;
    }
};

pub const Ffn = union(enum) {
    dense: struct { sw: Swiglu, post_norm: Arr },
    moe: Moe,
};

pub const EngramW = struct {
    module: usize,
    table: Arr,
    disk: ?engram_mod.Table = null,
    tensors: Engram,
    norms: [16]Arr,
    streams: [5][8]Arr,
};

pub const Layer = struct {
    attn: Attn,
    geometry: AttnGeometry,
    indexer: ?Indexer,
    mix_attn: Mix,
    mix_ffn: Mix,
    input_norm: Arr,
    post_norm: Arr,
    ffn: Ffn,
    engram: ?*EngramW,
};

pub const LoadCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: api.Stream,
    quant: Quant,
    streamed: bool,
    stq_owned: *std.ArrayList(Arr),
    stq_experts: *[max_layers]?trellis.Ragged,
    stq_decoded_bytes: *u64,
    decode_eye: *?Arr,
    decode_eye_dim: *usize,
    tp_shard: ?TpShard = null,
};

pub const EngramCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    layers: *[max_layers]Layer,
    hash: *?engram_mod.Hash,
    token_map: *[]u32,
    engram_store: *[]EngramW,
    engram_pool: *?*engram_mod.ReadPool,
    engram_cache_rows: ?u64 = null,
    engram_source: engram_store_types.Source = .default,
    engram_host_bytes: ?*u64 = null,
};

// ── hy4_moe types ──
/// True when router `bias` carries `[E]` plain biases or `[2*E]` packed `[eff_bias, mult]`.
pub fn biasWidthValid(bias_len: usize, experts: usize) bool {
    return experts > 0 and (bias_len == experts or bias_len == 2 * experts);
}

/// Encodes a single dimensionless critical flip-gap `delta_gap >= 0` into a synthetic `[experts]`
/// row whose `top1 - top2 == delta_gap` for `Engine.biasAutoSample` (1-line switch to
/// `Engine.biasAutoSampleDelta` once Wave B2a lands).
pub fn packDeltaGapRow(delta_gap: f32, out_row: []f32) void {
    std.debug.assert(out_row.len >= 2);
    out_row[0] = if (std.math.isFinite(delta_gap) and delta_gap > 0.0) delta_gap else 0.0;
    @memset(out_row[1..], 0.0);
}

pub const Pinned = struct { layer: u16, prepared: expert_stream.Prepared };

pub const StreamScratch = struct {
    picks: std.ArrayList(u32) = .empty,
    occurrences: std.ArrayList(u16) = .empty,
    slots: std.ArrayList(u32) = .empty,
    groups: std.ArrayList(u32) = .empty,
    seen: std.ArrayList(u32) = .empty,
    row_ids: std.ArrayList(u32) = .empty,
    mask_v: std.ArrayList(f32) = .empty,
    penalty: std.ArrayList(f32) = .empty,
    packed_bias: std.ArrayList(f32) = .empty,
    cached_map: std.ArrayList(i32) = .empty,
    gap_scores: std.ArrayList(f32) = .empty,
    in_use: bool = false,

    pub fn ensure(comptime T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, n: usize) ![]T {
        list.clearRetainingCapacity();
        try list.ensureTotalCapacity(gpa, n);
        list.items.len = n;
        return list.items;
    }

    pub fn deinit(self: *StreamScratch, gpa: std.mem.Allocator) void {
        self.picks.deinit(gpa);
        self.occurrences.deinit(gpa);
        self.slots.deinit(gpa);
        self.groups.deinit(gpa);
        self.seen.deinit(gpa);
        self.row_ids.deinit(gpa);
        self.mask_v.deinit(gpa);
        self.penalty.deinit(gpa);
        self.packed_bias.deinit(gpa);
        self.cached_map.deinit(gpa);
        self.gap_scores.deinit(gpa);
        self.* = .{};
    }
};

pub const StqBatches = struct {
    max_groups: u32,
    groups: []u32,
};

/// Phase-A router (+ optional latent projection) output of a wide streamed STQ MoE layer for macro prefill.
pub const MoeFrontSplit = struct {
    picks: Arr,
    weights: Arr,
    lat: Arr = api.none,

    pub fn deinit(self: *MoeFrontSplit) void {
        if (self.picks.ctx != null) api.free(self.picks);
        if (self.weights.ctx != null) api.free(self.weights);
        if (self.lat.ctx != null) api.free(self.lat);
        self.* = .{ .picks = api.none, .weights = api.none, .lat = api.none };
    }
};

pub const MoeCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: api.Stream,
    layers: *const [max_layers]Layer,
    experts: ?*expert_stream.Engine,
    stq_experts: *const [max_layers]?trellis.Ragged,
    quant: Quant,
    pinned: ?*const Pinned,
    stream_scratch: *StreamScratch,
    last_moe_acc: *?Arr,
    router_bias_host: *const [max_layers]?[]f32,
    router_bias_b0: *const [max_layers]f32,
    prefetch_lead_rows: u8,
    prefetch_n: u8,
    prefetch_m: u8,
    tap: ?*const Tap,
    routed_nax: bool = true,
    tp_expert_map: ?Arr = null,
    tp_expert_lo: u32 = 0,
    tp_expert_hi: u32 = 0,
};
