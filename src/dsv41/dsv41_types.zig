//! Pure data-layout and leaf helper module for DeepSeek-V4.1 (`deepseek_v41`).
//!
//! Shared by BOTH `dsv41_forward.o` (`src/dsv41/forward_unit.zig`) and `dsv41.o`
//! (`src/dsv41/unit.zig`). Imports ONLY Tier-0/Tier-1 leaf modules (`dsv41_config`,
//! `dsv41_scope`, `dsv41_store`, `dsv41_offload`, `dsv41_loop`, `dsv41_lora`, `dsv41_engram`,
//! `dsv41_qat`) — NEVER any of the 14 forward/compute files (`dsv41_kernels`, `dsv41_weights`,
//! `dsv41_mla`, `dsv41_mla_joined`, `dsv41_moe`, `dsv41_model`, `dsv41_forward`, `dsv41_mode`,
//! `dsv41_snapshot`, `dsv41_projection`, `dsv41_stream`, `dsv41_macro`, `dsv41_packed_prefill`,
//! `dsv41_warm`).
const std = @import("std");
const build_options = @import("build_options");
const err_name = @import("../err_name.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_call = @import("../unit_call.zig");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const log = @import("../log.zig");
const owned_mod = @import("../owned_weights.zig");
const exl3 = @import("sushi_trellis");
const expert_usage = @import("../expert_usage.zig");
const arch_seats = @import("../arch/prefix_controller.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const tp = @import("../tp_types.zig");
const sampler = @import("../sampler.zig");
const engram_store = @import("../engram_store_types.zig");

const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const engram = @import("dsv41_engram.zig");
const qat_mod = @import("dsv41_qat.zig");
const hck = @import("../hc_kernels.zig");
const sel = @import("../sparse_select.zig");
pub const loop_mod = @import("dsv41_loop.zig");
pub const lora_mod = @import("dsv41_lora.zig");
pub const offload_max_kv_sources = dsv41_offload.max_kv_sources;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const Config = cfg_mod.Config;
const State = store_mod.State;

pub const cfg_mod_max_engram = cfg_mod.max_engram;
pub const SPAN: usize = cfg_mod.attn_span;
pub const NARROW_ROWS: usize = @intCast(cfg_mod.narrow_rows);
pub const JOINED_NARROW_ROWS: usize = @intCast(exl3.policy.NAX_WIDE_JOINED_MAX);
pub const INDEX_STREAM_TILE: usize = @intCast(cfg_mod.index_stream_tile);
pub const sp_index_auto_p0: usize = 8192;
pub const default_hoist_fp4_max_nc: usize = @intCast(cfg_mod.default_hoist_fp4_max_nc);
pub const attn_nax_bar: f64 = 3e-5;
pub const hc_mix_nax_bar: f64 = 5e-6;
pub const pipe_max = 8;
pub const max_ride = 4;

// ── Opaque stream handles (concrete types live in `dsv41_stream.zig` inside `dsv41_forward.o`) ──

pub const StreamOpaque = opaque {};
pub const StqStreamOpaque = opaque {};

// ── Shared process-wide cells owned by `.dsv41_forward` ──

pub const KernelsSharedState = struct {
    gate_nax_override: ?bool = null,
    attn_qtile_override: ?bool = null,
    hoist_fp4_max_nc_override: ?usize = null,
    index_wide_override: ?bool = null,
    seg_ffn_in_off: bool = false,
    seg_ffn_rg_max: usize = 3,
    hc_fast_override: ?bool = null,
    hc_expand_tf32: bool = false,
    hc_expand_fp32: bool = false,
    hc_expand_probe_override: ?bool = null,
    attn_smat_override: ?bool = null,
    index_smat_override: ?bool = null,
};
pub const kernels_state_cell = shared_cell.SharedOwned(.dsv41_forward, KernelsSharedState, "dsv41_kernels_state", .{});
pub inline fn kernelsShared() *KernelsSharedState {
    return kernels_state_cell.get();
}

pub const HcExpandMode = enum { chain, tf32, fp32 };

pub const ReadSite = enum { settle, settle_last, picks_sync, engram, state, head };
const read_sites = std.enums.values(ReadSite).len;

pub const RoutePicks = [cfg_mod.max_layers]A;
pub const ProjectionForTest = struct { cap: u64 = 0, inter: u32 = 0 };

pub const DrainFault = enum(u8) {
    out_of_memory,
    dsv41_test_drain_fault,
    adaptive_test_drain,

    pub fn toError(self: DrainFault) anyerror {
        return switch (self) {
            .out_of_memory => error.OutOfMemory,
            .dsv41_test_drain_fault => error.Dsv41TestDrainFault,
            .adaptive_test_drain => error.AdaptiveTestDrain,
        };
    }
};

pub const WeightsSharedState = struct {
    exact_matmul: bool = false,
    width_probe: ?*Trace = null,
    async_evals: u64 = 0,
    read_diag: bool = false,
    read_n: [read_sites]u64 = @splat(0),
    read_ns: [read_sites]u64 = @splat(0),
    read_forwards: u64 = 0,
    read_total: [read_sites]u64 = @splat(0),
    settle_site: ReadSite = .settle,
    index_arrays_built: std.atomic.Value(usize) = .init(0),
    // Cross-unit test seams (0 bytes in production `-Dunits=true` builds where `test_seams == false`).
    route_picks_for_test: if (build_options.test_seams) ?*RoutePicks else void = if (build_options.test_seams) null else {},
    layer_inputs_for_test: if (build_options.test_seams) ?*[cfg_mod.max_layers]usize else void = if (build_options.test_seams) null else {},
    split_every_layer: if (build_options.test_seams) bool else void = if (build_options.test_seams) false else {},
    dry_greedy_heads_for_test: if (build_options.test_seams) usize else void = if (build_options.test_seams) 0 else {},
    projection_for_test: if (build_options.test_seams) ProjectionForTest else void = if (build_options.test_seams) .{} else {},
};
pub const weights_state_cell = shared_cell.SharedOwned(.dsv41_forward, WeightsSharedState, "dsv41_weights_state", .{});
pub inline fn weightsShared() *WeightsSharedState {
    return weights_state_cell.get();
}

pub const state_ids_cell = shared_cell.SharedOwned(.dsv41_forward, u64, "dsv41_model_state_ids", 0);
pub const dry_skip_greedy_choose_tls = shared_cell.SharedThreadLocalOwned(.dsv41_forward, bool, "dsv41_dry_skip_greedy_choose", false);

// ── Test-only flags (zero-sized in production `-Dunits=true` builds, backed by `shared_cells_test.o`) ──

const test_seam_cells = @import("../test_seam_cells.zig");

pub inline fn forceTpMicrobatchForTestPtr() *bool {
    return &test_seam_cells.state().force_tp_microbatch;
}
pub inline fn tpMicrobatchMinRowsForTestPtr() *?usize {
    return &test_seam_cells.state().tp_microbatch_min_rows;
}
pub inline fn tpSpSimForTestPtr() *?usize {
    return &test_seam_cells.state().tp_sp_sim;
}
pub inline fn markovHeadGathersForTestPtr() *usize {
    return &test_seam_cells.state().markov_head_gathers;
}

// ── Kernel / weight leaf structs ──

pub const Quant = struct { w: A, s: A };
pub const ExpertsBanks = struct { gate: Quant, up: Quant, down: Quant };
pub const SharedLins = struct { gate: Quant, up: Quant, down: Quant };

pub const Bank = Quant;
pub const BankSet = ExpertsBanks;

pub fn attnSplits(rows: usize) usize {
    return @max(1, @min(8, rows / 160));
}

pub fn attnNaxSplits(rows: usize) usize {
    return @max(1, @min(16, (rows + 159) / 160));
}

pub fn dequant(sc: *Scope, w: A, s: A, bits: c_int, mode: [*:0]const u8, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_dequantize(&o, w, s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, none, .{ .value = dt, .has_value = true }, sc.s), &o);
}

pub const Lin = struct {
    w: A,
    s: A = none,
    /// A trellis bank (`trunk_quant`); `w` and `s` are then unused.
    stq: ?Stq = null,

    pub fn outDim(self: *const Lin) usize {
        return if (self.stq) |q| q.outDim() else dim(self.w, 0);
    }

    pub fn apply(self: *const Lin, sc: *Scope, x: A) !A {
        if (self.stq) |q| return q.apply(sc, x);
        if (self.s.ctx == null) return sc.matmul(x, try sc.t2(self.w));
        if (weightsShared().exact_matmul) return sc.matmul(x, try sc.t2(try dequant(sc, self.w, self.s, 8, "mxfp8", mlx.mlx_array_dtype(x))));
        if (sc.prefill_int8 and !weightsShared().exact_matmul and !@import("../fp8_block.zig").shared().reference_route) {
            if (try @import("../fp8_int8_nax.zig").matmulMxfp8(sc.s, x, self.w, self.s)) |out| return sc.keep(out);
        }
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(&o, x, self.w, self.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), &o);
    }

    pub fn applyF32Out(self: *const Lin, sc: *Scope, x: A) !A {
        if (self.stq) |q| return q.applyF32Out(sc, x);
        return self.apply(sc, try sc.astype(x, .float32));
    }

    pub fn applyShared(sc: *Scope, x: A, lins: []const *const Lin, outs: []A) !bool {
        if (!sc.prefill_int8 or weightsShared().exact_matmul or @import("../fp8_block.zig").shared().reference_route) return false;
        if (lins.len < 2 or lins.len > 3 or outs.len < lins.len) return false;
        var ws: [3]A = undefined;
        var scs: [3]A = undefined;
        for (lins, 0..) |l, i| {
            if (l.stq != null or l.s.ctx == null) return false;
            ws[i] = l.w;
            scs[i] = l.s;
        }
        var raw: [3]A = .{ none, none, none };
        if (!(try @import("../fp8_int8_nax.zig").matmulMxfp8Multi(sc.s, x, ws[0..lins.len], scs[0..lins.len], &raw))) {
            return false;
        }
        for (raw[0..lins.len], 0..) |r, i| {
            outs[i] = sc.keep(r) catch |e| {
                for (raw[i + 1 .. lins.len]) |rest| if (rest.ctx != null) {
                    _ = mlx.mlx_array_free(rest);
                };
                return e;
            };
        }
        return true;
    }
};

pub const Stq = struct {
    p: exl3.Proj,
    dec: exl3.format.Decode,
    geo: ?*const exl3.linear.Geo = null,

    pub fn outDim(self: Stq) usize {
        if (self.p.columns) |tiles| return @as(usize, @intCast(tiles.ot)) * 16;
        return dim(self.p.trellis, 2) * 16;
    }

    pub fn apply(self: Stq, sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        const in = sh[sh.len - 1];
        const dt = mlx.mlx_array_dtype(x);
        const rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(in))));
        const x2 = if (sh.len == 2) x else try sc.reshape(x, &.{ rows, in });
        const bound = if (self.geo != null and dt == .bfloat16) try exl3.linear.linearGeo(sc.s, x2, rows, self.p, self.geo.?, self.dec, .{ .rows = sc.rows }) else null;
        const y = try sc.keep(bound orelse try exl3.linear.linearWith(sc.s, x2, self.p, self.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }));
        if (sh.len == 2 and mlx.mlx_array_dtype(y) == dt) return y;
        var shape: [8]c_int = undefined;
        @memcpy(shape[0..sh.len], sh);
        shape[sh.len - 1] = @intCast(self.outDim());
        return sc.astype(try sc.reshape(y, shape[0..sh.len]), dt);
    }

    pub fn applyF32Out(self: Stq, sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        const in = sh[sh.len - 1];
        const dt = mlx.mlx_array_dtype(x);
        const rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(in))));
        const x2 = if (sh.len == 2) x else try sc.reshape(x, &.{ rows, in });
        var rmode = sc.rows;
        rmode.out_f32 = true;
        const bound = if (self.geo != null and dt == .bfloat16) try exl3.linear.linearGeo(sc.s, x2, rows, self.p, self.geo.?, self.dec, .{ .rows = rmode }) else null;
        const y = try sc.keep(bound orelse try exl3.linear.linearWith(sc.s, x2, self.p, self.dec, .{ .rows = rmode, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }));
        if (sh.len == 2 and mlx.mlx_array_dtype(y) == .float32) return y;
        var shape: [8]c_int = undefined;
        @memcpy(shape[0..sh.len], sh);
        shape[sh.len - 1] = @intCast(self.outDim());
        const yr = try sc.reshape(y, shape[0..sh.len]);
        return if (mlx.mlx_array_dtype(yr) == .float32) yr else sc.astype(yr, .float32);
    }

    pub fn applyGrouped(self: Stq, sc: *Scope, x: A) !A {
        const dt = mlx.mlx_array_dtype(x);
        const y = try sc.keep(try exl3.linear.linearGroupedWith(sc.s, x, self.p, self.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }));
        return if (mlx.mlx_array_dtype(y) == dt) y else sc.astype(y, dt);
    }

    pub fn applyGroupedF32Out(self: Stq, sc: *Scope, x: A) !A {
        var rmode = sc.rows;
        rmode.out_f32 = true;
        const y = try sc.keep(try exl3.linear.linearGroupedWith(sc.s, x, self.p, self.dec, .{ .rows = rmode, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }));
        return if (mlx.mlx_array_dtype(y) == .float32) y else sc.astype(y, .float32);
    }
};

pub fn validateTokenId(t: u32, vocab: usize) error{Dsv41TokenOutOfRange}!i32 {
    if (t >= vocab or t > std.math.maxInt(i32)) return error.Dsv41TokenOutOfRange;
    return @intCast(t);
}

pub fn validateTokenIds(ids: []const u32, vocab: usize) error{Dsv41TokenOutOfRange}!void {
    for (ids) |t| _ = try validateTokenId(t, vocab);
}

pub fn validateTokenIdsToI32(ids: []const u32, out: []i32, vocab: usize) error{Dsv41TokenOutOfRange}!void {
    for (ids, out) |t, *o| o.* = try validateTokenId(t, vocab);
}

pub fn validateTokenIdsI32(ids: []const i32, vocab: usize) error{Dsv41TokenOutOfRange}!void {
    for (ids) |t| {
        if (t < 0 or @as(usize, @intCast(t)) >= vocab) return error.Dsv41TokenOutOfRange;
    }
}

pub const Embed = struct {
    w: A,
    scales: A = none,
    biases: A = none,
    bits: c_int = 0,
    group: c_int = 0,

    pub fn rows(self: *const Embed, sc: *Scope, ids_a: A, dt: mlx.mlx_dtype) !A {
        try self.validateRowsIds(ids_a);
        if (self.scales.ctx == null) return sc.take(self.w, ids_a, 0);
        return self.dequantRows(sc, try sc.take(self.w, ids_a, 0), try sc.take(self.scales, ids_a, 0), try sc.take(self.biases, ids_a, 0), dt);
    }

    /// Rejects out-of-range host-available token IDs before dense/affine embedding gather.
    /// Lazy GPU arrays and dry-mode tensors skip the host read and rely on `.take`'s GPU bounds guard.
    pub fn validateRowsIds(self: *const Embed, ids_a: A) error{Dsv41TokenOutOfRange}!void {
        if (plan_api.current().mode == .dry) return;
        const n = mlx.mlx_array_size(ids_a);
        if (n == 0) return;
        var avail = false;
        if (mlx._mlx_array_is_available(&avail, ids_a) != 0 or !avail) return;
        const v = self.vocab();
        switch (mlx.mlx_array_dtype(ids_a)) {
            .int32 => {
                const p = mlx.mlx_array_data_int32(ids_a) orelse return;
                try validateTokenIdsI32(p[0..n], v);
            },
            .uint32 => {
                const p = mlx.mlx_array_data_uint32(ids_a) orelse return;
                try validateTokenIds(p[0..n], v);
            },
            else => {},
        }
    }

    pub fn dequantRows(self: *const Embed, sc: *Scope, wt: A, scales: A, biases: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_dequantize(&o, wt, scales, biases, mlx.mlx_optional_int.some(self.group), mlx.mlx_optional_int.some(self.bits), "affine", none, .{ .value = dt, .has_value = true }, sc.s), &o);
    }

    pub fn vocab(self: *const Embed) usize {
        return dim(self.w, 0);
    }
};

pub const TapId = enum(u8) {
    attn_in,
    q_lora,
    index_latent,
    wo_a_in,
    wo_b_in,
    ffn_in,
    shared_act,
    engram_in,
    head_in,
    dspark_in,
};

pub const TapSink = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapId, x: A) err_name.Result(void),
    routes: *const fn (ctx: *anyopaque, layer: usize, idx: A, wts: A) err_name.Result(void),
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: A, ids: A) err_name.Result(void),

    comptime {
        err_name.assertNoRawErrors(@This());
    }

    pub inline fn callInput(self: TapSink, layer: usize, kind: TapId, x: A) err_name.Known!void {
        return self.input(self.ctx, layer, kind, x).unwrap();
    }

    pub inline fn callRoutes(self: TapSink, layer: usize, idx: A, wts: A) err_name.Known!void {
        return self.routes(self.ctx, layer, idx, wts).unwrap();
    }

    pub inline fn callExpertAct(self: TapSink, layer: usize, act: A, ids: A) err_name.Known!void {
        return self.expert_act(self.ctx, layer, act, ids).unwrap();
    }
};

pub const ActTap = struct { tap: TapSink, li: usize, ids: A };
pub const Expand = struct { x: A, post: A, comb: A };

pub const SharedLayer = struct {
    ly: *const Layer,
    li: usize,
    act: mlx.mlx_dtype,
    fused: bool,
    swiglu_limit: f32,
    tap: ?TapSink = null,
    expand: ?Expand = null,
};

pub const SharedExpanded = struct {
    y: A,
    expand: Expand,
};

pub const SharedOp = union(enum) {
    array: A,
    array_expand: SharedExpanded,
    layer: SharedLayer,

    pub fn precomputed(self: SharedOp) ?A {
        return switch (self) {
            .array => |a| a,
            .array_expand => |ae| ae.y,
            .layer => null,
        };
    }

    pub fn expandOf(self: SharedOp) ?Expand {
        return switch (self) {
            .array => null,
            .array_expand => |ae| ae.expand,
            .layer => |sl| sl.expand,
        };
    }
};

pub const Experts = union(enum) {
    resident: []BankSet,
    hook: Hook,

    pub const Hook = struct {
        ctx: *anyopaque,
        resident_views: ?ResidentViews = null,
        apply: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, logits: A, local: A, shared: ?SharedOp) anyerror!A,
        slot_map: ?*const fn (ctx: *anyopaque, layer: usize, queued: bool) A = null,
        lease: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, idx: A) anyerror!Lease,
        release: *const fn (ctx: *anyopaque) void,
        host_ns: ?*const fn (ctx: *anyopaque) u64 = null,
        prefetch: ?*const fn (ctx: *anyopaque, layer: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void = null,
        prefetch_visit: ?*const fn (ctx: *anyopaque, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void = null,
        can_prefetch: ?*const fn (ctx: *anyopaque, layer: usize) bool = null,
        spec: ?Spec = null,
        all_resident: ?*const fn (ctx: *anyopaque) callconv(.c) bool = null,
        layer_resident: ?*const fn (ctx: *anyopaque, layer: usize) callconv(.c) bool = null,
        penalty: ?*const fn (ctx: *anyopaque, layer: usize) anyerror!?A = null,
        penalty_host: ?*const fn (ctx: *anyopaque, layer: usize, out: []f32) anyerror!bool = null,
        cache_map_host: ?*const fn (ctx: *anyopaque, layer: usize, deltas: []f32) anyerror!?[]const i32 = null,
        has_penalty: ?*const fn (ctx: *anyopaque, layer: usize) bool = null,
        tight_residency: ?*const fn (ctx: *anyopaque) bool = null,
        prefetch_penalty: ?*const fn (ctx: *anyopaque, layer: usize, out: []f32) bool = null,
        prefetch_cache_map: ?*const fn (ctx: *anyopaque, layer: usize, deltas: []f32) ?[]const i32 = null,
        fix_spec: ?*const fn (ctx: *anyopaque) anyerror!void = null,
        gap_sample: ?*const fn (ctx: *anyopaque, layer: usize, values: []const f32, experts: usize) void = null,
        gap_sample_delta: ?*const fn (ctx: *anyopaque, layer: usize, scores: []const f32, bias: ?[]const f32, b0: f32, experts: usize) void = null,
        gap_sample_active: ?*const fn (ctx: *anyopaque, layer: usize) bool = null,
    };

    pub const ResidentViews = struct {
        full_bank: *const fn (*anyopaque, usize) anyerror!*const exl3.Ragged,
        pin: ?*const fn (*anyopaque) void = null,
        warm: *const fn (*anyopaque, *const anyopaque) anyerror!void,
        bind: *const fn (*anyopaque, ?[]const exl3.Ragged) anyerror!void,
    };

    pub const Spec = struct {
        can: *const fn (ctx: *anyopaque, layer: usize) bool,
        queue: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, local: A, wts: A, shared: SharedOp, ride: ?[]const A) anyerror!Queued,
        settle: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, shared: SharedOp, map: []const i32, kept: exl3.rate_groups.Kept) anyerror!?A,
    };

    pub const Queued = struct {
        out: A,
        idx: A,
        map: []const i32,
        kept: exl3.rate_groups.Kept = .{},
    };

    pub const Lease = struct { banks: BankSet, local: A };
};

pub const Hc = struct {
    fn_w: A,
    scale: A,
    base: A,
};

pub const CompW = struct { wkv: Lin, wgate: ?Lin, norm: A, shared: ?exl3.linear.Shared = null };
pub const IdxW = struct { wq_b: Lin, weights_proj: Lin, wk: ?Lin, k_norm: A };

pub const Layer = struct {
    attn_norm: A,
    ffn_norm: A,
    q_norm: A,
    kv_norm: A,
    hc_attn: Hc,
    hc_ffn: Hc,
    wq_a: Lin,
    wq_b: Lin,
    wkv: Lin,
    wo_a: Lin,
    wo_b: Lin,
    sink: A,
    ratio: u8,
    comp: ?CompW,
    idx: ?IdxW,
    gate_w: A,
    gate_bias: A,
    gate_bias_vl: A = none,
    gate_bias_non_bos: A = none,
    gate_bias_vl_non_bos: A = none,
    /// Host `f32` copy of `gate_bias` and its robust `q05` anchor (cached once at load, ~60 KB total).
    gate_bias_host: []f32 = &.{},
    gate_bias_b0: f32 = 0.0,
    /// Host `f32` copy of `gate_bias_non_bos` and its robust `q05` anchor (when `gate_bias_non_bos` is present).
    gate_bias_non_bos_host: []f32 = &.{},
    gate_bias_non_bos_b0: f32 = 0.0,
    shared: [3]Lin,
    shared_lane: ?exl3.rate_groups.SharedLane = null,
    shared_gu: ?exl3.linear.Shared = null,
    top_k: usize,
    in_shared: ?exl3.linear.Shared = null,
    lora: ?*const LayerLora = null,
    folded_active: bool = false,
};

pub const TrunkSlice = struct {
    wq_a: Lin,
    wq_b: Lin,
    wkv: Lin,
    wo_a: Lin,
    wo_b: Lin,
    shared: [3]Lin,
    shared_lane: ?exl3.rate_groups.SharedLane = null,
    in_shared: ?exl3.linear.Shared = null,

    pub fn capture(ly: *const Layer) TrunkSlice {
        return .{
            .wq_a = ly.wq_a,
            .wq_b = ly.wq_b,
            .wkv = ly.wkv,
            .wo_a = ly.wo_a,
            .wo_b = ly.wo_b,
            .shared = ly.shared,
            .shared_lane = ly.shared_lane,
            .in_shared = ly.in_shared,
        };
    }

    pub fn applyTo(self: *const TrunkSlice, ly: *Layer) void {
        ly.wq_a = self.wq_a;
        ly.wq_b = self.wq_b;
        ly.wkv = self.wkv;
        ly.wo_a = self.wo_a;
        ly.wo_b = self.wo_b;
        ly.shared = self.shared;
        ly.shared_lane = self.shared_lane;
        ly.in_shared = self.in_shared;
    }
};

pub const FoldedSlot = struct {
    stock: TrunkSlice,
    folded: TrunkSlice,
};

pub const LoraPair = loop_ops.LoraPair;

pub const StackedDown = struct {
    a_t: A,
    r0: usize,
    r1: usize,
};

pub const LayerLora = struct {
    q: ?LoraPair = null,
    kv: ?LoraPair = null,
    qb: ?LoraPair = null,
    oa: ?LoraPair = null,
    o: ?LoraPair = null,
    sh: [3]?LoraPair = .{ null, null, null },
    attn_in_stack: ?StackedDown = null,
    ffn_in_stack: ?StackedDown = null,

    pub fn attnIn(self: *const LayerLora) bool {
        return self.q != null or self.kv != null;
    }
    pub fn out(self: *const LayerLora) bool {
        return self.oa != null or self.o != null;
    }
    pub fn shared(self: *const LayerLora) bool {
        return self.sh[0] != null or self.sh[1] != null or self.sh[2] != null;
    }
};

pub const EntryW = struct {
    bufs: loop_ops.EntryBuffers,
    zero: bool,
};

pub fn toOpsRound(r: loop_mod.Round) loop_ops.Round {
    return switch (r) {
        .trainer => .trainer,
        .sushi => .sushi,
    };
}

pub fn sharedLora(ly: *const Layer) bool {
    return if (ly.lora) |ll| ll.shared() else false;
}

pub const EngramLayer = struct {
    layer: usize,
    wkv: Lin,
    qk: A,
    table: engram.Table,
};

pub const DsparkW = struct {
    main_proj: Lin,
    main_norm: A,
    norm: A,
    markov_embed: A,
    markov_head: A,
    conf: A,
    banks: []BankSet,
    stq: []exl3.Ragged = &.{},
};

pub const Rope = struct { freqs: A };

pub const Opts = struct {
    act: mlx.mlx_dtype = .bfloat16,
    qat: bool = true,
    experts: bool = true,
    dspark: bool = false,
    lookup_spec: bool = false,
    drop: ?*const expert_usage.Drop = null,
    on_engine: bool = true,
    tp_plan: ?tp.SlicePlan = null,
    adaptive_tp: bool = false,
    engram_policy: ?engram_store.HostPolicy = null,
};

pub const Want = enum { last, all };

pub const Trace = struct {
    gpa: std.mem.Allocator,
    items: std.ArrayList(struct { name: []u8, arr: A }) = .empty,

    pub fn put(self: *Trace, comptime fmt: []const u8, args: anytype, x: A) !void {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        errdefer _ = mlx.mlx_array_free(o);
        try self.items.ensureUnusedCapacity(self.gpa, 1);
        self.items.appendAssumeCapacity(.{ .name = try std.fmt.allocPrint(self.gpa, fmt, args), .arr = o });
    }

    pub fn get(self: *const Trace, name: []const u8) ?A {
        for (self.items.items) |it| if (std.mem.eql(u8, it.name, name)) return it.arr;
        return null;
    }

    pub fn deinit(self: *Trace) void {
        for (self.items.items) |it| {
            self.gpa.free(it.name);
            _ = mlx.mlx_array_free(it.arr);
        }
        self.items.deinit(self.gpa);
    }
};

pub const Profile = struct {
    pub const Stage = enum { engram, hc_attn, attn_in, q, kv_row, compress, indexer, core, attn_out, hc_ffn, router, shared, fill, routed, expand, head };
    ns: [std.enums.values(Stage).len]u64 = @splat(0),
    dec: [std.enums.values(Stage).len]u64 = @splat(0),
    decoder: bool = false,
    io: std.Io,
    last: std.Io.Timestamp,
    narrow: bool = false,

    pub fn init(narrow: bool) Profile {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .last = std.Io.Timestamp.now(io, .boot), .narrow = narrow };
    }

    pub fn restart(self: *Profile) void {
        self.last = std.Io.Timestamp.now(self.io, .boot);
    }

    pub fn mark(self: *Profile, stage: Stage, xs: []const A) !void {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (xs) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(vec, x));
        try mlx.check(mlx.mlx_eval(vec));
        const now = std.Io.Timestamp.now(self.io, .boot);
        const into = if (self.decoder) &self.dec else &self.ns;
        into[@backingInt(stage)] += @intCast(self.last.durationTo(now).nanoseconds);
        self.last = now;
    }

    pub fn hostShare(self: *Profile, host_ns: u64) void {
        const into = if (self.decoder) &self.dec else &self.ns;
        const moved = @min(host_ns, into[@backingInt(Stage.routed)]);
        into[@backingInt(Stage.routed)] -= moved;
        into[@backingInt(Stage.fill)] += moved;
    }

    pub fn report(self: *Profile, rows: usize, p0: usize) void {
        for ([_]*[std.enums.values(Stage).len]u64{ &self.ns, &self.dec }, [_][]const u8{ "", "-dec" }) |arr, tag| {
            var buf: [768]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            var total: u64 = 0;
            for (arr, 0..) |v, i| {
                total += v;
                w.print(" {s}={d:.1}", .{ @tagName(@as(Stage, @fromBackingInt(@intCast(i)))), @as(f64, @floatFromInt(v)) / 1e6 }) catch {};
            }
            if (total > 0) log.info("[dsv41-prof{s}] pos={d} rows={d} total_ms={d:.1}{s}\n", .{ tag, p0, rows, @as(f64, @floatFromInt(total)) / 1e6, w.buffered() });
            arr.* = @splat(0);
        }
        self.decoder = false;
    }
};

pub fn profFor(profile: ?*Profile, rows: usize) ?*Profile {
    const pf = profile orelse return null;
    if (!pf.narrow and rows <= NARROW_ROWS) return null;
    return pf;
}

pub const Inflight = struct {
    q: [pipe_max]A = @splat(none),
    head: usize = 0,
    n: usize = 0,

    pub fn push(self: *Inflight, depth: usize, x: A) ?A {
        std.debug.assert(self.n < pipe_max and depth < pipe_max);
        self.q[(self.head + self.n) % pipe_max] = x;
        self.n += 1;
        return if (self.n > depth) self.pop() else null;
    }

    pub fn pop(self: *Inflight) ?A {
        if (self.n == 0) return null;
        const x = self.q[self.head];
        self.q[self.head] = none;
        self.head = (self.head + 1) % pipe_max;
        self.n -= 1;
        return x;
    }
};

pub const BuiltBytes = struct { widened: u64 = 0, stacks: u64 = 0, ragged: u64 = 0 };

pub const InitBatch = struct {
    const max_count: usize = 256;
    const max_bytes: u64 = 64 << 20;

    pending: std.ArrayList(A) = .empty,
    pending_bytes: u64 = 0,
    owned_idx: std.AutoHashMapUnmanaged(usize, usize) = .empty,
    pending_idx: std.AutoHashMapUnmanaged(usize, usize) = .empty,

    pub fn deinit(self: *InitBatch, gpa: std.mem.Allocator) void {
        self.pending.deinit(gpa);
        self.owned_idx.deinit(gpa);
        self.pending_idx.deinit(gpa);
    }

    pub fn flush(self: *InitBatch) !void {
        if (self.pending.items.len == 0) return;
        defer {
            self.pending.clearRetainingCapacity();
            self.pending_idx.clearRetainingCapacity();
            self.pending_bytes = 0;
        }
        const vec = mlx.mlx_vector_array_new_data(self.pending.items.ptr, self.pending.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }

    pub fn stage(self: *InitBatch, gpa: std.mem.Allocator, x: A) !void {
        if (x.ctx == null) return;
        const key_ptr = @intFromPtr(x.ctx);
        if (self.pending_idx.contains(key_ptr)) return;
        const bytes: u64 = @as(u64, mlx.mlx_array_size(x)) * mlx.mlx_array_itemsize(x);
        if (self.pending.items.len > 0 and (self.pending.items.len >= max_count or self.pending_bytes +| bytes > max_bytes)) {
            try self.flush();
        }
        try self.pending.ensureUnusedCapacity(gpa, 1);
        try self.pending_idx.ensureUnusedCapacity(gpa, 1);
        const idx = self.pending.items.len;
        self.pending.appendAssumeCapacity(x);
        self.pending_idx.putAssumeCapacityNoClobber(key_ptr, idx);
        self.pending_bytes +|= bytes;
    }

    pub fn unstage(self: *InitBatch, x: A) void {
        if (x.ctx == null) return;
        const kv = self.pending_idx.fetchRemove(@intFromPtr(x.ctx)) orelse return;
        const idx = kv.value;
        const bytes: u64 = @as(u64, mlx.mlx_array_size(x)) * mlx.mlx_array_itemsize(x);
        self.pending_bytes -|= bytes;
        _ = self.pending.swapRemove(idx);
        if (idx < self.pending.items.len) {
            const moved = self.pending.items[idx];
            if (moved.ctx != null) if (self.pending_idx.getPtr(@intFromPtr(moved.ctx))) |slot| {
                slot.* = idx;
            };
        }
    }
};

pub fn handle(x: A) A {
    if (x.ctx == null) return none;
    var o = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&o, x);
    return o;
}

pub fn freeHandle(a: *A) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
    a.* = none;
}

pub fn setReadDiag(on: bool) void {
    weightsShared().read_diag = on;
}

pub fn readsAt(site: ReadSite) u64 {
    return weightsShared().read_total[@backingInt(site)];
}

pub fn readStart() u64 {
    if (!weightsShared().read_diag) return 0;
    const io = std.Io.Threaded.global_single_threaded.io();
    return @intCast(std.Io.Timestamp.now(io, .boot).nanoseconds);
}

pub fn readDone(site: ReadSite, t0: u64) void {
    const st = weightsShared();
    st.read_total[@backingInt(site)] += 1;
    if (!st.read_diag) return;
    st.read_n[@backingInt(site)] += 1;
    st.read_ns[@backingInt(site)] += readStart() -| t0;
}

pub fn reportReads(L: usize) void {
    const st = weightsShared();
    if (!st.read_diag or L > exl3.kernels.DECODE_ROWS_MAX) return;
    st.read_forwards += 1;
    if (st.read_forwards < 64) return;
    if (log.isDebug()) {
        const f: f64 = @floatFromInt(st.read_forwards);
        inline for (std.meta.tags(ReadSite), 0..) |site, i| {
            log.debug("[dsv41] reads/forward {s}: {d:.2} blocking, {d:.3} ms (mean of 64)\n", .{ @tagName(site), @as(f64, @floatFromInt(st.read_n[i])) / f, @as(f64, @floatFromInt(st.read_ns[i])) / 1e6 / f });
        }
    }
    st.read_n = @splat(0);
    st.read_ns = @splat(0);
    st.read_forwards = 0;
}

pub const IndexKey = struct { lens: bool, first: usize, n: usize, step: usize };

pub fn indexArray(sc: *Scope, spec: IndexKey) !A {
    _ = weightsShared().index_arrays_built.fetchAdd(1, .monotonic);
    const host = try sc.a.alloc(i32, spec.n);
    defer sc.a.free(host);
    for (host, 0..) |*v, i| v.* = @intCast(if (spec.lens) (spec.first + i + 1) / spec.step else spec.first + i * spec.step);
    const shape: []const c_int = if (spec.lens) &.{ ci(spec.n), 1 } else &.{ci(spec.n)};
    return sc.ints(host, shape);
}

pub fn posArray(sc: *Scope, first: usize, n: usize, step: usize) !A {
    return indexArray(sc, .{ .lens = false, .first = first, .n = n, .step = step });
}

pub const BosKind = cfg_mod.BosKind;
pub const BosBias = struct {
    kind: BosKind = .all,
    mask: A = none,
};

pub const Unresolved = struct {
    li: usize,
    map: []const i32,
    h: A,
    idx: A,
    wts: A,
    x1: A = none,
    post: A = none,
    comb: A = none,
    pre: A = none,
    pred: A = none,
    pred_layer: usize = 0,
    pred_bos: BosKind = .all,
    pred_visit: usize = 0,
    early_submitted: bool = false,
    folded: bool = false,
    kept: exl3.rate_groups.Kept = .{},

    pub fn deinit(self: *Unresolved) void {
        self.kept.deinit();
        for ([_]*A{ &self.h, &self.idx, &self.wts, &self.x1, &self.post, &self.comb, &self.pre, &self.pred }) |a| freeHandle(a);
    }
};

pub const Undo = struct {
    st: *State,
    li: usize,
    fixed: bool,
    arena_copy: bool = false,
    win_saved: bool = false,
    win_extra: bool = false,
    win_copy: A = none,
    ring: mlx_pages.InPlace = .none,
    comp_used: usize,
    idx_used: usize,
    pend_kv: A = none,
    pend_gate: A = none,
    verify_kv: A = none,
    verify_gate: A = none,
    pend_kv_rows: usize = 0,
    pend_gate_rows: usize = 0,
    verify_kv_rows: usize = 0,
    verify_gate_rows: usize = 0,
    s: S,
    ratio: usize,
    head_dim: usize,

    pub fn take(c: *const Config, st: *State, li: usize, rows: usize, s: S) !Undo {
        return takeAt(c, st, li, rows, s, true);
    }

    pub fn takeAt(c: *const Config, st: *State, li: usize, rows: usize, s: S, use_fixed_slot: bool) !Undo {
        const ls = &st.layers[li];
        const v = if (st.verify) |*vv| vv else null;
        const su_win: ?*store_mod.Ring = if (!use_fixed_slot)
            null
        else if (st.spec_undo.win.cap > 0 and st.spec_undo.win.cap == ls.win.cap)
            &st.spec_undo.win
        else if (st.spec_undo.win_extra.cap > 0 and st.spec_undo.win_extra.cap == ls.win.cap)
            &st.spec_undo.win_extra
        else
            null;
        if (su_win) |dst_win| {
            var su = &st.spec_undo;
            const win_saved = rows > 1;
            const use_extra = dst_win == &su.win_extra;
            if (win_saved) try dst_win.writeAll(ls.win.buf.array, s);
            const r = c.ratios[li];
            const hd = c.head_dim;
            const kv_rows = store_mod.rowsOf(ls.pend_kv);
            const gate_rows = store_mod.rowsOf(ls.pend_gate);
            if (kv_rows > 0 and su.pend_kv_buf != null) try store_mod.writeFixed(&su.pend_kv_buf, ls.pend_kv, &.{ ci(su.max_ratio - 1), ci(hd) }, s);
            if (gate_rows > 0 and su.pend_gate_buf != null) try store_mod.writeFixed(&su.pend_gate_buf, ls.pend_gate, &.{ ci(su.max_ratio - 1), ci(hd) }, s);
            var v_kv_rows: usize = 0;
            var v_gate_rows: usize = 0;
            if (v) |vv| {
                v_kv_rows = store_mod.rowsOf(vv.pend_kv[li]);
                v_gate_rows = store_mod.rowsOf(vv.pend_gate[li]);
                const vslack = st.verifySlackRows();
                if (v_kv_rows > 0 and su.verify_kv_buf != null) try store_mod.writeFixed(&su.verify_kv_buf, vv.pend_kv[li], &.{ ci(su.max_ratio - 1 + vslack), ci(hd) }, s);
                if (v_gate_rows > 0 and su.verify_gate_buf != null) try store_mod.writeFixed(&su.verify_gate_buf, vv.pend_gate[li], &.{ ci(su.max_ratio - 1 + vslack), ci(hd) }, s);
            }
            return .{
                .st = st,
                .li = li,
                .fixed = true,
                .win_saved = win_saved,
                .win_extra = use_extra,
                .comp_used = if (ls.comp) |rc| rc.used else 0,
                .idx_used = if (ls.idx_k) |rc| rc.used else 0,
                .pend_kv_rows = kv_rows,
                .pend_gate_rows = gate_rows,
                .verify_kv_rows = v_kv_rows,
                .verify_gate_rows = v_gate_rows,
                .s = s,
                .ratio = r,
                .head_dim = hd,
            };
        }
        if (!use_fixed_slot) {
            const win_saved = rows > 1;
            var win_copy = none;
            errdefer freeHandle(&win_copy);
            if (win_saved) win_copy = try store_mod.ownedRows(ls.win.buf.array, ls.win.cap, s);
            const kv_rows = store_mod.rowsOf(ls.pend_kv);
            const gate_rows = store_mod.rowsOf(ls.pend_gate);
            var pend_kv = none;
            errdefer freeHandle(&pend_kv);
            var pend_gate = none;
            errdefer freeHandle(&pend_gate);
            if (kv_rows > 0) pend_kv = try store_mod.ownedRows(ls.pend_kv, kv_rows, s);
            if (gate_rows > 0) pend_gate = try store_mod.ownedRows(ls.pend_gate, gate_rows, s);
            var v_kv_rows: usize = 0;
            var v_gate_rows: usize = 0;
            var verify_kv = none;
            errdefer freeHandle(&verify_kv);
            var verify_gate = none;
            errdefer freeHandle(&verify_gate);
            if (v) |vv| {
                v_kv_rows = store_mod.rowsOf(vv.pend_kv[li]);
                v_gate_rows = store_mod.rowsOf(vv.pend_gate[li]);
                if (v_kv_rows > 0) verify_kv = try store_mod.ownedRows(vv.pend_kv[li], v_kv_rows, s);
                if (v_gate_rows > 0) verify_gate = try store_mod.ownedRows(vv.pend_gate[li], v_gate_rows, s);
            }
            return .{
                .st = st,
                .li = li,
                .fixed = false,
                .arena_copy = true,
                .win_saved = win_saved,
                .win_copy = win_copy,
                .comp_used = if (ls.comp) |rc| rc.used else 0,
                .idx_used = if (ls.idx_k) |rc| rc.used else 0,
                .pend_kv = pend_kv,
                .pend_gate = pend_gate,
                .verify_kv = verify_kv,
                .verify_gate = verify_gate,
                .pend_kv_rows = kv_rows,
                .pend_gate_rows = gate_rows,
                .verify_kv_rows = v_kv_rows,
                .verify_gate_rows = v_gate_rows,
                .s = s,
                .ratio = c.ratios[li],
                .head_dim = c.head_dim,
            };
        }
        return .{
            .st = st,
            .li = li,
            .fixed = false,
            .ring = if (rows > 1) ls.win.buf.share() else .none,
            .comp_used = if (ls.comp) |r| r.used else 0,
            .idx_used = if (ls.idx_k) |r| r.used else 0,
            .pend_kv = handle(ls.pend_kv),
            .pend_gate = handle(ls.pend_gate),
            .verify_kv = if (v) |vv| handle(vv.pend_kv[li]) else none,
            .verify_gate = if (v) |vv| handle(vv.pend_gate[li]) else none,
            .s = s,
            .ratio = c.ratios[li],
            .head_dim = c.head_dim,
        };
    }

    fn give(slot: *A, saved: *A) void {
        if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
        slot.* = saved.*;
        saved.* = none;
    }

    fn restoreFixedView(dst_view: *A, dst_buf: *?A, src_buf: A, rows_n: usize, cap_rows: usize, hd: usize, s: S) !void {
        if (dst_view.ctx != null) _ = mlx.mlx_array_free(dst_view.*);
        dst_view.* = none;
        if (rows_n == 0) return;
        const head = try store_mod.headRows(src_buf, rows_n, s);
        defer _ = mlx.mlx_array_free(head);
        try store_mod.writeFixed(dst_buf, head, &.{ ci(cap_rows), ci(hd) }, s);
        dst_view.* = try store_mod.headRows(dst_buf.*.?, rows_n, s);
    }

    pub fn restore(self: *Undo) !void {
        const ls = &self.st.layers[self.li];
        if (ls.comp) |*r| r.used = self.comp_used;
        if (ls.idx_k) |*r| r.used = self.idx_used;
        if (self.fixed) {
            const su = &self.st.spec_undo;
            if (self.win_saved) {
                const src_win = if (self.win_extra) &su.win_extra else &su.win;
                try ls.win.writeAll(src_win.buf.array, self.s);
            }
            if (self.ratio > 1) {
                if (su.pend_kv_buf) |pkv| try restoreFixedView(&ls.pend_kv, &ls.pend_kv_buf, pkv, self.pend_kv_rows, self.ratio - 1, self.head_dim, self.s);
                if (su.pend_gate_buf) |pg| try restoreFixedView(&ls.pend_gate, &ls.pend_gate_buf, pg, self.pend_gate_rows, self.ratio - 1, self.head_dim, self.s);
                if (self.st.verify) |*v| {
                    const vslack = self.st.verifySlackRows();
                    if (su.verify_kv_buf) |vkv| try restoreFixedView(&v.pend_kv[self.li], &self.st.verify_pend_kv[self.li], vkv, self.verify_kv_rows, self.ratio - 1 + vslack, self.head_dim, self.s);
                    if (su.verify_gate_buf) |vg| try restoreFixedView(&v.pend_gate[self.li], &self.st.verify_pend_gate[self.li], vg, self.verify_gate_rows, self.ratio - 1 + vslack, self.head_dim, self.s);
                }
            }
            return;
        }
        if (self.arena_copy) {
            if (self.win_saved and self.win_copy.ctx != null) {
                try ls.win.writeAll(self.win_copy, self.s);
            }
            if (self.ratio > 1) {
                if (ls.pend_kv_buf != null) {
                    try restoreFixedView(&ls.pend_kv, &ls.pend_kv_buf, self.pend_kv, self.pend_kv_rows, self.ratio - 1, self.head_dim, self.s);
                } else {
                    give(&ls.pend_kv, &self.pend_kv);
                }
                if (ls.pend_gate_buf != null) {
                    try restoreFixedView(&ls.pend_gate, &ls.pend_gate_buf, self.pend_gate, self.pend_gate_rows, self.ratio - 1, self.head_dim, self.s);
                } else {
                    give(&ls.pend_gate, &self.pend_gate);
                }
                if (self.st.verify) |*v| {
                    const vslack = self.st.verifySlackRows();
                    if (self.st.verify_pend_kv[self.li] != null) {
                        try restoreFixedView(&v.pend_kv[self.li], &self.st.verify_pend_kv[self.li], self.verify_kv, self.verify_kv_rows, self.ratio - 1 + vslack, self.head_dim, self.s);
                    } else {
                        give(&v.pend_kv[self.li], &self.verify_kv);
                    }
                    if (self.st.verify_pend_gate[self.li] != null) {
                        try restoreFixedView(&v.pend_gate[self.li], &self.st.verify_pend_gate[self.li], self.verify_gate, self.verify_gate_rows, self.ratio - 1 + vslack, self.head_dim, self.s);
                    } else {
                        give(&v.pend_gate[self.li], &self.verify_gate);
                    }
                }
            }
            return;
        }
        if (self.ring.array.ctx != null) {
            ls.win.buf.deinit();
            ls.win.buf = self.ring;
            self.ring = .none;
        }
        give(&ls.pend_kv, &self.pend_kv);
        give(&ls.pend_gate, &self.pend_gate);
        if (self.st.verify) |*v| {
            give(&v.pend_kv[self.li], &self.verify_kv);
            give(&v.pend_gate[self.li], &self.verify_gate);
        }
    }

    pub fn deinit(self: *Undo) void {
        self.ring.deinit();
        self.ring = .none;
        for ([_]*A{ &self.win_copy, &self.pend_kv, &self.pend_gate, &self.verify_kv, &self.verify_gate }) |a| freeHandle(a);
    }
};

pub const Shared = struct {
    bos: BosBias = .{},
    topk: []A,
    topk_ratio: []u8,
    cand: []A,
    urows: []A,
    uids: []A,
    usrc: []usize,
    uclen: []usize,
    floor: ?usize = null,
    img: A = none,
    spec_on: bool = false,
    spec_ride_cb: bool = false,
    spec: ?Unresolved = null,
    index_keys: [8]IndexKey = undefined,
    index_arrays: [8]A = @splat(none),
    index_len: usize = 0,
    slot: u8 = 0,
    visit: usize = 0,
    loop_window: u32 = 0,
    topk_windowed: []bool = &.{},
    verify_mask_remap: A = none,
    verify_mask_rows: usize = 0,
    verify_mask_exact: usize = 0,

    pub fn setBos(self: *Shared, gpa: std.mem.Allocator, s: S, c: *const Config, ids: []const u32) !void {
        try self.setBosSegments(gpa, s, c, &[_]struct { ids: []const u32 }{.{ .ids = ids }});
    }

    pub fn setBosSegments(self: *Shared, gpa: std.mem.Allocator, s: S, c: *const Config, segments: anytype) !void {
        if (!c.non_bos_mask.has_any) return;
        const token = c.bos_token_id.?;
        var kind: BosKind = .all;
        var len: usize = 0;
        for (segments) |sg| {
            if (sg.ids.len == 0) continue;
            const next = BosKind.classify(sg.ids, token);
            kind = if (len == 0 or kind == next) next else .mixed;
            len += sg.ids.len;
        }
        var mask = none;
        if (kind == .mixed) {
            const flags = try gpa.alloc(bool, len);
            defer gpa.free(flags);
            var off: usize = 0;
            for (segments) |sg| {
                for (sg.ids) |id| {
                    flags[off] = id == token;
                    off += 1;
                }
            }
            const host = mlx.engine.enter(s);
            defer host.end();
            mask = try mlx.newData(flags.ptr, &.{ci(len)}, .bool_);
        }
        freeHandle(&self.bos.mask);
        self.bos = .{ .kind = kind, .mask = mask };
    }

    pub fn clearTopkWindowed(self: *Shared) void {
        @memset(self.topk_windowed, false);
    }

    pub fn index(self: *Shared, sc: *Scope, spec: IndexKey) !A {
        if (plan_api.planned()) return indexArray(sc, spec);
        for (self.index_keys[0..self.index_len], self.index_arrays[0..self.index_len]) |k, a| {
            if (std.meta.eql(k, spec)) return a;
        }
        const made = try indexArray(sc, spec);
        if (self.index_len < self.index_arrays.len) {
            self.index_keys[self.index_len] = spec;
            self.index_arrays[self.index_len] = sc.out(made);
            self.index_len += 1;
        }
        return made;
    }

    pub fn pos(self: *Shared, sc: *Scope, first: usize, n: usize, step: usize) !A {
        return self.index(sc, .{ .lens = false, .first = first, .n = n, .step = step });
    }

    pub fn lens(self: *Shared, sc: *Scope, first: usize, n: usize, ratio: usize) !A {
        return self.index(sc, .{ .lens = true, .first = first, .n = n, .step = ratio });
    }

    pub fn clearUnpacked(self: *Shared, si: usize) void {
        if (self.urows[si].ctx != null) {
            _ = mlx.mlx_array_free(self.urows[si]);
            self.urows[si] = none;
        }
        if (self.uids[si].ctx != null) {
            _ = mlx.mlx_array_free(self.uids[si]);
            self.uids[si] = none;
        }
        self.usrc[si] = std.math.maxInt(usize);
        self.uclen[si] = 0;
    }

    pub fn clearUnpackedAll(self: *Shared) void {
        for (0..self.urows.len) |si| self.clearUnpacked(si);
    }

    pub fn setUnpacked(self: *Shared, si: usize, src: usize, clen: usize, rows: A, ids: A) void {
        self.clearUnpacked(si);
        self.urows[si] = rows;
        self.uids[si] = ids;
        self.usrc[si] = src;
        self.uclen[si] = clen;
    }

    pub fn init(gpa: std.mem.Allocator, spans: usize) !Shared {
        const t = try gpa.alloc(A, spans);
        errdefer gpa.free(t);
        const cd = try gpa.alloc(A, spans);
        errdefer gpa.free(cd);
        const tr = try gpa.alloc(u8, spans);
        errdefer gpa.free(tr);
        const ur = try gpa.alloc(A, spans);
        errdefer gpa.free(ur);
        const ui = try gpa.alloc(A, spans);
        errdefer gpa.free(ui);
        const us = try gpa.alloc(usize, spans);
        errdefer gpa.free(us);
        const uc = try gpa.alloc(usize, spans);
        errdefer gpa.free(uc);
        const tw = try gpa.alloc(bool, spans);
        @memset(t, none);
        @memset(cd, none);
        @memset(tr, 0);
        @memset(ur, none);
        @memset(ui, none);
        @memset(us, std.math.maxInt(usize));
        @memset(uc, 0);
        @memset(tw, false);
        return .{ .topk = t, .topk_ratio = tr, .cand = cd, .urows = ur, .uids = ui, .usrc = us, .uclen = uc, .topk_windowed = tw };
    }

    pub fn deinit(self: *Shared, gpa: std.mem.Allocator) void {
        freeHandle(&self.bos.mask);
        freeHandle(&self.verify_mask_remap);
        if (self.spec) |*u| u.deinit();
        for (self.index_arrays[0..self.index_len]) |a| _ = mlx.mlx_array_free(a);
        for (self.topk) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.cand) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.urows) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.uids) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(self.topk);
        gpa.free(self.topk_ratio);
        gpa.free(self.cand);
        gpa.free(self.urows);
        gpa.free(self.uids);
        gpa.free(self.usrc);
        gpa.free(self.uclen);
        if (self.topk_windowed.len != 0) gpa.free(self.topk_windowed);
    }
};

pub const NameBuf = [192]u8;

pub fn key(buf: *NameBuf, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.NameTooLong;
}

pub fn lkey(buf: *NameBuf, pfx: []const u8, id: usize, comptime tail: []const u8) ![]const u8 {
    return key(buf, "{s}.{d}." ++ tail, .{ pfx, id });
}

pub const LoadCtx = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: *const Config,
    act: mlx.mlx_dtype,
    drop: ?*const expert_usage.Drop,
    owned: *std.ArrayList(A),
    built: *BuiltBytes,
    init_batch: ?*InitBatch,
    layers: *[]Layer,
    engrams: *[]EngramLayer,
    hash: *?engram.Hash,
    token_map: *[]u32,
    engram_pool: *?*engram.ReadPool,
    engram_policy: ?engram_store.HostPolicy = null,
    engram_host_bytes: ?*u64 = null,
    dspark: *?DsparkW,

    pub fn engramPolicy(self: *const LoadCtx) engram_store.HostPolicy {
        return self.engram_policy orelse .{
            .headroom = engram_store.defaultHeadroomBytes(),
            .options = engram_store.Options.resolve(.{}, .{}, engram_store.envOverrides()),
        };
    }

    pub fn own(self: *LoadCtx, x: A) !A {
        errdefer _ = mlx.mlx_array_free(x);
        if (self.init_batch) |b| try b.owned_idx.ensureUnusedCapacity(self.gpa, 1);
        try self.owned.append(self.gpa, x);
        if (self.init_batch) |b| {
            if (x.ctx != null) b.owned_idx.putAssumeCapacity(@intFromPtr(x.ctx), self.owned.items.len - 1);
        }
        return x;
    }

    pub fn stageEval(self: *LoadCtx, x: A) !void {
        if (self.init_batch) |b| return b.stage(self.gpa, x);
        try mlx.check(mlx.mlx_array_eval(x));
    }

    pub fn res(self: *LoadCtx, rc: c_int, o: *const A) !A {
        mlx.check(rc) catch |e| {
            _ = mlx.mlx_array_free(o.*);
            return e;
        };
        return self.own(o.*);
    }

    pub fn ownCast(self: *LoadCtx, x: A, dt: mlx.mlx_dtype) !A {
        if (mlx.mlx_array_dtype(x) == dt and mlx.engine.isOurs(x)) {
            var made = mlx.mlx_array_new();
            return self.res(mlx.mlx_array_set(&made, x), &made);
        }
        if (dt == .float32) if (try owned_mod.widenF32(x)) |wide| {
            self.built.widened += mlx.mlx_array_size(wide) * 4;
            return self.own(wide);
        };
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_astype(&made, x, dt, self.s), &made);
        try self.stageEval(o);
        return o;
    }

    pub fn ownSlice(self: *LoadCtx, x: A, start: []const c_int, stop: []const c_int) !A {
        var ones: [4]c_int = @splat(1);
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_slice(&made, x, start.ptr, start.len, stop.ptr, stop.len, &ones, start.len, self.s), &made);
        try self.stageEval(o);
        return o;
    }

    pub fn disown(self: *LoadCtx, x: A) void {
        if (x.ctx == null) return;
        if (self.init_batch) |b| {
            b.unstage(x);
            if (b.owned_idx.fetchRemove(@intFromPtr(x.ctx))) |kv| {
                const i = kv.value;
                _ = mlx.mlx_array_free(self.owned.swapRemove(i));
                if (i < self.owned.items.len) {
                    const moved = self.owned.items[i];
                    if (moved.ctx != null) if (b.owned_idx.getPtr(@intFromPtr(moved.ctx))) |slot| {
                        slot.* = i;
                    };
                }
                return;
            }
        }
        for (self.owned.items, 0..) |a, i| if (a.ctx == x.ctx) {
            _ = mlx.mlx_array_free(self.owned.swapRemove(i));
            return;
        };
    }

    pub fn ownReshape(self: *LoadCtx, x: A, shape: []const c_int) !A {
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_reshape(&made, x, shape.ptr, shape.len, self.s), &made);
        try self.stageEval(o);
        return o;
    }
};

// ── MLA / MoE context & speculative ring structs ──

pub const SpRows = struct {
    rank: usize,
    size: usize,
    sim: bool = false,

    pub fn shards(self: SpRows) usize {
        return self.size;
    }

    pub fn first(self: SpRows) usize {
        return if (self.sim) 0 else self.rank;
    }

    pub fn count(self: SpRows) usize {
        return if (self.sim) self.size else 1;
    }

    pub fn gather(self: SpRows, sc: *Scope, x: A) !A {
        if (self.sim) return x;
        var h = try tp.allGatherBegin(sc, x);
        errdefer h.deinit();
        return tp.allGatherAwait(sc, &h);
    }
};

pub const AttnCtx = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: *const Config,
    layers: []const Layer,
    rope_plain: *const Rope,
    rope_yarn: *const Rope,
    act: mlx.mlx_dtype,
    qat_on: bool,
    fused: bool,
    attn_f16: bool,
    attn_nax: bool,
    index_nax: bool,
    index_nax_keys: usize,
    index_stream_tile: usize,
    attn_epilogue: bool,
    attn_apart: bool,
    rows: exl3.project_rows.Mode,
    prefill_int8: bool,
    max_joined_rows: usize,
    pass_fixed: ?*store_mod.PassFixed,
    trace: ?*Trace,
    tap: ?TapSink,
    profile: ?*Profile,
    sp_index: ?SpRows = null,
    kv_offload: ?*dsv41_offload.Runtime = null,

    pub fn scope(self: AttnCtx) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    pub fn ratio(self: AttnCtx, l: usize) usize {
        return if (l < self.cfg.layers) self.cfg.ratios[l] else 0;
    }

    pub fn ropeFor(self: AttnCtx, li: usize) *const Rope {
        return if (self.ratio(li) > 0) self.rope_yarn else self.rope_plain;
    }

    pub fn fusedOn(self: AttnCtx, sc: *const Scope) bool {
        return self.fused and mlx.streamIsGpu(sc.s);
    }

    pub fn prof(self: AttnCtx, rows_n: usize) ?*Profile {
        return profFor(self.profile, rows_n);
    }

    pub fn tapInput(self: AttnCtx, layer: usize, kind: TapId, x: A) !void {
        if (self.tap) |t| try t.callInput(layer, kind, x);
    }

    pub fn activePassFixed(self: AttnCtx) ?*store_mod.PassFixed {
        if (plan_api.current().mode == .wide) return null;
        return self.pass_fixed;
    }

    pub fn maxJoinedRows(self: AttnCtx) usize {
        return self.max_joined_rows;
    }
};

pub const EngramShard = struct {
    rank: usize,
    size: usize,
    sim: bool = false,
    rows_local: bool = false,
};

pub const MoeCtx = struct {
    ablation: ?@import("../ablation.zig").Active = null,
    gpa: std.mem.Allocator,
    s: S,
    cfg: *const Config,
    layers: []const Layer,
    experts: *const Experts,
    dspark: ?*const DsparkW,
    act: mlx.mlx_dtype,
    fused: bool,
    shared_fold: bool,
    sync_layers: bool,
    route_spec: bool,
    route_spec_rebuilds: u32,
    prefetch_lead_rows: u8,
    prefetch_n: u8,
    prefetch_m: u8,
    pipe_depth: usize,
    rows: exl3.project_rows.Mode,
    prefill_int8: bool,
    engram_shard: ?EngramShard = null,
    trace: ?*Trace,
    tap: ?TapSink,
    profile: ?*Profile,
    loop_meta: ?loop_mod.Meta = null,
    loop_depth: usize = 1,
    /// When `1 <= verify_mask_exact_rows < rows`, MoE routing copies row `verify_mask_exact_rows - 1`'s
    /// expert picks onto tail rows `verify_mask_exact_rows..rows-1` (0 = disabled).
    verify_mask_exact_rows: usize = 0,

    pub fn scope(self: MoeCtx) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    pub fn fusedOn(self: MoeCtx, sc: *const Scope) bool {
        return self.fused and mlx.streamIsGpu(sc.s);
    }

    pub fn prof(self: MoeCtx, rows_n: usize) ?*Profile {
        return profFor(self.profile, rows_n);
    }

    pub fn tapInput(self: MoeCtx, layer: usize, kind: TapId, x: A) !void {
        if (self.tap) |t| try t.callInput(layer, kind, x);
    }

    pub fn sharedLayer(self: MoeCtx, li: usize, expand: ?Expand) SharedLayer {
        return .{
            .ly = &self.layers[li],
            .li = li,
            .act = self.act,
            .fused = self.fused,
            .swiglu_limit = self.cfg.swiglu_limit,
            .tap = self.tap,
            .expand = expand,
        };
    }
};

pub const PipeCtx = struct {
    s: S,
    pipe: *Inflight,
    pipe_depth: usize,
    drain_fault: if (build_options.test_seams) *?DrainFault else void,
};

pub const SpecGate = struct {
    pub const window_len: u8 = 10;
    pub const cooldown_init: u8 = 8;
    pub const cooldown_max: u8 = 32;
    pub const resident_reset_run: u8 = 4;
    pub const max_spec_depth: usize = 4;
    pub const warm_spec_depth: usize = 3;
    pub const warm_min_samples: u8 = 4;
    pub const deep_streak_min: u8 = 8;
    pub const deep_cb_stride: usize = 2;
    pub const ema_window: u8 = 16;
    pub const ema_scale: u16 = 16384;
    pub const warm_miss_max_q14: u16 = 3277;
    pub const hot_miss_max_q14: u16 = 655;
    pub const burst_window_misses: u8 = 3;
    pub const burst_miss_streak: u8 = 2;

    window: u16 = 0,
    window_n: u8 = 0,
    rollbacks: u32 = 0,
    settled_hits: u32 = 0,
    cooldown: u8 = 0,
    next_cooldown: u8 = cooldown_init,
    probing: bool = false,
    resident_run: u8 = 0,
    hit_streak: u8 = 0,
    miss_streak: u8 = 0,
    miss_ema: u16 = 0,
    samples: u8 = 0,

    fn updateEma(self: *SpecGate, is_miss: bool) void {
        if (self.samples < ema_window) self.samples += 1;
        const denom: u32 = self.samples;
        const cur: u32 = self.miss_ema;
        if (is_miss) {
            const diff: u32 = @as(u32, ema_scale) - cur;
            if (diff > 0) {
                const step: u32 = @max(@as(u32, 1), (diff + denom / 2) / denom);
                self.miss_ema = @intCast(@min(@as(u32, ema_scale), cur + step));
            }
        } else if (cur > 0) {
            const step: u32 = @max(@as(u32, 1), (cur + denom / 2) / denom);
            self.miss_ema = @intCast(cur -| step);
        }
    }

    pub fn canSpec(self: *const SpecGate, limit: usize) bool {
        if (plan_api.current().mode == .dry) return true;
        if (limit == 0) return false;
        if (limit == std.math.maxInt(u32) or limit == std.math.maxInt(usize)) return true;
        return self.cooldown == 0;
    }

    pub fn targetDepth(self: *const SpecGate) usize {
        if (plan_api.current().mode == .dry) return max_spec_depth;
        if (self.cooldown > 0 or self.probing) return 1;
        if (self.samples < warm_min_samples) return 1;
        if (self.miss_streak >= burst_miss_streak) return 1;
        if (@popCount(self.window) >= burst_window_misses) return 1;
        if (self.miss_ema > warm_miss_max_q14) return 1;
        if (self.miss_ema < hot_miss_max_q14 and self.hit_streak >= deep_streak_min) return max_spec_depth;
        return warm_spec_depth;
    }

    pub fn cbStride(self: *const SpecGate, max_depth: usize) usize {
        const eff = @min(self.targetDepth(), max_depth);
        return if (eff >= 2 * deep_cb_stride) deep_cb_stride else 1;
    }

    pub fn noteHit(self: *SpecGate) void {
        self.resident_run = 0;
        self.settled_hits +|= 1;
        self.hit_streak +|= 1;
        self.miss_streak = 0;
        self.updateEma(false);
        if (self.probing) {
            self.probing = false;
            self.next_cooldown = cooldown_init;
            self.window = 0;
            self.window_n = 1;
            return;
        }
        const mask: u16 = (@as(u16, 1) << window_len) - 1;
        self.window = (self.window << 1) & mask;
        if (self.window_n < window_len) self.window_n += 1;
    }

    pub fn noteMiss(self: *SpecGate, limit: usize) void {
        self.rollbacks +|= 1;
        self.resident_run = 0;
        self.hit_streak = 0;
        self.miss_streak +|= 1;
        self.updateEma(true);
        if (plan_api.current().mode == .dry or limit == std.math.maxInt(u32) or limit == std.math.maxInt(usize)) return;
        if (limit == 0) {
            self.cooldown = cooldown_max;
            return;
        }
        if (self.probing) {
            self.probing = false;
            self.cooldown = self.next_cooldown;
            self.next_cooldown = @min(cooldown_max, self.next_cooldown *| 2);
            return;
        }
        const mask: u16 = (@as(u16, 1) << window_len) - 1;
        self.window = ((self.window << 1) | 1) & mask;
        if (self.window_n < window_len) self.window_n += 1;
        const miss_cap: u8 = @intCast(@min(@as(usize, window_len), limit + 2));
        if (self.rollbacks >= limit and @popCount(self.window) >= miss_cap) {
            self.cooldown = self.next_cooldown;
            self.next_cooldown = @min(cooldown_max, self.next_cooldown *| 2);
            const win_rate: u16 = @intCast((@as(u32, @popCount(self.window)) * ema_scale) / @max(@as(u32, self.window_n), 1));
            if (win_rate > self.miss_ema) self.miss_ema = win_rate;
        }
    }

    pub fn noteSkipped(self: *SpecGate) void {
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            if (self.cooldown == 0) self.probing = true;
        }
    }

    pub fn noteResident(self: *SpecGate) void {
        if (self.cooldown > 0) {
            self.resident_run +|= 1;
            if (self.resident_run >= resident_reset_run) {
                self.cooldown = 0;
                self.probing = true;
                self.next_cooldown = cooldown_init;
                self.resident_run = 0;
            }
        }
    }
};

pub const SpecHistory = struct {
    miss_ema: u16 = 0,
    samples: u8 = 0,
    hit_streak: u8 = 0,

    pub fn seed(self: SpecHistory) SpecGate {
        return .{
            .miss_ema = self.miss_ema,
            .samples = self.samples,
            .hit_streak = self.hit_streak,
        };
    }

    pub fn record(self: *SpecHistory, sg: *const SpecGate) void {
        if (plan_api.current().mode == .dry) return;
        if (sg.settled_hits == 0 and sg.rollbacks == 0) return;
        self.miss_ema = sg.miss_ema;
        self.samples = sg.samples;
        self.hit_streak = sg.hit_streak;
    }

    pub fn reset(self: *SpecHistory) void {
        self.* = .{};
    }
};

pub fn shouldRideSpecCB(cb_stride: usize, batch_pos: usize, next_can_spec: bool) bool {
    return cb_stride > 1 and (batch_pos + 1) < cb_stride and next_can_spec;
}

pub fn SpecRing(comptime Entry: type) type {
    return struct {
        const Self = @This();
        pub const cap: usize = SpecGate.max_spec_depth;

        entries: [cap]Entry = undefined,
        head: usize = 0,
        len: usize = 0,
        fixed_undo_busy: bool = false,
        cb_batch_pos: usize = 0,

        pub fn isEmpty(self: *const Self) bool {
            return self.len == 0;
        }

        pub fn front(self: *Self) ?*Entry {
            if (self.len == 0) return null;
            return &self.entries[self.head];
        }

        pub fn frontConst(self: *const Self) ?*const Entry {
            if (self.len == 0) return null;
            return &self.entries[self.head];
        }

        pub fn back(self: *Self) ?*Entry {
            if (self.len == 0) return null;
            return &self.entries[(self.head + self.len - 1) % cap];
        }

        pub fn backConst(self: *const Self) ?*const Entry {
            if (self.len == 0) return null;
            return &self.entries[(self.head + self.len - 1) % cap];
        }

        pub fn atConst(self: *const Self, idx: usize) *const Entry {
            std.debug.assert(idx < self.len);
            return &self.entries[(self.head + idx) % cap];
        }

        pub fn acquireFixedUndo(self: *Self) bool {
            if (self.fixed_undo_busy) return false;
            self.fixed_undo_busy = true;
            return true;
        }

        pub fn releaseFixedUndo(self: *Self, used: bool) void {
            if (used) self.fixed_undo_busy = false;
        }

        pub fn push(self: *Self, entry: Entry) void {
            std.debug.assert(self.len < cap);
            self.entries[(self.head + self.len) % cap] = entry;
            self.len += 1;
        }

        pub fn popFront(self: *Self) ?Entry {
            if (self.len == 0) return null;
            const e = self.entries[self.head];
            self.head = (self.head + 1) % cap;
            self.len -= 1;
            if (e.uses_fixed_undo) self.fixed_undo_busy = false;
            if (self.len == 0) self.cb_batch_pos = 0;
            return e;
        }

        pub fn popBack(self: *Self) ?Entry {
            if (self.len == 0) return null;
            self.len -= 1;
            const e = self.entries[(self.head + self.len) % cap];
            if (e.uses_fixed_undo) self.fixed_undo_busy = false;
            if (self.len == 0) self.cb_batch_pos = 0;
            return e;
        }

        pub fn dropFrontUndo(self: *Self) void {
            const e = self.front() orelse return;
            if (e.uses_fixed_undo) {
                self.fixed_undo_busy = false;
                e.uses_fixed_undo = false;
            }
            e.dropUndo();
        }

        pub fn markAllSubmitted(self: *Self) void {
            for (0..self.len) |i| {
                self.entries[(self.head + i) % cap].idx_submitted = true;
            }
            self.cb_batch_pos = 0;
        }

        pub fn deinit(self: *Self) void {
            while (self.popBack()) |entry| {
                var e = entry;
                e.deinit();
            }
            self.head = 0;
            self.len = 0;
            self.fixed_undo_busy = false;
            self.cb_batch_pos = 0;
        }
    };
}

// ── Model / Request / Pass / Loop / Tap / Forward structs ──

pub const TapKind = enum {
    attn_in,
    q_lora,
    index_latent,
    wo_a_in,
    wo_b_in,
    ffn_in,
    shared_act,
    engram_in,
    head_in,
    dspark_in,
};

pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: A) err_name.Result(void),
    routes: *const fn (ctx: *anyopaque, layer: usize, idx: A, wts: A) err_name.Result(void),
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: A, ids: A) err_name.Result(void),

    comptime {
        err_name.assertNoRawErrors(@This());
    }

    pub fn init(
        ctx: *anyopaque,
        comptime input_fn: anytype,
        comptime routes_fn: anytype,
        comptime expert_act_fn: anytype,
    ) Tap {
        const Wrap = struct {
            fn input(c: *anyopaque, layer: usize, kind: TapKind, x: A) err_name.Result(void) {
                return err_name.Result(void).from(input_fn(c, layer, kind, x));
            }
            fn routes(c: *anyopaque, layer: usize, idx: A, wts: A) err_name.Result(void) {
                return err_name.Result(void).from(routes_fn(c, layer, idx, wts));
            }
            fn expertAct(c: *anyopaque, layer: usize, act: A, ids: A) err_name.Result(void) {
                return err_name.Result(void).from(expert_act_fn(c, layer, act, ids));
            }
        };
        return .{ .ctx = ctx, .input = Wrap.input, .routes = Wrap.routes, .expert_act = Wrap.expertAct };
    }

    pub inline fn callInput(self: Tap, layer: usize, kind: TapKind, x: A) err_name.Known!void {
        return self.input(self.ctx, layer, kind, x).unwrap();
    }

    pub inline fn callRoutes(self: Tap, layer: usize, idx: A, wts: A) err_name.Known!void {
        return self.routes(self.ctx, layer, idx, wts).unwrap();
    }

    pub inline fn callExpertAct(self: Tap, layer: usize, act: A, ids: A) err_name.Known!void {
        return self.expert_act(self.ctx, layer, act, ids).unwrap();
    }
};

fn tapKindFromId(id: TapId) TapKind {
    return switch (id) {
        .attn_in => .attn_in,
        .q_lora => .q_lora,
        .index_latent => .index_latent,
        .wo_a_in => .wo_a_in,
        .wo_b_in => .wo_b_in,
        .ffn_in => .ffn_in,
        .shared_act => .shared_act,
        .engram_in => .engram_in,
        .head_in => .head_in,
        .dspark_in => .dspark_in,
    };
}

fn tapInputBridge(raw: *anyopaque, layer: usize, id: TapId, x: A) err_name.Result(void) {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.input(t.ctx, layer, tapKindFromId(id), x);
}

fn tapRoutesBridge(raw: *anyopaque, layer: usize, idx: A, wts: A) err_name.Result(void) {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.routes(t.ctx, layer, idx, wts);
}

fn tapExpertActBridge(raw: *anyopaque, layer: usize, act: A, ids: A) err_name.Result(void) {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.expert_act(t.ctx, layer, act, ids);
}

pub const RouteStats = struct {
    counts: []u32,
    visits: u64 = 0,
    total_rows: u64 = 0,
    total_slots: u64 = 0,
    unique_experts: u64 = 0,
    hits: [4]u64 = @splat(0),

    pub fn add(self: *RouteStats, rows: usize, ids: []const u32) void {
        const counts = self.counts;
        @memset(counts, 0);
        for (ids) |id| {
            if (id >= counts.len) return;
            counts[id] += 1;
        }
        self.visits += 1;
        self.total_rows += rows;
        self.total_slots += ids.len;
        for (counts) |n| {
            if (n == 0) continue;
            self.unique_experts += 1;
            self.hits[@min(n, 4) - 1] += 1;
        }
    }

    pub fn record(self: *RouteStats, rows: usize, idx: A) !void {
        // The fallback router returns i32. A GPU cast here would be absent from the dry plan.
        try mlx.check(mlx.mlx_array_eval(idx));
        const ids: []const u32 = if (mlx.mlx_array_dtype(idx) == .int32)
            @ptrCast(try mlx.hostResult(i32, idx, null))
        else
            try mlx.hostResult(u32, idx, null);
        self.add(rows, ids);
        if (self.visits == 640) {
            self.report();
            self.* = .{ .counts = self.counts };
        }
    }

    pub fn report(self: *const RouteStats) void {
        log.info("[dsv41-route-stats] visits={d} total_rows={d} total_slots={d} unique_experts={d} hits_eq_1={d} hits_eq_2={d} hits_eq_3={d} hits_ge_4={d}\n", .{
            self.visits, self.total_rows, self.total_slots, self.unique_experts, self.hits[0], self.hits[1], self.hits[2], self.hits[3],
        });
    }
};

pub const Loop = struct {
    meta: loop_mod.Meta,
    depth: usize,
    entries: []EntryW,
    core: []LayerLora,
    coda: []LayerLora,
    core_folded: []?FoldedSlot = &.{},
    coda_folded: []?FoldedSlot = &.{},
    folded_active: bool = false,
    folded_digest: u64 = 0,
    folded_rate_n: u32 = 0,
    folded_dspark_active: bool = false,
    folded_dspark_has_markov: bool = false,
    folded_dspark_has_extras: bool = false,
    folded_dspark_block_size: u32 = 0,
    folded_dspark_digest: u64 = 0,
    folded_dspark_rate_n: u32 = 0,
    base_digest: u64 = 0,
    digest: u64,
    resident_bytes: u64 = 0,
    cd_omega: f32 = 0,
    cd_ref: loop_mod.CdRef = .prev,
    cd_on: bool = true,
    early_exit_cos: f32 = 0,
    early_exit_prev_x: ?A = null,
    early_exit_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    early_exit_eligible_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    ring_window: u32 = 0,
    coda_sel_topk: [store_mod.max_joined_slots]?A = @splat(null),
    coda_sel_cand_i32: [store_mod.max_joined_slots]?A = @splat(null),
    coda_sel_cand_bool: [store_mod.max_joined_slots]?A = @splat(null),

    pub const EarlyExitSummary = struct {
        exited: u64,
        eligible: u64,
        rate_pct: f64,
    };

    pub fn earlyExitActive(self: *const Loop) bool {
        return !tp.on() and self.depth >= 3 and std.math.isFinite(self.early_exit_cos) and self.early_exit_cos > 0.0;
    }

    pub fn earlyExitSummary(self: *const Loop) EarlyExitSummary {
        const exited = self.early_exit_steps.load(.monotonic);
        const eligible = self.early_exit_eligible_steps.load(.monotonic);
        const rate = if (eligible > 0) (@as(f64, @floatFromInt(exited)) * 100.0) / @as(f64, @floatFromInt(eligible)) else 0.0;
        return .{ .exited = exited, .eligible = eligible, .rate_pct = rate };
    }

    pub fn resetEarlyExitStats(self: *Loop) void {
        self.early_exit_steps.store(0, .monotonic);
        self.early_exit_eligible_steps.store(0, .monotonic);
    }

    pub fn needsCodaSelection(self: *const Loop, c: *const Config) bool {
        return self.depth > 1 and self.ring_window > c.window and self.meta.core_end < c.layers and !c.isIndexSource(self.meta.core_end);
    }

    pub fn cdPass(self: *const Loop) ?usize {
        return if (self.cd_on) loop_mod.cdRefPass(self.cd_omega, self.cd_ref, self.depth) else null;
    }

    pub fn cdArmed(self: *const Loop) bool {
        return loop_mod.cdRefPass(self.cd_omega, self.cd_ref, self.depth) != null;
    }

    pub fn extraLayers(self: *const Loop) usize {
        return loop_mod.extraLayers(self.meta, self.depth);
    }

    pub fn computeDigest(self: *const Loop, depth_t: usize) u64 {
        const base = if (self.base_digest != 0) self.base_digest else loop_mod.digestMeta(self.meta, null, null);
        return loop_mod.digestFromBaseWithFoldedAll(
            base,
            depth_t,
            if (self.folded_active) self.folded_digest else null,
            if (self.folded_dspark_active) self.folded_dspark_digest else null,
        );
    }
};

pub fn tpMicrobatchEnabledWith(env_raw: ?[]const u8) bool {
    const raw = env_raw orelse return true;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return true;
}

pub fn tpMicrobatchEnabled() bool {
    const raw = std.c.getenv("SUSHI_DSV41_TP_MICROBATCH");
    return tpMicrobatchEnabledWith(if (raw) |p| std.mem.span(p) else null);
}

pub fn tpSpIndexerEnabled() bool {
    const raw = if (std.c.getenv("SUSHI_DSV41_TP_SP_INDEXER")) |p| std.mem.sliceTo(p, 0) else return false;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
}

pub fn spIndexRows() ?SpRows {
    if (comptime build_options.test_seams) if (tpSpSimForTestPtr().*) |n| return .{ .rank = 0, .size = n, .sim = true };
    if (!tp.on() or !tpSpIndexerEnabled()) return null;
    const size = tp.effSize();
    return if (size > 1) .{ .rank = tp.shared().rank, .size = size } else null;
}

pub fn engramShard() ?EngramShard {
    if (comptime build_options.test_seams) if (tpSpSimForTestPtr().*) |n| return .{ .rank = 0, .size = n, .sim = true };
    if (!tp.on()) return null;
    const size = tp.effSize();
    return if (size > 1) .{ .rank = tp.shared().rank, .size = size } else null;
}

pub fn stateStream(_: *const Model) S {
    return mlx.engine.stream();
}

pub fn restoreLoopStock(m: *Model, lp: *const Loop) void {
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    for (lp.core_folded, 0..) |opt, j| if (opt) |*sl| {
        sl.stock.applyTo(&m.layers[cs + j]);
        m.layers[cs + j].folded_active = false;
    };
    for (lp.coda_folded, 0..) |opt, j| if (opt) |*sl| {
        sl.stock.applyTo(&m.layers[ce + j]);
        m.layers[ce + j].folded_active = false;
    };
    for (0..m.cfg.layers) |li| {
        m.layers[li].lora = null;
        m.layers[li].folded_active = false;
    }
}

pub fn forwardPlans(m: *const Model) ?*store_mod.Plans {
    const p = m.plans orelse return null;
    if (m.bound) |req| return if (if (req.ablation) |a| a.strength != 0 else false) null else p;
    if (m.dec_state) |*st| if (st.ablation) |a| if (a.strength != 0) return null;
    return p;
}

pub fn verifyMax(m: *const Model) usize {
    // A head-less lookup load verifies up to its width cap (`lookup_spec.Params.width_cap`), so its plans and arena cover that.
    if (m.lookup_spec and m.dspark == null) return @max(@as(usize, 1), @min(@as(usize, @import("../lookup_spec.zig").params().width_cap), @min(m.exactVerifyRows(), cfg_mod.ring_slack)));
    return @min(@max(@as(usize, m.cfg.dspark.block) + 1, m.exactVerifyRows()), cfg_mod.ring_slack);
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: Config,
    lookup_ablation: ?@import("../ablation.zig").Active = null,
    profile_registry: ?*const @import("../ablation.zig").Registry = null,
    adaptive_tp: bool = false,
    adaptive_modes: ?struct { ctx: *anyopaque, full_inter: u32, full_markov_head: A = none, release: *const fn (*Model) void } = null,
    act: mlx.mlx_dtype,
    qat_on: bool,
    embed: Embed,
    head: Lin,
    norm: A,
    layers: []Layer,
    experts: Experts = .{ .resident = &.{} },
    engrams: []EngramLayer = &.{},
    hash: ?engram.Hash = null,
    token_map: []u32 = &.{},
    rope_plain: Rope,
    rope_yarn: Rope,
    dspark: ?DsparkW = null,
    drop: ?*const expert_usage.Drop = null,
    owned: std.ArrayList(A) = .empty,
    built: BuiltBytes = .{},
    dec_state: ?State = null,
    bound: ?*Request = null,
    lessee: ?*const Request = null,
    drain_fault: if (build_options.test_seams) ?DrainFault else void = if (build_options.test_seams) null else {},
    trace: ?*Trace = null,
    tap: ?Tap = null,
    fused: bool = true,
    attn_f16: bool = false,
    attn_nax: bool = true,
    index_nax: bool = true,
    hc_mix_nax: bool = true,
    index_nax_keys: usize = 16384,
    attn_epilogue: bool = true,
    shared_fold: bool = true,
    decode_engram_ahead: bool = true,
    dspark_exact: bool = true,
    lookup_spec: bool = false,
    serves_rows: bool = false,
    joined_rows_cap: usize = 0,
    own_lent: bool = false,
    seats: []Seat = &.{},
    kv_offload: ?*dsv41_offload.Runtime = null,
    last_kvp_restored_entry: u64 = 0,
    seat_clock: u64 = 0,
    rows: exl3.project_rows.Mode = .{},
    borrowable_pools: bool = false,
    rows_lm_head_nax: ?bool = null,
    engram_ahead: ?*engram.Prefetch = null,
    draft_engram_warm: ?*engram.Prefetch = null,
    engram_pool: ?*engram.ReadPool = null,
    engram_host_bytes: u64 = 0,
    /// Reusable inference-thread scratch buffer for joined Engram prefetch row-id hashing.
    engram_prefetch_ids: []u32 = &.{},
    engram_ahead_used: u64 = 0,
    state_only_used: u64 = 0,
    lazy_head: bool = true,
    defer_head: bool = false,
    heads_deferred: u64 = 0,
    own_depth: u32 = 0,
    own_side: mlx.engine.Makers = .{ .was = false },
    engram_wait_ns: u64 = 0,
    engram_forwards: u64 = 0,
    index_stream_tile: usize = INDEX_STREAM_TILE,
    pack_kv: bool = true,
    route_stats: ?*RouteStats = null,
    sync_layers: bool = false,
    pipe_depth: usize = cfg_mod.prefill_pipe_depth,
    pipe: Inflight = .{},
    route_spec: bool = true,
    attn_apart: bool = false,
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    route_spec_rebuilds: u32 = 3,
    spec_history: SpecHistory = .{},
    ced_split: ?usize = null,
    profile: ?*Profile = null,
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    logits_rows: c_int = cfg_mod.ring_slack,
    /// Active verify rollback slack rows (`64` on resident single-node NAX GPU with verify slack; `16` otherwise).
    verify_slack: u32 = cfg_mod.ring_slack,
    ids_fixed: ?A = null,
    placeholder: ?A = null,
    pass_fixed: ?*store_mod.PassFixed = null,
    plans: ?*store_mod.Plans = null,
    recorded: ?*store_mod.Plans = null,
    init_batch: ?*InitBatch = null,
    skip_head: bool = false,
    vocab_lo: u32 = 0,
    vocab_hi: u32 = 0,
    head_plan: ?tp.SlicePlan = null,
    greedy_head: bool = false,
    use_suppress: bool = false,
    want_logprobs: bool = false,
    /// Active verify-pass MoE routing mask boundary (`1 <= exact < rows`; 0 = disabled).
    verify_mask_exact_rows: usize = 0,
    suppress_slice: ?A = null,
    suppress_src: ?*anyopaque = null,
    full_markov_head: ?A = null,
    full_markov_head_src: ?*anyopaque = null,
    full_markov_head_cached: bool = false,
    prefill_int8: bool = false,
    loop: ?*Loop = null,
    loop_pass: usize = 0,
    visits_built: if (build_options.test_seams) ?*std.ArrayList(usize) else void = if (build_options.test_seams) null else {},

    pub fn hasVerifySlack(self: *const Model) bool {
        return self.dspark != null or self.lookup_spec;
    }

    pub fn verifySlack(self: *const Model) u32 {
        return @max(self.verify_slack, cfg_mod.ring_slack);
    }

    /// Ensures `engram_prefetch_ids` holds at least `len` elements and returns the prefix slice.
    pub fn ensureEngramPrefetchIds(self: *Model, len: usize) ?[]u32 {
        if (len == 0) return &.{};
        if (self.engram_prefetch_ids.len < len) {
            self.engram_prefetch_ids = self.gpa.realloc(self.engram_prefetch_ids, len) catch return null;
        }
        return self.engram_prefetch_ids[0..len];
    }

    pub fn drafting(self: *const Model, st: *const State) bool {
        return self.dspark != null and st.ds.len > 0;
    }

    pub fn vocabSharded(self: *const Model) bool {
        return self.head_plan != null and self.head_plan.?.headShardActive();
    }

    pub fn localVocab(self: *const Model) usize {
        return @intCast(self.vocab_hi - self.vocab_lo);
    }

    pub const Forward = enum { prefill, step, verify, rows };

    pub fn rowsOf(self: *const Model, kind: Forward) exl3.project_rows.Mode {
        return switch (kind) {
            .prefill => .{},
            .step => .{ .exact = (self.hasVerifySlack() and self.dspark_exact) or self.serves_rows, .lm_head_nax_all = self.hasVerifySlack() },
            .verify => .{ .exact = self.dspark_exact, .wide = true, .lm_head_nax_all = self.hasVerifySlack() },
            .rows => .{
                .exact = true,
                .wide = true,
                .lm_head_nax = self.rows_lm_head_nax orelse !self.dspark_exact,
                .lm_head_nax_all = self.hasVerifySlack(),
                .i8_row32 = !weightsShared().exact_matmul,
            },
        };
    }

    pub fn maxJoinedRows(self: *const Model) usize {
        const mode = self.rowsOf(.rows);
        if (mode.i8_row32 and exl3.kernels.gemmNaxOn()) return JOINED_NARROW_ROWS;
        return @intCast(exl3.project_rows.rowsMax(mode));
    }

    pub fn servedJoinedRows(self: *const Model) usize {
        const hw = self.maxJoinedRows();
        return if (self.joined_rows_cap > 0) @min(hw, self.joined_rows_cap) else hw;
    }

    pub fn exactVerifyRows(self: *const Model) usize {
        return @intCast(@min(exl3.project_rows.rowsMax(self.rowsOf(.verify)), exl3.project_rows.exactRowsMax()));
    }

    pub fn arm(self: *Model, kind: Forward) Armed {
        const was: Armed = .{ .m = self, .rows = self.rows, .defer_head = self.defer_head, .prefill_int8 = self.prefill_int8 };
        self.rows = self.rowsOf(kind);
        self.defer_head = false;
        self.prefill_int8 = (kind == .prefill);
        return was;
    }

    pub const Armed = struct {
        m: *Model,
        rows: exl3.project_rows.Mode,
        defer_head: bool,
        prefill_int8: bool,

        pub fn lazyHead(self: Armed, on: bool) void {
            self.m.defer_head = on and self.m.lazy_head;
        }

        pub fn end(self: Armed) void {
            self.m.rows = self.rows;
            self.m.defer_head = self.defer_head;
            self.m.prefill_int8 = self.prefill_int8;
        }
    };

    pub const RowsLmHeadNax = arch_seats.ScopedOptBool;

    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        return arch_seats.ScopedOptBool.push(&self.rows_lm_head_nax, v);
    }

    pub fn scope(self: *const Model) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    pub fn tapSink(self: *const Model) ?TapSink {
        const ptr = &(self.tap orelse return null);
        return .{
            .ctx = @ptrCast(@constCast(ptr)),
            .input = tapInputBridge,
            .routes = tapRoutesBridge,
            .expert_act = tapExpertActBridge,
        };
    }

    pub fn loadCtx(self: *Model) LoadCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .act = self.act,
            .drop = self.drop,
            .owned = &self.owned,
            .built = &self.built,
            .init_batch = self.init_batch,
            .layers = &self.layers,
            .engrams = &self.engrams,
            .hash = &self.hash,
            .token_map = &self.token_map,
            .engram_pool = &self.engram_pool,
            .engram_host_bytes = &self.engram_host_bytes,
            .dspark = &self.dspark,
        };
    }

    pub fn sharedLayer(self: *const Model, li: usize, expand: ?Expand) SharedLayer {
        return .{
            .ly = &self.layers[li],
            .li = li,
            .act = self.act,
            .fused = self.fused,
            .swiglu_limit = self.cfg.swiglu_limit,
            .tap = self.tapSink(),
            .expand = expand,
        };
    }

    pub fn attnCtx(self: *const Model) AttnCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .layers = self.layers,
            .rope_plain = &self.rope_plain,
            .rope_yarn = &self.rope_yarn,
            .act = self.act,
            .qat_on = self.qat_on,
            .fused = self.fused,
            .attn_f16 = self.attn_f16,
            .attn_nax = self.attn_nax,
            .index_nax = self.index_nax,
            .index_nax_keys = self.index_nax_keys,
            .index_stream_tile = self.index_stream_tile,
            .attn_epilogue = self.attn_epilogue,
            .attn_apart = self.attn_apart,
            .rows = self.rows,
            .prefill_int8 = self.prefill_int8,
            .max_joined_rows = self.maxJoinedRows(),
            .pass_fixed = self.pass_fixed,
            .trace = self.trace,
            .tap = self.tapSink(),
            .profile = self.profile,
            .kv_offload = self.kv_offload,
            .sp_index = spIndexRows(),
        };
    }

    pub fn moeCtx(self: *const Model) MoeCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .layers = self.layers,
            .experts = &self.experts,
            .dspark = if (self.dspark) |*ds| ds else null,
            .act = self.act,
            .fused = self.fused,
            .shared_fold = self.shared_fold,
            .sync_layers = self.sync_layers,
            .route_spec = self.route_spec,
            .route_spec_rebuilds = self.route_spec_rebuilds,
            .prefetch_lead_rows = self.prefetch_lead_rows,
            .prefetch_n = self.prefetch_n,
            .prefetch_m = self.prefetch_m,
            .pipe_depth = self.pipe_depth,
            .rows = self.rows,
            .prefill_int8 = self.prefill_int8,
            .engram_shard = engramShard(),
            .trace = self.trace,
            .tap = self.tapSink(),
            .profile = self.profile,
            .loop_meta = if (self.loop) |lp| lp.meta else null,
            .loop_depth = if (self.loop) |lp| lp.depth else 1,
            .verify_mask_exact_rows = self.verify_mask_exact_rows,
        };
    }

    pub fn pipeCtx(self: *Model) PipeCtx {
        return .{
            .s = self.s,
            .pipe = &self.pipe,
            .pipe_depth = self.pipe_depth,
            .drain_fault = if (build_options.test_seams) &self.drain_fault else {},
        };
    }

    pub fn extraRingWindow(self: *const Model) usize {
        const rw: u32 = if (self.loop) |lp| lp.ring_window else 0;
        return loop_mod.extraRingWindow(self.cfg.window, rw);
    }

    pub fn deinit(self: *Model) void {
        callCore("modelDeinit", .{self});
    }

    pub fn activePassFixed(self: *const Model) ?*store_mod.PassFixed {
        if (plan_api.current().mode == .wide) return null;
        return self.pass_fixed;
    }

    pub fn makeLogitsBlocks(self: *Model) !void {
        self.freeLogitsBlocks();
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&self.pick_fixed, &.{self.logits_rows}, .uint32, stateStream(self));
        self.logits_turn = 0;
        self.pick_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        fixed_ring.freeSlice(&self.pick_fixed);
    }

    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&r.pick_fixed, &.{self.logits_rows}, .uint32, stateStream(self));
    }

    pub fn freeFullMarkovHead(self: *Model) void {
        if (self.full_markov_head) |a| {
            _ = mlx.mlx_array_free(a);
            self.full_markov_head = null;
        }
        self.full_markov_head_src = null;
        self.full_markov_head_cached = false;
    }

    pub fn prepareSuppressSlice(self: *Model, suppress_mask: A) !bool {
        if (!self.vocabSharded() or suppress_mask.ctx == null) return false;
        if (mlx.mlx_array_size(suppress_mask) < self.vocab_hi) return false;
        if (self.suppress_src != suppress_mask.ctx or self.suppress_slice == null) {
            const mask_bools = mlx.mlx_array_data_bool(suppress_mask) orelse blk: {
                if (mlx.engine.isOurs(suppress_mask)) {
                    const h = mlx.engine.enter(stateStream(self));
                    defer h.end();
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                } else {
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                }
                break :blk mlx.mlx_array_data_bool(suppress_mask) orelse return false;
            };
            const mask_bytes: [*]const u8 = @ptrCast(mask_bools);
            const n = self.localVocab();
            if (self.suppress_slice) |old| {
                _ = mlx.mlx_array_free(old);
                self.suppress_slice = null;
            }
            const owned = mlx.engine.widePhase();
            defer owned.end();
            const arr = (try mlx_pages.ringBuffer(&.{@intCast(n)}, .uint8, stateStream(self))).array;
            errdefer _ = mlx.mlx_array_free(arr);
            const dst = try mlx.engine.hostWritable(arr);
            @memcpy(dst[0..n], mask_bytes[self.vocab_lo..self.vocab_hi]);
            self.suppress_slice = arr;
            self.suppress_src = suppress_mask.ctx;
        }
        return self.suppress_slice != null;
    }

    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    pub fn makeIdsBlock(self: *Model) !void {
        if (self.ids_fixed == null) {
            const owned = mlx.engine.widePhase();
            defer owned.end();
            try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, stateStream(self));
        }
    }

    pub fn passFixedSlots(self: *const Model) usize {
        if (!self.serves_rows) return 1;
        const cap = @max(@as(usize, 1), @min(self.servedJoinedRows(), store_mod.joinedSlotsCap()));
        if (self.seats.len > 0) return @max(@as(usize, 1), @min(self.seats.len, cap));
        return cap;
    }

    pub fn makePassFixed(self: *Model, reach: usize) !void {
        self.freePassFixed();
        const has_spec = self.cfg.expert_dec != null and switch (self.experts) {
            .hook => |hk| hk.spec != null,
            .resident => false,
        };
        const engram_cols = if (self.hash) |*hs| hs.cols() else 0;
        const n_slots = self.passFixedSlots();
        const pf = try self.gpa.create(store_mod.PassFixed);
        errdefer self.gpa.destroy(pf);
        var scratch_cfg = self.cfg;
        if (self.adaptive_modes) |modes| scratch_cfg.moe_inter = modes.full_inter;
        pf.* = try store_mod.PassFixed.initWithSlots(&scratch_cfg, self.act, self.dspark != null, has_spec, self.hash != null, engram_cols, n_slots, reach, stateStream(self));
        errdefer pf.deinit();
        if (self.loop) |lp| {
            const need_coda = lp.needsCodaSelection(&self.cfg);
            const active_slots = pf.slot_cap;
            if (lp.earlyExitActive() or need_coda) {
                const wide = mlx.engine.widePhase();
                defer wide.end();
                const s = stateStream(self);
                errdefer {
                    fixed_ring.freeOne(&lp.early_exit_prev_x);
                    fixed_ring.freeSlice(&lp.coda_sel_topk);
                    fixed_ring.freeSlice(&lp.coda_sel_cand_i32);
                    fixed_ring.freeSlice(&lp.coda_sel_cand_bool);
                }
                if (lp.earlyExitActive()) try fixed_ring.ensureCap(&lp.early_exit_prev_x, pf.x_cap, self.act, s);
                if (need_coda) {
                    if (pf.topk_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_topk[0..active_slots], pf.topk_cap, .int32, s);
                    if (pf.cand_i32_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_cand_i32[0..active_slots], pf.cand_i32_cap, .int32, s);
                    if (pf.cand_bool_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_cand_bool[0..active_slots], pf.cand_bool_cap, .bool_, s);
                    if (active_slots < store_mod.max_joined_slots) {
                        fixed_ring.freeSlice(lp.coda_sel_topk[active_slots..]);
                        fixed_ring.freeSlice(lp.coda_sel_cand_i32[active_slots..]);
                        fixed_ring.freeSlice(lp.coda_sel_cand_bool[active_slots..]);
                    }
                }
            }
        }
        self.pass_fixed = pf;
    }

    pub fn freePassFixed(self: *Model) void {
        if (self.pass_fixed) |pf| {
            pf.deinit();
            self.gpa.destroy(pf);
            self.pass_fixed = null;
        }
    }

    pub fn freeLoop(self: *Model) void {
        const lp = self.loop orelse return;
        if (lp.early_exit_cos > 0.0) {
            const st = lp.earlyExitSummary();
            if (st.eligible > 0) {
                log.info("[dsv41] loop early-exit summary: {d}/{d} steps ({d:.1}%, cos>={d:.4})\n", .{
                    st.exited, st.eligible, st.rate_pct, lp.early_exit_cos,
                });
            }
        }
        fixed_ring.freeOne(&lp.early_exit_prev_x);
        fixed_ring.freeSlice(&lp.coda_sel_topk);
        fixed_ring.freeSlice(&lp.coda_sel_cand_i32);
        fixed_ring.freeSlice(&lp.coda_sel_cand_bool);
        restoreLoopStock(self, lp);
        self.gpa.free(lp.entries);
        self.gpa.free(lp.core);
        self.gpa.free(lp.coda);
        if (lp.core_folded.len > 0) self.gpa.free(lp.core_folded);
        if (lp.coda_folded.len > 0) self.gpa.free(lp.coda_folded);
        self.gpa.destroy(lp);
        self.loop = null;
        self.loop_pass = 0;
    }

    pub fn idsInput(self: *Model, ids: []const i32) !A {
        if (ids.len > ids_rows) return error.Dsv41IdsPastBlock;
        const dst = self.ids_fixed orelse return error.Dsv41IdsBlockMissing;
        return fixed_ring.idsInputU32(dst, ids, stateStream(self));
    }

    pub fn ensurePlaceholder(self: *Model) !A {
        if (self.placeholder) |p| return p;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const made = (try mlx_pages.ringBuffer(&.{1}, .uint8, stateStream(self))).array;
        self.placeholder = made;
        return made;
    }

    pub fn dropDraftEngramWarm(self: *Model) void {
        if (self.draft_engram_warm) |pf| pf.finish();
        self.draft_engram_warm = null;
    }

    pub fn dropAhead(self: *Model) void {
        if (self.engram_ahead) |pf| pf.finish();
        self.engram_ahead = null;
        self.dropDraftEngramWarm();
    }

    pub fn widthExactLinears(self: *const Model) bool {
        if (self.cfg.expert_dec == null) return false;
        const mlxQuant = struct {
            fn of(l: Lin) bool {
                return l.stq == null and l.s.ctx != null;
            }
        }.of;
        if (mlxQuant(self.head)) return false;
        for (self.layers) |ly| {
            for ([_]Lin{ ly.wq_a, ly.wq_b, ly.wkv, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2] }) |l| if (mlxQuant(l)) return false;
            if (ly.comp) |cw| if (mlxQuant(cw.wkv) or (cw.wgate != null and mlxQuant(cw.wgate.?))) return false;
            if (ly.idx) |iw| if (mlxQuant(iw.wq_b) or mlxQuant(iw.weights_proj) or (iw.wk != null and mlxQuant(iw.wk.?))) return false;
        }
        for (self.engrams) |e| if (mlxQuant(e.wkv)) return false;
        if (self.dspark) |ds| if (mlxQuant(ds.main_proj)) return false;
        return true;
    }

    pub fn widthExact(self: *const Model) bool {
        if (!self.dspark_exact) return false;
        if (!self.widthExactLinears()) return false;
        if (self.loop) |lp| if (lp.earlyExitActive()) return false;
        switch (self.experts) {
            .resident => {},
            .hook => |hk| {
                const streamed = if (hk.all_resident) |ar| !ar(hk.ctx) else true;
                if (streamed and @import("../expert_plan_types.zig").shared().pick_tolerance > 0) return false;
            },
        }
        return true;
    }

    pub fn isKvSource(self: *const Model, l: usize) bool {
        return self.cfg.isKvSource(l);
    }
    pub fn isIndexSource(self: *const Model, l: usize) bool {
        return self.cfg.isIndexSource(l);
    }
    pub fn ratio(self: *const Model, l: usize) usize {
        return if (l < self.cfg.layers) self.cfg.ratios[l] else 0;
    }
    pub fn ropeFor(self: *const Model, li: usize) *const Rope {
        return if (self.ratio(li) > 0) &self.rope_yarn else &self.rope_plain;
    }
    pub fn compressedId(self: *const Model, t: u32) u32 {
        if (self.cfg.image_token_id != 0 and t == self.cfg.image_token_id) return engram.Hash.DEAD;
        return if (t < self.token_map.len) self.token_map[t] else 0;
    }
};

pub const Pair = struct { x: A, pre: A };

pub const PendEx = struct {
    y: A,
    post: A,
    comb: A,

    pub fn deinit(self: PendEx) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.post.ctx != null) _ = mlx.mlx_array_free(self.post);
        if (self.comb.ctx != null) _ = mlx.mlx_array_free(self.comb);
    }
};

pub const BlockOut = struct { x: A, pre: A, pend_ex: ?PendEx = null };

/// Core lifecycle hooks exported by `dsv41_forward.o` (`forward_exports.zig`) and verified via
/// `unit_call.verifySigs(types.CoreHookSigs, fns)`.
pub const CoreHookSigs = struct {
    pub const modelDeinit = fn (*Model) void;
    pub const drainQuietly = fn (*Model, ?[]const u8) void;
    pub const endLocalFullWidth = fn (*Model, usize, bool) void;
};

inline fn callCore(comptime name: []const u8, args: std.meta.ArgsTuple(@field(CoreHookSigs, name))) @typeInfo(@field(CoreHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_dsv41_forward_" ++ name, @field(CoreHookSigs, name), args);
}

fn drainModelQuietly(m: *Model, msg: ?[]const u8) void {
    callCore("drainQuietly", .{ m, msg });
}

pub const Request = struct {
    session_tag: [32]u8 = @splat(0),
    ablation: ?@import("../ablation.zig").Active = null,
    state: ?State = null,
    model: ?*Model = null,
    seat: ?u8 = null,
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    tp_led: bool = false,
    thinking: bool = true,

    pub fn init(_: std.mem.Allocator, _: usize) !Request {
        return .{};
    }

    fn dropRemote(self: *Request) void {
        if (!self.tp_led) return;
        self.tp_led = false;
        tp.leader.dropReq(tp.TpReqId.fromPtr(self));
    }

    pub fn freeLogits(self: *Request) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        self.logits_turn = 0;
        fixed_ring.freeSlice(&self.pick_fixed);
        self.pick_turn = 0;
    }

    pub fn deinit(self: *Request) void {
        self.dropRemote();
        if (self.model) |m| if (!m.serves_rows) self.dropState();
        _ = self.trimReserve();
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) self.parkSeat(m);
        self.park();
        if (self.state) |*st| st.deinit();
        self.state = null;
        self.freeLogits();
    }

    pub fn dropState(self: *Request) void {
        if (self.model) |m| drainModelQuietly(m, null);
        if (self.state) |*st| st.deinit();
        self.state = null;
    }

    pub fn reset(self: *Request) void {
        if (self.model) |m| if (!m.serves_rows) self.dropState();
        _ = self.parkReusable();
        self.pending_turn = .{};
        self.thinking = true;
        self.freeLogits();
        self.dropRemote();
    }

    pub fn parkReusable(self: *Request) bool {
        self.endLease();
        const trimmed_ok = self.trimReserve();
        if (self.model) |m| if (m.serves_rows) self.parkSeat(m);
        self.park();
        return trimmed_ok;
    }

    fn parkSeat(self: *Request, m: *Model) void {
        const seat = &m.seats[self.seat orelse return];
        std.debug.assert(seat.holder == self);
        self.endLease();
        drainModelQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.seat = null;
        self.model = null;
        self.pending_turn = .{};
        seat.holder = null;
        if (self.state) |*st| {
            if (st.n == 0) {
                st.deinit();
                self.state = null;
            } else {
                st.dropVerify();
                st.compactForPark();
            }
        }
        seat.req.state = self.state;
        self.state = null;
        if (seat.req.state != null) {
            m.seat_clock += 1;
            seat.used = m.seat_clock;
        } else {
            seat.turn = .{};
        }
    }

    pub fn residentBytes(self: *const Request) u64 {
        const st = &(self.state orelse return 0);
        if (st.points != null or self.model != null) return store_mod.heldBytes(st);
        return store_mod.stateBytes(st);
    }

    pub fn position(self: *const Request) usize {
        return if (self.state) |st| st.n else 0;
    }

    fn endLease(self: *const Request) void {
        const m = self.model orelse return;
        if (m.lessee == self) m.lessee = null;
    }

    fn trimReserve(self: *Request) bool {
        const m = self.model orelse return true;
        const st = &(self.state orelse return true);
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        drainModelQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const owned = mlx.engine.widePhase();
        defer owned.end();
        var ok = true;
        for (st.layers) |*ls| {
            if (ls.idx_k) |*rows| {
                rows.trim(stateStream(m)) catch |e| {
                    ok = false;
                    log.warn("[dsv41] a row store was not trimmed as its request ended: {s}\n", .{@errorName(e)});
                };
            }
            if (st.offload_rt == null) if (ls.comp) |*rows| {
                rows.trim(stateStream(m)) catch |e| {
                    ok = false;
                    log.warn("[dsv41] a row store was not trimmed as its request ended: {s}\n", .{@errorName(e)});
                };
            };
        }
        return ok;
    }

    pub fn park(self: *Request) void {
        self.endLease();
        const m = self.model orelse return;
        drainModelQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.model = null;
        var st = self.state orelse return;
        self.state = null;
        if (m.serves_rows) return st.deinit();
        if (m.dec_state != null) @panic("dsv41: two decode states resident at one row");
        if (st.n == 0) return st.deinit();
        st.dropVerify();
        st.compactForPark();
        m.dec_state = st;
    }
};

pub const Seat = arch_seats.Seat(Request);
pub const Lent = arch_seats.Lent(Request);

pub const SpecEntry = struct {
    u: Unresolved,
    undo: ?Undo = null,
    uses_fixed_undo: bool = false,
    visit: usize = 0,
    idx_submitted: bool = true,

    pub fn dropUndo(self: *SpecEntry) void {
        if (self.undo) |*un| un.deinit();
        self.undo = null;
    }

    pub fn deinit(self: *SpecEntry) void {
        self.u.deinit();
        self.dropUndo();
    }
};

pub const ModelSpecRing = SpecRing(SpecEntry);

pub const Pass = struct {
    st: *State,
    ids: []const u32,
    p0: usize,
    span: usize,
    rows: []u32,
    x: A,
    cpre: A,
    sh: Shared,
    targets: [cfg_mod.max_targets]A = @splat(none),
    tail: ?usize = null,
    engram_pf: ?*engram.Prefetch = null,
    engram_inputs: [cfg_mod.max_engram]?engram.Table.Input = @splat(null),
    engram_local_tokens: usize = 0,
    ahead: []const u32 = &.{},
    ahead_started: bool = false,
    report_rows: usize = 0,
    img: A = none,
    spec_ring: ModelSpecRing = .{},
    engram_rows: [cfg_mod.max_engram]A = @splat(none),
    spec_gate: SpecGate = .{},
    x_turn: u1 = 0,
    cpre_turn: u1 = 0,
    unres_turn: u1 = 0,
    targets_fixed: bool = true,
    pend_ex: ?PendEx = null,
    loop_q: usize = 0,

    pub fn deinit(self: *Pass, gpa: std.mem.Allocator) void {
        if (self.pend_ex) |ex| ex.deinit();
        self.spec_ring.deinit();
        for (self.engram_rows) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.engram_inputs) |input| if (input) |rows| rows.deinit(gpa);
        if (self.engram_pf) |pf| pf.finish();
        if (self.img.ctx != null) _ = mlx.mlx_array_free(self.img);
        gpa.free(self.rows);
        if (self.x.ctx != null) _ = mlx.mlx_array_free(self.x);
        if (self.cpre.ctx != null) _ = mlx.mlx_array_free(self.cpre);
        for (self.targets) |t| if (t.ctx != null) {
            _ = mlx.mlx_array_free(t);
        };
        self.sh.deinit(gpa);
    }
};

pub const VisionRows = struct { rows: A, offset: usize };
pub const Seg = struct { request: *Request, ids: []const u32, loop_cd: bool = true };

pub const Draft = struct {
    gpa: std.mem.Allocator,
    ids: []u32,
    logits: []f32,
    logits_gpu: A = none,
    conf: []f32,

    pub fn deinit(self: *Draft) void {
        self.gpa.free(self.ids);
        self.gpa.free(self.logits);
        if (self.logits_gpu.ctx != null) {
            _ = mlx.mlx_array_free(self.logits_gpu);
            self.logits_gpu = none;
        }
        self.gpa.free(self.conf);
    }
};

pub const Heads = enum { none, conf, full };

pub const DraftSample = struct {
    sampling: sampler.SamplingParams,
    draw_root: u64,
    draw_base: u64,
};

pub const LocalWidth = struct {
    m: *Model,
    prior: usize,
    prior_local: bool,

    pub fn end(self: LocalWidth) void {
        callCore("endLocalFullWidth", .{ self.m, self.prior, self.prior_local });
    }
};

pub const WarmScope = enum { all, mlx };

pub fn nextCoveringTotal(cur: usize, limit: usize) usize {
    const dense_max: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    if (cur <= dense_max) return cur + 1;
    if (cur >= limit) return limit + 1;
    return @min(((cur / 32) + 1) * 32, limit);
}

pub const PlanPhase = enum {
    forward,
    joined,
    draft,
    draft_batch,
    finish_verify,
    finish_verify_joined,
    wide,
};

/// Plan test counters and test-seam flags owned by `dsv41_kld_aux.o` (`dsv41_plan.zig`).
pub const PlanSharedState = struct {
    group_wide_ticks_for_test: usize = 0,
    group_plan_ticks_for_test: usize = 0,
    force_alias_for_test: bool = false,
    last_prep_deaths_for_test: if (build_options.test_seams) u32 else void = if (build_options.test_seams) 0 else {},
    sharded_probes_for_test: if (build_options.test_seams) [std.enums.values(PlanPhase).len]usize else void = if (build_options.test_seams) @splat(0) else {},
};
pub const plan_state_cell = shared_cell.SharedOwned(.dsv41_kld_aux, PlanSharedState, "dsv41_plan_state", .{});
pub const envelope_arch = "dsv41-halves-v4";

pub const StartStreams = struct { A, A };
pub const HcSplit = hck.HcSplit;
pub const topk_splits = sel.topk_splits;

pub const Routes = struct {
    idx: A,
    wts: A,
    logits: A = .{ .ctx = null },
    local: A = .{ .ctx = null },
};

pub const RouteSplit = struct { routes: Routes, split: HcSplit, scores: A = .{ .ctx = null } };
pub const MarkovRowOut = struct { row: A, conf: A };

pub const HcMix = struct {
    sp: ?qat_mod.Split = null,
    z: A = none,

    pub fn splitOnce(self: *HcMix, sc: *Scope, c: *const Config) !qat_mod.Split {
        self.sp = try self.split(sc, c);
        return self.sp.?;
    }

    pub fn split(self: HcMix, sc: *Scope, c: *const Config) !qat_mod.Split {
        if (self.sp) |s| return s;
        if (@import("build_options").host_tier) unreachable;
        return unit_call.callTyped("sushi_dsv41_forward_hcMixSplitZ", fn (*Scope, A, *const Config) anyerror!qat_mod.Split, .{ sc, self.z, c });
    }
};

pub const HcPre = struct { mix: HcMix, h: A, x1: A };
pub const HcPrev = struct { y: A, prev: HcMix };
pub const RideSplit = struct { z: A, out: *?qat_mod.Split, x: A, expanded: *bool, allow_expand: bool = true };

pub const WarmSpec = struct {
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    o_groups: usize,
    act: mlx.mlx_dtype,
    sink_dt: mlx.mlx_dtype,
    qat_on: bool,
    attn_nax: bool,
};

/// Upward C-ABI hooks exported by `dsv41.o` (`arch.zig`) and called by `dsv41_forward.o` /
/// `dsv41_kld_aux.o` (`dsv41_packed_prefill`, `dsv41_macro`, `dsv41_vision`, `dsv41_plan`,
/// `kld_capture`) with zero reverse imports into `DSV41_UPPER_FILES`.
pub const UpperHookSigs = struct {
    pub const modelOf = fn (*const @import("../trunk.zig").Trunk) ?*Model;
    pub const expertsOf = fn (*const @import("../trunk.zig").Trunk) ?*StreamOpaque;
    pub const requestOf = fn (*const @import("../trunk.zig").ForwardCtx) ?*Request;
    pub const loopCdFor = fn (*const @import("../trunk.zig").ForwardCtx, ?*Request) bool;
    pub const forwardDsv41With = fn (*@import("../trunk.zig").Trunk, *@import("../trunk.zig").ForwardCtx, A, *Model) anyerror!A;
    pub const visionBilled = fn () bool;
    pub const enterVision = fn (u64, *const @import("../model.zig").ModelConfig) void;
    pub const leaveVision = fn (*const @import("../model.zig").ModelConfig) void;
    pub const poolRamCapPtr = fn () *u64;
    pub const coolerRows = fn (*const @import("../model.zig").ModelConfig) usize;
    pub const engramHostBytes = fn (*const @import("../model.zig").ModelConfig) u64;
};

pub const upper = struct {
    inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(UpperHookSigs, name))) @typeInfo(@field(UpperHookSigs, name)).@"fn".return_type.? {
        return unit_call.callTyped("sushi_dsv41_upper_" ++ name, @field(UpperHookSigs, name), args);
    }

    pub fn modelOf(t: *const @import("../trunk.zig").Trunk) ?*Model {
        return call("modelOf", .{t});
    }
    pub fn expertsOf(t: *const @import("../trunk.zig").Trunk) ?*StreamOpaque {
        return call("expertsOf", .{t});
    }
    pub fn requestOf(ctx: *const @import("../trunk.zig").ForwardCtx) ?*Request {
        return call("requestOf", .{ctx});
    }
    pub fn loopCdFor(ctx: *const @import("../trunk.zig").ForwardCtx, req: ?*Request) bool {
        return call("loopCdFor", .{ ctx, req });
    }
    pub fn forwardDsv41With(xfm: *@import("../trunk.zig").Trunk, ctx: *@import("../trunk.zig").ForwardCtx, tokens: A, m: *Model) anyerror!A {
        return call("forwardDsv41With", .{ xfm, ctx, tokens, m });
    }
    pub fn visionBilled() bool {
        return call("visionBilled", .{});
    }
    pub fn enterVision(bytes: u64, cfg: *const @import("../model.zig").ModelConfig) void {
        return call("enterVision", .{ bytes, cfg });
    }
    pub fn leaveVision(cfg: *const @import("../model.zig").ModelConfig) void {
        return call("leaveVision", .{cfg});
    }
    pub fn poolRamCapPtr() *u64 {
        return call("poolRamCapPtr", .{});
    }
    pub fn coolerRows(cfg: *const @import("../model.zig").ModelConfig) usize {
        return call("coolerRows", .{cfg});
    }
    pub fn engramHostBytes(cfg: *const @import("../model.zig").ModelConfig) u64 {
        return call("engramHostBytes", .{cfg});
    }
};
