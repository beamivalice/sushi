//! Flash-Next MTP cost surfaces: the runtime fingerprint of the packs the G17 surfaces were measured on.
const spec_kind = @import("../spec_kind.zig");
const MtpCostSurface = spec_kind.MtpCostSurface;
const MtpEvCosts = spec_kind.MtpEvCosts;
const trunk_mod = @import("../trunk.zig");
const Trunk = trunk_mod.Trunk;
const arch_state = @import("../arch/handle.zig");
const expert_quant = @import("../expert_quant.zig");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_state = @import("qwen4_state.zig");
const std = @import("std");
const testing = std.testing;

pub const G17_NAX_Q4_GS64_SURFACE: MtpCostSurface = .{
    .ev_costs = MTP_EV_G17_NAX_QWEN4_Q4_GS64_COSTS,
    .calibrated = true,
};

pub const G17_NAX_MIXED_4_8_GS64_SURFACE: MtpCostSurface = .{
    .ev_costs = MTP_EV_G17_NAX_QWEN4_MIXED_4_8_GS64_COSTS,
    .calibrated = true,
};

pub const QWEN4_STQ_NAX_SURFACE: MtpCostSurface = .{
    .ev_costs = MTP_EV_QWEN4_STQ_NAX_COSTS,
    .calibrated = true,
};

pub const QWEN4_STQ_SIMD_SURFACE: MtpCostSurface = .{
    .ev_costs = MTP_EV_QWEN4_STQ_SIMD_COSTS,
    // Keep `.calibrated = false` off NAX so hardware-measured per-silicon cold-start depth fences
    // (M1 Pro / M4 base cap 4) still apply while supplying the calibrated non-NAX STQ EV prior.
    .calibrated = false,
};

/// Extra per-draft normalized cost when coarse draft reranking is unavailable or disabled
/// (`SUSHI_MTP_DRAFT_HEAD_BITS=0`), reflecting the ~200 MB/draft-step full STQ `lm_head` read.
pub const STQ_UNRERANKED_DRAFT_DELTA: f32 = 0.04;

/// Pure classifier for Qwen4 / Qwen4-MoE (`qwen4_exp` and `qwen4_moe`) STQ MoE packs
/// (`.trellis_k4` routed experts + in-checkpoint MTP head), covering both NAX and non-NAX hardware
/// as well as reranked (2-bit/3-bit coarse head) vs unreranked draft readouts.
pub fn qwen4StqCostSurfaceForFingerprint(
    expert_layout: expert_quant.Layout,
    has_mtp_head: bool,
    is_moe: bool,
    gpu_stream: bool,
    nax_lane_live: bool,
    rerank_ready: bool,
) MtpCostSurface {
    if (expert_layout != .trellis_k4 or !has_mtp_head or !is_moe or !gpu_stream) return .generic;
    var surface = if (nax_lane_live) QWEN4_STQ_NAX_SURFACE else QWEN4_STQ_SIMD_SURFACE;
    if (!rerank_ready) surface.ev_costs.draft += STQ_UNRERANKED_DRAFT_DELTA;
    return surface;
}

/// Pure first-stage classifier for the qwen4_exp in-checkpoint head.
pub fn qwen4G17CostSurfaceForFingerprint(
    trunk_affine: bool,
    trunk_bits: u32,
    trunk_group_size: u32,
    head_packs_match: bool,
    nax_lane_live: bool,
    expert_layout: expert_quant.Layout,
) MtpCostSurface {
    if (expert_layout != .quantized_split) return .generic;
    if (!trunk_affine or trunk_bits != 4 or trunk_group_size != 64) return .generic;
    if (!head_packs_match) return .generic;
    if (!nax_lane_live) return .generic;
    return G17_NAX_Q4_GS64_SURFACE;
}

const Qwen4MixedGeometry = struct {
    hidden: u32 = 2560,
    layers: u32 = 48,
    hc: u32 = 4,
    experts: u32 = 512,
    top_k: u32 = 10,
    expert_width: u32 = 640,
    vocab: u32 = 248320,
    ple_layer: i32 = 1,
    kv_bits: u32 = 8,
    kv_group: u32 = 64,
    head_kv_bits: u32 = 8,
    head_kv_group: u32 = 64,
};

fn qwen4MixedCostSurfaceForFingerprint(geometry: Qwen4MixedGeometry, packs_match: bool, rerank_ready: bool, nax_live: bool) MtpCostSurface {
    if (!std.meta.eql(geometry, Qwen4MixedGeometry{}) or !packs_match or !rerank_ready or !nax_live) return .generic;
    return G17_NAX_MIXED_4_8_GS64_SURFACE;
}

fn qwen4MixedPackMatches(w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, logical: []const c_int, bits: u32) bool {
    if (logical.len < 2 or logical.len > 3 or (bits != 4 and bits != 8)) return false;
    if (w.ctx == null or s.ctx == null or b.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(s) != .bfloat16 or mlx.mlx_array_dtype(b) != .bfloat16) return false;
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(s);
    const bs = mlx.getShape(b);
    if (ws.len != logical.len or ss.len != logical.len or !std.mem.eql(c_int, ss, bs)) return false;
    const last = logical.len - 1;
    for (logical[0..last], ws[0..last], ss[0..last]) |want, wc, sc| {
        if (want <= 0 or wc != want or sc != want) return false;
    }
    const k = logical[last];
    if (k <= 0 or @mod(k, 64) != 0) return false;
    return @as(i64, ws[last]) * 32 == @as(i64, k) * bits and ss[last] == @divExact(k, 64);
}

test "Qwen4 mixed pack matcher pins actual quantization geometry" {
    const stream = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(stream);
    for ([_]u32{ 4, 8 }) |bits| for ([_]bool{ false, true }) |stacked| {
        const words: c_int = @intCast(bits * 2);
        const logical: []const c_int = if (stacked) &.{ 2, 16, 64 } else &.{ 16, 64 };
        const ws: []const c_int = if (stacked) &.{ 2, 16, words } else &.{ 16, words };
        const ss: []const c_int = if (stacked) &.{ 2, 16, 1 } else &.{ 16, 1 };
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var scales = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scales);
        var biases = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(biases);
        try mlx.check(mlx.mlx_zeros(&w, ws.ptr, @intCast(ws.len), .uint32, stream));
        try mlx.check(mlx.mlx_zeros(&scales, ss.ptr, @intCast(ss.len), .bfloat16, stream));
        try mlx.check(mlx.mlx_zeros(&biases, ss.ptr, @intCast(ss.len), .bfloat16, stream));
        try testing.expect(qwen4MixedPackMatches(w, scales, biases, logical, bits));
        try testing.expect(!qwen4MixedPackMatches(w, scales, biases, logical, if (bits == 4) 8 else 4));
        try testing.expect(!qwen4MixedPackMatches(w, scales, .{}, logical, bits));
        try testing.expect(!qwen4MixedPackMatches(w, scales, biases, &.{ 16, 128 }, bits));
        var wrong_dtype = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wrong_dtype);
        try mlx.check(mlx.mlx_zeros(&wrong_dtype, ss.ptr, @intCast(ss.len), .float32, stream));
        try testing.expect(!qwen4MixedPackMatches(w, wrong_dtype, biases, logical, bits));
        try testing.expect(!qwen4MixedPackMatches(w, scales, wrong_dtype, logical, bits));
    };
}

test "Qwen4 mixed MTP profile requires its measured geometry and packs" {
    try testing.expectEqual(G17_NAX_MIXED_4_8_GS64_SURFACE, qwen4MixedCostSurfaceForFingerprint(.{}, true, true, true));
    inline for (.{ "hidden", "layers", "hc", "experts", "top_k", "expert_width", "vocab", "ple_layer", "kv_bits", "kv_group", "head_kv_bits", "head_kv_group" }) |field| {
        var geometry: Qwen4MixedGeometry = .{};
        @field(geometry, field) += 1;
        try testing.expectEqual(MtpCostSurface.generic, qwen4MixedCostSurfaceForFingerprint(geometry, true, true, true));
    }
    for ([_]bool{ false, true }) |packs| for ([_]bool{ false, true }) |rerank| for ([_]bool{ false, true }) |nax| {
        if (packs and rerank and nax) continue;
        try testing.expectEqual(MtpCostSurface.generic, qwen4MixedCostSurfaceForFingerprint(.{}, packs, rerank, nax));
    };
}

test "Qwen4 mixed MTP profile validates the live checkpoint (QWEN4_TEST_MODEL)" {
    const path = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or !trunk_mod.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, a, std.mem.span(path));
    defer if (config.ngram_table_path) |name| a.free(name);
    // Any other geometry answers `.generic`, field by field in the fingerprint test: only the surface's pack loads.
    const served_geometry: Qwen4MixedGeometry = .{};
    if (config.hidden_size != served_geometry.hidden or config.num_hidden_layers != served_geometry.layers) return error.SkipZigTest;
    var weights = try model_weights.loadWeights(io, a, std.mem.span(path));
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    const old_kv_flag = Trunk.mtpHeadKvQuantFlag().*;
    defer Trunk.mtpHeadKvQuantFlag().* = old_kv_flag;
    Trunk.mtpHeadKvQuantFlag().* = true;
    try xfm.cache.reinit(config.num_hidden_layers, trunk_mod.KVQuantConfig.affine(8));
    try arch_state.applyHeadKvQuant(&xfm, trunk_mod.KVQuantConfig.affine(8));
    // The mixed surface's costs were measured on the served geometry over the 8-bit group-64 trunk; any other pack
    // never takes them, whether or not its head builds a rerank.
    const served = config.hidden_size == 2560 and @import("qwen4_test_support.zig").joinedRowsTrunk(&xfm);
    const rerank = try arch_state.buildDraftRerank(&xfm);
    if (served) try testing.expect(rerank);
    if (config.expert_layout == .trellis_k4) {
        const want_nax = qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, true, rerank);
        const want_simd = qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, false, rerank);
        try testing.expectEqual(want_nax, qwen4G17CostSurface(&xfm));
        const no_nax = @import("sushi_trellis").device.forceMatrix(false);
        defer no_nax.end();
        try testing.expectEqual(want_simd, qwen4G17CostSurface(&xfm));
        return;
    }
    const want: MtpCostSurface = if (served) G17_NAX_MIXED_4_8_GS64_SURFACE else .generic;
    try testing.expectEqual(want, qwen4G17CostSurface(&xfm));
    try testing.expectEqual(MtpCostSurface.generic, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.dense));
    try testing.expectEqual(MtpCostSurface.generic, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(4)));
    const head = qwen4_state.mtpOf(&xfm).?;
    const old_fc = head.fc_emb;
    defer head.fc_emb = old_fc;
    if (head.fc_emb == .affine) head.fc_emb.affine.b = .{};
    try testing.expectEqual(MtpCostSurface.generic, qwen4G17CostSurface(&xfm));
}

var qwen4_g17_profile_logged: bool = false;

var qwen4_mixed_profile_logged: bool = false;

var qwen4_stq_profile_logged: bool = false;

fn qwen4MixedHcMatches(hc: anytype) bool {
    return qwen4MixedPackMatches(hc.down_w, hc.down_s, hc.down_b, &.{ 320, 10240 }, 8) and
        qwen4MixedPackMatches(hc.up_w, hc.up_s, hc.up_b, &.{ 10240, 320 }, 8);
}

fn qwen4MixedLayerMatches(layer: anytype) bool {
    const mw = switch (layer.mlp) {
        .moe => |value| value,
        else => return false,
    };
    if (!qwen4MixedPackMatches(mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, &.{ 512, 640, 2560 }, 4) or
        !qwen4MixedPackMatches(mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, &.{ 512, 640, 2560 }, 4) or
        !qwen4MixedPackMatches(mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, &.{ 512, 2560, 640 }, 4) or
        !qwen4MixedPackMatches(mw.shared_gate_w, mw.shared_gate_s, mw.shared_gate_b, &.{ 640, 2560 }, 8) or
        !qwen4MixedPackMatches(mw.shared_up_w, mw.shared_up_s, mw.shared_up_b, &.{ 640, 2560 }, 8) or
        !qwen4MixedPackMatches(mw.shared_down_w, mw.shared_down_s, mw.shared_down_b, &.{ 2560, 640 }, 8) or
        !qwen4MixedPackMatches(mw.router.weight(), mw.router.scales(), mw.router.biases(), &.{ 512, 2560 }, 8)) return false;
    if (!qwen4MixedHcMatches(layer.hc_attn orelse return false) or !qwen4MixedHcMatches(layer.hc_mlp orelse return false)) return false;
    if (layer.ple) |ple| {
        if (!qwen4MixedPackMatches(ple.key_w, ple.key_s, ple.key_b, &.{ 10240, 2560 }, 8) or
            !qwen4MixedPackMatches(ple.value_w, ple.value_s, ple.value_b, &.{ 2560, 2560 }, 8)) return false;
    }
    return switch (layer.attn) {
        .full => |f| qwen4MixedPackMatches(f.q_w, f.q_s, f.q_b, &.{ 12288, 2560 }, 8) and
            qwen4MixedPackMatches(f.k_w, f.k_s, f.k_b, &.{ 512, 2560 }, 8) and
            qwen4MixedPackMatches(f.v_w, f.v_s, f.v_b, &.{ 512, 2560 }, 8) and
            qwen4MixedPackMatches(f.o_w, f.o_s, f.o_b, &.{ 2560, 6144 }, 8) and
            qwen4MixedPackMatches(f.idx_qk_w, f.idx_qk_s, f.idx_qk_b, &.{ 640, 2560 }, 8),
        .linear => |l| qwen4MixedPackMatches(l.qkv_w, l.qkv_s, l.qkv_b, &.{ 10240, 2560 }, 8) and
            qwen4MixedPackMatches(l.z_w, l.z_s, l.z_b, &.{ 6144, 2560 }, 8) and
            qwen4MixedPackMatches(l.a_w, l.a_s, l.a_b, &.{ 48, 2560 }, 8) and
            qwen4MixedPackMatches(l.b_w, l.b_s, l.b_b, &.{ 48, 2560 }, 8) and
            qwen4MixedPackMatches(l.out_w, l.out_s, l.out_b, &.{ 2560, 6144 }, 8),
    };
}

fn qwen4MixedModelPacksMatch(target: *const Trunk) bool {
    const q4 = qwen4_state.stateOfConst(target);
    if (q4.model == null or q4.stream_f32 or target.config.quant_mode != .affine or target.config.quant_group_size != 64) return false;
    const cfg = &target.config;
    if (cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128 or cfg.linear_num_key_heads != 16 or
        cfg.linear_num_value_heads != 48 or cfg.linear_conv_kernel_dim != 4 or cfg.ple_embed_dim != 2560) return false;
    const head = if (q4.mtp) |*h| h else return false;
    if (!qwen4MixedPackMatches(target.emb.w, target.emb.s, target.emb.b, &.{ 248320, 2560 }, 4) or
        !qwen4MixedPackMatches(target.head.w, target.head.s, target.head.b, &.{ 248320, 2560 }, 8) or
        !qwen4MixedPackMatches(head.fc_emb.weight(), head.fc_emb.scales(), head.fc_emb.biases(), &.{ 2560, 2560 }, 8) or
        !qwen4MixedPackMatches(head.fc_hid.weight(), head.fc_hid.scales(), head.fc_hid.biases(), &.{ 2560, 2560 }, 8)) return false;
    if (!qwen4MixedHcMatches(q4.mixer orelse return false) or !qwen4MixedHcMatches(head.mixer) or
        head.layer.is_linear or !qwen4MixedLayerMatches(&head.layer)) return false;
    const layers = target.moe_layers orelse return false;
    if (layers.len != 48) return false;
    for (layers, 0..) |*layer, i| {
        if (layer.is_linear != (i % 4 != 3) or (layer.ple != null) != (i == 1) or !qwen4MixedLayerMatches(layer)) return false;
    }
    return true;
}

/// Effective trunk layer-visit multiplier (`loop_visits / base_layers`) when Qwen4 looping is active,
/// or `1.0` when unlooped.
pub fn qwen4LoopVisitScale(base_layers: u32, loop_visits: u32) f32 {
    if (base_layers == 0 or loop_visits <= base_layers) return 1.0;
    return @as(f32, @floatFromInt(loop_visits)) / @as(f32, @floatFromInt(base_layers));
}

/// Scales fixed non-looped per-round terms (`draft` and `sync`) by `1 / loop_scale` so the normalized
/// EV prior matches looped trunk step time (`loop_visits / base_layers` — e.g. `80 / 48` on L3) instead
/// of inflating the 1-layer MTP head cost relative to a multi-pass trunk.
pub fn scaleSurfaceForLoop(surface: MtpCostSurface, base_layers: u32, loop_visits: u32) MtpCostSurface {
    const scale = qwen4LoopVisitScale(base_layers, loop_visits);
    if (scale <= 1.0) return surface;
    var out = surface;
    out.ev_costs.draft /= scale;
    out.ev_costs.sync /= scale;
    return out;
}

fn activeLoopVisits(target: *const Trunk) u32 {
    const base = target.config.num_hidden_layers;
    if (base == 0) return 0;
    if (qwen4_state.ofConst(target).loop) |lp| {
        return if (lp.isActive()) @intCast(qwen4_loop.visits(lp.meta, base, lp.depth)) else base;
    }
    const lc = target.config.loop;
    if (lc.active and lc.depth > 1 and lc.core_end > lc.core_start and lc.core_end <= base) {
        return base +| (lc.depth - 1) *| (lc.core_end - lc.core_start);
    }
    return base;
}

/// Live resolver for the qwen4_exp head: validates the runtime fingerprint
/// the G17 surface was measured on — uniform affine-4/gs-64 config and both
/// head fc packs at that width (K derived from the scales, so no input-dim
/// formula is assumed). Revoked without matrix units like the
/// other profiles: auto depth never assumes a lane the hardware lacks.
pub fn qwen4G17CostSurface(target: *const Trunk) MtpCostSurface {
    return qwen4G17CostSurfaceForKv(target, target.cache.config);
}

/// Mixed-pack prices use the request's actual KV format, including a slot
/// override. STQ MoE packs (`.trellis_k4`, both `qwen4_exp` and `qwen4_moe`)
/// select the calibrated NAX or non-NAX STQ surface. The original all-4-bit
/// classifier retains its existing scope.
pub fn qwen4G17CostSurfaceForKv(target: *const Trunk, kv: trunk_mod.KVQuantConfig) MtpCostSurface {
    const head = qwen4_state.mtpOfConst(target) orelse return .generic;
    const cfg = &target.config;
    const loop_visits = activeLoopVisits(target);
    if (cfg.expert_layout == .trellis_k4) {
        const is_moe = cfg.num_experts > 0 and cfg.num_experts_per_tok > 0;
        const nax_live = trunk_mod.verifyQmmNaxAvailable();
        const stq_rerank = head.rerank != null;
        const surface = scaleSurfaceForLoop(
            qwen4StqCostSurfaceForFingerprint(
                cfg.expert_layout,
                true,
                is_moe,
                mlx.streamIsGpu(target.s),
                nax_live,
                stq_rerank,
            ),
            cfg.num_hidden_layers,
            loop_visits,
        );
        if (is_moe and mlx.streamIsGpu(target.s) and !qwen4_stq_profile_logged) {
            qwen4_stq_profile_logged = true;
            log.info(
                "[mtp] cost profile {s} engaged ({s}, rerank={s}, visits={d}/{d})\n",
                .{
                    if (nax_live) "qwen4-stq-nax" else "qwen4-stq-simd",
                    cfg.model_type,
                    if (stq_rerank) "on" else "off",
                    loop_visits,
                    cfg.num_hidden_layers,
                },
            );
        }
        return surface;
    }
    const geometry = Qwen4MixedGeometry{
        .hidden = cfg.hidden_size,
        .layers = cfg.num_hidden_layers,
        .hc = cfg.hc_count,
        .experts = cfg.num_experts,
        .top_k = cfg.num_experts_per_tok,
        .expert_width = cfg.moe_intermediate_size,
        .vocab = cfg.vocab_size,
        .ple_layer = cfg.ple_layer_idx,
        .kv_bits = if (kv.scheme == .affine) kv.bits else 0,
        .kv_group = kv.group_size,
        .head_kv_bits = if (head.cache.config.scheme == .affine) head.cache.config.bits else 0,
        .head_kv_group = head.cache.config.group_size,
    };
    const rerank_ready = if (head.rerank) |r| r.bits == 3 and r.group_size == 64 and r.rows == 248320 else false;
    const mixed = scaleSurfaceForLoop(
        qwen4MixedCostSurfaceForFingerprint(geometry, std.meta.eql(geometry, Qwen4MixedGeometry{}) and qwen4MixedModelPacksMatch(target), rerank_ready, mlx.streamIsGpu(target.s) and trunk_mod.verifyQmmNaxAvailable()),
        cfg.num_hidden_layers,
        loop_visits,
    );
    if (mixed.calibrated) {
        if (!qwen4_mixed_profile_logged) {
            qwen4_mixed_profile_logged = true;
            log.info("[mtp] cost profile g17-nax-qwen4-mixed-4-8-gs64 engaged (affine8 target/head KV)\n", .{});
        }
        return mixed;
    }
    if (cfg.hidden_size == 0 or cfg.hidden_size > std.math.maxInt(c_int)) return .generic;
    const hidden: c_int = @intCast(cfg.hidden_size);
    const packs = qwen4PackTripleMatches(head.fc_emb.weight(), head.fc_emb.scales(), head.fc_emb.biases(), hidden) and
        qwen4PackTripleMatches(head.fc_hid.weight(), head.fc_hid.scales(), head.fc_hid.biases(), hidden);
    const surface = scaleSurfaceForLoop(
        qwen4G17CostSurfaceForFingerprint(
            cfg.quant_mode == .affine,
            cfg.quant_bits,
            cfg.quant_group_size,
            packs,
            trunk_mod.verifyQmmNaxAvailable(),
            cfg.expert_layout,
        ),
        cfg.num_hidden_layers,
        loop_visits,
    );
    if (surface.calibrated and !qwen4_g17_profile_logged) {
        qwen4_g17_profile_logged = true;
        log.info("[mtp] cost profile g17-nax-qwen4-q4-gs64 engaged (SUSHI_FORCE_GPU_FAMILY_FALLBACK=1 restores generic)\n", .{});
    }
    return surface;
}

/// One packed projection of the qwen4 head: uint32 codes [N, K*4/32] with
/// bf16 scales and biases [N, K/64], N == hidden. K comes from the scales.
fn qwen4PackTripleMatches(w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, hidden: c_int) bool {
    if (w.ctx == null or s.ctx == null or b.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32) return false;
    if (mlx.mlx_array_dtype(s) != .bfloat16 or mlx.mlx_array_dtype(b) != .bfloat16) return false;
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(s);
    const bs = mlx.getShape(b);
    if (ws.len != 2 or ss.len != 2 or bs.len != 2) return false;
    if (ws[0] != hidden or ss[0] != hidden or bs[0] != hidden) return false;
    if (ss[1] <= 0 or ss[1] != bs[1]) return false;
    const k = @as(u64, @intCast(ss[1])) * 64;
    return @as(u64, @intCast(ws[1])) * 32 == k * 4;
}

/// qwen4_exp (Qwen3.8-Flash-Next 125B-A6B) on G17, M5 Max 40-core refit
/// (2026-08-27/28). Fitted at ~8.5k context like every prior surface
/// (a short-context fit planned too shallow at 8.5k, measured -4% —
/// every constant this controller ever shipped was fitted at ONE
/// context length, and 8K is the house one). Forced-depth saturated
/// echo (the test_mtp_equivalence echo appended to ~8.3k of neutral
/// filler, temp 0, prefix cache off, round-cost persist off),
/// depths {1,2,3,4,6} x two reversed passes x 3 reps, medians of
/// per-request round_ms: T(1)=25.41, T(2)=31.18, T(3)=35.70,
/// T(4)=41.33, T(6)=53.58 ms -> 20.34 ms floor, composite
/// (draft + per-position) marginals .257/.303 (SSE 0.28), shipped
/// house-style below as `.draft = 0.02` plus per-position .237/.283 —
/// composite minus draft, the same split every calibrated surface
/// carries. Short-context fit for the record: T(1..4,6,8)=
/// 23.61/28.12/33.91/38.87/50.16/62.70 -> floor 18.24, composite
/// .283/.310/.344 (the .344 ships as per-position `.325`).
/// A verify row on this arch is BYTES — a second row reads its own
/// experts — so the marginals sit 3-5x above the dense-sidecar surfaces
/// and there is NO NAX flattening: routed expert banks never ride the
/// vqmm NAX lane (that is the M5 plan's grouped-expert item, and this
/// table is its before-number). `per_pos_nax` carries the short-context
/// k>=7 STEEPENING (+11%/pos, a measurement not a discount) and is
/// inert under this profile's default cap of 6. sync stays nominal per
/// the dry-spell-gate doctrine (measured chunk-boundary sync ~1.7 ms is
/// governed by the realized-rate gate, not the prior). draft/verify
/// split arbitrary but positive; only the sums enter the controller.
pub const MTP_EV_G17_NAX_QWEN4_Q4_GS64_COSTS: MtpEvCosts = .{
    .draft = 0.02,
    .per_pos_lo = 0.237,
    .per_pos_hi = 0.283,
    .flat_max = 4,
    .sync = 0.02,
    .nax_from = 7,
    .per_pos_nax = 0.325,
};

/// 2026-09-13 M5 Max mixed4/8 refit after the single-stream verifier
/// fast paths. Affine8 target/head KV, 3-bit draft shortlist, ~8.6k
/// context; forced depths {1,2,3,4,5,6,8}, three echo repetitions in
/// each of two reversed boot orders. Median full-round EMAs (ms):
/// 24.145/28.970/34.035/38.470/44.310/51.970/61.600.
/// Fit floor=19.037 and position slopes=4.983/8.018/4.815 ms;
/// max relative residual 1.30%. Depth6 verifies seven positions and
/// leaves the optimized width2..6 envelope, hence flat_max=5.
/// Only composite marginals are identifiable; retain draft=.02 and
/// nominal sync=.02. Runtime fingerprint and KV guards live in mtp.zig.
/// Evidence and reproduction: notes/MTP-SINGLE-VERIFY.md.
pub const MTP_EV_G17_NAX_QWEN4_MIXED_4_8_GS64_COSTS: MtpEvCosts = .{
    .draft = 0.02,
    .per_pos_lo = 0.241753,
    .per_pos_hi = 0.401180,
    .flat_max = 5,
    .sync = 0.02,
    .nax_from = 7,
    .per_pos_nax = 0.232929,
};

/// Calibrated Qwen4 / Qwen4-MoE STQ MoE NAX prior (`qwen4_exp` & `qwen4_moe`,
/// `.trellis_k4`, 2-bit/3-bit coarse draft rerank).
/// Measured on M5 Ultra (Qwen3.8-Flash-Next-Sushi-STQ-2bpw, kv8, 8k code,
/// --no-loop, 2-bit STQ coarse rerank, 3 repeats per depth):
///   serial = 11.85 ms (84.4 tok/s)
///   T(1..6) = 14.79 / 17.21 / 18.91 / 20.98 / 23.22 / 25.11 ms
///   OLS floor = 12.87 ms, slope = 2.05 ms/draft (composite 0.159, max rel err 1.43%),
///   draft step ~0.68 ms (0.053 of floor), completely flat across d=1..6 (no d>4 cliff).
/// Also brackets M5 Max STQ-2.75 verify-only slope (`verify_ms`: 2.89 ms/row
/// on 16.71 ms floor = 0.173 verify, + 0.053 draft = 0.226, flat to 8 verify rows).
/// Composite 0.18 (draft=0.05 + per_pos_lo=0.13, per_pos_hi=0.14 through flat_max=6)
/// prevents prose overshoot while letting high-acceptance code climb cleanly to d=6.
pub const MTP_EV_QWEN4_STQ_NAX_COSTS: MtpEvCosts = .{
    .draft = 0.05,
    .per_pos_lo = 0.13,
    .per_pos_hi = 0.14,
    .flat_max = 6,
    .sync = 0.02,
    .nax_from = 7,
    .per_pos_nax = 0.20,
};

/// Calibrated Qwen4 / Qwen4-MoE STQ MoE non-NAX (SIMD / M1-M4 / fallback) prior.
/// Measured under SUSHI_FORCE_GPU_FAMILY_FALLBACK=1 on Qwen3.8-Flash-Next-Sushi-STQ-2bpw
/// (kv8, 8k code, --no-loop, 2-bit STQ coarse rerank, 3 repeats per depth):
///   serial = 10.85 ms (92.2 tok/s)
///   T(1, 2, 4, 6) = 13.83 / 15.75 / 20.68 / 26.73 ms
///   Piecewise (flat_max=4): floor = 11.37 ms, lo = 2.31 ms/pos (0.203),
///   hi = 3.03 ms/pos (0.266, +31% steepening past d=4), max lo err 1.48%.
/// Exact piecewise fit (draft=0.06, per_pos_lo=0.145 -> 0.205 composite,
/// per_pos_hi=0.205 -> 0.265 composite past flat_max=4, nax_from=7 steepening
/// to 0.32 where non-NAX verify exits decode-rows for sorted GEMM) replaces the
/// dense-27B `.generic` prior (per_pos_lo=0.10) without over-throttling code.
pub const MTP_EV_QWEN4_STQ_SIMD_COSTS: MtpEvCosts = .{
    .draft = 0.06,
    .per_pos_lo = 0.145,
    .per_pos_hi = 0.205,
    .flat_max = 4,
    .sync = 0.02,
    .nax_from = 7,
    .per_pos_nax = 0.32,
};

test "qwen4 G17 cost surfaces carry explicit calibrated costs" {
    try std.testing.expect(!MtpCostSurface.generic.calibrated);
    try std.testing.expectEqual(spec_kind.MTP_EV_DEFAULT_COSTS, MtpCostSurface.generic.ev_costs);

    try std.testing.expect(G17_NAX_Q4_GS64_SURFACE.calibrated);
    try std.testing.expectEqual(MTP_EV_G17_NAX_QWEN4_Q4_GS64_COSTS, G17_NAX_Q4_GS64_SURFACE.ev_costs);
    try std.testing.expect(!std.meta.eql(MtpCostSurface.generic.ev_costs, G17_NAX_Q4_GS64_SURFACE.ev_costs));

    try std.testing.expect(G17_NAX_MIXED_4_8_GS64_SURFACE.calibrated);
    try std.testing.expectEqual(MTP_EV_G17_NAX_QWEN4_MIXED_4_8_GS64_COSTS, G17_NAX_MIXED_4_8_GS64_SURFACE.ev_costs);
    try std.testing.expectEqual(
        G17_NAX_Q4_GS64_SURFACE,
        qwen4G17CostSurfaceForFingerprint(true, 4, 64, true, true, .quantized_split),
    );
    try std.testing.expectEqual(
        MtpCostSurface.generic,
        qwen4G17CostSurfaceForFingerprint(true, 4, 64, true, false, .quantized_split),
    );
}

test "qwen4 STQ MTP cost surface covers NAX and non-NAX, reranked and unreranked, qwen4_exp and qwen4_moe" {
    // NAX + rerank engages calibrated NAX STQ surface; non-NAX engages uncalibrated SIMD STQ surface
    // (preserving per-silicon cap-4 cold-start fences while replacing dense-27B `.generic` ev_costs).
    try testing.expect(QWEN4_STQ_NAX_SURFACE.calibrated);
    try testing.expect(!QWEN4_STQ_SIMD_SURFACE.calibrated);
    try testing.expect(!std.meta.eql(MtpCostSurface.generic.ev_costs, QWEN4_STQ_NAX_SURFACE.ev_costs));
    try testing.expect(!std.meta.eql(MtpCostSurface.generic.ev_costs, QWEN4_STQ_SIMD_SURFACE.ev_costs));

    try testing.expectEqual(
        QWEN4_STQ_NAX_SURFACE,
        qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, true, true),
    );
    try testing.expectEqual(
        QWEN4_STQ_SIMD_SURFACE,
        qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, false, true),
    );

    // Without coarse rerank, draft step cost increases by STQ_UNRERANKED_DRAFT_DELTA on both arms.
    const nax_no_rerank = qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, true, false);
    const simd_no_rerank = qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, true, false, false);
    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE.ev_costs.draft + STQ_UNRERANKED_DRAFT_DELTA, nax_no_rerank.ev_costs.draft);
    try testing.expectEqual(QWEN4_STQ_SIMD_SURFACE.ev_costs.draft + STQ_UNRERANKED_DRAFT_DELTA, simd_no_rerank.ev_costs.draft);
    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE.ev_costs.per_pos_lo, nax_no_rerank.ev_costs.per_pos_lo);
    try testing.expectEqual(QWEN4_STQ_SIMD_SURFACE.ev_costs.per_pos_lo, simd_no_rerank.ev_costs.per_pos_lo);

    // Non-STQ layouts, missing MTP head, dense (non-MoE), or CPU stream fall back to `.generic`.
    try testing.expectEqual(MtpCostSurface.generic, qwen4StqCostSurfaceForFingerprint(.quantized_split, true, true, true, true, true));
    try testing.expectEqual(MtpCostSurface.generic, qwen4StqCostSurfaceForFingerprint(.bf16_fused, true, true, true, true, true));
    try testing.expectEqual(MtpCostSurface.generic, qwen4StqCostSurfaceForFingerprint(.trellis_k4, false, true, true, true, true));
    try testing.expectEqual(MtpCostSurface.generic, qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, false, true, true, true));
    try testing.expectEqual(MtpCostSurface.generic, qwen4StqCostSurfaceForFingerprint(.trellis_k4, true, true, false, true, true));

    // Verify cold-start EV depth discipline:
    // - Non-NAX composite marginal is strictly steeper than NAX at every depth, preventing cold-start overshoot.
    // - NAX flat region reaches depth 6 at high acceptance (p=0.90), unlike `.generic` which clips at d=4.
    const nax_c = QWEN4_STQ_NAX_SURFACE.ev_costs;
    const simd_c = QWEN4_STQ_SIMD_SURFACE.ev_costs;
    try testing.expect(simd_c.draft + simd_c.per_pos_lo > nax_c.draft + nax_c.per_pos_lo);
    try testing.expect(simd_c.draft + simd_c.per_pos_hi > nax_c.draft + nax_c.per_pos_hi);
    try testing.expect(simd_c.per_pos_lo > spec_kind.MTP_EV_DEFAULT_COSTS.per_pos_lo);
    try testing.expect(nax_c.per_pos_lo > spec_kind.MTP_EV_DEFAULT_COSTS.per_pos_lo);

    const bestDepth = struct {
        fn pick(c: MtpEvCosts, p: f32) u32 {
            var best_m: u32 = 1;
            var best_v: f32 = -1.0;
            var m: u32 = 1;
            while (m <= 6) : (m += 1) {
                var exp_tok: f32 = 1.0;
                var chain: f32 = 1.0;
                var cost: f32 = 1.0;
                var k: u32 = 1;
                while (k <= m) : (k += 1) {
                    chain *= p;
                    exp_tok += chain;
                    const v = if (c.nax_from != 0 and k >= c.nax_from)
                        c.per_pos_nax
                    else if (k <= c.flat_max)
                        c.per_pos_lo
                    else
                        c.per_pos_hi;
                    cost += c.draft + v;
                }
                const score = exp_tok / cost;
                if (score > best_v) {
                    best_v = score;
                    best_m = m;
                }
            }
            return best_m;
        }
    }.pick;
    // Prose (p=0.50): non-NAX stays disciplined at d=1; code (p=0.90): NAX climbs cleanly to d=6
    // while non-NAX holds d=4 across its +31% steepening cliff (reaching d=6 at p=0.95 unlike `.generic`).
    try testing.expectEqual(@as(u32, 1), bestDepth(simd_c, 0.50));
    try testing.expectEqual(@as(u32, 4), bestDepth(simd_c, 0.90));
    try testing.expectEqual(@as(u32, 6), bestDepth(simd_c, 0.95));
    try testing.expectEqual(@as(u32, 6), bestDepth(nax_c, 0.90));
    try testing.expectEqual(@as(u32, 4), bestDepth(spec_kind.MTP_EV_DEFAULT_COSTS, 0.95));

    // Live resolver covers both `qwen4_exp` (512E/top10) and `qwen4_moe` (256E/top8) on NAX and non-NAX.
    if (!mlx.noGpuBackend()) {
        const s = mlx.gpuStream();
        var mtp_stub: @import("qwen4_mtp.zig").Qwen4Mtp = undefined;
        mtp_stub.rerank = .{
            .q = .{ .w = .{}, .s = .{}, .b = .{} },
            .bits = 2,
            .group_size = 64,
            .rows = 248320,
        };
        for ([_]struct { mt: []const u8, e: u32, k: u32, h: u32 }{
            .{ .mt = "qwen4_exp", .e = 512, .k = 10, .h = 2560 },
            .{ .mt = "qwen4_moe", .e = 256, .k = 8, .h = 2048 },
        }) |spec| {
            var xfm: Trunk = undefined;
            xfm.arch_state = .{};
            qwen4_state.of(&xfm).mtp = mtp_stub;
            xfm.s = s;
            xfm.config = .{
                .model_type = spec.mt,
                .expert_layout = .trellis_k4,
                .num_experts = spec.e,
                .num_experts_per_tok = spec.k,
                .hidden_size = spec.h,
            };
            const want_live = if (trunk_mod.verifyQmmNaxAvailable()) QWEN4_STQ_NAX_SURFACE else QWEN4_STQ_SIMD_SURFACE;
            try testing.expectEqual(want_live, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(8)));
            const no_nax = @import("sushi_trellis").device.forceMatrix(false);
            defer no_nax.end();
            try testing.expectEqual(QWEN4_STQ_SIMD_SURFACE, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(8)));
        }
    }
}

test "qwen4 loop-aware cost prior scales draft and sync by base_layers / loop_visits without changing unlooped surfaces" {
    try testing.expectApproxEqAbs(@as(f32, 1.0), qwen4LoopVisitScale(48, 48), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), qwen4LoopVisitScale(0, 80), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 80.0 / 48.0), qwen4LoopVisitScale(48, 80), 1e-6);

    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE, scaleSurfaceForLoop(QWEN4_STQ_NAX_SURFACE, 48, 48));
    const l3_nax = scaleSurfaceForLoop(QWEN4_STQ_NAX_SURFACE, 48, 80);
    const ratio: f32 = 80.0 / 48.0;
    try testing.expect(l3_nax.calibrated);
    try testing.expectApproxEqAbs(QWEN4_STQ_NAX_SURFACE.ev_costs.draft / ratio, l3_nax.ev_costs.draft, 1e-6);
    try testing.expectApproxEqAbs(QWEN4_STQ_NAX_SURFACE.ev_costs.sync / ratio, l3_nax.ev_costs.sync, 1e-6);
    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE.ev_costs.per_pos_lo, l3_nax.ev_costs.per_pos_lo);
    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE.ev_costs.per_pos_hi, l3_nax.ev_costs.per_pos_hi);
    try testing.expectEqual(QWEN4_STQ_NAX_SURFACE.ev_costs.per_pos_nax, l3_nax.ev_costs.per_pos_nax);

    if (!mlx.noGpuBackend()) {
        const s = mlx.gpuStream();
        var mtp_stub: @import("qwen4_mtp.zig").Qwen4Mtp = undefined;
        mtp_stub.rerank = .{
            .q = .{ .w = .{}, .s = .{}, .b = .{} },
            .bits = 2,
            .group_size = 64,
            .rows = 248320,
        };
        var xfm: Trunk = undefined;
        xfm.arch_state = .{};
        qwen4_state.of(&xfm).mtp = mtp_stub;
        xfm.s = s;
        xfm.config = .{
            .model_type = "qwen4_exp",
            .expert_layout = .trellis_k4,
            .num_hidden_layers = 48,
            .num_experts = 512,
            .num_experts_per_tok = 10,
            .hidden_size = 2560,
        };
        xfm.config.loop.active = true;
        xfm.config.loop.depth = 3;
        xfm.config.loop.core_start = 16;
        xfm.config.loop.core_end = 32;
        const base = if (trunk_mod.verifyQmmNaxAvailable()) QWEN4_STQ_NAX_SURFACE else QWEN4_STQ_SIMD_SURFACE;
        const got = qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(8));
        try testing.expectApproxEqAbs(base.ev_costs.draft / ratio, got.ev_costs.draft, 1e-6);
        try testing.expectApproxEqAbs(base.ev_costs.sync / ratio, got.ev_costs.sync, 1e-6);

        // Runtime loop disabled (`depth = 1`) must override `config.loop` and remain a 100% no-op.
        var inactive_lp: @import("qwen4_loop_rt.zig").LoopRuntime = undefined;
        inactive_lp.depth = 1;
        qwen4_state.of(&xfm).loop = &inactive_lp;
        try testing.expectEqual(@as(u32, 48), activeLoopVisits(&xfm));
        try testing.expectEqual(base, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(8)));
        qwen4_state.of(&xfm).loop = null;

        // `base_layers == 0` / `loop == null` + `config.loop.active == false` are 100% no-op.
        xfm.config.loop.active = false;
        try testing.expectEqual(@as(u32, 48), activeLoopVisits(&xfm));
        try testing.expectEqual(base, qwen4G17CostSurfaceForKv(&xfm, trunk_mod.KVQuantConfig.affine(8)));
        xfm.config.num_hidden_layers = 0;
        try testing.expectEqual(@as(u32, 0), activeLoopVisits(&xfm));
    }
}
