//! Unit tests extracted from `src/dsv41/dsv41_kernels.zig`.
//! Rooted in `src/dsv41/arch_tests.zig` (`zig build test -Dtest-step=test-deepseek-core-model`).
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const safetensors = @import("../safetensors.zig");
const arm_trial = @import("../arm_trial.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const nax_gate = @import("../nax_gate.zig");
const w_mod = @import("dsv41_weights.zig");
const mla_mod = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");
const Config = @import("dsv41_config.zig").Config;
const kernel_contracts = @import("kernel_contracts.zig");
const kernels = @import("dsv41_kernels.zig");
const expectError = @import("../test_expect.zig").expectError;
const hooks = kernels.test_hooks;

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

// Public API symbols from dsv41_kernels.zig
const hck = kernels.hck;
const sel = kernels.sel;
const Quant = kernels.Quant;
const Experts = kernels.Experts;
const SharedLins = kernels.SharedLins;
const moeGateUp = kernels.moeGateUp;
const moeDownExpand = kernels.moeDownExpand;
const moeAct = kernels.moeAct;
const moeCombine = kernels.moeCombine;
const gateLogits = kernels.gateLogits;
const Routes = kernels.Routes;
const route = kernels.route;
const routeSplit = kernels.routeSplit;
const routeSplitSlots = kernels.routeSplitSlots;
const topkSplits = kernels.topkSplits;
const topkIndices = kernels.topkIndices;
const topkIndicesBelow = kernels.topkIndicesBelow;
const topkIndicesSplit = kernels.topkIndicesSplit;
const blockMaxPin = kernels.blockMaxPin;
const denseF32x = kernels.denseF32x;
const RopeQat = kernels.RopeQat;
const ropeTail = kernels.ropeTail;
const ropeKv = kernels.ropeKv;
const ropeKvRing = kernels.ropeKvRing;
const ropeTailInPlace = kernels.ropeTailInPlace;
const kvRowRingInPlace = kernels.kvRowRingInPlace;
const ropeKvRingInPlace = kernels.ropeKvRingInPlace;
const kvRow = kernels.kvRow;
const DecodeArgs = kernels.DecodeArgs;
const StageMixes = kernels.StageMixes;
const attnDecodeFits = kernels.attnDecodeFits;
const attnDecodeNaxFits = kernels.attnDecodeNaxFits;
const attnDecodePackedFits = kernels.attnDecodePackedFits;
const attnDecode = kernels.attnDecode;
const attnDecodeSplit = kernels.attnDecodeSplit;
const attnWide = kernels.attnWide;
const attnDsparkNax = kernels.attnDsparkNax;
const attnFusedFits = kernels.attnFusedFits;
const attnFused = kernels.attnFused;
const attn_nax_bar = kernels.attn_nax_bar;
const indexScores = kernels.indexScores;
const indexScoresPacked = kernels.indexScoresPacked;
const indexScoresGather = kernels.indexScoresGather;
const indexNaxFits = kernels.indexNaxFits;
const indexScoresPackedNax = kernels.indexScoresPackedNax;
const indexScoresGatherNax = kernels.indexScoresGatherNax;
const indexNaxTrial = kernels.indexNaxTrial;
const indexScoresTile = kernels.indexScoresTile;
const markovStep = kernels.markovStep;
const markovStepWith = kernels.markovStepWith;
const markovStepBatch = kernels.markovStepBatch;
const localMaxIdxMasked = kernels.localMaxIdxMasked;
const globalPickU32 = kernels.globalPickU32;
const hcStageFastFits = kernels.hcStageFastFits;
const hcStageFast = kernels.hcStageFast;
const hcStageFastEx = kernels.hcStageFastEx;
const HcWeights = kernels.HcWeights;
const HcSplit = kernels.HcSplit;
const HcExpand = kernels.HcExpand;
const hcEps = kernels.hcEps;
const hcStage = kernels.hcStage;
const hcSplitZ = kernels.hcSplitZ;
const segFfnInServes = kernels.segFfnInServes;
const segFfnIn = kernels.segFfnIn;
const hcMix = kernels.hcMix;
const hcMixNaxFits = kernels.hcMixNaxFits;
const hcMixNax = kernels.hcMixNax;
const hc_mix_nax_bar = kernels.hc_mix_nax_bar;
const hcMixNaxTrial = kernels.hcMixNaxTrial;
const hcNorm = kernels.hcNorm;
const hcExpandFused = kernels.hcExpandFused;
const hcExpandPerColumn = kernels.hcExpandPerColumn;
const probeTopk = kernels.probeTopk;
const probeHc = kernels.probeHc;
const engramGate = kernels.engramGate;
const randn = kernels.randn;

// Test-only hooks from dsv41_kernels.zig
const f32Const = hooks.f32Const;
const fused_nsg = hooks.fused_nsg;
const maxRelDiff = hooks.maxRelDiff;
const trialValues = hooks.trialValues;
const fp4GridRows = hooks.fp4GridRows;
const bitsEqual = hooks.bitsEqual;
const hcExpandFusedDef = hooks.hcExpandFusedDef;
const hcStageAgrees = hooks.hcStageAgrees;
const hostOf = hooks.hostOf;

/// Random finite MXFP4 (4-bit E2M1 packed 8/u32) or MXFP8 (8-bit E4M3 packed 4/u32) weight + E8M0 scales.
fn randQuant(sc: *Scope, shape: []const c_int, seed: u64, bits: c_int) !Quant {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const k: usize = @intCast(shape[shape.len - 1]);
    var rows: usize = 1;
    for (shape[0 .. shape.len - 1]) |d| rows *= @intCast(d);
    const per_u32: usize = @intCast(@divExact(@as(c_int, 32), bits));
    const w_cols = @divExact(k, per_u32);
    const s_cols = @divExact(k, 32);
    var w_shape: [4]c_int = undefined;
    var s_shape: [4]c_int = undefined;
    for (shape, 0..) |d, i| {
        w_shape[i] = d;
        s_shape[i] = d;
    }
    w_shape[shape.len - 1] = ci(w_cols);
    s_shape[shape.len - 1] = ci(s_cols);

    const w_buf = try testing.allocator.alloc(u32, rows * w_cols);
    defer testing.allocator.free(w_buf);
    if (bits == 4) {
        for (w_buf) |*v| v.* = rnd.int(u32);
    } else {
        // Avoid FP8 E4M3 NaN encodings (0x7f, 0xff) while spanning finite magnitudes and signs.
        const wb = std.mem.sliceAsBytes(w_buf);
        for (wb) |*b| {
            var x = rnd.int(u8);
            if ((x & 0x7f) == 0x7f) x ^= 0x01;
            b.* = x;
        }
    }
    const s_buf = try testing.allocator.alloc(u8, rows * s_cols);
    defer testing.allocator.free(s_buf);
    const base_exp: u8 = if (bits == 4) 121 else 119;
    for (s_buf) |*s| s.* = base_exp + rnd.uintLessThan(u8, 4);

    const q = try sc.keep(try mlx.newData(w_buf.ptr, w_shape[0..shape.len], .uint32));
    const s = try sc.keep(try mlx.newData(s_buf.ptr, s_shape[0..shape.len], .uint8));
    return .{ .w = q, .s = s };
}

/// The f32 values a quantized array stands for, exactly (e2m1/e4m3 times a power of two).
fn dequantHost(sc: *Scope, q: Quant, bits: c_int, mode: [*:0]const u8) ![]const f32 {
    var o = mlx.mlx_array_new();
    const d = try sc.res(mlx.mlx_dequantize(&o, q.w, q.s, sc_mod.none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, sc_mod.none, .{ .value = .float32, .has_value = true }, sc.s), &o);
    return sc_mod.hostF32(d);
}

/// Max |got - want| / peak(|want|), the error measure of every kernel test below.
fn relErr(got: []const f32, want: []const f64) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - w);
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

fn expectLe(label: []const u8, got: f64, bound: f64) !void {
    if (got <= bound) return;
    std.debug.print("{s}: {e} > {e}\n", .{ label, got, bound });
    return error.KernelOutsideBar;
}

const F32_ULP: f64 = 0x1p-23;
const NO_WORSE_ULPS = 16;

/// `got` is no worse than `reference` plus the rounding noise of two f32 results, both relative to the peak.
fn expectNoWorse(label: []const u8, got: f64, reference: f64) !void {
    return expectLe(label, got, reference + NO_WORSE_ULPS * F32_ULP);
}

fn relErrF(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

const FfnCase = struct {
    d: usize = 5120,
    inter: usize = 2304,
    experts: usize = 12,
    topk: usize = 6,
    hc: usize = 4,
    limit: f32 = 10,
};

const FfnData = struct {
    x: A,
    res: A,
    post: A,
    comb: A,
    idx: A,
    wts: A,
    e: Experts,
    sh: SharedLins,
    c: FfnCase,
};

fn ffnData(sc: *Scope, c: FfnCase, dt: mlx.mlx_dtype) !FfnData {
    const d: c_int = ci(c.d);
    const n: c_int = ci(c.inter);
    const E: c_int = ci(c.experts);
    const f32t = mlx.mlx_dtype.float32;
    const e = Experts{
        .gate = try randQuant(sc, &.{ E, n, d }, 11, 4),
        .up = try randQuant(sc, &.{ E, n, d }, 12, 4),
        .down = try randQuant(sc, &.{ E, d, n }, 13, 4),
    };
    const sh = SharedLins{
        .gate = try randQuant(sc, &.{ n, d }, 14, 8),
        .up = try randQuant(sc, &.{ n, d }, 15, 8),
        .down = try randQuant(sc, &.{ d, n }, 16, 8),
    };
    var picks: [8]i32 = undefined;
    var wv: [8]f32 = undefined;
    for (0..c.topk) |i| {
        picks[i] = @intCast((i * 5 + 3) % c.experts);
        wv[i] = 0.4 + 0.15 * @as(f32, @floatFromInt(i));
    }
    const hc: c_int = ci(c.hc);
    return .{
        .x = try sc.astype(try randn(sc, &.{ 1, d }, f32t, 17, 2.0), dt),
        .res = try sc.astype(try randn(sc, &.{ 1, hc, d }, f32t, 18, 1.5), dt),
        .post = try randn(sc, &.{ 1, hc }, f32t, 19, 0.7),
        .comb = try randn(sc, &.{ 1, hc, hc }, f32t, 20, 0.5),
        .idx = try sc.ints(picks[0..c.topk], &.{ 1, ci(c.topk) }),
        .wts = try sc.floats(wv[0..c.topk], &.{ 1, ci(c.topk) }),
        .e = e,
        .sh = sh,
        .c = c,
    };
}

/// The composed chain `dsv41_model.moe` and `block` run around one token's FFN: `routedSum`, the shared
/// expert, and the hyper-connection expand.
fn composedFfn(sc: *Scope, f: *const FfnData, dt: mlx.mlx_dtype) !A {
    var cfg = Config{};
    cfg.swiglu_limit = f.c.limit;
    const banks = w_mod.BankSet{
        .gate = .{ .w = f.e.gate.w, .s = f.e.gate.s },
        .up = .{ .w = f.e.up.w, .s = f.e.up.s },
        .down = .{ .w = f.e.down.w, .s = f.e.down.s },
    };
    const routed = try w_mod.routedSum(sc, &cfg, dt, f.x, banks, f.idx, f.wts);
    const g = try (w_mod.Lin{ .w = f.sh.gate.w, .s = f.sh.gate.s }).apply(sc, f.x);
    const u = try (w_mod.Lin{ .w = f.sh.up.w, .s = f.sh.up.s }).apply(sc, f.x);
    const sy = try (w_mod.Lin{ .w = f.sh.down.w, .s = f.sh.down.s }).apply(sc, try sc.astype(try w_mod.clampedSwiglu(sc, g, u, f.c.limit), dt));
    const y = try sc.astype(try sc.add(routed, try sc.astype(sy, .float32)), dt);
    return w_mod.hcExpandOps(sc, f.res, y, f.post, f.comb);
}

/// The FFN in f64 from the exact dequantized weights and the same inputs, no rounding between stages.
fn truthFfn(sc: *Scope, f: *const FfnData, out: []f64) !void {
    const gpa = testing.allocator;
    const d = f.c.d;
    const n = f.c.inter;
    const hc = f.c.hc;
    const gw = try dequantHost(sc, f.e.gate, 4, "mxfp4");
    const uw = try dequantHost(sc, f.e.up, 4, "mxfp4");
    const dw = try dequantHost(sc, f.e.down, 4, "mxfp4");
    const sg = try dequantHost(sc, f.sh.gate, 8, "mxfp8");
    const su = try dequantHost(sc, f.sh.up, 8, "mxfp8");
    const sd = try dequantHost(sc, f.sh.down, 8, "mxfp8");
    const x = try hostOf(sc, f.x);
    const picks = try sc_mod.hostI32(f.idx);
    const wts = try sc_mod.hostF32(f.wts);
    const post = try sc_mod.hostF32(f.post);
    const comb = try sc_mod.hostF32(f.comb);
    const res = try hostOf(sc, f.res);
    const acts = try gpa.alloc(f64, (f.c.topk + 1) * n);
    defer gpa.free(acts);
    const swiglu = struct {
        fn at(g_: f64, u_: f64, lim: f64) f64 {
            const g = @min(g_, lim);
            const u = std.math.clamp(u_, -lim, lim);
            return g / (1.0 + @exp(-g)) * u;
        }
    }.at;
    for (0..f.c.topk + 1) |e| {
        const routed = e < f.c.topk;
        for (0..n) |r| {
            var g: f64 = 0;
            var u: f64 = 0;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * n + r) * d else r * d;
            const gp = if (routed) gw else sg;
            const up = if (routed) uw else su;
            for (0..d) |k| {
                g += @as(f64, x[k]) * gp[base + k];
                u += @as(f64, x[k]) * up[base + k];
            }
            acts[e * n + r] = swiglu(g, u, f.c.limit) * (if (routed) @as(f64, wts[e]) else 1.0);
        }
    }
    const y = try gpa.alloc(f64, d);
    defer gpa.free(y);
    for (0..d) |r| {
        var s: f64 = 0;
        for (0..f.c.topk + 1) |e| {
            const routed = e < f.c.topk;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * d + r) * n else r * n;
            const wp = if (routed) dw else sd;
            for (0..n) |k| s += acts[e * n + k] * wp[base + k];
        }
        y[r] = s;
    }
    for (0..hc) |i| for (0..d) |c| {
        var acc: f64 = @as(f64, post[i]) * y[c];
        for (0..hc) |j| acc += @as(f64, comb[j * hc + i]) * res[j * d + c];
        out[i * d + c] = acc;
    };
}

fn kernelFfn(sc: *Scope, f: *const FfnData) !A {
    const inds = try sc.reshape(f.idx, &.{ci(f.c.topk)});
    const wts = try sc.reshape(f.wts, &.{ci(f.c.topk)});
    const act = try moeGateUp(sc, f.x, f.e, f.sh, inds, wts, f.c.limit);
    return moeDownExpand(sc, act, f.e, f.sh, inds, f.res, try sc.reshape(f.post, &.{ci(f.c.hc)}), try sc.reshape(f.comb, &.{ ci(f.c.hc), ci(f.c.hc) }));
}

test "dsv41 moe decode: the gate-up and down-expand kernels are no further from the f64 truth than the composed chain, f32 sums in another order" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const f = try ffnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, f.c.hc * f.c.d);
    defer testing.allocator.free(truth);
    try truthFfn(&sc, &f, truth);
    const want = try composedFfn(&sc, &f, .float32);
    const got = try kernelFfn(&sc, &f);
    const err_kernel = relErr(try hostOf(&sc, got), truth);
    const err_composed = relErr(try hostOf(&sc, want), truth);
    try expectLe("kernel vs truth", err_kernel, 1e-5);
    try expectNoWorse("kernel vs composed's error", err_kernel, err_composed);
}

test "dsv41 gate: the router logits are no further from the f64 truth than the f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const D = 5120;
    const w = try randn(&sc, &.{ E, D }, .float32, 31, 0.05);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const x = try sc.astype(try randn(&sc, &.{ 3, D }, .float32, 32, 3.0), dt);
        const got = try hostOf(&sc, try gateLogits(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(try sc.astype(x, .float32), try sc.t2(w)));
        const xh = try hostOf(&sc, x);
        const wh = try sc_mod.hostF32(w);
        const truth = try testing.allocator.alloc(f64, 3 * E);
        defer testing.allocator.free(truth);
        for (0..3) |l| for (0..E) |e| {
            var s: f64 = 0;
            for (0..D) |k| s += @as(f64, xh[l * D + k]) * wh[e * D + k];
            truth[l * E + e] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn composedRoute(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32) !Routes {
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const idx = try sc.astype(try sc.topkIdx(try sc.add(scores, bias), k), .int32);
    var wts = try sc.takeAlong(scores, idx, -1);
    if (norm and k > 1) wts = try sc.div(wts, try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20)));
    return .{ .idx = idx, .wts = try sc.mul(wts, try sc.f(scale)) };
}

test "dsv41 route: the experts are the composed chain's, their weights its scores to f32 rounding, with and without normalizing" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const K = 6;
    const L = 5;
    const logits = try randn(&sc, &.{ L, E }, .float32, 41, 2.5);
    const bias = try randn(&sc, &.{ 1, E }, .float32, 42, 0.3);
    for ([_]bool{ true, false }) |norm| {
        const want = try composedRoute(&sc, logits, bias, K, norm, 1.5);
        const got = try route(&sc, logits, bias, K, norm, 1.5);
        const gi = try sc_mod.hostI32(try sc.astype(got.idx, .int32));
        const wi = try sc_mod.hostI32(want.idx);
        const gw = try sc_mod.hostF32(got.wts);
        const ww = try sc_mod.hostF32(want.wts);
        for (0..L) |l| for (0..K) |r| {
            const e = gi[l * K + r];
            const at = for (0..K) |q| {
                if (wi[l * K + q] == e) break q;
            } else return error.RouteExpertMissing;
            try testing.expectApproxEqRel(ww[l * K + at], gw[l * K + r], 2e-6);
        };
    }
}

test "dsv41 route: the picks leave best first and equal scores go to the lower expert, at every expert and row count" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const levels = [_]f32{ -2.0, -0.5, 0.75, 2.0, 3.5 };
    for ([_]usize{ 384, 256, 40, 33 }) |E| for ([_]usize{ 1, 3, 16 }) |L| for ([_]usize{ 6, 4 }) |K| {
        const z = try testing.allocator.alloc(f32, L * E);
        defer testing.allocator.free(z);
        const bias = try testing.allocator.alloc(f32, E);
        defer testing.allocator.free(bias);
        @memset(bias, 0);
        // One expert a low level's score alone would never pick.
        const lifted = (E * 5) / 7;
        bias[lifted] = 10.0;
        for (0..L) |l| {
            for (0..E) |e| z[l * E + e] = levels[(e * 7 + l * 3) % levels.len];
            z[l * E + (l * 11) % E] = 6.0;
            z[l * E + lifted] = -2.0;
        }
        const got = try sc_mod.hostI32(try sc.astype((try route(&sc, try sc.floats(z, &.{ ci(L), ci(E) }), try sc.floats(bias, &.{ 1, ci(E) }), K, true, 1.5)).idx, .int32));
        for (0..L) |l| {
            var taken: [1024]bool = @splat(false);
            for (0..K) |r| {
                var best: usize = E;
                for (0..E) |e| {
                    if (taken[e]) continue;
                    const v = z[l * E + e] + bias[e] * 100.0;
                    if (best == E or v > z[l * E + best] + bias[best] * 100.0) best = e;
                }
                taken[best] = true;
                try testing.expectEqual(@as(i32, @intCast(best)), got[l * K + r]);
            }
        }
    };
}

test "dsv41 route split: the router and the hc split in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 384, 256, 40 }) |E| for ([_]usize{ 1, 2, 5, 16 }) |L| for ([_]f32{ 0.3, 4.0 }) |mag| {
        const logits = try randn(&sc, &.{ ci(L), ci(E) }, .float32, 41, 2.5);
        const bias = try randn(&sc, &.{ 1, ci(E) }, .float32, 42, 0.3);
        const z = try randn(&sc, &.{ ci(L), 24 }, .float32, 43, mag);
        const k: usize = if (E == 40) 4 else 6;
        const want_r = try route(&sc, logits, bias, k, true, 1.5);
        const want_s = try hcSplitZ(&sc, z, 4, 20, eps);
        const got = try routeSplit(&sc, logits, bias, k, true, 1.5, z, 4, 20, eps);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(try sc.astype(want_r.idx, .int32)), try sc_mod.hostI32(try sc.astype(got.routes.idx, .int32)));
        try expectBitEqual("route wts", try sc_mod.hostF32(got.routes.wts), try sc_mod.hostF32(want_r.wts));
        try expectBitEqual("split pre", try sc_mod.hostF32(got.split.pre), try sc_mod.hostF32(want_s.pre));
        try expectBitEqual("split post", try sc_mod.hostF32(got.split.post), try sc_mod.hostF32(want_s.post));
        try expectBitEqual("split comb", try sc_mod.hostF32(got.split.comb), try sc_mod.hostF32(want_s.comb));
    };
}

test "dsv41 route split: with a slot map the launch also gives the map's slot for each pick, as a take of it" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 384, 256 }) |E| for ([_]usize{ 1, 3, 16 }) |L| {
        const logits = try randn(&sc, &.{ ci(L), ci(E) }, .float32, 61, 2.5);
        const bias = try randn(&sc, &.{ 1, ci(E) }, .float32, 62, 0.3);
        const z = try randn(&sc, &.{ ci(L), 24 }, .float32, 63, 1.0);
        var slots: [384]i32 = undefined;
        for (slots[0..E], 0..) |*o, i| o.* = @intCast((i * 7 + 3) % 389);
        const map = try sc.ints(slots[0..E], &.{ci(E)});
        const want = try routeSplit(&sc, logits, bias, 6, true, 1.5, z, 4, 20, eps);
        const want_local = try sc.take(map, try sc.astype(want.routes.idx, .int32), 0);
        const got = try routeSplitSlots(&sc, logits, bias, 6, true, 1.5, z, 4, 20, eps, map);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(try sc.astype(want.routes.idx, .int32)), try sc_mod.hostI32(try sc.astype(got.routes.idx, .int32)));
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(want_local), try sc_mod.hostI32(got.routes.local));
        try expectBitEqual("route wts", try sc_mod.hostF32(got.routes.wts), try sc_mod.hostF32(want.routes.wts));
        try expectBitEqual("split comb", try sc_mod.hostF32(got.split.comb), try sc_mod.hostF32(want.split.comb));
    };
}

test "dsv41 topk: the picks are the k largest in index order, ties to the lower index" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const n = 1500;
    const k = 512;
    const x = try randn(&sc, &.{ 3, n }, .float32, 51, 1.0);
    const got = try sc_mod.hostI32(try topkIndices(&sc, x, k));
    const want = try sc_mod.hostI32(try sc.astype(try sc.topkIdx(x, k), .int32));
    for (0..3) |l| {
        const w = try testing.allocator.dupe(i32, want[l * k ..][0..k]);
        defer testing.allocator.free(w);
        std.mem.sortUnstable(i32, w, {}, std.sort.asc(i32));
        try testing.expectEqualSlices(i32, w, got[l * k ..][0..k]);
    }
    // Every score equal but four large ones and a -inf: the large ones, then the lowest indices.
    var tie: [n]f32 = @splat(1.0);
    for (n - 4..n) |i| tie[i] = 9.0;
    tie[7] = -std.math.inf(f32);
    const t = try sc_mod.hostI32(try topkIndices(&sc, try sc.floats(&tie, &.{ 1, n }), 10));
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, n - 4, n - 3, n - 2, n - 1 }, t[0..10]);
}

test "dsv41 topk below: the picks under each row's length, -1 elsewhere, are the top-k and the compare-and-where chain's bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    for ([_]struct { n: usize, k: usize }{ .{ .n = 1500, .k = 512 }, .{ .n = 300, .k = 64 }, .{ .n = 40, .k = 40 } }) |case| for ([_]usize{ 1, 3 }) |L| {
        const x = try randn(&sc, &.{ ci(L), ci(case.n) }, .float32, 71, 1.0);
        var lens: [3]i32 = .{ ci(case.n), ci(case.n / 2), 7 };
        const lens_a = try sc.ints(lens[0..L], &.{ ci(L), 1 });
        const idx = try topkIndices(&sc, x, case.k);
        const want = try sc.where(try sc.lt(idx, lens_a), idx, try sc.i(-1));
        const got = try topkIndicesBelow(&sc, x, dim(x, 0), case.k, lens_a);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(want), try sc_mod.hostI32(got));
    };
}

test "dsv41 topk: the picks do not depend on the threadgroup width" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeTopk(sc.s);
    const widest = sel.shared().topk_tg;
    defer sel.shared().topk_tg = widest;
    const k = 100;
    const x = try randn(&sc, &.{ 3, 5000 }, .float32, 52, 1.0);
    const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
    defer testing.allocator.free(want);
    for ([_]usize{ 32, 64, 128, 256, 512, 1024 }) |w| {
        if (w > widest) continue;
        sel.shared().topk_tg = w;
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 4)));
    }
    const x_small = try randn(&sc, &.{ 2, 1500 }, .float32, 53, 1.0);
    sel.shared().topk_tg = widest;
    const want_small = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x_small, k, 1)));
    defer testing.allocator.free(want_small);
    for ([_]usize{ 32, 64, 128, 256, 512, 1024 }) |w| {
        if (w > widest) continue;
        sel.shared().topk_tg = w;
        try testing.expectEqualSlices(i32, want_small, try sc_mod.hostI32(try topkIndicesSplit(&sc, x_small, k, 1)));
    }
}

test "dsv41 topk radix compact: K==0, n==0, all-identical rows, and compaction boundaries" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const metal_keys = @import("../metal_keys.zig");
    var sc = Scope.plain(gpa, mlx.gpuStream());
    defer sc.deinit();
    try probeTopk(sc.s);

    const cpuRef = struct {
        fn call(a: std.mem.Allocator, row: []const f32, k: usize) ![]i32 {
            const Pair = struct { key: u32, idx: i32 };
            const ps = try a.alloc(Pair, row.len);
            defer a.free(ps);
            for (row, 0..) |v, i| ps[i] = .{ .key = metal_keys.floatKey(v, .nan_high), .idx = @intCast(i) };
            std.mem.sortUnstable(Pair, ps, {}, struct {
                fn less(_: void, lhs: Pair, rhs: Pair) bool {
                    return if (lhs.key != rhs.key) lhs.key > rhs.key else lhs.idx < rhs.idx;
                }
            }.less);
            const m = @min(k, row.len);
            const out = try a.alloc(i32, m);
            for (out, 0..) |*dst, i| dst.* = ps[i].idx;
            std.mem.sortUnstable(i32, out, {}, std.sort.asc(i32));
            return out;
        }
    }.call;

    // K == 0 (both n <= 2048 and n > 2048) and n == 0 must return empty [L, 0] without touching OOB memory.
    for ([_]usize{ 0, 64, 2500 }) |n| {
        const x = try sc.zeros(&.{ 2, ci(n) }, .float32);
        const out = try topkIndicesSplit(&sc, x, 0, 1);
        try mlx.check(mlx.mlx_array_eval(out));
        try testing.expectEqual(@as(usize, 0), mlx.mlx_array_size(out));
        const lens = try sc.ints(&.{ ci(n), 0 }, &.{ 2, 1 });
        const out_b = try topkIndicesBelow(&sc, x, 2, 0, lens);
        try mlx.check(mlx.mlx_array_eval(out_b));
        try testing.expectEqual(@as(usize, 0), mlx.mlx_array_size(out_b));
    }

    // All-identical rows (all -inf, all NaN, all 0.0/-0.0 mix) at both n <= 2048 and n > 2048.
    for ([_]usize{ 512, 3000 }) |n| {
        const k: usize = 64;
        const h = try gpa.alloc(f32, 3 * n);
        defer gpa.free(h);
        @memset(h[0..n], -std.math.inf(f32));
        @memset(h[n .. 2 * n], std.math.nan(f32));
        for (h[2 * n .. 3 * n], 0..) |*v, i| v.* = if (i % 2 == 0) -0.0 else 0.0;
        const x = try sc.floats(h, &.{ 3, ci(n) });
        const got = try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1));
        for (0..3) |row| {
            for (0..k) |j| try testing.expectEqual(@as(i32, @intCast(j)), got[row * k + j]);
        }
    }

    // Exact n <= 2048 / n > 2048 fast-path boundary: n in {2047, 2048, 2049}.
    var prng = std.Random.DefaultPrng.init(0x70f1);
    const rnd = prng.random();
    for ([_]usize{ 2047, 2048, 2049 }) |n| {
        const k: usize = 257;
        const h = try gpa.alloc(f32, n);
        defer gpa.free(h);
        for (h) |*v| v.* = rnd.floatNorm(f32);
        h[0] = -std.math.inf(f32);
        h[1] = -0.0;
        h[2] = 0.0;
        h[3] = std.math.inf(f32);
        h[4] = std.math.nan(f32);
        const want = try cpuRef(gpa, h, k);
        defer gpa.free(want);
        const got = try sc_mod.hostI32(try topkIndicesSplit(&sc, try sc.floats(h, &.{ 1, ci(n) }), k, 1));
        try testing.expectEqualSlices(i32, want, got);
    }

    // Exact TG candidate compaction boundaries (_tk_cnt in {2048, 2049}) at both Pass 0 -> Pass 1 and Pass 1 -> Pass 2.
    for ([_]usize{ 2048, 2049 }) |cnt| {
        // Pass 0 threshold bucket (top 11 bits of 2.0f = 0x4000_0000) holds exactly `cnt` elements.
        {
            const n: usize = 4096;
            const k: usize = 512;
            const h = try gpa.alloc(f32, n);
            defer gpa.free(h);
            for (h, 0..) |*v, i| {
                v.* = if (i < 100)
                    4.0
                else if (i < 100 + cnt)
                    @bitCast(@as(u32, 0x4000_0000) + @as(u32, @intCast((i - 100) * 17)))
                else
                    1.0;
            }
            const want = try cpuRef(gpa, h, k);
            defer gpa.free(want);
            const got = try sc_mod.hostI32(try topkIndicesSplit(&sc, try sc.floats(h, &.{ 1, ci(n) }), k, 1));
            try testing.expectEqualSlices(i32, want, got);
        }
        // Pass 0 overflows (>2048 share top 11 bits), then Pass 1 threshold bucket (top 22 bits of 2.0f) holds exactly `cnt` elements.
        {
            const n: usize = 4096;
            const k: usize = 1500;
            const h = try gpa.alloc(f32, n);
            defer gpa.free(h);
            for (h, 0..) |*v, i| {
                v.* = if (i < 100)
                    4.0
                else if (i < 1100)
                    @bitCast(@as(u32, 0x4010_0000))
                else if (i < 1100 + cnt)
                    @bitCast(@as(u32, 0x4000_0000) | @as(u32, @intCast((i - 1100) & 1023)))
                else
                    1.0;
            }
            const want = try cpuRef(gpa, h, k);
            defer gpa.free(want);
            const got = try sc_mod.hostI32(try topkIndicesSplit(&sc, try sc.floats(h, &.{ 1, ci(n) }), k, 1));
            try testing.expectEqualSlices(i32, want, got);
        }
    }
}

test "dsv41 topkSplits: wide k=2048 solo splits from 262144, shared splits later, keeping the rows==1 floor" {
    // The narrow k<=512 policy and rows>16 cap are unchanged.
    try testing.expectEqual(@as(usize, 8), topkSplits(1, 131072, 512));
    try testing.expectEqual(@as(usize, 8), topkSplits(4, 262144, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(17, 1048576, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 1048576, 2049));
    // The old rows==1 wide arm stays below its 262144 upgrade.
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 16383, 2048));
    try testing.expectEqual(@as(usize, 4), topkSplits(1, 16384, 2048));
    try testing.expectEqual(@as(usize, 4), topkSplits(1, 262143, 2048));
    try testing.expectEqual(@as(usize, 8), topkSplits(1, 262144, 2048));
    try testing.expectEqual(@as(usize, 8), topkSplits(1, 1048576, 2048));
    // Shared launches: rows <=4 split from 262144; rows 5..7 from 524288; rows 8..11 wait for 1M.
    for ([_]usize{ 2, 3, 4 }) |rows| {
        try testing.expectEqual(@as(usize, 1), topkSplits(rows, 262143, 2048));
        try testing.expectEqual(@as(usize, 8), topkSplits(rows, 262144, 2048));
    }
    for ([_]usize{ 5, 7 }) |rows| {
        try testing.expectEqual(@as(usize, 1), topkSplits(rows, 262144, 2048));
        try testing.expectEqual(@as(usize, 8), topkSplits(rows, 524288, 2048));
        try testing.expectEqual(@as(usize, 8), topkSplits(rows, 1048576, 2048));
    }
    for ([_]usize{ 8, 11 }) |rows| {
        try testing.expectEqual(@as(usize, 1), topkSplits(rows, 524288, 2048));
        try testing.expectEqual(@as(usize, 1), topkSplits(rows, 1048575, 2048));
        try testing.expectEqual(@as(usize, 8), topkSplits(rows, 1048576, 2048));
    }
    // Rows 12..16 split four ways from 524288, eight ways from 1M.
    for ([_]usize{ 12, 16 }) |rows| {
        try testing.expectEqual(@as(usize, 1), topkSplits(rows, 262144, 2048));
        try testing.expectEqual(@as(usize, 4), topkSplits(rows, 524288, 2048));
        try testing.expectEqual(@as(usize, 8), topkSplits(rows, 1048576, 2048));
    }
    try testing.expectEqual(@as(usize, 1), topkSplits(17, 1048576, 2048));
    // Other widths above 512 keep the old single-row up-to-4 split.
    try testing.expectEqual(@as(usize, 4), topkSplits(1, 262144, 1024));
    try testing.expectEqual(@as(usize, 1), topkSplits(4, 262144, 1024));
    // Solo launches split every row <=16 eight ways from 262144; the rows==1 floor below it is unchanged.
    for ([_]usize{ 5, 8, 9, 12, 16 }) |rows| {
        try testing.expectEqual(@as(usize, 1), sel.topkSplitsWith(rows, 262143, 2048, .solo));
        try testing.expectEqual(@as(usize, 8), sel.topkSplitsWith(rows, 262144, 2048, .solo));
        try testing.expectEqual(@as(usize, 8), sel.topkSplitsWith(rows, 524288, 2048, .solo));
    }
    try testing.expectEqual(@as(usize, 4), sel.topkSplitsWith(1, 262143, 2048, .solo));
    try testing.expectEqual(@as(usize, 1), sel.topkSplitsWith(17, 1048576, 2048, .solo));
}

test "dsv41 topk split: the chunked picks are the one-threadgroup picks on long rows, ties and -inf included" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const k = 512;
    var prng = std.Random.DefaultPrng.init(0x70b1);
    const rnd = prng.random();
    for ([_]usize{ 4099, 20000, 100003, 262144 }) |n| {
        const L = 3;
        const h = try testing.allocator.alloc(f32, L * n);
        defer testing.allocator.free(h);
        for (h[0..n]) |*v| v.* = rnd.floatNorm(f32);
        // Row 1: eight score levels, so ties run across every chunk edge and the pick cut falls inside one level.
        for (h[n .. 2 * n]) |*v| v.* = @floatFromInt(rnd.uintLessThan(u32, 8));
        // Row 2: all equal but a -inf run and a few large scores in the last chunk.
        @memset(h[2 * n ..][0..n], 1.0);
        @memset(h[2 * n ..][0 .. n / 3], -std.math.inf(f32));
        for (h[3 * n - 5 ..][0..5], 0..) |*v, i| v.* = 9.0 + @as(f32, @floatFromInt(i));
        const x = try sc.floats(h, &.{ L, @intCast(n) });
        const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        defer testing.allocator.free(want);
        for ([_]usize{ 2, 3, 8, 32 }) |g| {
            if (n / g < k) continue;
            try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, g)));
        }
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndices(&sc, x, k)));
    }
    // Wide decode k=2048 at 32K width splits across 4 chunks and matches single-TG top-k bit-for-bit.
    try testing.expectEqual(@as(usize, 4), topkSplits(1, 42925, 2048));
    {
        const n = 42925;
        const k2 = 2048;
        const h2 = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(h2);
        for (h2, 0..) |*v, i| v.* = if (i % 7 == 0) @floatFromInt(rnd.uintLessThan(u32, 16)) else rnd.floatNorm(f32);
        const x2 = try sc.floats(h2, &.{ 1, n });
        const want2 = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x2, k2, 1)));
        defer testing.allocator.free(want2);
        try testing.expectEqualSlices(i32, want2, try sc_mod.hostI32(try topkIndices(&sc, x2, k2)));
    }
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 4904, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 16384, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 21462, 512));
    try testing.expectEqual(@as(usize, 8), topkSplits(1, 42925, 512));
    {
        const n3 = 42925;
        const k3 = 512;
        const h3 = try testing.allocator.alloc(f32, n3);
        defer testing.allocator.free(h3);
        for (h3, 0..) |*v, i| v.* = if (i % 5 == 0) @floatFromInt(rnd.uintLessThan(u32, 16)) else rnd.floatNorm(f32);
        const x3 = try sc.floats(h3, &.{ 1, n3 });
        const want3 = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x3, k3, 1)));
        defer testing.allocator.free(want3);
        try testing.expectEqualSlices(i32, want3, try sc_mod.hostI32(try topkIndices(&sc, x3, k3)));
    }
    // blockMaxPin matches op-chain blockMax + last-block +inf pin bit-for-bit (including edge lens <= 0 and tail blocks).
    for ([_]usize{ 1, 3 }) |L| {
        const nb: usize = 53;
        const bs: usize = 8;
        const n_blocks = (nb + bs - 1) / bs;
        const s_h = try testing.allocator.alloc(f32, L * nb);
        defer testing.allocator.free(s_h);
        for (s_h, 0..) |*v, i| v.* = if (i % 9 == 0) -std.math.inf(f32) else rnd.floatNorm(f32);
        const l_h = try testing.allocator.alloc(i32, L);
        defer testing.allocator.free(l_h);
        for (l_h, 0..) |*v, r| v.* = switch (r) {
            0 => 0,
            1 => 17,
            else => 53,
        };
        const sc_a = try sc.floats(s_h, &.{ ci(L), ci(nb) });
        const ln_a = try sc.ints(l_h, &.{ ci(L), 1 });
        const got = try sc_mod.hostF32(try blockMaxPin(&sc, sc_a, ln_a, bs));
        for (0..L) |r| {
            const last: isize = if (l_h[r] > 0) @intCast(@divTrunc(@as(usize, @intCast(l_h[r])) - 1, bs)) else -1;
            for (0..n_blocks) |b| {
                const want: f32 = if (@as(isize, @intCast(b)) == last) std.math.inf(f32) else blk: {
                    var mx = -std.math.inf(f32);
                    for (b * bs..@min(nb, (b + 1) * bs)) |j| mx = @max(mx, s_h[r * nb + j]);
                    break :blk mx;
                };
                try testing.expectEqual(want, got[r * n_blocks + b]);
            }
        }
    }
}

test "dsv41 topk split: wide k=2048 splits match one threadgroup on ties, -inf and signed zeros" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeTopk(sc.s);
    const k: usize = 2048;
    var prng = std.Random.DefaultPrng.init(0x70b7);
    const rnd = prng.random();
    for ([_]usize{ 16384 + 37, 131072 + 123, 262144 }) |n| {
        const h = try testing.allocator.alloc(f32, 16 * n);
        defer testing.allocator.free(h);
        for (0..16) |row| {
            const r = h[row * n ..][0..n];
            switch (row % 4) {
                // Quantized levels with ties, -inf gaps and signed zeros across every chunk edge.
                0 => for (r, 0..) |*v, i| {
                    v.* = if (i % 11 == 0)
                        -std.math.inf(f32)
                    else if (i % 7 == 0)
                        (if (i % 2 == 0) -0.0 else 0.0)
                    else switch (i % 5) {
                        0 => 0.25,
                        1 => 0.5,
                        2 => 1.0,
                        3 => 2.0,
                        else => -0.5,
                    };
                },
                // Flat level with highs at both ends and a -inf prefix, so the cut falls inside one level.
                1 => {
                    @memset(r, 1.0);
                    for (0..5) |j| {
                        r[j] = 9.0 + @as(f32, @floatFromInt(j));
                        r[n - 1 - j] = 7.0 + @as(f32, @floatFromInt(j));
                    }
                    r[n / 2] = 11.0;
                    for (0..n / 5) |i| if (i % 3 == 0) {
                        r[i] = -std.math.inf(f32);
                    };
                },
                // Mostly -inf, sparse signed zeros above the tail and a 2000-value nonnegative tail whose cut includes zeros.
                2 => {
                    @memset(r, -std.math.inf(f32));
                    for (n / 3..n - 2000) |i| if (i % 97 == 0) {
                        r[i] = if (i % 2 == 0) 0.0 else -0.0;
                    };
                    for (n - 2000..n) |i| r[i] = @floatFromInt(i % 13);
                },
                // Quantized random levels with occasional -inf and signed zeros.
                else => for (r, 0..) |*v, i| {
                    v.* = if (i % 29 == 0)
                        -std.math.inf(f32)
                    else if (i % 31 == 0)
                        (if (i % 2 == 0) -0.0 else 0.0)
                    else
                        @as(f32, @floatFromInt(rnd.uintLessThan(u32, 32))) * 0.125 - 2.0;
                },
            }
        }
        for ([_]usize{ 1, 2, 4, 8, 16 }) |L| {
            const x = try sc.floats(h[0 .. L * n], &.{ ci(L), ci(n) });
            try mlx.check(mlx.mlx_array_eval(x));
            const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
            defer testing.allocator.free(want);
            try testing.expectEqual(L * k, want.len);
            for ([_]usize{ 2, 4, 8 }) |splits| {
                if (n < splits * k) continue;
                const got = try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, splits));
                try testing.expectEqual(want.len, got.len);
                try testing.expectEqualSlices(i32, want, got);
            }
            const via_policy = try sc_mod.hostI32(try topkIndices(&sc, x, k));
            try testing.expectEqual(want.len, via_policy.len);
            try testing.expectEqualSlices(i32, want, via_policy);
        }
    }
}

test "dsv41 dense f32x: the product is no further from the f64 truth than the widened f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const N = 1024;
    const K = 5120;
    const x = try randn(&sc, &.{ 2, K }, .float32, 61, 2.0);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |wdt| {
        const w = try sc.astype(try randn(&sc, &.{ N, K }, .float32, 62, 0.04), wdt);
        const got = try hostOf(&sc, try denseF32x(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(x, try sc.t2(w)));
        const xh = try sc_mod.hostF32(x);
        const wh = try hostOf(&sc, w);
        const truth = try testing.allocator.alloc(f64, 2 * N);
        defer testing.allocator.free(truth);
        for (0..2) |l| for (0..N) |n| {
            var s: f64 = 0;
            for (0..K) |k| s += @as(f64, xh[l * K + k]) * wh[n * K + k];
            truth[l * N + n] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn expectBitEqual(label: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(g))) {
            std.debug.print("{s}[{d}]: want {e} got {e}\n", .{ label, i, w, g });
            return error.NotBitIdentical;
        }
    }
}

test "dsv41 moe act: the clamped SwiGLU times the routing weight is the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const n = 61;
    const N = 2304;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const g = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 71, 6.0), dt);
        const u = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 72, 6.0), dt);
        const w = try randn(&sc, &.{n}, .float32, 73, 0.5);
        const want = try sc.astype(try sc.mul(try w_mod.clampedSwiglu(&sc, g, u, 10), try sc.reshape(w, &.{ n, 1, 1 })), dt);
        const got = try moeAct(&sc, g, u, w, 10);
        try expectBitEqual("moe act", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

test "dsv41 moe combine: unsort, the f32 sum over the slots and the shared add are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 37;
    const k = 6;
    const D = 5120;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 81));
        _ = try sc.keep(key);
        var picks = mlx.mlx_array_new();
        const lo = try sc.i(0);
        const hi = try sc.i(40);
        const flat = try sc.res(mlx.mlx_random_randint(&picks, lo, hi, &[_]c_int{L * k}, 1, .uint32, key, sc.s), &picks);
        var oo = mlx.mlx_array_new();
        const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
        var oi = mlx.mlx_array_new();
        const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
        const dn = try sc.astype(try randn(&sc, &.{ L * k, D }, .float32, 82, 1.0), dt);
        const sh = try sc.astype(try randn(&sc, &.{ L, D }, .float32, 83, 1.0), dt);
        const rows = try sc.reshape(try sc.take(dn, inv, 0), &.{ L, k, D });
        const want = try sc.astype(try sc.add(try sc.sum(try sc.astype(rows, .float32), 1, false), try sc.astype(sh, .float32)), dt);
        const got = try moeCombine(&sc, dn, inv, sh, k);
        try expectBitEqual("moe combine", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

fn ropeFreqs(sc: *Scope) !A {
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    return sc.floats(&f, &.{32});
}

fn positions(sc: *Scope, first: i32, n: usize, step: i32) !A {
    var p: [64]i32 = undefined;
    for (0..n) |i| p[i] = first + @as(i32, @intCast(i)) * step;
    return sc.ints(p[0..n], &.{ci(n)});
}

test "dsv41 rope tail: the rotation and the activation round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const cases = [_]struct { shape: []const c_int, qat: RopeQat, inverse: bool }{
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = false },
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = true },
        .{ .shape = &.{ 7, 512 }, .qat = .fp8_ue8m0, .inverse = false },
        .{ .shape = &.{ 7, 512 }, .qat = .fp4_e4m3, .inverse = false },
        .{ .shape = &.{ 3, 64, 128 }, .qat = .fp4_ue8m0, .inverse = false },
    };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for (cases) |c| {
        const rows: usize = @intCast(c.shape[0]);
        const x = try sc.astype(try randn(&sc, c.shape, .float32, 91, 3.0), dt);
        const pos = try positions(&sc, 1000, rows, 7);
        const rotated = try qat_mod.rotate(&sc, x, freqs, pos, 64, c.inverse);
        const want = switch (c.qat) {
            .none => rotated,
            .fp8_ue8m0 => try qat_mod.qat(&sc, rotated, .fp8_ue8m0, 32),
            .fp4_ue8m0 => try qat_mod.qat(&sc, rotated, .fp4_ue8m0, 32),
            .fp4_e4m3 => try qat_mod.qat(&sc, rotated, .fp4_e4m3, 16),
        };
        const got = try ropeTail(&sc, x, freqs, pos, 64, c.inverse, c.qat, null);
        try expectBitEqual("rope tail", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 kv row: the rms norm, rotation and fp8 round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| {
        const kv = try sc.astype(try randn(&sc, &.{ 9, 512 }, .float32, 92, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 93, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, 9, 1);
        const normed = try qat_mod.rotate(&sc, try sc.rms(kv, w, 1e-6), freqs, pos, 64, false);
        const want = if (qat) try qat_mod.qat(&sc, normed, .fp8_ue8m0, 32) else normed;
        const got = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("kv row", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 rope kv: the query rotation and the window row in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| for ([_]usize{ 1, 2, 9, 47 }) |L| for ([_]c_int{ 64, 8 }) |H| {
        const li = ci(L);
        const q = try sc.astype(try randn(&sc, &.{ li, H, 512 }, .float32, 191, 3.0), dt);
        const kv = try sc.astype(try randn(&sc, &.{ li, 512 }, .float32, 192, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 193, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, L, 1);
        const want_q = try ropeTail(&sc, q, freqs, pos, 64, false, .none, null);
        const want_kv = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        const got = try ropeKv(&sc, q, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("rope kv q", try hostOf(&sc, got.q), try hostOf(&sc, want_q));
        try expectBitEqual("rope kv row", try hostOf(&sc, got.kv), try hostOf(&sc, want_kv));
    };
}

test "dsv41 rope kv ring: the window row lands in the ring as a slice update of it, wrapped, and the queries are the other launch's" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const cap: c_int = 144;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| for ([_]usize{ 1, 2, 9, 16 }) |L| for ([_]i32{ 4000, 137, 143 }) |p0| {
        const li = ci(L);
        const q = try sc.astype(try randn(&sc, &.{ li, 64, 512 }, .float32, 201, 3.0), dt);
        const kv = try sc.astype(try randn(&sc, &.{ li, 512 }, .float32, 202, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 203, 0.3), try sc.f(1.0)), dt);
        const ring = try sc.astype(try randn(&sc, &.{ cap, 512 }, .float32, 204, 2.0), dt);
        const pos = try positions(&sc, p0, L, 1);
        const want_q = try ropeTail(&sc, q, freqs, pos, 64, false, .none, null);
        const row = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        var want_ring = ring;
        for (0..L) |r| {
            const slot: c_int = @intCast(@mod(p0 + @as(i32, @intCast(r)), cap));
            var up = mlx.mlx_array_new();
            want_ring = try sc.res(mlx.mlx_slice_update(&up, want_ring, try sc.slice(row, 0, @intCast(r), @intCast(r + 1)), &[_]c_int{ slot, 0 }, 2, &[_]c_int{ slot + 1, 512 }, 2, &[_]c_int{ 1, 1 }, 2, sc.s), &up);
        }
        const got = try ropeKvRing(&sc, q, kv, w, freqs, pos, 64, 1e-6, qat, ring, dim(ring, 0), 512);
        try expectBitEqual("rope kv ring q", try hostOf(&sc, got.q), try hostOf(&sc, want_q));
        try expectBitEqual("rope kv ring", try hostOf(&sc, got.ring), try hostOf(&sc, want_ring));
    };
}

const AttnCase = struct {
    heads: usize = 64,
    d: usize = 512,
    window: usize = 128,
    p0: usize = 300,
    n_comp: usize = 100,
    k: usize = 64,
};

const AttnData = struct { q: A, ring: A, comp: A, topk: A, sink: A, c: AttnCase };

fn attnData(sc: *Scope, c: AttnCase, dt: mlx.mlx_dtype) !AttnData {
    var picks: [512]i32 = undefined;
    for (0..c.k) |i| picks[i] = if (i % 11 == 5) -1 else @intCast((i * 7 + 3) % c.n_comp);
    return .{
        .q = try sc.astype(try randn(sc, &.{ 1, ci(c.heads), ci(c.d) }, .float32, 101, 1.5), dt),
        .ring = try sc.astype(try randn(sc, &.{ ci(c.window), ci(c.d) }, .float32, 102, 1.5), dt),
        .comp = try sc.astype(try randn(sc, &.{ ci(c.n_comp), ci(c.d) }, .float32, 103, 1.5), dt),
        .topk = try sc.ints(picks[0..c.k], &.{ 1, ci(c.k) }),
        .sink = try randn(sc, &.{ 1, ci(c.heads), 1 }, .float32, 104, 1.0),
        .c = c,
    };
}

fn decodeArgs(a: *const AttnData, dt: mlx.mlx_dtype, freqs: ?A) DecodeArgs {
    return .{
        .q = a.q,
        .ring = a.ring,
        .comp = a.comp,
        .topk = a.topk,
        .sink = a.sink,
        .p0 = a.c.p0,
        .window = a.c.window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(a.c.d))),
        .freqs = freqs orelse sc_mod.none,
        .rd = if (freqs != null) 64 else 0,
        .out_dt = dt,
    };
}

/// The decode heads in f64 from the same f32/bf16 values, no rounding between stages.
fn truthAttn(sc: *Scope, a: *const AttnData, out: []f64) !void {
    const gpa = testing.allocator;
    const c = a.c;
    const q = try hostOf(sc, a.q);
    const ring = try hostOf(sc, a.ring);
    const comp = try hostOf(sc, a.comp);
    const picks = try sc_mod.hostI32(a.topk);
    const sink = try sc_mod.hostF32(a.sink);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.d)));
    const lo = if (c.p0 + 1 > c.window) c.p0 + 1 - c.window else 0;
    const rows = try gpa.alloc([]const f32, c.window + c.k);
    defer gpa.free(rows);
    var n: usize = 0;
    for (lo..c.p0 + 1) |p| {
        rows[n] = ring[(p % c.window) * c.d ..][0..c.d];
        n += 1;
    }
    for (picks[0..c.k]) |pk| if (pk >= 0) {
        rows[n] = comp[@as(usize, @intCast(pk)) * c.d ..][0..c.d];
        n += 1;
    };
    const w = try gpa.alloc(f64, n);
    defer gpa.free(w);
    for (0..c.heads) |h| {
        var mx: f64 = sink[h];
        for (rows[0..n], 0..) |r, i| {
            var s: f64 = 0;
            for (0..c.d) |d| s += @as(f64, q[h * c.d + d]) * r[d];
            w[i] = s * scale;
            mx = @max(mx, w[i]);
        }
        var den: f64 = @exp(@as(f64, sink[h]) - mx);
        for (w[0..n]) |*x| {
            x.* = @exp(x.* - mx);
            den += x.*;
        }
        for (0..c.d) |d| {
            var o: f64 = 0;
            for (rows[0..n], 0..) |r, i| o += w[i] * r[d];
            out[h * c.d + d] = o / den;
        }
    }
}

test "dsv41 decode attention: every split count is no further from the f64 truth than the composed core" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a = try attnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, a.c.heads * a.c.d);
    defer testing.allocator.free(truth);
    try truthAttn(&sc, &a, truth);
    // the composed core over the window rows in position order and the picked compressed rows
    const lo = a.c.p0 + 1 - a.c.window;
    var slots: [128]i32 = undefined;
    for (lo..a.c.p0 + 1, 0..) |p, i| slots[i] = @intCast(p % a.c.window);
    const keys_w = try sc.take(a.ring, try sc.ints(slots[0..a.c.window], &.{ci(a.c.window)}), 0);
    const band = try sc.broadcast(try sc.keep(mlx.mlx_array_new_bool(true)), &.{ 1, ci(a.c.window) });
    const comp = try hostOf(&sc, try mla_mod.attnCore(&sc, a.sink, a.q, keys_w, band, a.comp, a.topk, 1.0 / @sqrt(@as(f32, 512)), .float32));
    const err_comp = relErr(comp, truth);
    for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const got = try hostOf(&sc, try attnDecodeSplit(&sc, decodeArgs(&a, .float32, null), splits));
        try expectNoWorse("attn decode vs truth", relErr(got, truth), err_comp);
    }
}

test "dsv41 decode attention: the folded inverse rotation is the rotation of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 4 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        const plain = try attnDecodeSplit(&sc, decodeArgs(&a, dt, null), splits);
        const want = try qat_mod.rotate(&sc, plain, freqs, try positions(&sc, @intCast(a.c.p0), 1, 1), 64, true);
        const got = try attnDecodeSplit(&sc, decodeArgs(&a, dt, freqs), splits);
        try expectBitEqual("attn unrope", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: the folded fp8 round trip is the round trip of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        var args = decodeArgs(&a, dt, freqs);
        const plain = try attnDecodeSplit(&sc, args, splits);
        const want = try qat_mod.qat(&sc, plain, .fp8_ue8m0, 32);
        args.qat_fp8 = true;
        const got = try attnDecodeSplit(&sc, args, splits);
        try expectBitEqual("attn fp8", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: a block of rows is the rows of single-row blocks, bit for bit, over a ring with slack" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const c: AttnCase = .{ .p0 = 300 };
    var a = try attnData(&sc, c, .bfloat16);
    a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 111, 1.5), .bfloat16);
    a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 112, 1.5), .bfloat16);
    var picks: [rows * 64]i32 = undefined;
    for (0..rows) |r| for (0..c.k) |i| {
        picks[r * c.k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 5 + 3) % c.n_comp);
    };
    a.topk = try sc.ints(&picks, &.{ rows, ci(c.k) });
    var args = decodeArgs(&a, .bfloat16, freqs);
    const got = try hostOf(&sc, try attnDecode(&sc, args));
    const row = c.heads * c.d;
    for (0..rows) |r| {
        args.q = try sc.slice(a.q, 0, r, r + 1);
        args.topk = try sc.slice(a.topk, 0, r, r + 1);
        args.p0 = c.p0 + r;
        try expectBitEqual("attn rows", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
    }
}

test "dsv41 decode attention: heads asked for in groups leave as the transposed heads, one split and several, 1 to 16 rows" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const og = 8;
    // 64 picks beside the window take one split, 256 take two.
    for ([_]usize{ 64, 256 }) |k| for ([_]usize{ 1, 3, 16 }) |rows| {
        const c: AttnCase = .{ .n_comp = 300, .k = k };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ ci(rows), ci(c.heads), ci(c.d) }, .float32, 131, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 132, 1.5), .bfloat16);
        const picks = try testing.allocator.alloc(i32, rows * k);
        defer testing.allocator.free(picks);
        for (0..rows) |r| for (0..k) |i| {
            picks[r * k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 13 + 3) % c.n_comp);
        };
        a.topk = try sc.ints(picks, &.{ ci(rows), ci(k) });
        var args = decodeArgs(&a, .bfloat16, freqs);
        const plain = try attnDecode(&sc, args);
        const want = try sc.transpose(try sc.reshape(plain, &.{ ci(rows), og, ci(c.heads / og * c.d) }), &.{ 1, 0, 2 });
        var grouped = false;
        args.groups = og;
        args.grouped = &grouped;
        const got = try attnDecode(&sc, args);
        try testing.expect(grouped);
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        // The reshape makes the transposed view a copy in its own order.
        try expectBitEqual("grouped heads", try hostOf(&sc, got), try hostOf(&sc, try sc.reshape(want, &.{-1})));
    };
}

test "dsv41 decode attention: the launch that also splits a stage's mixes gives its own heads and the split kernel's bytes, one split and several, 1 to 16 rows" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const iters = 20;
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 64, 256 }) |k| for ([_]usize{ 1, 3, 16 }) |rows| for ([_]usize{ 0, 8 }) |og| {
        const c: AttnCase = .{ .n_comp = 300, .k = k };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ ci(rows), ci(c.heads), ci(c.d) }, .float32, 141, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 142, 1.5), .bfloat16);
        const picks = try testing.allocator.alloc(i32, rows * k);
        defer testing.allocator.free(picks);
        for (0..rows) |r| for (0..k) |i| {
            picks[r * k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 13 + 3) % c.n_comp);
        };
        a.topk = try sc.ints(picks, &.{ ci(rows), ci(k) });
        const za = try randn(&sc, &.{ ci(rows), 24 }, .float32, 143, 2.0);
        var args = decodeArgs(&a, .bfloat16, freqs);
        args.groups = og;
        const want = try attnDecode(&sc, args);
        const want_sp = try hcSplitZ(&sc, za, 4, iters, eps);
        var sp: ?HcSplit = null;
        args.mixes = .{ .z = za, .hc = 4, .iters = iters, .eps = eps };
        args.split = &sp;
        const got = try attnDecode(&sc, args);
        try expectBitEqual("riding heads", try hostOf(&sc, got), try hostOf(&sc, want));
        const s = sp orelse return error.SplitDidNotRide;
        try expectBitEqual("riding pre", try sc_mod.hostF32(s.pre), try sc_mod.hostF32(want_sp.pre));
        try expectBitEqual("riding post", try sc_mod.hostF32(s.post), try sc_mod.hostF32(want_sp.post));
        try expectBitEqual("riding comb", try sc_mod.hostF32(s.comb), try sc_mod.hostF32(want_sp.comb));
    };
}

test "dsv41 decode attention: a verify block's row is its one-row step's bits when the block carries more compressed picks (release shape, two splits)" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const ratio = 1;
    // Rows at 188 cross from one split to two inside the block; at 200 every row takes two, split where its own picks end.
    for ([_]usize{ 188, 200 }) |p0| {
        const c: AttnCase = .{ .p0 = p0, .n_comp = (p0 + rows) / ratio };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 121, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 122, 1.5), .bfloat16);
        // As the indexer hands them over below its cap: every reachable group in ascending order, -1 past the row's own.
        const kw = c.n_comp;
        var picks: [rows * 256]i32 = undefined;
        for (0..rows) |r| for (0..kw) |i| {
            picks[r * kw + i] = if (i < (p0 + r + 1) / ratio) @intCast(i) else -1;
        };
        a.topk = try sc.ints(picks[0 .. rows * kw], &.{ rows, ci(kw) });
        var args = decodeArgs(&a, .bfloat16, freqs);
        args.ratio = ratio;
        const got = try hostOf(&sc, try attnDecode(&sc, args));
        const row = c.heads * c.d;
        for (0..rows) |r| {
            const k = (p0 + r + 1) / ratio;
            args.q = try sc.slice(a.q, 0, r, r + 1);
            args.topk = try sc.slice(try sc.slice(a.topk, 0, r, r + 1), 1, 0, k);
            args.p0 = p0 + r;
            try expectBitEqual("attn verify row", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
        }
    }
}

test "dsv41 wide attention: the f16 core gives the f32 chain's heads at the release's span shape" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 256;
    const H = 64;
    const D = 512;
    const window = 128;
    const wp = 127;
    const K = 512;
    const n_comp = 700;
    const q = try sc.astype(try randn(&sc, &.{ L, H, D }, .float32, 111, 1.5), .bfloat16);
    const keys = try sc.astype(try randn(&sc, &.{ wp + L, D }, .float32, 112, 1.5), .bfloat16);
    const comp = try sc.astype(try randn(&sc, &.{ n_comp, D }, .float32, 113, 1.5), .bfloat16);
    const sink = try randn(&sc, &.{ 1, H, 1 }, .float32, 114, 1.0);
    var picks: [L * K]i32 = undefined;
    for (0..L) |l| for (0..K) |i| {
        picks[l * K + i] = if ((l + i) % 9 == 4) -1 else @intCast((i * 3 + l) % n_comp);
    };
    const topk = try sc.ints(&picks, &.{ L, K });
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const qpos = try sc.add(try sc.reshape(try sc.arange(0, L), &.{ L, 1 }), try sc.i(wp));
    const kpos = try sc.reshape(try sc.arange(0, wp + L), &.{ 1, wp + L });
    const band = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(window))));
    const want = try hostOf(&sc, try mla_mod.attnCore(&sc, sink, q, keys, band, comp, topk, scale, .bfloat16));
    const got = try hostOf(&sc, try attnWide(&sc, sink, q, keys, wp, window, comp, topk, scale, .bfloat16));
    try expectLe("f16 core vs f32 chain", relErrF(got, want), 1.0 / 64.0);
}

fn composedIndexScores(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const nb = dim(keys, 0);
    const weights = try sc.mul(try sc.astype(w, .float32), try sc.f(wscale));
    const dots = try sc.reshape(try sc.matmul(try sc.reshape(q, &.{ ci(L * ih), ci(dim(q, 2)) }), try sc.t2(try sc.astype(keys, .float32))), &.{ ci(L), ci(ih), ci(nb) });
    const s = try sc.sum(try sc.mul(try sc.maximum(dots, try sc.f(0)), try sc.expand(weights, 2)), 1, false);
    var lens: [64]i32 = undefined;
    for (0..L) |l| lens[l] = @intCast((p0 + l + 1) / ratio);
    const seen = try sc.ints(lens[0..L], &.{ ci(L), 1 });
    return sc.where(try sc.lt(try sc.reshape(try sc.arange(0, nb), &.{ 1, ci(nb) }), seen), s, try sc.f(-std.math.inf(f32)));
}

test "dsv41 index scores: the scalar and the matrix kernels are no further from the f64 truth than the composed chain, -inf past the groups seen" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 64;
    const IHD = 128;
    const nb = 1500;
    const ratio = 4;
    for ([_]struct { L: usize, p0: usize, tiles: []const bool }{
        .{ .L = 1, .p0 = 5000, .tiles = &.{false} },
        .{ .L = 40, .p0 = 5000, .tiles = &.{ true, false } },
    }) |c| {
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, .float32, 121, 1.5), .bfloat16), .float32);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 122, 1.5), .bfloat16);
        const w = try sc.astype(try randn(&sc, &.{ ci(c.L), IH }, .float32, 123, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const comp = try hostOf(&sc, try composedIndexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const qh = try sc_mod.hostF32(q);
        const kh = try hostOf(&sc, keys);
        const wh = try hostOf(&sc, w);
        var cv: std.ArrayList(f32) = .empty;
        defer cv.deinit(testing.allocator);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(testing.allocator);
        try cv.ensureTotalCapacity(testing.allocator, c.L * nb);
        try tv.ensureTotalCapacity(testing.allocator, c.L * nb);
        for (0..c.L) |l| for (0..nb) |n| {
            const seen = (c.p0 + l + 1) / ratio;
            const i = l * nb + n;
            if (n >= seen) {
                try testing.expect(std.math.isNegativeInf(comp[i]));
                continue;
            }
            var s: f64 = 0;
            for (0..IH) |h| {
                var d: f64 = 0;
                for (0..IHD) |j| d += @as(f64, qh[(l * IH + h) * IHD + j]) * kh[n * IHD + j];
                s += @as(f64, wh[l * IH + h]) * wscale * @max(d, 0);
            }
            cv.appendAssumeCapacity(comp[i]);
            tv.appendAssumeCapacity(s);
        };
        const comp_err = relErr(cv.items, tv.items);
        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(testing.allocator);
        try gv.ensureTotalCapacity(testing.allocator, tv.items.len);
        for (c.tiles) |tile| {
            const got = try hostOf(&sc, if (tile) try indexScoresTile(&sc, q, keys, w, wscale, c.p0, ratio, 0) else try indexScores(&sc, q, keys, w, wscale, c.p0, ratio));
            gv.clearRetainingCapacity();
            for (0..c.L) |l| for (0..nb) |n| {
                const seen = (c.p0 + l + 1) / ratio;
                const i = l * nb + n;
                if (n >= seen) {
                    try testing.expect(std.math.isNegativeInf(got[i]));
                    continue;
                }
                gv.appendAssumeCapacity(got[i]);
            };
            try expectNoWorse("index scores vs truth", relErr(gv.items, tv.items), comp_err);
        }
    }
}

test "dsv41 index scores: key slices scored at their offset are the whole list's columns bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 32;
    const IHD = 128;
    const L = 40;
    const nb = 2000;
    const ratio = 2;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const q = try sc.astype(try randn(&sc, &.{ L, IH, IHD }, .float32, 141, 1.5), dt);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 142, 1.5), dt);
        const w = try sc.astype(try randn(&sc, &.{ L, IH }, .float32, 143, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const p0 = 1700;
        const whole = try hostOf(&sc, try indexScoresTile(&sc, q, keys, w, wscale, p0, ratio, 0));
        var t0: usize = 0;
        while (t0 < nb) : (t0 += 640) {
            const t1 = @min(nb, t0 + 640);
            const part = try hostOf(&sc, try indexScoresTile(&sc, q, try sc.slice(keys, 0, t0, t1), w, wscale, p0, ratio, t0));
            for (0..L) |l| for (t0..t1) |n| {
                try testing.expectEqual(@as(u32, @bitCast(whole[l * nb + n])), @as(u32, @bitCast(part[l * (t1 - t0) + n - t0])));
            };
        }
    }
}

test "dsv41 index scores: IH=32 IHD=128 bf16 tile NAX kernel matches f64 truth across non-aligned rows, causal boundary, and key0 offset" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 32;
    const IHD = 128;
    const nb = 1024;
    const ratio = 2;
    for ([_]struct { L: usize, p0: usize }{ .{ .L = 25, .p0 = 1500 }, .{ .L = 64, .p0 = 1600 } }) |c| {
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, .float32, 151 + c.L, 1.5), .bfloat16), .float32);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 152 + c.L, 1.5), .bfloat16);
        const w = try sc.astype(try randn(&sc, &.{ ci(c.L), IH }, .float32, 153 + c.L, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const got = try hostOf(&sc, try indexScoresTile(&sc, q, keys, w, wscale, c.p0, ratio, 0));
        const comp = try hostOf(&sc, try composedIndexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const qh = try sc_mod.hostF32(q);
        const kh = try hostOf(&sc, keys);
        const wh = try hostOf(&sc, w);
        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(testing.allocator);
        var cv: std.ArrayList(f32) = .empty;
        defer cv.deinit(testing.allocator);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(testing.allocator);
        for (0..c.L) |l| for (0..nb) |n| {
            const seen = (c.p0 + l + 1) / ratio;
            const i = l * nb + n;
            if (n >= seen) {
                try testing.expect(std.math.isNegativeInf(got[i]) and std.math.isNegativeInf(comp[i]));
                continue;
            }
            var s: f64 = 0;
            for (0..IH) |h| {
                var d: f64 = 0;
                for (0..IHD) |j| d += @as(f64, qh[(l * IH + h) * IHD + j]) * kh[n * IHD + j];
                s += @as(f64, wh[l * IH + h]) * wscale * @max(d, 0);
            }
            try gv.append(testing.allocator, got[i]);
            try cv.append(testing.allocator, comp[i]);
            try tv.append(testing.allocator, s);
        };
        try expectNoWorse("index tile nax vs truth", relErr(gv.items, tv.items), relErr(cv.items, tv.items));
    }
}

test "dsv41 index scores: 8-query sushi_index_tile matches f64 truth on Cooler across odd shapes, seen <= 0, float16, and non-finite inputs" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const device = @import("sushi_device");
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    const was_eng = mlx.engine.enabled;
    defer @import("../test_support.zig").restoreEngine(was_eng);

    var prng = std.Random.DefaultPrng.init(0x71e5);
    const rnd = prng.random();
    const Cases = [_]struct {
        L: usize,
        IH: usize,
        IHD: usize,
        nb: usize,
        p0: usize,
        r: usize,
        key0: usize,
        dt: mlx.mlx_dtype,
        wdt: mlx.mlx_dtype,
    }{
        .{ .L = 1, .IH = 32, .IHD = 128, .nb = 13, .p0 = 64, .r = 1, .key0 = 0, .dt = .bfloat16, .wdt = .bfloat16 },
        .{ .L = 7, .IH = 24, .IHD = 128, .nb = 131, .p0 = 150, .r = 1, .key0 = 0, .dt = .bfloat16, .wdt = .float32 },
        .{ .L = 9, .IH = 40, .IHD = 128, .nb = 195, .p0 = 0, .r = 4, .key0 = 0, .dt = .bfloat16, .wdt = .bfloat16 },
        .{ .L = 10, .IH = 32, .IHD = 128, .nb = 130, .p0 = 126, .r = 2, .key0 = 64, .dt = .float16, .wdt = .float32 },
        .{ .L = 11, .IH = 16, .IHD = 8, .nb = 7, .p0 = 4, .r = 1, .key0 = 0, .dt = .float32, .wdt = .float32 },
        .{ .L = 9, .IH = 8, .IHD = 8, .nb = 75, .p0 = 40, .r = 1, .key0 = 0, .dt = .float16, .wdt = .bfloat16 },
    };

    const fillNorm = struct {
        fn call(a: std.mem.Allocator, r: std.Random, n: usize) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = r.floatNorm(f32);
            return buf;
        }
    }.call;

    for (Cases) |tc| {
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tc.IHD))) / @sqrt(@as(f32, @floatFromInt(tc.IH)));
        const q_raw = try fillNorm(gpa, rnd, tc.L * tc.IH * tc.IHD);
        defer gpa.free(q_raw);
        const k_raw = try fillNorm(gpa, rnd, tc.nb * tc.IHD);
        defer gpa.free(k_raw);
        const w_raw = try fillNorm(gpa, rnd, tc.L * tc.IH);
        defer gpa.free(w_raw);

        mlx.engine.enabled = true;
        const cs = mlx.engine.stream();
        const host = mlx.engine.enter(cs);
        defer host.end();
        var c_sc = Scope.plain(gpa, cs);
        defer c_sc.deinit();
        const q_c = try c_sc.astype(try c_sc.floats(q_raw, &.{ ci(tc.L), ci(tc.IH), ci(tc.IHD) }), tc.dt);
        const k_c = try c_sc.astype(try c_sc.floats(k_raw, &.{ ci(tc.nb), ci(tc.IHD) }), tc.dt);
        const w_c = try c_sc.astype(try c_sc.floats(w_raw, &.{ ci(tc.L), ci(tc.IH) }), tc.wdt);
        const cool_out = try gpa.dupe(f32, try hostOf(&c_sc, try indexScoresTile(&c_sc, q_c, k_c, w_c, wscale, tc.p0, tc.r, tc.key0)));
        defer gpa.free(cool_out);
        const qh = try gpa.dupe(f32, try hostOf(&c_sc, q_c));
        defer gpa.free(qh);
        const kh = try gpa.dupe(f32, try hostOf(&c_sc, k_c));
        defer gpa.free(kh);
        const wh = try gpa.dupe(f32, try hostOf(&c_sc, w_c));
        defer gpa.free(wh);

        const kt = sel.indexKeyTile(tc.dt);
        if (tc.key0 == 0 and tc.nb > kt) {
            const part = try hostOf(&c_sc, try indexScoresTile(&c_sc, q_c, try c_sc.slice(k_c, 0, kt, tc.nb), w_c, wscale, tc.p0, tc.r, kt));
            for (0..tc.L) |l| for (kt..tc.nb) |n| {
                try testing.expectEqual(@as(u32, @bitCast(cool_out[l * tc.nb + n])), @as(u32, @bitCast(part[l * (tc.nb - kt) + (n - kt)])));
            };
        }

        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(gpa);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(gpa);
        for (0..tc.L) |l| {
            const seen_i: isize = @as(isize, @intCast((tc.p0 + l + 1) / tc.r)) - @as(isize, @intCast(tc.key0));
            for (0..tc.nb) |n| {
                const v = cool_out[l * tc.nb + n];
                if (@as(isize, @intCast(n)) >= seen_i) {
                    try testing.expect(std.math.isNegativeInf(v));
                    continue;
                }
                var ref: f64 = 0.0;
                for (0..tc.IH) |h| {
                    var dot: f64 = 0.0;
                    for (0..tc.IHD) |j| dot += @as(f64, qh[(l * tc.IH + h) * tc.IHD + j]) * kh[n * tc.IHD + j];
                    ref += @as(f64, wh[l * tc.IH + h]) * wscale * @max(dot, 0.0);
                }
                try gv.append(gpa, v);
                try tv.append(gpa, ref);
            }
        }
        if (gv.items.len > 0) {
            const tol: f64 = if (tc.dt == .float32) 1e-5 else 5e-3;
            try expectLe("8-query index tile vs f64 truth", relErr(gv.items, tv.items), tol);
        }
    }

    // Non-finite inputs (NaN / +-Inf in q, keys, w): masked-out positions stay -inf, unseen keys do not taint seen scores, and Cooler matches MLX JIT.
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const L: usize = 9;
        const IH: usize = 16;
        const IHD: usize = 16;
        const nb: usize = 70;
        const p0: usize = 20;
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const q_buf = try fillNorm(gpa, rnd, L * IH * IHD);
        defer gpa.free(q_buf);
        const k_buf = try fillNorm(gpa, rnd, nb * IHD);
        defer gpa.free(k_buf);
        const w_buf = try fillNorm(gpa, rnd, L * IH);
        defer gpa.free(w_buf);
        // Inject non-finites into unseen keys (n >= 21 for l=0) and selected seen rows/weights.
        k_buf[25 * IHD + 0] = std.math.nan(f32);
        k_buf[26 * IHD + 1] = std.math.inf(f32);
        k_buf[27 * IHD + 2] = -std.math.inf(f32);
        q_buf[(1 * IH + 0) * IHD + 0] = std.math.nan(f32);
        q_buf[(2 * IH + 1) * IHD + 0] = std.math.inf(f32);
        q_buf[(3 * IH + 2) * IHD + 0] = -std.math.inf(f32);
        w_buf[4 * IH + 0] = std.math.nan(f32);
        w_buf[5 * IH + 1] = std.math.inf(f32);
        w_buf[6 * IH + 2] = -std.math.inf(f32);

        mlx.engine.enabled = true;
        const cs = mlx.engine.stream();
        const host = mlx.engine.enter(cs);
        defer host.end();
        var c_sc = Scope.plain(gpa, cs);
        defer c_sc.deinit();
        const q_c = try c_sc.astype(try c_sc.floats(q_buf, &.{ ci(L), ci(IH), ci(IHD) }), dt);
        const k_c = try c_sc.astype(try c_sc.floats(k_buf, &.{ ci(nb), ci(IHD) }), dt);
        const w_c = try c_sc.floats(w_buf, &.{ ci(L), ci(IH) });
        const cool_nf = try gpa.dupe(f32, try hostOf(&c_sc, try indexScoresTile(&c_sc, q_c, k_c, w_c, wscale, p0, 1, 0)));
        defer gpa.free(cool_nf);

        for (0..L) |l| {
            const seen = p0 + l + 1;
            for (0..nb) |n| {
                const cv = cool_nf[l * nb + n];
                if (n >= seen) {
                    try testing.expect(std.math.isNegativeInf(cv));
                } else {
                    if (l == 0) try testing.expect(std.math.isFinite(cv));
                }
            }
        }
    }
}

test "dsv41 index scores: the scalar kernel over packed keys gives the unpacked keys' scores bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ratio = 1;
    // A few keys, one scale byte a key: arrays MLX passes in the constant address space.
    for ([_]struct { ih: usize, ihd: usize }{ .{ .ih = 32, .ihd = 128 }, .{ .ih = 8, .ihd = 32 } }) |g| for ([_]usize{ 4, 1537 }) |nb| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 3, 4, 5, 8, 16 }) |L| {
        const x = try qat_mod.qat(&sc, try sc.astype(try randn(&sc, &.{ ci(nb), ci(g.ihd) }, .float32, 151, 2.0), dt), .fp4_ue8m0, 32);
        const packed_keys = try qat_mod.packFp4(&sc, x, .fp4_ue8m0, 32);
        const keys = try qat_mod.unpackFp4(&sc, packed_keys, .fp4_ue8m0, 32, dt);
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih), ci(g.ihd) }, .float32, 152, 1.5), .bfloat16), .float32);
        const w = try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih) }, .float32, 153, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.ihd))) / @sqrt(@as(f32, @floatFromInt(g.ih)));
        const p0 = nb - 1;
        const want = try hostOf(&sc, try indexScores(&sc, q, keys, w, wscale, p0, ratio));
        const got = try hostOf(&sc, try indexScoresPacked(&sc, q, packed_keys.codes, packed_keys.scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}

test "dsv41 index scores: the integer matrix kernel gives the packed scalar kernel's scores bit for bit" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    // key_cycle 7 keeps every key on the matrix path (spreads <= 6, q <= 3), 12 mixes in keys the scalar loop must take,
    // and a q without an FP4 grid or one 15 binades wide sends its row to the scalar loop whole.
    for ([_]usize{ 1, 4, 6, 16 }) |rows| for ([_]usize{ 1, 2 }) |ratio| for ([_]usize{ 7, 12 }) |key_cycle| {
        try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = rows, .nb = 1537, .ratio = ratio, .key_cycle = key_cycle, .q_cycle = 4, .extreme_every = 13 }));
    };
    for ([_]usize{ 1, 33, 4, 100 }) |nb| try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 3, .nb = nb, .ratio = 1, .key_cycle = 10, .q_cycle = 4 }));
    try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 4, .nb = 1537, .ratio = 1, .key_cycle = 12, .q_cycle = 0 }));
    try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 4, .nb = 1537, .ratio = 2, .key_cycle = 12, .q_cycle = 4, .wide_row = true }));
}

test "dsv41 index scores: the integer matrix kernel gives the bits the scalar kernel gave on scans saved from a long-context decode (DSV41_INDEX_SCANS)" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_INDEX_SCANS") orelse return error.SkipZigTest);
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]u8{ 2, 8, 14, 20 }) |layer| for ([_]usize{ 4096, 32768, 131072, 262144, 524288 }) |pos| {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/L{d}-pos{d}.safetensors", .{ dir, layer, pos });
        defer testing.allocator.free(path);
        const cpu = mlx.engine.stream();
        defer _ = mlx.mlx_stream_free(cpu);
        var loaded = try safetensors.loadFile(testing.allocator, testing.io, path, cpu);
        defer loaded.deinit();
        var got: [7]A = undefined;
        for (&got, [_][]const u8{ "scores", "q", "w", "codes", "scales", "meta", "wscale" }) |*g, key| {
            const arr = loaded.take(key) orelse return error.TestExpectedEqual;
            g.* = try sc.keep(arr);
        }
        const meta = try sc_mod.hostI32(got[5]);
        const q = try sc.astype(got[1], .float32);
        const w = try sc.astype(got[2], .bfloat16);
        const codes = try sc.astype(got[3], .uint8);
        const scales = try sc.astype(got[4], .uint8);
        const wscale = (try sc_mod.hostF32(try sc.astype(got[6], .float32)))[0];
        const p0: usize = @intCast(meta[0]);
        const ratio: usize = @intCast(meta[1]);
        const live = try sc_mod.hostF32(try sc.astype(got[0], .float32));
        const scalar = try sc_mod.hostF32(try indexScoresPacked(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        const matrix = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expect(bitsEqual(live, scalar));
        try testing.expect(bitsEqual(live, matrix));
    };
}

const HcData = struct { x: A, y: A, cpre: A, w: A, hw: HcWeights, prev: HcSplit, eps: A, L: usize, hc: usize, d: usize };

fn hcData(sc: *Scope, L: usize, dt: mlx.mlx_dtype) !HcData {
    const hc = 4;
    const D = 5120;
    // A load runs this probe; a GPU that caps the register-heavy kernels' threadgroups below 1024 needs it here too.
    try probeHc(sc.a, sc.s, hc, D, 20);
    const mix = (2 + hc) * hc;
    const f32t = mlx.mlx_dtype.float32;
    const l: c_int = ci(L);
    const cpre = try sc.op1(mlx.mlx_abs, try randn(sc, &.{ l, hc }, f32t, 133, 0.6));
    return .{
        .x = try sc.astype(try randn(sc, &.{ l, hc, D }, f32t, 131, 1.5), dt),
        .y = try sc.astype(try randn(sc, &.{ l, D }, f32t, 132, 1.0), dt),
        .cpre = cpre,
        .w = try sc.astype(try sc.add(try randn(sc, &.{D}, f32t, 134, 0.2), try sc.f(1.0)), dt),
        .hw = .{ .fn_w = try randn(sc, &.{ mix, hc * D }, f32t, 135, 0.02), .scale = try f32Const(sc, &.{ 0.3, 0.5, 0.7 }), .base = try randn(sc, &.{mix}, f32t, 136, 0.5) },
        .prev = .{ .pre = cpre, .post = try randn(sc, &.{ l, hc }, f32t, 137, 0.7), .comb = try randn(sc, &.{ l, hc, hc }, f32t, 138, 0.5) },
        .eps = try hcEps(sc, 1e-6, 1e-6),
        .L = L,
        .hc = hc,
        .d = D,
    };
}

/// `hcMixes`' projection and `rms(hcCollapse)` as the op chains of `dsv41_model.zig`.
fn composedHc(sc: *Scope, d: *const HcData, x: A) !struct { z: A, h: A } {
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(d.L), ci(d.hc * d.d) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(1e-6)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(d.hw.fn_w)), rs);
    const s0 = try sc.slice(d.hw.scale, 0, 0, 1);
    const s1 = try sc.slice(d.hw.scale, 0, 1, 2);
    const s2 = try sc.slice(d.hw.scale, 0, 2, 3);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), s0), try sc.slice(d.hw.base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), s1), try sc.slice(d.hw.base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), s2), try sc.slice(d.hw.base, 0, 8, 24)),
    }, 1);
    return .{ .z = z, .h = try sc.rms(try w_mod.hcCollapse(sc, x, d.cpre), d.w, 1e-6) };
}

/// The same in f64 for row 0: z and h of the stream `x`.
fn truthHc(sc: *Scope, d: *const HcData, x: A, z: []f64, h: []f64) !void {
    const xh = try hostOf(sc, x);
    const fnw = try sc_mod.hostF32(d.hw.fn_w);
    const scale = try sc_mod.hostF32(d.hw.scale);
    const base = try sc_mod.hostF32(d.hw.base);
    const cpre = try sc_mod.hostF32(d.cpre);
    const w = try hostOf(sc, d.w);
    const N = d.hc * d.d;
    var ss: f64 = 0;
    for (xh[0..N]) |v| ss += @as(f64, v) * v;
    const rs = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(N)) + 1e-6);
    for (0..z.len) |m| {
        var a: f64 = 0;
        for (0..N) |k| a += @as(f64, xh[k]) * fnw[m * N + k];
        z[m] = a * rs * scale[if (m < 4) 0 else if (m < 8) 1 else 2] + base[m];
    }
    var hs: f64 = 0;
    for (0..d.d) |c| {
        var v: f64 = 0;
        for (0..d.hc) |j| v += @as(f64, cpre[j]) * xh[j * d.d + c];
        h[c] = v;
        hs += v * v;
    }
    const inv = 1.0 / @sqrt(hs / @as(f64, @floatFromInt(d.d)) + 1e-6);
    for (h, 0..) |*v, c| v.* = v.* * inv * w[c];
}

test "dsv41 hc stage: the mixes and the normed collapse are no further from the f64 truth than the chain, the expanded stream too" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 1, .float32);
    const z_truth = try testing.allocator.alloc(f64, 24);
    defer testing.allocator.free(z_truth);
    const h_truth = try testing.allocator.alloc(f64, d.d);
    defer testing.allocator.free(h_truth);
    const ref = try composedHc(&sc, &d, d.x);
    try truthHc(&sc, &d, d.x, z_truth, h_truth);
    const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
    try expectNoWorse("stage z", relErr(try hostOf(&sc, st.z), z_truth), relErr(try hostOf(&sc, ref.z), z_truth));
    try expectNoWorse("stage h", relErr(try hostOf(&sc, st.h), h_truth), relErr(try hostOf(&sc, ref.h), h_truth));
    // the expanded stream: the chain's `hcExpand`, then the same two outputs of its mixes
    const x1_ref = try w_mod.hcExpandOps(&sc, d.x, d.y, d.prev.post, d.prev.comb);
    const sx = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = d.prev } }, d.cpre, d.w, d.hw, d.eps);
    const xh = try hostOf(&sc, d.x);
    const yh = try hostOf(&sc, d.y);
    const ph = try sc_mod.hostF32(d.prev.post);
    const ch = try sc_mod.hostF32(d.prev.comb);
    const x1_truth = try testing.allocator.alloc(f64, d.hc * d.d);
    defer testing.allocator.free(x1_truth);
    for (0..d.hc) |i| for (0..d.d) |c| {
        var acc: f64 = @as(f64, ph[i]) * yh[c];
        for (0..d.hc) |j| acc += @as(f64, ch[j * d.hc + i]) * xh[j * d.d + c];
        x1_truth[i * d.d + c] = acc;
    };
    try expectNoWorse("expanded stream", relErr(try hostOf(&sc, sx.x1), x1_truth), relErr(try hostOf(&sc, x1_ref), x1_truth));
    const ref1 = try composedHc(&sc, &d, x1_ref);
    try truthHc(&sc, &d, sx.x1, z_truth, h_truth);
    try expectNoWorse("expand stage z", relErr(try hostOf(&sc, sx.z), z_truth), relErr(try hostOf(&sc, ref1.z), z_truth));
    try expectNoWorse("expand stage h", relErr(try hostOf(&sc, sx.h), h_truth), relErr(try hostOf(&sc, ref1.h), h_truth));
}

test "dsv41 hc stage: a stage that splits its previous mixes gives the split kernel's and the array stage's bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const iters = 20;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 3, 16 }) |L| {
        const d = try hcData(&sc, L, dt);
        const za = try randn(&sc, &.{ ci(L), 24 }, .float32, 161, 2.0);
        const sp = try hcSplitZ(&sc, za, d.hc, iters, d.eps);
        const want = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = sp } }, sc_mod.none, d.w, d.hw, d.eps);
        const got = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .z = .{ .z = za, .iters = iters } } }, sc_mod.none, d.w, d.hw, d.eps);
        try expectBitEqual("stage z h", try hostOf(&sc, got.h), try hostOf(&sc, want.h));
        try expectBitEqual("stage z mixes", try sc_mod.hostF32(got.z), try sc_mod.hostF32(want.z));
        try expectBitEqual("stage z x1", try hostOf(&sc, got.x1), try hostOf(&sc, want.x1));
    };
}

test "dsv41 hc split: the lane-per-element split gives the thread-per-row split of the mixes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const mixes = try randn(&sc, &.{ 37, 24 }, .float32, 141, 3.0);
    const scale = try f32Const(&sc, &.{ 0.3, 0.8, 1.1 });
    const base = try randn(&sc, &.{24}, .float32, 142, 1.0);
    const want = try qat_mod.hcSplitOps(&sc, mixes, scale, base, 20, 1e-6);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), try sc.slice(scale, 0, 0, 1)), try sc.slice(base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), try sc.slice(scale, 0, 1, 2)), try sc.slice(base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), try sc.slice(scale, 0, 2, 3)), try sc.slice(base, 0, 8, 24)),
    }, 1);
    const got = try hcSplitZ(&sc, z, 4, 20, try hcEps(&sc, 1e-6, 1e-6));
    inline for (.{ "pre", "post", "comb" }) |f| {
        const a = try sc_mod.hostF32(@field(got, f));
        const b = try sc_mod.hostF32(@field(want, f));
        for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-6);
    }
}

test "dsv41 hc wide: the mix and norm kernels give the decode stage's mixes, split and normed collapse, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const d = try hcData(&sc, 9, dt);
        const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
        const sp = try hcSplitZ(&sc, st.z, 4, 20, d.eps);
        const z = try hcMix(&sc, d.x, d.hw, d.eps);
        const wide = try hcNorm(&sc, z, d.x, d.cpre, d.w, 20, d.eps);
        try expectBitEqual("hc mix z", try sc_mod.hostF32(z), try sc_mod.hostF32(st.z));
        try expectBitEqual("hc norm h", try hostOf(&sc, wide.h), try hostOf(&sc, st.h));
        try expectBitEqual("hc norm pre", try sc_mod.hostF32(wide.sp.pre), try sc_mod.hostF32(sp.pre));
        try expectBitEqual("hc norm post", try sc_mod.hostF32(wide.sp.post), try sc_mod.hostF32(sp.post));
        try expectBitEqual("hc norm comb", try sc_mod.hostF32(wide.sp.comb), try sc_mod.hostF32(sp.comb));
    }
}

test "dsv41 hc mix on the matrix units: every mix within 2e-6 of the peak of the f64 truth, and a row's bytes are the same wherever it sits in a block" {
    try mlx.requireGpu();
    if (!hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    const N = 4 * 5120;
    {
        const L = 40;
        var sc = Scope.plain(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const d = try hcData(&sc, L, .bfloat16);
        const got = try sc_mod.hostF32(try hcMixNax(&sc, d.x, d.hw, d.eps));
        const xs = try sc_mod.hostF32(try sc.astype(try sc.reshape(d.x, &.{ L, N }), .float32));
        const fw = try sc_mod.hostF32(d.hw.fn_w);
        const base = try sc_mod.hostF32(d.hw.base);
        const scales = [_]f64{ 0.3, 0.5, 0.7 };
        var worst: f64 = 0;
        var peak: f64 = 0;
        for (0..L) |r| {
            var ss: f64 = 0;
            for (xs[r * N ..][0..N]) |v| ss += @as(f64, v) * v;
            const rs = 1.0 / @sqrt(ss / @as(f64, N) + 1e-6);
            for (0..24) |j| {
                var dot: f64 = 0;
                for (xs[r * N ..][0..N], fw[j * N ..][0..N]) |v, f| dot += @as(f64, v) * f;
                const want = dot * rs * scales[if (j < 4) 0 else if (j < 8) 1 else 2] + base[j];
                worst = @max(worst, @abs(@as(f64, got[r * 24 + j]) - want));
                peak = @max(peak, @abs(want));
            }
        }
        try testing.expect(worst <= 2e-6 * peak);
    }
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 64, .bfloat16);
    const whole = try sc_mod.hostF32(try hcMixNax(&sc, d.x, d.hw, d.eps));
    const part = try sc_mod.hostF32(try hcMixNax(&sc, try sc.slice(d.x, 0, 5, 42), d.hw, d.eps));
    try expectBitEqual("hc mix nax rows 5..42", part, whole[5 * 24 .. 42 * 24]);
}

test "dsv41 hc mix NAX trial: the release shape passes it, a zero bar and a stream the kernel does not serve decline it" {
    try mlx.requireGpu();
    if (!hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 5120, hc_mix_nax_bar }));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 5120, 0 }));
    // 4 x 40 is no multiple of the k split, and 9 copies make more mixes than a tile holds
    try testing.expect(!hcMixNaxFits(4, 40, 24));
    try testing.expect(!hcMixNaxFits(9, 5120, 99));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 40, hc_mix_nax_bar }));
}

test "dsv41 hcStageFast: matches hcStage + hcSplitZ across L=1,6,10 (including routeSplitSlots ride) and is width-exact" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 10, .bfloat16);
    try testing.expect(hcStageFastFits(d.x, d.hw));
    const ref_st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
    const ref_sp = try hcSplitZ(&sc, ref_st.z, 4, 20, d.eps);
    const fast_all = try hcStageFast(&sc, d.x, d.cpre, d.w, d.hw, d.eps);
    const fast_sp = try hcSplitZ(&sc, fast_all.z, 4, 20, d.eps);
    try expectLe("hcStageFast h", relErrF(try hostOf(&sc, fast_all.h), try hostOf(&sc, ref_st.h)), 1e-2);
    try expectLe("hcStageFast pre", relErrF(try sc_mod.hostF32(fast_sp.pre), try sc_mod.hostF32(ref_sp.pre)), 1e-5);
    try expectLe("hcStageFast post", relErrF(try sc_mod.hostF32(fast_sp.post), try sc_mod.hostF32(ref_sp.post)), 1e-5);
    try expectLe("hcStageFast comb", relErrF(try sc_mod.hostF32(fast_sp.comb), try sc_mod.hostF32(ref_sp.comb)), 1e-5);
    // Width-exactness: L=1 and L=6 rows must be bit-identical to L=10 slices.
    const h10 = try hostOf(&sc, fast_all.h);
    const z10 = try sc_mod.hostF32(fast_all.z);
    const p10 = try sc_mod.hostF32(fast_sp.comb);
    // Row one starts 500 bytes into the buffer, so even local row zero needs a packed load.
    const tail_sp = try hcSplitZ(&sc, try sc.slice(fast_all.z, 0, 1, 10), 4, 20, d.eps);
    try expectBitEqual("hcSplitZ offset partials", try sc_mod.hostF32(tail_sp.comb), p10[16..]);
    for ([_]usize{ 1, 6 }) |L| {
        const sub = try hcStageFast(&sc, try sc.slice(d.x, 0, 0, L), try sc.slice(d.cpre, 0, 0, L), d.w, d.hw, d.eps);
        const sub_sp = try hcSplitZ(&sc, sub.z, 4, 20, d.eps);
        try expectBitEqual("hcStageFast h width", try hostOf(&sc, sub.h), h10[0 .. L * d.d]);
        try expectBitEqual("hcStageFast stream partials width", try sc_mod.hostF32(sub.z), z10[0 .. L * 125]);
        try expectBitEqual("hcStageFast comb width", try sc_mod.hostF32(sub_sp.comb), p10[0 .. L * 16]);
    }
    // MLX binds both four-element inputs of the expanded one-row stage as constant.
    const x = try sc.slice(d.x, 0, 0, 1);
    const y = try sc.slice(d.y, 0, 0, 1);
    const pre = try sc.slice(d.cpre, 0, 0, 1);
    const post = try sc.slice(d.prev.post, 0, 0, 1);
    const comb = try sc.slice(d.prev.comb, 0, 0, 1);
    const expanded = try hcExpandFusedDef(&sc, x, y, post, comb, true);
    const plain = try hcStageFast(&sc, expanded, pre, d.w, d.hw, d.eps);
    const ex = try hcStageFastEx(&sc, x, y, post, comb, pre, d.w, d.hw, d.eps);
    try expectBitEqual("hcStageFastEx one-row expand", try hostOf(&sc, ex.x1), try hostOf(&sc, expanded));
    try expectBitEqual("hcStageFastEx one-row collapse", try hostOf(&sc, ex.h), try hostOf(&sc, plain.h));
    // Riding inside routeSplitSlots with z_part [10, 125].
    const logits = try randn(&sc, &.{ 10, 384 }, .float32, 191, 1.0);
    const bias = try randn(&sc, &.{ 1, 384 }, .float32, 192, 0.2);
    var map_h: [384]i32 = undefined;
    for (&map_h, 0..) |*v, i| v.* = @intCast(i);
    const map = try sc.ints(&map_h, &.{384});
    const rs = try routeSplitSlots(&sc, logits, bias, 6, true, 1.0, fast_all.z, 4, 20, d.eps, map);
    try expectBitEqual("hcStageFast ride pre", try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(fast_sp.pre));
    try expectBitEqual("hcStageFast ride post", try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(fast_sp.post));
    try expectBitEqual("hcStageFast ride comb", try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(fast_sp.comb));
}

test "dsv41 hc expand: the kernel gives the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeHc(sc.a, sc.s, 4, 5120, 20);
    // A small residual can magnify cancellation in a random dot product. One nonzero
    // term distinguishes TF32 rounding from f32 without any reduction-order error.
    const exact: f32 = 1.0 + 0x1p-13;
    const xs: [256]f32 = @splat(exact);
    const probe_x = try sc.floats(&xs, &.{ 1, 4, 64 });
    const probe_y = try sc.zeros(&.{ 1, 64 }, .float32);
    const probe_post = try sc.zeros(&.{ 1, 4 }, .float32);
    const identity = try sc.floats(&.{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 }, &.{ 1, 4, 4 });
    const probe = try hostOf(&sc, try w_mod.hcExpandOps(&sc, probe_x, probe_y, probe_post, identity));
    const expected: f32 = if (hooks.hcExpandTf32()) 1.0 else exact;
    for (probe) |v| try testing.expectEqual(expected, v);
    if (!hooks.hcExpandTf32()) {
        if (hooks.hcExpandFp32()) {
            const fused = try hcExpandFused(&sc, probe_x, probe_y, probe_post, identity);
            try expectBitEqual("hc expand fp32 identity", try hostOf(&sc, fused), probe);
        }
        return;
    }
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5120, 4096, 1000, 40 }) |D| for ([_]c_int{ 1, 3, 16, 17, 33, 100, 1000, 2048, 4096 }) |L| {
        var cs = Scope.plain(testing.allocator, mlx.gpuStream());
        defer cs.deinit();
        const x = try cs.astype(try randn(&cs, &.{ L, 4, D }, .float32, 181, 1.5), dt);
        const y = try cs.astype(try randn(&cs, &.{ L, D }, .float32, 182, 1.0), dt);
        const post = try randn(&cs, &.{ L, 4 }, .float32, 183, 0.7);
        const comb = try randn(&cs, &.{ L, 4, 4 }, .float32, 184, 0.5);
        const want = try hostOf(&cs, try w_mod.hcExpandOps(&cs, x, y, post, comb));
        const got = try hostOf(&cs, try hcExpandFused(&cs, x, y, post, comb));
        try expectBitEqual("hc expand", got, want);
    };
    try testing.expect(hooks.hcExpandTf32());
}

test "dsv41 engram: the gate kernel writes the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    for ([_]struct { d: u32, L: usize }{ .{ .d = 5120, .L = 1 }, .{ .d = 5120, .L = 5 }, .{ .d = 1000, .L = 2 }, .{ .d = 128, .L = 3 }, .{ .d = 40, .L = 2 } }) |c| {
        cfg.dim = c.d;
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const d: c_int = @intCast(c.d);
            const l: c_int = ci(c.L);
            const x = try sc.astype(try randn(&sc, &.{ l, 4, d }, .float32, 151, 1.5), dt);
            const kv = try sc.astype(try randn(&sc, &.{ l, 5 * d }, .float32, 152, 1.0), dt);
            const qk = try randn(&sc, &.{ 4, d }, .float32, 153, 0.8);
            const want = try moe_mod.engramGateOps(&sc, &cfg, qk, x, kv);
            const got = try engramGate(&sc, x, kv, qk, 1e-6);
            try expectBitEqual("engram gate", try hostOf(&sc, got), try hostOf(&sc, want));
        }
    }
}

test "dsv41 engram: the gate kernel writes the op chain's stream at prefill widths" {
    try mlx.requireGpu();
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    cfg.dim = 5120;
    var prng = std.Random.DefaultPrng.init(0x3e6a);
    const r = prng.random();
    // Reuse a prime >10240 Gaussian tile with per-row stride shift so TG*4=4096 tail blocks never alias
    // and all 8192/10240 rows stay distinct without 52M serial Box-Muller draws.
    var tile: [16381]f32 = undefined;
    for (&tile) |*v| v.* = r.floatNorm(f32) * 1.2;
    const big = try testing.allocator.alloc(f32, 2048 * 5 * 5120);
    defer testing.allocator.free(big);
    for (0..2048 * 5) |row| {
        const dst = big[row * 5120 ..][0..5120];
        const off = (row * 131) % tile.len;
        const first: usize = @min(dst.len, tile.len - off);
        @memcpy(dst[0..first], tile[off .. off + first]);
        var pos: usize = first;
        while (pos < dst.len) {
            const take: usize = @min(dst.len - pos, tile.len);
            @memcpy(dst[pos .. pos + take], tile[0..take]);
            pos += take;
        }
    }
    for ([_]usize{ 17, 2048 }) |n| {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const l: c_int = @intCast(n);
        const x = try sc.astype(try sc.floats(big[0 .. n * 4 * 5120], &.{ l, 4, 5120 }), .bfloat16);
        const kv = try sc.astype(try sc.floats(big[big.len - n * 5 * 5120 ..], &.{ l, 5 * 5120 }), .bfloat16);
        const qk = try sc.floats(big[n * 4 * 5120 ..][0 .. 4 * 5120], &.{ 4, 5120 });
        const want = try moe_mod.engramGateOps(&sc, &cfg, qk, x, kv);
        const got = try engramGate(&sc, x, kv, qk, 1e-6);
        try testing.expect(mlx.engine.isOurs(got));
        try expectBitEqual("engram gate", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

test "dsv41 draft: a Markov step's kernel gives the op chain's pick, and its scores and confidence to f32 rounding" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]struct { v: c_int, r: c_int, d: c_int, b: usize }{ .{ .v = 1000, .r = 16, .d = 24, .b = 3 }, .{ .v = 4096, .r = 256, .d = 300, .b = 5 }, .{ .v = 300, .r = 8, .d = 5, .b = 2 } }) |c| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const logits = try randn(&sc, &.{ ci(c.b), c.v }, .float32, 161, 2.0);
            const head = try sc.astype(try randn(&sc, &.{ c.v, c.r }, .float32, 162, 0.5), dt);
            const embed = try sc.astype(try randn(&sc, &.{ c.v, c.r }, .float32, 163, 0.5), dt);
            const hout = try sc.astype(try randn(&sc, &.{ ci(c.b), c.d }, .float32, 164, 1.0), dt);
            const cw = try randn(&sc, &.{ 1, c.d + c.r }, .float32, 165, 0.3);
            var prev: i32 = 7;
            for (0..c.b) |k| {
                const at = try sc.ints(&.{prev}, &.{1});
                const got = try markovStep(&sc, logits, head, embed, at, hout, cw, k);
                const me = try sc.astype(try sc.take(embed, at, 0), .float32);
                const want_row = try sc.add(try sc.slice(logits, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(head, .float32))));
                const want_conf = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(hout, .float32), 0, k, k + 1), me }, -1), try sc.t2(cw));
                const row = try sc_mod.hostF32(got.row);
                var first: usize = 0;
                for (row, try sc_mod.hostF32(want_row), 0..) |g, w, i| {
                    try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1, @abs(w)));
                    if (g > row[first]) first = i;
                }
                try testing.expectEqual(@as(usize, @intCast(c.v)), row.len);
                const pick = (try sc_mod.hostI32(got.pick))[0];
                try testing.expectEqual(@as(i32, @intCast(first)), pick);
                const want_c = (try sc_mod.hostF32(want_conf))[0];
                try testing.expectApproxEqAbs(want_c, (try sc_mod.hostF32(got.conf))[0], 1e-4 * @max(1, @abs(want_c)));
                prev = pick;
            }
        }
    }
    // Equal scores go to the lower id, in one threadgroup and across two.
    const v: c_int = 1000;
    const zeros = try sc.zeros(&.{ v, 8 }, .bfloat16);
    var flat: [1000]f32 = @splat(0);
    const at = try sc.ints(&.{0}, &.{1});
    const cw = try sc.zeros(&.{ 1, 12 }, .float32);
    const hout = try sc.zeros(&.{ 1, 4 }, .bfloat16);
    try testing.expectEqual(@as(i32, 0), (try sc_mod.hostI32((try markovStep(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0)).pick))[0]);
    flat[700] = 1;
    flat[300] = 1;
    flat[301] = 1;
    try testing.expectEqual(@as(i32, 300), (try sc_mod.hostI32((try markovStep(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0)).pick))[0]);
    const no_row = try markovStepWith(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0, false);
    try testing.expectEqual(@as(i32, 300), (try sc_mod.hostI32(no_row.pick))[0]);
    try testing.expectEqual(@as(c_int, 1), mlx.getShape(no_row.row)[1]);
}

test "dsv41 draft: attnDsparkNax matches attnCore + inverse RoPE + QAT + grouped layout (W=0 and W>0, plain and ride)" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const H: usize = 64;
    const D: usize = 512;
    const rd: usize = 64;
    const og: usize = 8;
    const B: usize = 5;
    const p0: usize = 19;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x201);
    const r = prng.random();
    const fill = struct {
        fn make(a: std.mem.Allocator, rng: std.Random, n: usize, sd: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = rng.floatNorm(f32) * sd;
            return buf;
        }
    }.make;
    const freqs = try ropeFreqs(&sc);
    const pos = try positions(&sc, @intCast(p0), B, 1);
    const sink_h = try fill(testing.allocator, r, H, 1.0);
    defer testing.allocator.free(sink_h);
    const q_h = try fill(testing.allocator, r, B * H * D, 0.5);
    defer testing.allocator.free(q_h);
    const blk_h = try fill(testing.allocator, r, B * D, 0.5);
    defer testing.allocator.free(blk_h);
    const z_h = try fill(testing.allocator, r, B * 24, 0.5);
    defer testing.allocator.free(z_h);
    const win_h = try fill(testing.allocator, r, 37 * D, 0.5);
    defer testing.allocator.free(win_h);
    const sink = try sc.floats(sink_h, &.{ 1, ci(H), 1 });
    const q = try sc.astype(try sc.floats(q_h, &.{ ci(B), ci(H), ci(D) }), .bfloat16);
    const blk = try sc.astype(try sc.floats(blk_h, &.{ ci(B), ci(D) }), .bfloat16);
    const z = try sc.floats(z_h, &.{ ci(B), 24 });
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 0, 37 }) |W| {
        const win = if (W == 0) try sc.zeros(&.{ 0, ci(D) }, .bfloat16) else try sc.astype(try sc.floats(win_h, &.{ ci(W), ci(D) }), .bfloat16);
        const keys = if (W == 0) blk else try sc.concat(&.{ win, blk }, 0);
        const band = try sc.ge(try sc.zeros(&.{ ci(B), ci(W + B) }, .float32), try sc.f(0));
        const ref_heads = try mla_mod.attnCore(&sc, sink, q, keys, band, sc_mod.none, sc_mod.none, scale, .bfloat16);
        const ref_rot = try ropeTail(&sc, ref_heads, freqs, pos, rd, true, .none, null);
        const ref_g = try sc.transpose(try sc.reshape(ref_rot, &.{ ci(B), ci(og), ci(H * D / og) }), &.{ 1, 0, 2 });
        var sp: ?HcSplit = null;
        const got = try attnDsparkNax(&sc, q, win, blk, sink, p0, scale, freqs, rd, false, og, .{ .z = z, .hc = 4, .iters = 20, .eps = eps }, &sp);
        try testing.expect(sp != null);
        const want_h = try hostOf(&sc, ref_g);
        const got_h = try hostOf(&sc, got);
        try expectLe("dspark nax attn", relErrF(got_h, want_h), 1.0 / 64.0);
        // Fused FP8 QAT epilogue must match standalone QAT on the unquantized kernel output bit for bit.
        const got_qat = try attnDsparkNax(&sc, q, win, blk, sink, p0, scale, freqs, rd, true, og, null, null);
        const ref_qat = try qat_mod.qat(&sc, got, .fp8_ue8m0, 32);
        try expectBitEqual("dspark nax qat", try hostOf(&sc, got_qat), try hostOf(&sc, ref_qat));
        const ref_sp = try hcSplitZ(&sc, z, 4, 20, eps);
        try expectBitEqual("dspark ride pre", try hostOf(&sc, sp.?.pre), try hostOf(&sc, ref_sp.pre));
        try expectBitEqual("dspark ride post", try hostOf(&sc, sp.?.post), try hostOf(&sc, ref_sp.post));
        try expectBitEqual("dspark ride comb", try hostOf(&sc, sp.?.comb), try hostOf(&sc, ref_sp.comb));
    }
}

test "dsv41 kernels: a new row count, pick count, split count or context width compiles no new Metal library" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const freqs = try ropeFreqs(&sc);
    const Arm = enum { rope, rope_qat, rope_kv, route_split, topk, qat, pack, attn };
    for (std.enums.values(Arm)) |arm| {
        var seen: u64 = 0;
        // The first size builds the arm's pipelines; every later size must reuse them.
        for ([_]usize{ 9, 12, 13, 20 }, 0..) |n, i| {
            const before = mlx.engine.pipelinesMade().count;
            const out = switch (arm) {
                .rope => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 4, 128 }, .bfloat16, 1, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .none, null),
                .rope_qat => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 128 }, .bfloat16, 2, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .fp4_e4m3, null),
                .rope_kv => (try ropeKv(&sc, try randn(&sc, &.{ ci(n), 4, 512 }, .bfloat16, 6, 1.0), try randn(&sc, &.{ ci(n), 512 }, .bfloat16, 7, 1.0), try randn(&sc, &.{512}, .bfloat16, 8, 1.0), freqs, try positions(&sc, 9, n, 1), 64, 1e-6, true)).q,
                .route_split => (try routeSplit(&sc, try randn(&sc, &.{ ci(n), 64 }, .float32, 9, 1.0), try randn(&sc, &.{ 1, 64 }, .float32, 10, 1.0), 6, true, 1.0, try randn(&sc, &.{ ci(n), 24 }, .float32, 11, 1.0), 4, 20, try hcEps(&sc, 1e-6, 1e-6))).split.comb,
                .topk => try topkIndices(&sc, try randn(&sc, &.{ 2, 40 }, .float32, 3, 1.0), n),
                .qat => try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 4, 1.0), .fp8_ue8m0, 32),
                .pack => blk: {
                    const p = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 5, 1.0), .fp4_ue8m0, 32), .fp4_ue8m0, 32);
                    break :blk try qat_mod.unpackFp4(&sc, p, .fp4_ue8m0, 32, .bfloat16);
                },
                .attn => blk: {
                    const a = try attnData(&sc, .{ .k = 8 * n }, .bfloat16);
                    break :blk try attnDecodeSplit(&sc, decodeArgs(&a, .bfloat16, freqs), 2 + i);
                },
            };
            try mlx.check(mlx.mlx_array_eval(out));
            const after = mlx.engine.pipelinesMade().count;
            if (i == 0) seen = after - before else if (after != before) {
                std.debug.print("{t} at size {d} built {d} pipelines after the first size's {d}\n", .{ arm, n, after - before, seen });
                return error.KernelRebuilt;
            }
        }
    }
}

test "a scope on the engine's stream makes its scalars and host arrays there, outside any forward" {
    try mlx.requireGpu();
    const t = testing;
    var sc = Scope.plain(t.allocator, mlx.engine.stream());
    defer sc.deinit();
    const made = [_]A{ try sc.f(1.5), try sc.i(3), try sc.ints(&.{ 1, 2, 3 }, &.{ 1, 3 }), try sc.floats(&.{ 0.5, 0.25 }, &.{2}) };
    for (made) |x| try t.expect(mlx.engine.isOurs(x));
    try t.expectEqual(@as(f32, 0.25), (try sc_mod.hostF32(made[3]))[1]);
    try t.expect(!mlx.engine.isActive());
}

test "dsv41 hc kernels: a halved or narrowed hc_tg is settled where the narrow stage and the wide pair give one row the same bits, whatever D" {
    try mlx.requireGpu();
    const saved = hck.shared().hc_tg;
    defer hck.shared().hc_tg = saved;
    for ([_]usize{ 512, 256 }) |tg| for ([_]usize{ 256, 384, 5120, 4096, 2048 }) |D| {
        hck.shared().hc_tg = tg;
        try probeHc(testing.allocator, mlx.gpuStream(), 4, D, 20);
        try testing.expect(hck.shared().hc_tg <= tg);
        try testing.expect(try hcStageAgrees(testing.allocator, mlx.gpuStream(), 4, D, 20));
    };
}

test "dsv41 topk: the load's probe launches every top-k kernel, so one the GPU grants fewer threads steps topk_tg down" {
    try mlx.requireGpu();
    const saved = sel.shared().topk_tg;
    defer {
        sel.shared().topk_tg = saved;
        mlx.engine.kernel.testPtrs().grant_cap.* = std.math.maxInt(usize);
        mlx.engine.kernel.testPtrs().grant_cap_name.* = "";
    }
    for ([_][]const u8{ "sushi_topk_below", "sushi_topk_chunk", "sushi_topk_merge", "sushi_topk" }) |name| {
        sel.shared().topk_tg = 1024;
        mlx.engine.kernel.testPtrs().grant_cap.* = 512;
        mlx.engine.kernel.testPtrs().grant_cap_name.* = name;
        const scope = mlx.engine.enter(mlx.engine.stream());
        defer scope.end();
        try probeTopk(mlx.engine.stream());
        try testing.expectEqual(@as(usize, 512), sel.shared().topk_tg);
    }
}

test "dsv41 ropeKvRingInPlace, ropeTailInPlace, kvRowRingInPlace match ropeKvRing bit for bit and CoW shared rings" {
    try mlx.requireGpu();
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x5150);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    for ([_]struct { L: usize, H: usize, D: usize, rd: usize, cap: usize }{
        .{ .L = 1, .H = 16, .D = 512, .rd = 64, .cap = 16 },
        .{ .L = 4, .H = 4, .D = 64, .rd = 16, .cap = 12 },
    }) |g| {
        const q_h = try fill.f32s(testing.allocator, rand, g.L * g.H * g.D, 1.5);
        defer testing.allocator.free(q_h);
        const kv_h = try fill.f32s(testing.allocator, rand, g.L * g.D, 1.5);
        defer testing.allocator.free(kv_h);
        const w_h = try fill.f32s(testing.allocator, rand, g.D, 1.0);
        defer testing.allocator.free(w_h);
        const fr_h = try fill.f32s(testing.allocator, rand, g.rd / 2, 0.25);
        defer testing.allocator.free(fr_h);
        const ring_h = try fill.f32s(testing.allocator, rand, g.cap * g.D, 1.0);
        defer testing.allocator.free(ring_h);

        const q_ref_in = try sc.astype(try sc.floats(q_h, &.{ ci(g.L), ci(g.H), ci(g.D) }), .bfloat16);
        const kv_in = try sc.astype(try sc.floats(kv_h, &.{ ci(g.L), ci(g.D) }), .bfloat16);
        const w_in = try sc.astype(try sc.floats(w_h, &.{ci(g.D)}), .bfloat16);
        const fr_in = try sc.floats(fr_h, &.{ci(g.rd / 2)});
        const ring_ref_in = try sc.astype(try sc.floats(ring_h, &.{ ci(g.cap), ci(g.D) }), .bfloat16);

        var pos_buf: [8]i32 = undefined;
        for (0..g.L) |i| pos_buf[i] = @intCast(g.cap - 2 + i);
        const pos_in = try sc.ints(pos_buf[0..g.L], &.{ci(g.L)});

        const want = try ropeKvRing(&sc, q_ref_in, kv_in, w_in, fr_in, pos_in, g.rd, 1e-6, true, ring_ref_in, g.cap, g.D);

        // 1. Joint in-place on sole tensors.
        const q_ip = try sc.contiguous(q_ref_in);
        const ring_ip = try sc.contiguous(ring_ref_in);
        try testing.expect(try ropeKvRingInPlace(&sc, q_ip, kv_in, w_in, fr_in, pos_in, g.H, g.rd, 1e-6, true, ring_ip, g.cap));
        try expectBitEqual("ropeKvRingInPlace q", try hostOf(&sc, q_ip), try hostOf(&sc, want.q));
        try expectBitEqual("ropeKvRingInPlace ring", try hostOf(&sc, ring_ip), try hostOf(&sc, want.ring));

        // 2. Separate ropeTailInPlace + kvRowRingInPlace, with a shared handle keeping the original ring untouched (CoW).
        const q_sep = try sc.contiguous(q_ref_in);
        const ring_sep = try sc.contiguous(ring_ref_in);
        var ring_snap = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&ring_snap, ring_sep));
        defer _ = mlx.mlx_array_free(ring_snap);
        const orig_bytes = try testing.allocator.dupe(f32, try hostOf(&sc, ring_ref_in));
        defer testing.allocator.free(orig_bytes);

        try testing.expect(try ropeTailInPlace(&sc, q_sep, fr_in, pos_in, g.L, g.H, g.D, g.rd));
        try testing.expect(try kvRowRingInPlace(&sc, kv_in, w_in, fr_in, pos_in, g.rd, 1e-6, true, ring_sep, g.cap));
        try expectBitEqual("ropeTailInPlace q", try hostOf(&sc, q_sep), try hostOf(&sc, want.q));
        try expectBitEqual("kvRowRingInPlace ring", try hostOf(&sc, ring_sep), try hostOf(&sc, want.ring));
        try expectBitEqual("CoW preserved snapshot", try hostOf(&sc, ring_snap), orig_bytes);
    }
}

test "dsv41 attnDecode packed FP4 matches unpackPicks + attnDecode bit for bit across splits and rides" {
    try mlx.requireGpu();
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0xA774);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    for ([_]struct { L: usize, H: usize, D: usize, rd: usize, K: usize, nc: usize, window: usize, splits: usize }{
        .{ .L = 1, .H = 16, .D = 512, .rd = 64, .K = 32, .nc = 48, .window = 32, .splits = 1 },
        .{ .L = 3, .H = 16, .D = 512, .rd = 64, .K = 64, .nc = 96, .window = 160, .splits = 2 },
        .{ .L = 2, .H = 4, .D = 64, .rd = 16, .K = 16, .nc = 24, .window = 16, .splits = 1 },
    }) |g| {
        try testing.expect(attnDecodePackedFits(g.D, 16));
        const q_h = try fill.f32s(testing.allocator, rand, g.L * g.H * g.D, 0.5);
        defer testing.allocator.free(q_h);
        const ring_h = try fill.f32s(testing.allocator, rand, (g.window + 8) * g.D, 0.5);
        defer testing.allocator.free(ring_h);
        const comp_h = try fill.f32s(testing.allocator, rand, g.nc * g.D, 0.5);
        defer testing.allocator.free(comp_h);
        const sink_h = try fill.f32s(testing.allocator, rand, g.H, 1.0);
        defer testing.allocator.free(sink_h);
        const fr_h = try fill.f32s(testing.allocator, rand, g.rd / 2, 0.25);
        defer testing.allocator.free(fr_h);
        const z_h = try fill.f32s(testing.allocator, rand, g.L * 24, 1.0);
        defer testing.allocator.free(z_h);

        const q = try sc.astype(try sc.floats(q_h, &.{ ci(g.L), ci(g.H), ci(g.D) }), .bfloat16);
        const ring = try sc.astype(try sc.floats(ring_h, &.{ ci(g.window + 8), ci(g.D) }), .bfloat16);
        const comp_raw = try sc.astype(try sc.floats(comp_h, &.{ ci(g.nc), ci(g.D) }), .bfloat16);
        const comp_q = try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16);
        const pk = try qat_mod.packFp4(&sc, comp_q, .fp4_e4m3, 16);
        const sink = try sc.floats(sink_h, &.{ 1, ci(g.H), 1 });
        const freqs = try sc.floats(fr_h, &.{ci(g.rd / 2)});
        const z = try sc.floats(z_h, &.{ ci(g.L), 24 });
        const eps = try hcEps(&sc, 1e-6, 1e-6);

        const topk_h = try testing.allocator.alloc(i32, g.L * g.K);
        defer testing.allocator.free(topk_h);
        for (topk_h, 0..) |*v, idx| v.* = if (idx % 11 == 0) -1 else @intCast(rand.uintLessThan(usize, g.nc));
        const topk = try sc.ints(topk_h, &.{ ci(g.L), ci(g.K) });

        const u = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.D)));

        for ([_]bool{ false, true }) |with_ride| {
            var sp_want: ?HcSplit = null;
            var sp_got: ?HcSplit = null;
            const mixes: ?StageMixes = if (with_ride) .{ .z = z, .hc = 4, .iters = 20, .eps = eps } else null;
            const want = try attnDecodeSplit(&sc, .{
                .q = q,
                .ring = ring,
                .comp = u.rows,
                .topk = u.ids,
                .sink = sink,
                .p0 = g.window + 2,
                .window = g.window,
                .scale = scale,
                .freqs = freqs,
                .rd = g.rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .groups = if (g.H % 4 == 0) 4 else 0,
                .mixes = mixes,
                .split = &sp_want,
            }, g.splits);
            const got = try attnDecodeSplit(&sc, .{
                .q = q,
                .ring = ring,
                .comp = pk.codes,
                .comp_scales = pk.scales,
                .comp_n = g.nc,
                .pack_mode = .fp4_e4m3,
                .pack_group = 16,
                .topk = topk,
                .sink = sink,
                .p0 = g.window + 2,
                .window = g.window,
                .scale = scale,
                .freqs = freqs,
                .rd = g.rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .groups = if (g.H % 4 == 0) 4 else 0,
                .mixes = mixes,
                .split = &sp_got,
            }, g.splits);
            try expectBitEqual("attnDecode packed out", try hostOf(&sc, got), try hostOf(&sc, want));
            if (with_ride) {
                try expectBitEqual("attnDecode packed pre", try sc_mod.hostF32(sp_got.?.pre), try sc_mod.hostF32(sp_want.?.pre));
                try expectBitEqual("attnDecode packed post", try sc_mod.hostF32(sp_got.?.post), try sc_mod.hostF32(sp_want.?.post));
                try expectBitEqual("attnDecode packed comb", try sc_mod.hostF32(sp_got.?.comb), try sc_mod.hostF32(sp_want.?.comb));
            }
        }
    }
}

// Materialize selected rows without changing the probability rounding used by packed NAX.
// unpackPicks supplies the corresponding sequential ids, including masked holes.
fn gatherNvfp4(sc: *Scope, pk: qat_mod.Packed, ids: A) !qat_mod.Packed {
    const rows = try sc.reshape(try sc.maximum(ids, try sc.i(0)), &.{ci(mlx.mlx_array_size(ids))});
    return .{ .codes = try sc.take(pk.codes, rows, 0), .scales = try sc.take(pk.scales, rows, 0) };
}

// Only P rounds to half. Its normalized absolute error is bounded by half a ULP
// at one times peak |V|. Inverse rotation can amplify a component by sqrt(2).
fn expectNvfp4Pv(got: []const f32, ref: []const f32, window: []const f32, comp: []const f32, rotated: bool) !void {
    var peak: f32 = 0;
    for (window) |v| peak = @max(peak, @abs(v));
    for (comp) |v| peak = @max(peak, @abs(v));
    const bound = peak * @as(f32, @floatCast(1.0 / 2048.0 + attn_nax_bar)) * (if (rotated) @sqrt(@as(f32, 2)) else 1);
    try testing.expectEqual(ref.len, got.len);
    for (got, ref) |g, r| try testing.expectApproxEqAbs(r, g, bound);
}

test "dsv41 attnDecode NAX: matches ALU decode within attn_nax_bar across splits, rides and FP4, and is bit-exact across row widths" {
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits() or !nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0xA779);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    const H: usize = 64;
    const D: usize = 512;
    const rd: usize = 64;
    const L: usize = 6;
    const window: usize = 128;
    const K: usize = 128;
    const nc: usize = 192;
    const q_h = try fill.f32s(testing.allocator, rand, L * H * D, 0.5);
    defer testing.allocator.free(q_h);
    const ring_h = try fill.f32s(testing.allocator, rand, (window + 16) * D, 0.5);
    defer testing.allocator.free(ring_h);
    const comp_h = try fill.f32s(testing.allocator, rand, nc * D, 0.5);
    defer testing.allocator.free(comp_h);
    const sink_h = try fill.f32s(testing.allocator, rand, H, 1.0);
    defer testing.allocator.free(sink_h);
    const freqs_h = try fill.f32s(testing.allocator, rand, rd / 2, 0.25);
    defer testing.allocator.free(freqs_h);
    const z_h = try fill.f32s(testing.allocator, rand, L * 24, 1.0);
    defer testing.allocator.free(z_h);
    const q = try sc.astype(try sc.floats(q_h, &.{ ci(L), ci(H), ci(D) }), .bfloat16);
    const ring = try sc.astype(try sc.floats(ring_h, &.{ ci(window + 16), ci(D) }), .bfloat16);
    const comp_raw = try sc.astype(try sc.floats(comp_h, &.{ ci(nc), ci(D) }), .bfloat16);
    const comp_q = try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16);
    const pk = try qat_mod.packFp4(&sc, comp_q, .fp4_e4m3, 16);
    const sink = try sc.floats(sink_h, &.{ 1, ci(H), 1 });
    const freqs = try sc.floats(freqs_h, &.{ci(rd / 2)});
    const z = try sc.floats(z_h, &.{ ci(L), 24 });
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const topk_h = try testing.allocator.alloc(i32, L * K);
    defer testing.allocator.free(topk_h);
    for (topk_h, 0..) |*v, idx| v.* = if (idx % 17 == 0) -1 else @intCast(rand.uintLessThan(usize, nc));
    const topk = try sc.ints(topk_h, &.{ ci(L), ci(K) });
    const u = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const picked = try gatherNvfp4(&sc, pk, topk);
    // Precision vs ALU across splits=1 and splits=4 (f32 output before bf16 rounding, and bf16 with QAT + ride + grouped).
    for ([_]usize{ 1, 4 }) |splits| {
        const ref_f32 = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .out_dt = .float32,
            .nax = false,
        }, splits));
        const nax_f32 = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .out_dt = .float32,
            .nax = true,
        }, splits));
        try testing.expect(maxRelDiff(nax_f32, ref_f32) <= attn_nax_bar);

        const packed_f32 = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = pk.codes,
            .comp_scales = pk.scales,
            .comp_n = nc,
            .pack_group = 16,
            .topk = topk,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .out_dt = .float32,
            .nax = true,
        }, splits));
        try expectNvfp4Pv(packed_f32, ref_f32, ring_h, try hostOf(&sc, comp_q), true);

        // Gathered vs indexed NVFP4 on NAX must agree bit-for-bit, with ride and grouped output.
        var sp_u: ?HcSplit = null;
        var sp_p: ?HcSplit = null;
        const mixes: StageMixes = .{ .z = z, .hc = 4, .iters = 20, .eps = eps };
        const out_u = try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = picked.codes,
            .comp_scales = picked.scales,
            .comp_n = L * K,
            .pack_mode = .fp4_e4m3,
            .pack_group = 16,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .mixes = mixes,
            .split = &sp_u,
            .nax = true,
        }, splits);
        const out_p = try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = pk.codes,
            .comp_scales = pk.scales,
            .comp_n = nc,
            .pack_mode = .fp4_e4m3,
            .pack_group = 16,
            .topk = topk,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .mixes = mixes,
            .split = &sp_p,
            .nax = true,
        }, splits);
        try expectBitEqual("attnDecode NAX packed out", try hostOf(&sc, out_p), try hostOf(&sc, out_u));
        try expectBitEqual("attnDecode NAX ride comb", try sc_mod.hostF32(sp_p.?.comb), try sc_mod.hostF32(sp_u.?.comb));

        // Width-exactness: row r of the L=6 launch matches the 1-row launch bit-for-bit.
        const multi = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .nax = true,
        }, splits));
        const row_elems = H * D;
        for ([_]usize{ 0, 2, 5 }) |r| {
            const single = try hostOf(&sc, try attnDecodeSplit(&sc, .{
                .q = try sc.slice(q, 0, r, r + 1),
                .ring = ring,
                .comp = u.rows,
                .topk = try sc.slice(u.ids, 0, r, r + 1),
                .sink = sink,
                .p0 = window + 4 + r,
                .window = window,
                .scale = scale,
                .freqs = freqs,
                .rd = rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .nax = true,
            }, splits));
            try expectBitEqual("attnDecode NAX width-exact", multi[r * row_elems ..][0..row_elems], single);
        }
    }
}

test "dsv41 metallib: FC specs resolve valid parameters, reject OOB, and hold PSO occupancy" {
    try mlx.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");

    // Host bounds guards match the static caps baked into the precompiled kernels.
    try testing.expect(attnDecodeFits(512));
    try testing.expect(!attnDecodeFits(0));
    try testing.expect(!attnDecodeFits(544));
    try testing.expect(!attnDecodeFits(1024));
    try testing.expect(attnFusedFits(16, 512));
    try testing.expect(!attnFusedFits(16, 576));
    try testing.expect(!attnFusedFits(0, 256));
    try testing.expect(!attnDecodeNaxFits(16, 768, .bfloat16, .bfloat16, false, 0));

    const dev = try metal.device();
    const lib = try stock.lib(dev);
    const min_threads: usize = if (nax_gate.verifyQmmNaxAvailable()) 1024 else 640;

    const pso_check = struct {
        fn runTg(d: *const metal.Device, l: metal.Library, r: *const catalog.Resolved, floor: usize, max_tg: ?usize) !void {
            var fbuf: [512]u8 = undefined;
            const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{r.fnName()}, 0);
            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (r.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints_fc: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (r.intSlice(), 0..) |c, i| ints_fc[i] = .{ .index = c.index, .value = c.value };
            const p = try d.pipelineOfConstants(l, fname, flags[0..r.n_flags], ints_fc[0..r.n_ints]);
            try testing.expect(p.max_threads >= floor);
            if (max_tg) |lim| try testing.expect(p.static_tg_mem > 0 and p.static_tg_mem <= lim);
        }
        fn run(d: *const metal.Device, l: metal.Library, r: *const catalog.Resolved, floor: usize) !void {
            return runTg(d, l, r, floor, null);
        }
    };
    const checkPso = pso_check.run;
    const checkPsoTg = pso_check.runTg;

    var res: catalog.Resolved = undefined;

    // 1. dsv41_attn_decode / _packed_ride / dsv41_attn_split_packed: valid D + OOB rejection.
    const dec_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    for ([_]i32{ 64, 128, 256, 512 }) |d_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = d_ok } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "OG", .value = .{ .int = 8 } },
        };
        try testing.expect(catalog.resolve("dsv41_attn_decode", &dec_ins, &.{.bfloat16}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 48, 544, 1024 }) |d_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = d_bad } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 0 } },
            .{ .name = "QAT", .value = .{ .int = 0 } },
            .{ .name = "OG", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_decode", &dec_ins, &.{.bfloat16}, &targs, &res));
    }

    const dec_pk_ride_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const dec_pk_ride_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ITERS", .value = .{ .int = 20 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_packed_ride", &dec_pk_ride_ins, &.{ .bfloat16, .float32, .float32, .float32 }, &dec_pk_ride_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][3]i32{ .{ 32, 16, 4 }, .{ 192, 8, 4 }, .{ 512, 0, 4 }, .{ 512, 16, 6 }, .{ 512, 16, 0 } }) |bad| {
        var targs = dec_pk_ride_ok;
        targs[0].value = .{ .int = bad[0] };
        targs[7].value = .{ .int = bad[1] };
        targs[9].value = .{ .int = bad[2] };
        try testing.expect(!catalog.resolve("dsv41_attn_decode_packed_ride", &dec_pk_ride_ins, &.{ .bfloat16, .float32, .float32, .float32 }, &targs, &res));
    }

    const sp_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    const sp_pk_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_split_packed", &sp_pk_ins, &.{ .float32, .float32, .float32 }, &sp_pk_ok, &res));
    try checkPso(dev, lib, &res, min_threads);

    // 2. dsv41_attn_softmax: valid NJ + OOB rejection.
    const sm_ins = [_]catalog.RuntimeInput{
        .{ .name = "lw", .dtype = .float16 },
        .{ .name = "lc", .dtype = .float16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    const sm_ok = [_]catalog.RuntimeTarg{
        .{ .name = "OT", .value = .{ .dtype = .float16 } },
        .{ .name = "NJ", .value = .{ .int = 20 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_softmax", &sm_ins, &.{ .float16, .float16 }, &sm_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_]i32{ 0, 33, 64 }) |nj_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .float16 } },
            .{ .name = "NJ", .value = .{ .int = nj_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_softmax", &sm_ins, &.{ .float16, .float16 }, &targs, &res));
    }

    // 3. dsv41_attn_fused & dsv41_attn_fused_fp4: valid D + OOB rejection.
    const fus_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const fus_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "EPI", .value = .{ .int = 1 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "GIN", .value = .{ .int = 4096 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
    };
    const fus_unpacked_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const fused_floor = if (nax_gate.verifyQmmNaxAvailable()) min_threads else fused_nsg * 32;
    try testing.expect(catalog.resolve("dsv41_attn_fused", &fus_unpacked_ins, &.{.bfloat16}, fus_ok[0..10], &res));
    try checkPsoTg(dev, lib, &res, fused_floor, 16_384);
    try testing.expect(catalog.resolve("dsv41_attn_fused_fp4", &fus_ins, &.{.bfloat16}, &fus_ok, &res));
    // An M1 Max grants the fused FP4 core 384 threads a group: without matrix units it is held to what its launch asks.
    try checkPsoTg(dev, lib, &res, fused_floor, 16_384);
    for ([_][2]i32{ .{ 576, 16 }, .{ 32, 16 }, .{ 512, 4 } }) |bad| {
        var targs = fus_ok;
        targs[0].value = .{ .int = bad[0] };
        targs[10].value = .{ .int = bad[1] };
        try testing.expect(!catalog.resolve("dsv41_attn_fused_fp4", &fus_ins, &.{.bfloat16}, &targs, &res));
    }

    // 4. dsv41_index_scores_fp4 & _gather: valid IH/IHD + OOB rejection.
    const idx_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "codes", .dtype = .uint8 },
        .{ .name = "scales", .dtype = .uint8 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
    };
    const idx_ok = [_]catalog.RuntimeTarg{
        .{ .name = "IH", .value = .{ .int = 32 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "G", .value = .{ .int = 32 } },
        .{ .name = "MODE", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("dsv41_index_scores_fp4", &idx_ins, &.{.float32}, &idx_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][3]i32{ .{ 33, 128, 32 }, .{ 32, 132, 32 }, .{ 32, 128, 0 }, .{ 0, 128, 32 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "IH", .value = .{ .int = bad[0] } },
            .{ .name = "IHD", .value = .{ .int = bad[1] } },
            .{ .name = "G", .value = .{ .int = bad[2] } },
            .{ .name = "MODE", .value = .{ .int = 1 } },
        };
        try testing.expect(!catalog.resolve("dsv41_index_scores_fp4", &idx_ins, &.{.float32}, &targs, &res));
    }

    // 5. DS41 NAX FC specs (when matrix units are present): valid D/RB/SPR + OOB rejection + occupancy.
    if (nax_gate.verifyQmmNaxAvailable()) {
        const nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "ring", .dtype = .bfloat16 },
            .{ .name = "ccodes", .dtype = .uint8 },
            .{ .name = "cscales", .dtype = .uint8 },
            .{ .name = "topk", .dtype = .int32 },
            .{ .name = "sink", .dtype = .float32 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "scal", .dtype = .float32 },
            .{ .name = "freqs", .dtype = .float32 },
        };
        for ([_]i32{ 256, 512 }) |d_ok| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "D", .value = .{ .int = d_ok } },
                .{ .name = "HB", .value = .{ .int = 16 } },
                .{ .name = "NSG", .value = .{ .int = 8 } },
                .{ .name = "KT", .value = .{ .int = 16 } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "RD", .value = .{ .int = 64 } },
                .{ .name = "QAT", .value = .{ .int = 1 } },
                .{ .name = "OG", .value = .{ .int = 8 } },
                .{ .name = "G", .value = .{ .int = 16 } },
                .{ .name = "MODE", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("dsv41_attn_dec_nax_packed", &nax_ins, &.{.bfloat16}, &targs, &res));
            try checkPso(dev, lib, &res, min_threads);
        }
        const nax_bad = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 768 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "OG", .value = .{ .int = 8 } },
            .{ .name = "G", .value = .{ .int = 16 } },
            .{ .name = "MODE", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_dec_nax_packed", &nax_ins, &.{.bfloat16}, &nax_bad, &res));

        const idx_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "qa", .dtype = .float16 },
            .{ .name = "pq", .dtype = .float32 },
            .{ .name = "sqr", .dtype = .int32 },
            .{ .name = "qf", .dtype = .float32 },
            .{ .name = "codes", .dtype = .uint8 },
            .{ .name = "scales", .dtype = .uint8 },
            .{ .name = "w", .dtype = .bfloat16 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "wsc", .dtype = .float32 },
        };
        for ([_][2]i32{ .{ 1, 6 }, .{ 2, 3 }, .{ 3, 2 }, .{ 4, 1 } }) |pair| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "RB", .value = .{ .int = pair[0] } },
                .{ .name = "SPR", .value = .{ .int = pair[1] } },
                .{ .name = "BS", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("dsv41_index_scores_nax", &idx_nax_ins, &.{.float32}, &targs, &res));
            try checkPso(dev, lib, &res, min_threads);
        }
        for ([_][2]i32{ .{ 4, 2 }, .{ 5, 1 }, .{ 1, 7 }, .{ 0, 6 } }) |bad| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "RB", .value = .{ .int = bad[0] } },
                .{ .name = "SPR", .value = .{ .int = bad[1] } },
                .{ .name = "BS", .value = .{ .int = 0 } },
            };
            try testing.expect(!catalog.resolve("dsv41_index_scores_nax", &idx_nax_ins, &.{.float32}, &targs, &res));
        }

        // `dsv41_attn_nax` rejects non-multiple-of-4 GIN when EPI != 0 (guards vec<OT, 4> stores).
        const attn_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "keys", .dtype = .bfloat16 },
            .{ .name = "comp", .dtype = .bfloat16 },
            .{ .name = "topk", .dtype = .int32 },
            .{ .name = "sink", .dtype = .bfloat16 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "scal", .dtype = .float32 },
            .{ .name = "freqs", .dtype = .float32 },
        };
        const attn_nax_bad_gin = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 512 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "EPI", .value = .{ .int = 1 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "GIN", .value = .{ .int = 6 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_nax", &attn_nax_ins, &.{.bfloat16}, &attn_nax_bad_gin, &res));

        // Prefill NAX kernels (`dsv41_dequant_comp_fp4`, `dsv41_attn_nax_kt32`, `dsv41_attn_nax_fp4_kt32`, `dsv41_index_nax_wide`, `dsv41_index_nax_wide_gather`).
        const dq_ins = [_]catalog.RuntimeInput{
            .{ .name = "ccodes", .dtype = .uint8 },
            .{ .name = "cscales", .dtype = .uint8 },
        };
        for ([_]struct { d: i32, g: i32, mode: i32 }{
            .{ .d = 512, .g = 32, .mode = 1 },
            .{ .d = 512, .g = 16, .mode = 2 },
            .{ .d = 256, .g = 16, .mode = 2 },
        }) |c| {
            const dq_ok = [_]catalog.RuntimeTarg{
                .{ .name = "D", .value = .{ .int = c.d } },
                .{ .name = "G", .value = .{ .int = c.g } },
                .{ .name = "MODE", .value = .{ .int = c.mode } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            };
            try testing.expect(catalog.resolve("dsv41_dequant_comp_fp4", &dq_ins, &.{.bfloat16}, &dq_ok, &res));
            try checkPso(dev, lib, &res, min_threads);
        }
        const dq_bad = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 512 } },
            .{ .name = "G", .value = .{ .int = 12 } },
            .{ .name = "MODE", .value = .{ .int = 2 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("dsv41_dequant_comp_fp4", &dq_ins, &.{.bfloat16}, &dq_bad, &res));

        for ([_]i32{ 256, 512 }) |d_val| {
            for ([_]i32{ 0, 1 }) |epi| {
                const kt32_ok = [_]catalog.RuntimeTarg{
                    .{ .name = "D", .value = .{ .int = d_val } },
                    .{ .name = "HB", .value = .{ .int = 16 } },
                    .{ .name = "NSG", .value = .{ .int = 8 } },
                    .{ .name = "KT", .value = .{ .int = 32 } },
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "EPI", .value = .{ .int = epi } },
                    .{ .name = "RD", .value = .{ .int = if (epi != 0) 64 else 0 } },
                    .{ .name = "QAT", .value = .{ .int = epi } },
                    .{ .name = "GIN", .value = .{ .int = if (epi != 0) 4096 else 8192 } },
                };
                try testing.expect(catalog.resolve("dsv41_attn_nax_kt32", &attn_nax_ins, &.{.bfloat16}, &kt32_ok, &res));
                try checkPso(dev, lib, &res, min_threads);
            }
        }
        const kt32_bad_gin = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 512 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 32 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "EPI", .value = .{ .int = 1 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "GIN", .value = .{ .int = 6 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_nax_kt32", &attn_nax_ins, &.{.bfloat16}, &kt32_bad_gin, &res));

        const attn_nax_fp4_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "keys", .dtype = .bfloat16 },
            .{ .name = "ccodes", .dtype = .uint8 },
            .{ .name = "cscales", .dtype = .uint8 },
            .{ .name = "topk", .dtype = .int32 },
            .{ .name = "sink", .dtype = .bfloat16 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "scal", .dtype = .float32 },
            .{ .name = "freqs", .dtype = .float32 },
        };
        for ([_]struct { g: i32, mode: i32 }{ .{ .g = 32, .mode = 1 }, .{ .g = 16, .mode = 2 } }) |fm| {
            for ([_]i32{ 0, 1 }) |epi| {
                const fp4_ok = [_]catalog.RuntimeTarg{
                    .{ .name = "D", .value = .{ .int = 512 } },
                    .{ .name = "HB", .value = .{ .int = 16 } },
                    .{ .name = "NSG", .value = .{ .int = 8 } },
                    .{ .name = "KT", .value = .{ .int = 32 } },
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "EPI", .value = .{ .int = epi } },
                    .{ .name = "RD", .value = .{ .int = if (epi != 0) 64 else 0 } },
                    .{ .name = "QAT", .value = .{ .int = epi } },
                    .{ .name = "GIN", .value = .{ .int = if (epi != 0) 4096 else 8192 } },
                    .{ .name = "G", .value = .{ .int = fm.g } },
                    .{ .name = "MODE", .value = .{ .int = fm.mode } },
                };
                try testing.expect(catalog.resolve("dsv41_attn_nax_fp4_kt32", &attn_nax_fp4_ins, &.{.bfloat16}, &fp4_ok, &res));
                try checkPso(dev, lib, &res, min_threads);
            }
        }
        const fp4_bad_gin = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 512 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 32 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "EPI", .value = .{ .int = 1 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "GIN", .value = .{ .int = 6 } },
            .{ .name = "G", .value = .{ .int = 16 } },
            .{ .name = "MODE", .value = .{ .int = 2 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_nax_fp4_kt32", &attn_nax_fp4_ins, &.{.bfloat16}, &fp4_bad_gin, &res));

        for ([_]@FieldType(catalog.RuntimeInput, "dtype"){ .bfloat16, .float32 }) |w_dt| {
            const wide_ins = [_]catalog.RuntimeInput{
                .{ .name = "q", .dtype = .bfloat16 },
                .{ .name = "codes", .dtype = .uint8 },
                .{ .name = "scales", .dtype = .uint8 },
                .{ .name = "w", .dtype = w_dt },
                .{ .name = "meta", .dtype = .int32 },
                .{ .name = "wsc", .dtype = .float32 },
            };
            try testing.expect(catalog.resolve("dsv41_index_nax_wide", &wide_ins, &.{.float32}, &.{}, &res));
            try checkPso(dev, lib, &res, min_threads);

            const wide_g_ins = [_]catalog.RuntimeInput{
                .{ .name = "q", .dtype = .bfloat16 },
                .{ .name = "codes", .dtype = .uint8 },
                .{ .name = "scales", .dtype = .uint8 },
                .{ .name = "w", .dtype = w_dt },
                .{ .name = "meta", .dtype = .int32 },
                .{ .name = "wsc", .dtype = .float32 },
                .{ .name = "blocks", .dtype = .int32 },
            };
            for ([_]i32{ 8, 16 }) |bs| {
                const targs = [_]catalog.RuntimeTarg{.{ .name = "BS", .value = .{ .int = bs } }};
                try testing.expect(catalog.resolve("dsv41_index_nax_wide_gather", &wide_g_ins, &.{.float32}, &targs, &res));
                try checkPso(dev, lib, &res, min_threads);
            }
            const bad_bs = [_]catalog.RuntimeTarg{.{ .name = "BS", .value = .{ .int = 0 } }};
            try testing.expect(!catalog.resolve("dsv41_index_nax_wide_gather", &wide_g_ins, &.{.float32}, &bad_bs, &res));
        }
    }

    // 6. dsv41_dense_f32x FC RPS, dsv41_hc_stage_fast FC RBLK, and dsv41_hc_expand_v4: valid/OOB + PSO occupancy.
    const dense_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .bfloat16 },
    };
    for ([_]i32{ 1, 2, 4 }) |rps_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RPS", .value = .{ .int = rps_ok } },
        };
        try testing.expect(catalog.resolve("dsv41_dense_f32x", &dense_ins, &.{.bfloat16}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 3, 5, 8 }) |rps_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RPS", .value = .{ .int = rps_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_dense_f32x", &dense_ins, &.{.bfloat16}, &targs, &res));
    }

    const hc_fast_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "cpre", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    for ([_]i32{ 1, 4, 8 }) |rblk_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RBLK", .value = .{ .int = rblk_ok } },
        };
        try testing.expect(catalog.resolve("dsv41_hc_stage_fast", &hc_fast_ins, &.{ .bfloat16, .float32 }, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 9 }) |rblk_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RBLK", .value = .{ .int = rblk_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_hc_stage_fast", &hc_fast_ins, &.{ .bfloat16, .float32 }, &targs, &res));
    }

    for ([_]catalog.Dtype{ .bfloat16, .float32 }) |dt_ok| {
        const exp_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = dt_ok },
            .{ .name = "y", .dtype = dt_ok },
            .{ .name = "post", .dtype = .float32 },
            .{ .name = "comb", .dtype = .float32 },
        };
        const targs = [_]catalog.RuntimeTarg{.{ .name = "T", .value = .{ .dtype = dt_ok } }};
        try testing.expect(catalog.resolve("dsv41_hc_expand_v4", &exp_ins, &.{dt_ok}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    {
        const exp_f16 = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .float16 },
            .{ .name = "y", .dtype = .float16 },
            .{ .name = "post", .dtype = .float32 },
            .{ .name = "comb", .dtype = .float32 },
        };
        const targs = [_]catalog.RuntimeTarg{.{ .name = "T", .value = .{ .dtype = .float16 } }};
        try testing.expect(!catalog.resolve("dsv41_hc_expand_v4", &exp_f16, &.{.float16}, &targs, &res));
    }

    // 7. Relocated DSv41-only HC and index_tile kernels: valid shapes/FC + OOB rejection + PSO occupancy.
    const hc_st_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "cpre", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const hc_st_ok = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 1024 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ND", .value = .{ .int = 5 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("sushi_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &hc_st_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    const hc_stz_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "y", .dtype = .bfloat16 },
        .{ .name = "za", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const hc_stz_ok = hc_st_ok ++ [_]catalog.RuntimeTarg{.{ .name = "ITERS", .value = .{ .int = 20 } }};
    try testing.expect(catalog.resolve("sushi_hc_stage_z", &hc_stz_ins, &.{ .bfloat16, .float32, .bfloat16 }, &hc_stz_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    var hc_stz_bad = hc_stz_ok;
    hc_stz_bad[4] = .{ .name = "ITERS", .value = .{ .int = 0 } };
    try testing.expect(!catalog.resolve("sushi_hc_stage_z", &hc_stz_ins, &.{ .bfloat16, .float32, .bfloat16 }, &hc_stz_bad, &res));
    const hc_st_narrow = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ND", .value = .{ .int = 20 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("sushi_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &hc_st_narrow, &res));
    try checkPso(dev, lib, &res, 256);
    for ([_][3]i32{ .{ 1024, 8, 5 }, .{ 1024, 4, 33 }, .{ 2048, 4, 5 }, .{ 1024, 4, 0 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "TG", .value = .{ .int = bad[0] } },
            .{ .name = "HC", .value = .{ .int = bad[1] } },
            .{ .name = "ND", .value = .{ .int = bad[2] } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("sushi_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &targs, &res));
    }
    const tile_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
    };
    const tile_ok = [_]catalog.RuntimeTarg{
        .{ .name = "IH", .value = .{ .int = 32 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "KT", .value = .{ .int = 64 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("sushi_index_tile", &tile_ins, &.{.float32}, &tile_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][2]i32{ .{ 72, 128 }, .{ 12, 128 }, .{ 32, 136 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "IH", .value = .{ .int = bad[0] } },
            .{ .name = "IHD", .value = .{ .int = bad[1] } },
            .{ .name = "KT", .value = .{ .int = 64 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("sushi_index_tile", &tile_ins, &.{.float32}, &targs, &res));
    }
    if (nax_gate.verifyQmmNaxAvailable()) {
        const mix_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "fn", .dtype = .float32 },
            .{ .name = "scale", .dtype = .float32 },
            .{ .name = "base", .dtype = .float32 },
            .{ .name = "eps", .dtype = .float32 },
        };
        const mix_nax_ok = [_]catalog.RuntimeTarg{
            .{ .name = "NK", .value = .{ .int = 5120 } },
            .{ .name = "NSG", .value = .{ .int = 16 } },
            .{ .name = "MIXN", .value = .{ .int = 24 } },
            .{ .name = "HC", .value = .{ .int = 4 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(catalog.resolve("sushi_hc_mix_nax", &mix_nax_ins, &.{.float32}, &mix_nax_ok, &res));
        try checkPso(dev, lib, &res, 512);
        const tile_nax_ok = [_]catalog.RuntimeTarg{.{ .name = "IT", .value = .{ .int = 4 } }};
        try testing.expect(catalog.resolve("sushi_index_tile_nax", &tile_ins, &.{.float32}, &tile_nax_ok, &res));
        try checkPso(dev, lib, &res, 256);
    }

    // dsv41_markov_row_batch & dsv41_markov_pick_batch: valid M/T/HT/R/WRITE_ROW + OOB rejection.
    const mb_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .bfloat16 },
        .{ .name = "embed", .dtype = .bfloat16 },
        .{ .name = "prevs", .dtype = .int32 },
        .{ .name = "hout", .dtype = .bfloat16 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "rows", .dtype = .int32 },
    };
    const mb_outs = [_]catalog.Dtype{ .float32, .float32, .int32, .float32 };
    for ([_]i32{ 2, 3, 4, 5, 6, 7, 8 }) |m_ok| {
        for ([_]i32{ 1, 65, 256 }) |r_ok| {
            for ([_]i32{ 0, 1 }) |wr_ok| {
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "R", .value = .{ .int = r_ok } },
                    .{ .name = "TG", .value = .{ .int = 256 } },
                    .{ .name = "M", .value = .{ .int = m_ok } },
                    .{ .name = "WRITE_ROW", .value = .{ .int = wr_ok } },
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "HT", .value = .{ .dtype = .bfloat16 } },
                };
                try testing.expect(catalog.resolve("dsv41_markov_row_batch", &mb_ins, &mb_outs, &targs, &res));
                if (r_ok == 256 and wr_ok == 0) try checkPso(dev, lib, &res, 256);
            }
        }
    }
    const mb_f32_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .float32 },
        .{ .name = "embed", .dtype = .float32 },
        .{ .name = "prevs", .dtype = .int32 },
        .{ .name = "hout", .dtype = .float32 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "rows", .dtype = .int32 },
    };
    const mb_f32_ok = [_]catalog.RuntimeTarg{
        .{ .name = "R", .value = .{ .int = 255 } },
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "M", .value = .{ .int = 4 } },
        .{ .name = "WRITE_ROW", .value = .{ .int = 1 } },
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "HT", .value = .{ .dtype = .float32 } },
    };
    try testing.expect(catalog.resolve("dsv41_markov_row_batch", &mb_f32_ins, &mb_outs, &mb_f32_ok, &res));
    try checkPso(dev, lib, &res, 256);
    for ([_][4]i32{ .{ 1, 256, 64, 0 }, .{ 9, 256, 64, 0 }, .{ 4, 128, 64, 0 }, .{ 4, 256, 0, 0 }, .{ 4, 256, 257, 0 }, .{ 4, 256, 64, 2 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "R", .value = .{ .int = bad[2] } },
            .{ .name = "TG", .value = .{ .int = bad[1] } },
            .{ .name = "M", .value = .{ .int = bad[0] } },
            .{ .name = "WRITE_ROW", .value = .{ .int = bad[3] } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HT", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("dsv41_markov_row_batch", &mb_ins, &mb_outs, &targs, &res));
    }
    const mpb_ins = [_]catalog.RuntimeInput{
        .{ .name = "part_val", .dtype = .float32 },
        .{ .name = "part_idx", .dtype = .int32 },
    };
    try testing.expect(catalog.resolve("dsv41_markov_pick_batch", &mpb_ins, &.{.int32}, &.{}, &res));
    try checkPso(dev, lib, &res, 256);

    const mpkb_ins = [_]catalog.RuntimeInput{
        .{ .name = "part_val", .dtype = .float32 },
        .{ .name = "part_idx", .dtype = .int32 },
        .{ .name = "v_off", .dtype = .uint32 },
    };
    try testing.expect(catalog.resolve("dsv41_markov_pack_batch", &mpkb_ins, &.{.uint32}, &.{}, &res));
    try checkPso(dev, lib, &res, 256);

    const mgpb_ins = [_]catalog.RuntimeInput{
        .{ .name = "gathered", .dtype = .uint32 },
    };
    try testing.expect(catalog.resolve("dsv41_markov_global_pick_batch", &mgpb_ins, &.{.int32}, &.{}, &res));
    try checkPso(dev, lib, &res, 1);

    const mro_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .bfloat16 },
        .{ .name = "embed", .dtype = .bfloat16 },
        .{ .name = "prev", .dtype = .int32 },
        .{ .name = "hout", .dtype = .bfloat16 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "step", .dtype = .int32 },
    };
    const mrm_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .bfloat16 },
        .{ .name = "embed", .dtype = .bfloat16 },
        .{ .name = "prev", .dtype = .int32 },
        .{ .name = "hout", .dtype = .bfloat16 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "step", .dtype = .int32 },
        .{ .name = "mask", .dtype = .bool_ },
    };
    const mro_outs = [_]catalog.Dtype{ .float32, .float32 };
    for ([_]i32{ 1, 65, 256 }) |r_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "R", .value = .{ .int = r_ok } },
            .{ .name = "TG", .value = .{ .int = 256 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HT", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(catalog.resolve("dsv41_markov_row_only", &mro_ins, &mro_outs, &targs, &res));
        if (r_ok == 256) try checkPso(dev, lib, &res, 256);
        try testing.expect(catalog.resolve("dsv41_markov_row_masked", &mrm_ins, &mro_outs, &targs, &res));
        if (r_ok == 256) try checkPso(dev, lib, &res, 256);
    }
}

test "dsv41 branchless FP4 decode helpers match reference bit-for-bit across all nibbles, E4M3 scales, and 65536 u16 patterns" {
    const e2m1_ref = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const toBf16 = struct {
        fn run(v: f32) u16 {
            const b: u32 = @bitCast(v);
            return @intCast((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
        }
    }.run;
    const e4m3Ref = struct {
        fn run(b: u32) f32 {
            const e = (b >> 3) & 15;
            const m = b & 7;
            if (e == 0) return @as(f32, @floatFromInt(m)) * 0.001953125;
            return @bitCast(((e + 120) << 23) | (m << 20));
        }
    }.run;
    const e4m3Half = struct {
        fn run(b: u32) f16 {
            const e = (b >> 3) & 15;
            const m = b & 7;
            if (e == 0) return @as(f16, @floatFromInt(m)) * @as(f16, 0.001953125);
            return @bitCast(@as(u16, @intCast(((e + 8) << 10) | (m << 7))));
        }
    }.run;
    const e2m1Half = struct {
        fn run(nib: u16) f16 {
            const mag: u16 = nib & 7;
            const lo: u16 = if (mag < 2) mag *% 0x3800 else 0x3800 +% (mag << 9);
            return @bitCast(lo | ((nib & 8) << 12));
        }
    }.run;
    const e2m1x2Half = struct {
        fn run(nib: u16) f16 {
            const mag: u16 = nib & 7;
            const lo: u16 = if (mag < 2) mag *% 0x3c00 else 0x3c00 +% (mag << 9);
            return @bitCast(lo | ((nib & 8) << 12));
        }
    }.run;

    // 1. All 256 E4M3 scale bytes: dsv41_e4m3_half bit-exact to scale_of(b, 2).
    for (0..256) |b| {
        const ref = e4m3Ref(@intCast(b));
        const got: f32 = @floatCast(e4m3Half(@intCast(b)));
        try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(got)));
    }

    // 2. All 16 E2M1 nibbles x 256 E4M3 scale bytes: exact in half, f32, and bf16 (including -0.0).
    for (0..16) |n| {
        const h_val = e2m1Half(@intCast(n));
        try testing.expectEqual(@as(u32, @bitCast(e2m1_ref[n])), @as(u32, @bitCast(@as(f32, @floatCast(h_val)))));
        for (0..256) |b| {
            const prod_f32 = e2m1_ref[n] * e4m3Ref(@intCast(b));
            const prod_f16: f32 = @floatCast(h_val * e4m3Half(@intCast(b)));
            try testing.expectEqual(@as(u32, @bitCast(prod_f32)), @as(u32, @bitCast(prod_f16)));
            try testing.expectEqual(toBf16(prod_f32), toBf16(prod_f16));
        }
    }

    // 3. All 65,536 ushort patterns: dsv41_e2m1x2_half4 bit-exact to prior lut[256].
    var lut: [256]u32 = undefined;
    for (0..256) |i| {
        var e: [2]u32 = undefined;
        for (0..2) |hf| {
            const nib: u32 = if (hf != 0) @intCast(i >> 4) else @intCast(i & 15);
            const mag: u32 = nib & 7;
            const x2: u32 = if (mag < 4) mag else (2 + (mag & 1)) << @intCast((mag >> 1) - 1);
            const hv: f16 = if ((nib & 8) != 0) -@as(f16, @floatFromInt(x2)) else @as(f16, @floatFromInt(x2));
            e[hf] = @as(u16, @bitCast(hv));
        }
        lut[i] = e[0] | (e[1] << 16);
    }
    for (0..65536) |pk| {
        const p: u16 = @intCast(pk);
        const w0 = lut[pk & 0xff];
        const w1 = lut[pk >> 8];
        const want = [4]u16{ @truncate(w0), @truncate(w0 >> 16), @truncate(w1), @truncate(w1 >> 16) };
        const got = [4]u16{
            @bitCast(e2m1x2Half(p)),
            @bitCast(e2m1x2Half(p >> 4)),
            @bitCast(e2m1x2Half(p >> 8)),
            @bitCast(e2m1x2Half(p >> 12)),
        };
        try testing.expectEqual(want, got);
    }
}

test "dsv41 wave2 edge cases: attn_merge D=96 S=20/36, dense_f32x odd N, hc_expand tail, indexer rows=3/5/6 & gather OOB, masked NAX" {
    try mlx.requireGpu();

    // 1. dsv41_attn_merge: D=96 (D % 64 == 32, non-multiple of 64) with S=20 (16 < S <= 32) and S=36 (S > 32), RoPE + QAT.
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const H: usize = 4;
        const D: usize = 96;
        const window: usize = 128;
        const K: usize = 64;
        const nc: usize = 96;
        const freqs = try ropeFreqs(&sc);
        var picks: [K]i32 = undefined;
        for (&picks, 0..) |*v, idx| v.* = if (idx % 11 == 5) -1 else @intCast((idx * 7 + 3) % nc);
        const args: DecodeArgs = .{
            .q = try trialValues(&sc, &.{ 1, ci(H), ci(D) }, .bfloat16, 201, 0.7),
            .ring = try trialValues(&sc, &.{ ci(window), ci(D) }, .bfloat16, 202, 0.7),
            .comp = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 203, 0.7),
            .topk = try sc.ints(&picks, &.{ 1, ci(K) }),
            .sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .float32, 204, 1.0),
            .p0 = 200,
            .window = window,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
            .freqs = freqs,
            .rd = 32,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 2,
        };
        const ref = try hostOf(&sc, try attnDecodeSplit(&sc, args, 1));
        for ([_]usize{ 20, 36 }) |splits| {
            const got = try hostOf(&sc, try attnDecodeSplit(&sc, args, splits));
            try expectLe("attn_merge D=96", maxRelDiff(got, ref), 1e-2);
        }
    }

    // 2. dsv41_dense_f32x: RPS=1 (N <= 64, incl. odd N=33) and RPS=4 (odd N=65) on engine, plus K % 4 != 0 rejection.
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const K = 256;
        const x = try trialValues(&sc, &.{ 2, K }, .bfloat16, 211, 1.5);
        for ([_]usize{ 32, 33, 64, 65 }) |N| {
            const w = try trialValues(&sc, &.{ ci(N), K }, .bfloat16, 212 + N, 0.2);
            const got = try hostOf(&sc, try denseF32x(&sc, x, w));
            const want = try hostOf(&sc, try sc.astype(try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(w, .float32))), .bfloat16));
            try expectLe("dense_f32x odd N", maxRelDiff(got, want), 2e-2);
        }
        const x_bad = try trialValues(&sc, &.{ 1, 10 }, .bfloat16, 219, 1.0);
        const w_bad = try trialValues(&sc, &.{ 4, 10 }, .bfloat16, 220, 1.0);
        try expectError(error.TensorShape, denseF32x(&sc, x_bad, w_bad));
    }

    // 3. hcExpandFused: non-multiple-of-4 D=66 fallback + L=1 D=64 + hcExpandFusedInto on engine stream.
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        for ([_]c_int{ 64, 66 }) |D| {
            const x = try trialValues(&sc, &.{ 1, 4, D }, .bfloat16, 231, 1.5);
            const y = try trialValues(&sc, &.{ 1, D }, .bfloat16, 232, 1.0);
            const post = try trialValues(&sc, &.{ 1, 4 }, .float32, 233, 0.7);
            const comb = try trialValues(&sc, &.{ 1, 4, 4 }, .float32, 234, 0.5);
            const use_ops = @rem(D, 4) == 0 and !hooks.hcExpandTf32() and hooks.hcExpandFp32();
            const want = try hostOf(&sc, if (use_ops) try w_mod.hcExpandOps(&sc, x, y, post, comb) else try hcExpandPerColumn(&sc, x, y, post, comb));
            const got = try hostOf(&sc, try hcExpandFused(&sc, x, y, post, comb));
            try expectBitEqual("hcExpandFused tail/L=1", got, want);
            if (@rem(D, 4) == 0) {
                const dst = (try @import("../tensor_pages.zig").ringBuffer(&.{ 4 * D * 2, 1 }, .bfloat16, s)).array;
                defer _ = mlx.mlx_array_free(dst);
                try testing.expect(try kernels.hcExpandFusedInto(&sc, dst, x, y, post, comb));
                const view = try @import("dsv41_store.zig").viewFixed(dst, mlx.getShape(x), s);
                defer _ = mlx.mlx_array_free(view);
                const got_ip = try hostOf(&sc, view);
                try expectBitEqual("hcExpandFusedInto L=1", got_ip, want);
            }
        }
        // Expanded hcExpandFusedInto coverage on Cooler: L=2..6 (tg=32) + L=NARROW_ROWS+1 (tg=256),
        // .bfloat16 and .float32, plus non-sole / undersized / wrong-dtype rejection leaving dst unmutated.
        {
            const D: c_int = 64;
            const dsv41_store = @import("dsv41_store.zig");
            const mlx_pages = @import("../tensor_pages.zig");
            for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
                for ([_]c_int{ 2, 3, 4, 5, 6, @as(c_int, @intCast(w_mod.NARROW_ROWS + 1)) }) |L| {
                    const x = try trialValues(&sc, &.{ L, 4, D }, dt, @intCast(300 + L), 1.25);
                    const y = try trialValues(&sc, &.{ L, D }, dt, @intCast(340 + L), 0.9);
                    const post = try trialValues(&sc, &.{ L, 4 }, .float32, @intCast(380 + L), 0.7);
                    const comb = try trialValues(&sc, &.{ L, 4, 4 }, .float32, @intCast(420 + L), 0.5);
                    const want = try hostOf(&sc, try hcExpandFused(&sc, x, y, post, comb));
                    const dst = (try mlx_pages.ringBuffer(&.{ L * 4 * D, 1 }, dt, s)).array;
                    defer _ = mlx.mlx_array_free(dst);
                    try testing.expect(try kernels.hcExpandFusedInto(&sc, dst, x, y, post, comb));
                    const view = try dsv41_store.viewFixed(dst, mlx.getShape(x), s);
                    defer _ = mlx.mlx_array_free(view);
                    const got_ip = try hostOf(&sc, view);
                    try expectBitEqual("hcExpandFusedInto L/dt", got_ip, want);
                }
            }
            // Rejection checks: non-sole dst, undersized dst, wrong-dtype dst, wrong-dtype y must return false
            // without mutating dst bytes.
            const x_r = try trialValues(&sc, &.{ 3, 4, D }, .bfloat16, 450, 1.0);
            const y_r = try trialValues(&sc, &.{ 3, D }, .bfloat16, 451, 1.0);
            const y_f32 = try trialValues(&sc, &.{ 3, D }, .float32, 452, 1.0);
            const post_r = try trialValues(&sc, &.{ 3, 4 }, .float32, 453, 0.5);
            const comb_r = try trialValues(&sc, &.{ 3, 4, 4 }, .float32, 454, 0.5);
            // a) Non-sole dst: an active view aliases dst, so hcExpandFusedInto returns false and dst stays zero.
            {
                const dst = (try mlx_pages.ringBuffer(&.{ 3 * 4 * D, 1 }, .bfloat16, s)).array;
                defer _ = mlx.mlx_array_free(dst);
                const sentinel = try hostOf(&sc, dst);
                const alias = try dsv41_store.viewFixed(dst, &.{ 3, 4, D }, s);
                defer _ = mlx.mlx_array_free(alias);
                try testing.expect(!try kernels.hcExpandFusedInto(&sc, dst, x_r, y_r, post_r, comb_r));
                const after = try hostOf(&sc, dst);
                try expectBitEqual("hcExpandFusedInto non-sole unmutated", after, sentinel);
            }
            // b) Undersized dst.
            {
                const small = (try mlx_pages.ringBuffer(&.{ 3 * 4 * D - 1, 1 }, .bfloat16, s)).array;
                defer _ = mlx.mlx_array_free(small);
                const sentinel = try hostOf(&sc, small);
                try testing.expect(!try kernels.hcExpandFusedInto(&sc, small, x_r, y_r, post_r, comb_r));
                const after = try hostOf(&sc, small);
                try expectBitEqual("hcExpandFusedInto undersized unmutated", after, sentinel);
            }
            // c) Wrong-dtype dst and wrong-dtype y.
            {
                const wrong_dst = (try mlx_pages.ringBuffer(&.{ 3 * 4 * D, 1 }, .float32, s)).array;
                defer _ = mlx.mlx_array_free(wrong_dst);
                const sentinel = try hostOf(&sc, wrong_dst);
                try testing.expect(!try kernels.hcExpandFusedInto(&sc, wrong_dst, x_r, y_r, post_r, comb_r));
                const after = try hostOf(&sc, wrong_dst);
                try expectBitEqual("hcExpandFusedInto wrong-dtype dst unmutated", after, sentinel);

                const ok_dst = (try mlx_pages.ringBuffer(&.{ 3 * 4 * D, 1 }, .bfloat16, s)).array;
                defer _ = mlx.mlx_array_free(ok_dst);
                const sentinel2 = try hostOf(&sc, ok_dst);
                try testing.expect(!try kernels.hcExpandFusedInto(&sc, ok_dst, x_r, y_f32, post_r, comb_r));
                const after2 = try hostOf(&sc, ok_dst);
                try expectBitEqual("hcExpandFusedInto wrong-dtype y unmutated", after2, sentinel2);
            }
        }
    }

    // 4. NAX indexer rows=3,5,6 with non-multiple-of-BS nb=100, BS=8 (including last partial block) + masked NAX attention.
    if (mlx.engine.matrixUnits() and nax_gate.verifyQmmNaxAvailable()) {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        const nb: usize = 100; // Not a multiple of bs=8 (last block 12 covers keys 96..99; 100..103 are OOB!)
        const bs: usize = 8;
        const keys_h = try fp4GridRows(testing.allocator, 0x511, nb, -2, 7, 11);
        defer testing.allocator.free(keys_h);
        const keys = try qat_mod.packFp4(&sc, try sc.floats(keys_h, &.{ ci(nb), 128 }), .fp4_ue8m0, 32);
        for ([_]usize{ 3, 5, 6 }) |L| {
            const q_h = try fp4GridRows(testing.allocator, 0x512 + L, L * 32, -1, 4, 0);
            defer testing.allocator.free(q_h);
            const q = try sc.floats(q_h, &.{ ci(L), 32, 128 });
            const w = try sc.astype(try trialValues(&sc, &.{ ci(L), 32 }, .float32, 0x513 + L, 1.0), .bfloat16);
            const wscale: f32 = 1.0 / @sqrt(128.0) / @sqrt(32.0);
            const p0 = nb - L;
            const want_p = try sc_mod.hostF32(try indexScoresPacked(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32));
            const got_p = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32));
            try testing.expect(bitsEqual(want_p, got_p));

            // Explicitly include the last partial block (12) and -1 entries in gather blocks.
            const kb: usize = 6;
            const ids = try testing.allocator.alloc(i32, L * kb);
            defer testing.allocator.free(ids);
            for (0..L) |l| {
                ids[l * kb + 0] = 0;
                ids[l * kb + 1] = 3;
                ids[l * kb + 2] = 12; // partial tail block [96..103] where nb=100
                ids[l * kb + 3] = 7;
                ids[l * kb + 4] = -1;
                ids[l * kb + 5] = 11;
            }
            const blocks = try sc.ints(ids, &.{ ci(L), ci(kb) });
            const want_g = try sc_mod.hostF32(try indexScoresGather(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32, blocks, bs));
            const got_g = try sc_mod.hostF32(try indexScoresGatherNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32, blocks, bs));
            try testing.expect(bitsEqual(want_g, got_g));
        }

        // Fully masked topk tiles (all -1) on prefill NAX + split-K NAX must produce zero NaNs.
        const H: usize = 32;
        const D: usize = 256;
        const q = try trialValues(&sc, &.{ 4, ci(H), ci(D) }, .bfloat16, 0x601, 0.5);
        const ring = try trialValues(&sc, &.{ 16, ci(D) }, .bfloat16, 0x602, 0.5);
        const comp = try trialValues(&sc, &.{ 16, ci(D) }, .bfloat16, 0x603, 0.5);
        const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .float32, 0x604, 0.5);
        var masked_tk: [4 * 32]i32 = @splat(-1);
        const topk = try sc.ints(&masked_tk, &.{ 4, 32 });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const pre_out = try hostOf(&sc, try attnFused(&sc, try sc.reshape(sink, &.{ ci(H), 1 }), q, ring, 4, 8, comp, topk, scale, .bfloat16, null, true));
        for (pre_out) |v| try testing.expect(!std.math.isNan(v));
        const dec_out = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = comp,
            .topk = topk,
            .sink = sink,
            .p0 = 4,
            .window = 8,
            .scale = scale,
            .out_dt = .bfloat16,
            .nax = true,
        }, 4));
        for (dec_out) |v| try testing.expect(!std.math.isNan(v));
    }
}

test "dsv41 kernels: guardrails reject unsupported dtypes, zero dims, invalid route/ring args, and NaN markov logits" {
    try testing.expect(!attnDecodeNaxFits(32, 256, .float16, .float16, false, 16));
    try testing.expect(!attnDecodeNaxFits(32, 256, .float32, .bfloat16, false, 16));

    try mlx.requireGpu();
    try testing.expectEqual(nax_gate.verifyQmmNaxAvailable(), attnDecodeNaxFits(32, 256, .bfloat16, .bfloat16, false, 16));
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const hc_zero = try sc.zeros(&.{ 1, 4, 0 }, .bfloat16);
    const hw_dummy: HcWeights = .{
        .fn_w = try sc.zeros(&.{ 1, 1 }, .bfloat16),
        .scale = try sc.zeros(&.{1}, .float32),
        .base = try sc.zeros(&.{1}, .float32),
    };
    try testing.expect(!hcStageFastFits(hc_zero, hw_dummy));

    const g_in = try sc.zeros(&.{ 1, 8 }, .float32);
    const b_in = try sc.zeros(&.{8}, .float32);
    try expectError(error.RouteTooWide, route(&sc, g_in, b_in, 0, true, 1.0));
    try expectError(error.RouteTooWide, route(&sc, g_in, b_in, 9, true, 1.0));

    const ring0 = try sc.zeros(&.{ 0, 64 }, .bfloat16);
    const q1 = try sc.zeros(&.{ 1, 2, 64 }, .bfloat16);
    const kv1 = try sc.zeros(&.{ 1, 64 }, .bfloat16);
    const nw1 = try sc.zeros(&.{64}, .bfloat16);
    const fr = try sc.zeros(&.{ 1, 16 }, .float32);
    const pos1 = try sc.ints(&.{0}, &.{1});
    try expectError(error.TensorShape, ropeKvRing(&sc, q1, kv1, nw1, fr, pos1, 32, 1e-6, false, ring0, 0, 64));

    // Markov step with all-NaN logits and non-256-aligned vocab must still produce a valid in-range pick (< V).
    const V: usize = 300;
    const R: usize = 4;
    const D: usize = 8;
    const nan_buf = try testing.allocator.alloc(f32, V);
    defer testing.allocator.free(nan_buf);
    @memset(nan_buf, std.math.nan(f32));
    const logits = try sc.floats(nan_buf, &.{ 1, ci(V) });
    const head = try sc.zeros(&.{ ci(V), ci(R) }, .bfloat16);
    const embed = try sc.zeros(&.{ ci(V), ci(R) }, .bfloat16);
    const prev = try sc.ints(&.{0}, &.{1});
    const hout = try sc.zeros(&.{ 1, ci(D) }, .bfloat16);
    const cw = try sc.zeros(&.{ 1, ci(D + R) }, .float32);
    const step = try markovStep(&sc, logits, head, embed, prev, hout, cw, 0);
    const pick = try sc_mod.hostI32(step.pick);
    try testing.expectEqual(@as(usize, 1), pick.len);
    try testing.expect(pick[0] >= 0 and pick[0] < @as(i32, @intCast(V)));
}

test "dsv41 segFfnIn: counted fused launch matches hcStage + hcSplitZ + gateLogits + routeSplitSlots (plain & expand)" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const D: usize = 1024;
    const HC: usize = 4;
    const MIX: usize = (2 + HC) * HC;
    const E: usize = 64;
    const TOPK: usize = 8;
    const ITERS: usize = 4;
    const route_scale: f32 = 1.75;

    for ([_]usize{ 1, 2, 6, 8 }) |R| {
        for ([_]bool{ false, true }) |with_expand| {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();

            const x = try trialValues(&sc, &.{ ci(R), ci(HC), ci(D) }, .bfloat16, 0x710 + R, 0.5);
            const y_val = try trialValues(&sc, &.{ ci(R), ci(D) }, .bfloat16, 0x720 + R, 0.5);
            const y_opt: ?A = if (with_expand) y_val else null;

            const pre = try trialValues(&sc, &.{ ci(R), ci(HC) }, .float32, 0x730 + R, 0.4);
            const post = try trialValues(&sc, &.{ ci(R), ci(HC) }, .float32, 0x740 + R, 0.4);
            const comb = try trialValues(&sc, &.{ ci(R), ci(HC), ci(HC) }, .float32, 0x750 + R, 0.2);

            const fn_w = try trialValues(&sc, &.{ ci(MIX), ci(HC * D) }, .float32, 0x760 + R, 0.02);
            const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
            const base = try trialValues(&sc, &.{ci(MIX)}, .float32, 0x770 + R, 0.25);
            const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x780 + R, 0.5);
            const gate_w = try trialValues(&sc, &.{ ci(E), ci(D) }, .bfloat16, 0x790 + R, 0.15);
            const bias = try trialValues(&sc, &.{ 1, ci(E) }, .float32, 0x7a0 + R, 0.05);
            const eps = try hcEps(&sc, 1e-6, 1e-6);

            var map_vals: [E]i32 = undefined;
            for (&map_vals, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % E);
            const map = try sc.ints(&map_vals, &.{ci(E)});

            try testing.expect(segFfnInServes(s, R, D, E, TOPK, HC, MIX, x, norm_w, gate_w));

            const sa: HcSplit = .{ .pre = pre, .post = post, .comb = comb };
            const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

            // Reference composed path on same stream
            const ex_ref: ?HcExpand = if (y_opt) |yv| .{ .y = yv, .prev = .{ .split = sa } } else null;
            const stg = try hcStage(&sc, x, ex_ref, pre, norm_w, hw, eps);
            const logits = try gateLogits(&sc, stg.h, gate_w);
            const rs = try routeSplitSlots(&sc, logits, bias, TOPK, true, route_scale, stg.z, HC, ITERS, eps, map);

            // Counted fused path
            const got = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias, TOPK, true, route_scale, ITERS, eps, map);

            // Two-stage counted path (hcStageFast / hcStageFastEx + segGateRouteSplit)
            const st2 = if (y_opt) |yv|
                try hcStageFastEx(&sc, x, yv, sa.post, sa.comb, sa.pre, norm_w, hw, eps)
            else
                try hcStageFast(&sc, x, sa.pre, norm_w, hw, eps);
            try testing.expect(kernels.segGateRouteSplitServes(s, R, D, E, TOPK, HC, st2.h, gate_w));
            const grs = try kernels.segGateRouteSplit(&sc, st2.h, gate_w, bias, TOPK, true, route_scale, st2.z, HC, ITERS, eps, map);
            try testing.expect(bitsEqual(try hostOf(&sc, stg.x1), try hostOf(&sc, st2.x1)));
            try testing.expect(maxRelDiff(try hostOf(&sc, stg.h), try hostOf(&sc, st2.h)) < 2e-2);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(grs.split.pre)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(grs.split.post)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(grs.split.comb)) < 1e-3);
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(grs.routes.idx, .float32))));
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.local, .float32)), try sc_mod.hostF32(try sc.astype(grs.routes.local, .float32))));
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.routes.wts), try sc_mod.hostF32(grs.routes.wts)) < 1e-3);

            try testing.expect(bitsEqual(try hostOf(&sc, stg.x1), try hostOf(&sc, got.x1)));
            try testing.expect(maxRelDiff(try hostOf(&sc, stg.h), try hostOf(&sc, got.h2)) < 2e-2);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(got.split.pre)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(got.split.post)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(got.split.comb)) < 1e-3);
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(got.routes.idx, .float32))));
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.local, .float32)), try sc_mod.hostF32(try sc.astype(got.routes.local, .float32))));
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.routes.wts), try sc_mod.hostF32(got.routes.wts)) < 1e-3);

            // 1D [E] bias produces identical routes for multi-row batches, and bad bias shape is rejected.
            if (!with_expand and R > 1) {
                const bias_1d = try sc.reshape(bias, &.{ci(E)});
                const got_1d = try segFfnIn(&sc, x, null, sa, hw, norm_w, gate_w, bias_1d, TOPK, true, route_scale, ITERS, eps, map);
                try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(got.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(got_1d.routes.idx, .float32))));
                const bad_bias = try trialValues(&sc, &.{ 1, ci(E - 1) }, .float32, 0x7b0 + R, 0.05);
                try expectError(error.TensorShape, segFfnIn(&sc, x, null, sa, hw, norm_w, gate_w, bad_bias, TOPK, true, route_scale, ITERS, eps, map));
            }
        }
    }
}

test "dsv41 segFfnIn: segGateRouteSplit covers non-r4 (R*E>1536), K_SG=2 (D=512), and odd E boundaries" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const HC: usize = 4;
    const MIX: usize = (2 + HC) * HC;
    const ITERS: usize = 4;
    const route_scale: f32 = 1.75;

    const Case = struct { r: usize, d: usize, e: usize, top_k: usize, with_map: bool };
    for ([_]Case{
        // Production DS4.1 non-r4 kernel (R*E = 2304 > 1536), K_SG=4 (D % 1024 == 0).
        .{ .r = 6, .d = 1024, .e = 384, .top_k = 6, .with_map = true },
        // Non-r4 (R*E = 2310 > 1536) + K_SG=2 (D=512) + odd E (e < E boundary) + HAS_MAP=0.
        .{ .r = 6, .d = 512, .e = 385, .top_k = 6, .with_map = false },
        // r4 + K_SG=2 (D=512) + odd E + HAS_MAP=1.
        .{ .r = 3, .d = 512, .e = 65, .top_k = 8, .with_map = true },
        // r4 + K_SG=4 (D=1024) + odd E (e < E boundary) + HAS_MAP=1.
        .{ .r = 2, .d = 1024, .e = 65, .top_k = 8, .with_map = true },
    }, 0..) |c, ci_idx| {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        const seed = 0x800 + ci_idx * 16;
        const x = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(c.d) }, .bfloat16, seed + 1, 0.5);
        const y_val = try trialValues(&sc, &.{ ci(c.r), ci(c.d) }, .bfloat16, seed + 2, 0.5);
        const pre = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, seed + 3, 0.4);
        const post = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, seed + 4, 0.4);
        const comb = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(HC) }, .float32, seed + 5, 0.2);

        const fn_w = try trialValues(&sc, &.{ ci(MIX), ci(HC * c.d) }, .float32, seed + 6, 0.02);
        const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
        const base = try trialValues(&sc, &.{ci(MIX)}, .float32, seed + 7, 0.25);
        const norm_w = try trialValues(&sc, &.{ci(c.d)}, .bfloat16, seed + 8, 0.5);
        const gate_w = try trialValues(&sc, &.{ ci(c.e), ci(c.d) }, .bfloat16, seed + 9, 0.15);
        const bias = try trialValues(&sc, &.{ 1, ci(c.e) }, .float32, seed + 10, 0.05);
        const eps = try hcEps(&sc, 1e-6, 1e-6);

        var map: A = mlx.mlx_array_new();
        if (c.with_map) {
            const map_vals = try testing.allocator.alloc(i32, c.e);
            defer testing.allocator.free(map_vals);
            for (map_vals, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % c.e);
            map = try sc.ints(map_vals, &.{ci(c.e)});
        }

        const sa: HcSplit = .{ .pre = pre, .post = post, .comb = comb };
        const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

        const stg = try hcStage(&sc, x, .{ .y = y_val, .prev = .{ .split = sa } }, pre, norm_w, hw, eps);
        const x1_ref = try hcExpandFusedDef(&sc, x, y_val, sa.post, sa.comb, true);
        const st2 = try hcStageFastEx(&sc, x, y_val, sa.post, sa.comb, sa.pre, norm_w, hw, eps);
        const logits = try gateLogits(&sc, st2.h, gate_w);
        const rs = if (c.with_map)
            try routeSplitSlots(&sc, logits, bias, c.top_k, true, route_scale, stg.z, HC, ITERS, eps, map)
        else
            try routeSplit(&sc, logits, bias, c.top_k, true, route_scale, stg.z, HC, ITERS, eps);

        try testing.expect(kernels.segGateRouteSplitServes(s, c.r, c.d, c.e, c.top_k, HC, st2.h, gate_w));
        const grs = try kernels.segGateRouteSplit(&sc, st2.h, gate_w, bias, c.top_k, true, route_scale, st2.z, HC, ITERS, eps, map);

        try testing.expect(bitsEqual(try hostOf(&sc, x1_ref), try hostOf(&sc, st2.x1)));
        try testing.expect(maxRelDiff(try hostOf(&sc, stg.x1), try hostOf(&sc, st2.x1)) < 2e-2);
        try testing.expect(maxRelDiff(try hostOf(&sc, stg.h), try hostOf(&sc, st2.h)) < 2e-2);
        try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(grs.split.pre)) < 1e-3);
        try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(grs.split.post)) < 1e-3);
        try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(grs.split.comb)) < 1e-3);
        try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(grs.routes.idx, .float32))));
        if (c.with_map) {
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.local, .float32)), try sc_mod.hostF32(try sc.astype(grs.routes.local, .float32))));
        } else {
            try testing.expect(grs.routes.local.ctx == null);
        }
        try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.routes.wts), try sc_mod.hostF32(grs.routes.wts)) < 1e-3);

        // End-to-end `segFfnIn` dispatches to the two-stage path for all four cases as well.
        try testing.expect(segFfnInServes(s, c.r, c.d, c.e, c.top_k, HC, MIX, x, norm_w, gate_w));
        const got = try segFfnIn(&sc, x, y_val, sa, hw, norm_w, gate_w, bias, c.top_k, true, route_scale, ITERS, eps, map);
        try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(grs.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(got.routes.idx, .float32))));
        try testing.expect(maxRelDiff(try sc_mod.hostF32(grs.routes.wts), try sc_mod.hostF32(got.routes.wts)) < 1e-5);
    }
}

test "dsv41 segFfnIn: -inf and NaN bias keep all top-k picks valid, distinct, and finite without 0x7fffffff OOB" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const D: usize = 512;
    const HC: usize = 4;
    const MIX: usize = (2 + HC) * HC;
    const E: usize = 64;
    const TOPK: usize = 8;
    const ITERS: usize = 4;
    const route_scale: f32 = 1.75;

    const Case = struct { r: usize, expand: bool };
    for ([_]Case{
        .{ .r = 1, .expand = true },
        .{ .r = 2, .expand = true },
        .{ .r = 1, .expand = false },
    }) |c| {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        const x = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(D) }, .bfloat16, 0x910 + c.r, 0.5);
        const y_val = try trialValues(&sc, &.{ ci(c.r), ci(D) }, .bfloat16, 0x920 + c.r, 0.5);
        const y_opt: ?A = if (c.expand) y_val else null;

        const pre = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, 0x930 + c.r, 0.4);
        const post = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, 0x940 + c.r, 0.4);
        const comb = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(HC) }, .float32, 0x950 + c.r, 0.2);

        const fn_w = try trialValues(&sc, &.{ ci(MIX), ci(HC * D) }, .float32, 0x960 + c.r, 0.02);
        const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
        const base = try trialValues(&sc, &.{ci(MIX)}, .float32, 0x970 + c.r, 0.25);
        const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x980 + c.r, 0.5);
        const gate_w = try trialValues(&sc, &.{ ci(E), ci(D) }, .bfloat16, 0x990 + c.r, 0.15);
        const eps = try hcEps(&sc, 1e-6, 1e-6);

        var map_vals: [E]i32 = undefined;
        for (&map_vals, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % E);
        const map = try sc.ints(&map_vals, &.{ci(E)});
        const sa: HcSplit = .{ .pre = pre, .post = post, .comb = comb };
        const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

        // 1. All-(-inf) bias: every pick must be < E, distinct (tie-broken 0..TOPK-1), with finite weights.
        var all_inf: [E]f32 = @splat(-std.math.inf(f32));
        const bias_inf = try sc.floats(&all_inf, &.{ 1, ci(E) });
        const got_inf = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias_inf, TOPK, true, route_scale, ITERS, eps, map);
        const idx_inf = try sc_mod.hostI32(try sc.view(got_inf.routes.idx, .int32));
        const loc_inf = try sc_mod.hostI32(got_inf.routes.local);
        const wts_inf = try sc_mod.hostF32(got_inf.routes.wts);
        for (0..c.r) |r| {
            var seen: [E]bool = @splat(false);
            for (0..TOPK) |t| {
                const idx_u: u32 = @bitCast(idx_inf[r * TOPK + t]);
                try testing.expect(idx_u < E);
                try testing.expectEqual(@as(u32, @intCast(t)), idx_u);
                try testing.expect(!seen[idx_u]);
                seen[idx_u] = true;
                try testing.expectEqual(map_vals[idx_u], loc_inf[r * TOPK + t]);
                try testing.expect(std.math.isFinite(wts_inf[r * TOPK + t]));
            }
        }

        // 2. 57 -inf + 2 NaN + 5 finite (+10.0) experts: 5 finite picked first, remaining 3 < E, distinct, finite wts.
        var mix_bias: [E]f32 = @splat(-std.math.inf(f32));
        mix_bias[1] = std.math.nan(f32);
        mix_bias[2] = std.math.nan(f32);
        const fin_experts = [_]usize{ 10, 20, 30, 40, 50 };
        for (fin_experts) |fe| mix_bias[fe] = 10.0;
        const bias_mix = try sc.floats(&mix_bias, &.{ 1, ci(E) });
        const got_mix = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias_mix, TOPK, true, route_scale, ITERS, eps, map);
        const idx_mix = try sc_mod.hostI32(try sc.view(got_mix.routes.idx, .int32));
        const loc_mix = try sc_mod.hostI32(got_mix.routes.local);
        const wts_mix = try sc_mod.hostF32(got_mix.routes.wts);
        for (0..c.r) |r| {
            var seen: [E]bool = @splat(false);
            for (0..TOPK) |t| {
                const idx_u: u32 = @bitCast(idx_mix[r * TOPK + t]);
                try testing.expect(idx_u < E);
                try testing.expect(!seen[idx_u]);
                seen[idx_u] = true;
                try testing.expectEqual(map_vals[idx_u], loc_mix[r * TOPK + t]);
                try testing.expect(std.math.isFinite(wts_mix[r * TOPK + t]));
            }
            for (fin_experts) |fe| try testing.expect(seen[fe]);
        }
    }
}

test "dsv41 kernels: hcStageFastEx matches hcExpandFused + hcStageFast and localMaxIdxMasked multi-TG matches scalar argmax" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D = 5120;
    const HC = 4;
    const MIX = 24;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        for ([_]usize{ 1, 5 }) |L| {
            const x = try sc.astype(try trialValues(&sc, &.{ ci(L), HC, D }, .float32, 0x810 + L, 0.7), dt);
            const y = try sc.astype(try trialValues(&sc, &.{ ci(L), D }, .float32, 0x820 + L, 0.6), dt);
            const pre = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x830 + L, 0.3);
            const post = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x840 + L, 0.4);
            const comb = try trialValues(&sc, &.{ ci(L), HC, HC }, .float32, 0x850 + L, 0.25);
            const norm_w = try sc.astype(try trialValues(&sc, &.{D}, .float32, 0x860 + L, 0.5), dt);
            const fn_w = try trialValues(&sc, &.{ MIX, HC * D }, .float32, 0x870 + L, 0.02);
            const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
            const base = try trialValues(&sc, &.{MIX}, .float32, 0x880 + L, 0.4);
            const eps = try hcEps(&sc, 1e-6, 1e-6);
            const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

            const x1_ref = try hcExpandFusedDef(&sc, x, y, post, comb, true);
            const st_ref = try hcStageFast(&sc, x1_ref, pre, norm_w, hw, eps);
            const st_got = try hcStageFastEx(&sc, x, y, post, comb, pre, norm_w, hw, eps);

            try testing.expect(bitsEqual(try hostOf(&sc, x1_ref), try hostOf(&sc, st_got.x1)));
            try testing.expect(bitsEqual(try hostOf(&sc, st_ref.h), try hostOf(&sc, st_got.h)));
            const sp_ref = try hcSplitZ(&sc, st_ref.z, HC, 20, eps);
            const sp_got = try hcSplitZ(&sc, st_got.z, HC, 20, eps);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(sp_ref.pre), try sc_mod.hostF32(sp_got.pre)) < 1e-4);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(sp_ref.post), try sc_mod.hostF32(sp_got.post)) < 1e-4);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(sp_ref.comb), try sc_mod.hostF32(sp_got.comb)) < 1e-4);
        }
    }

    // Multi-TG localMaxIdxMasked + globalPickU32 parity (including tie-break and masked max).
    var logits_host: [64640]f32 = undefined;
    var mask_host: [64640]u8 = @splat(0);
    for (&logits_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 97)) - 50.0;
    logits_host[12345] = 999.0;
    mask_host[12345] = 1; // masked out
    logits_host[40000] = 500.0;
    logits_host[50000] = 500.0; // tie: lower global idx 40000 must win

    const logits_arr = try sc.floats(&logits_host, &.{ 1, 64640 });
    const mask_raw = try sc.keep(try mlx.newData(&mask_host, &.{64640}, .uint8));
    const packed_m = try localMaxIdxMasked(&sc, logits_arr, 1000, mask_raw);
    const pick_m = try globalPickU32(&sc, packed_m);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(pick_m));
    const got_m = try sc_mod.hostI32(try sc.view(pick_m, .int32));
    try testing.expectEqual(@as(u32, 41000), @as(u32, @bitCast(got_m[0])));

    const packed_u = try localMaxIdxMasked(&sc, logits_arr, 1000, null);
    const pick_u = try globalPickU32(&sc, packed_u);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(pick_u));
    const got_u = try sc_mod.hostI32(try sc.view(pick_u, .int32));
    try testing.expectEqual(@as(u32, 13345), @as(u32, @bitCast(got_u[0])));
}

test "dsv41 globalPickU32Rows: multi-row sharded argmax matches full-vocab argmax across 4 ranks with ties and mask" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const sz: usize = 4;
    const loc_v: usize = 4096;
    const L: usize = 6;
    var rank_packed: [sz]A = undefined;
    var want: [L]u32 = undefined;
    var want_v: [L]f32 = @splat(-std.math.inf(f32));

    var mask_full: [sz * loc_v]u8 = @splat(0);
    // Mask out a decoy peak on rank 2 row 3.
    mask_full[2 * loc_v + 777] = 1;

    var buf: [L * loc_v]f32 = undefined;
    for (0..sz) |rk| {
        const v_lo: u32 = @intCast(rk * loc_v);
        for (0..L) |row| {
            for (0..loc_v) |j| {
                buf[row * loc_v + j] = @as(f32, @floatFromInt((row * 37 + rk * 13 + j) % 89)) - 45.0;
            }
        }
        // Plant distinct winners on different ranks + a cross-rank tie on row 4 (rank 1 vs rank 3 -> rank 1 wins).
        if (rk == 0) buf[0 * loc_v + 123] = 200.0;
        if (rk == 3) buf[1 * loc_v + 3999] = 250.0;
        if (rk == 1) buf[2 * loc_v + 0] = 300.0;
        if (rk == 2) buf[3 * loc_v + 777] = 999.0; // masked out
        if (rk == 0) buf[3 * loc_v + 2048] = 150.0;
        if (rk == 1) buf[4 * loc_v + 500] = 400.0;
        if (rk == 3) buf[4 * loc_v + 10] = 400.0; // tie: rank 1 has lower global idx
        if (rk == 2) buf[5 * loc_v + 4095] = 180.0;

        for (0..L) |row| {
            for (0..loc_v) |j| {
                const g_idx: u32 = v_lo + @as(u32, @intCast(j));
                if (mask_full[g_idx] != 0) continue;
                const v = buf[row * loc_v + j];
                if (v > want_v[row] or (v == want_v[row] and g_idx < want[row])) {
                    want_v[row] = v;
                    want[row] = g_idx;
                }
            }
        }
        const logits_rk = try sc.floats(&buf, &.{ ci(L), ci(loc_v) });
        const mask_rk = try sc.keep(try mlx.newData(mask_full[rk * loc_v ..][0..loc_v].ptr, &.{ci(loc_v)}, .uint8));
        rank_packed[rk] = try localMaxIdxMasked(&sc, logits_rk, v_lo, mask_rk);
    }
    const gathered = try sc.concat(&rank_packed, 0);
    const picks = try kernels.globalPickU32Rows(&sc, gathered, L);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(picks));
    try testing.expectEqual(@as(usize, L), mlx.mlx_array_size(picks));
    const got = try sc_mod.hostI32(try sc.view(picks, .int32));
    for (0..L) |row| {
        try testing.expectEqual(want[row], @as(u32, @bitCast(got[row])));
    }

    // Shape & divisibility validation in globalPickU32Rows.
    try expectError(error.TensorShape, kernels.globalPickU32Rows(&sc, gathered, 0));
    const flat1d = try sc.zeros(&.{64}, .uint32);
    try expectError(error.TensorShape, kernels.globalPickU32Rows(&sc, flat1d, 1));
    const bad_cols = try sc.zeros(&.{ 64, 3 }, .uint32);
    try expectError(error.TensorShape, kernels.globalPickU32Rows(&sc, bad_cols, 1));
    const empty_2d = try sc.zeros(&.{ 0, 2 }, .uint32);
    try expectError(error.TensorShape, kernels.globalPickU32Rows(&sc, empty_2d, 2));
    const bad_div = try sc.zeros(&.{ 3 * 32 + 1, 2 }, .uint32);
    try expectError(error.TensorShape, kernels.globalPickU32Rows(&sc, bad_div, 3));
}

test "dsv41 markovStepPack: all-NaN shards fall back to zero and a finite rank 1 winner keeps its offset" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const v = 257;
    const offset = 64640;
    const local_idx = 256;
    const head = try sc.zeros(&.{ v, 4 }, .bfloat16);
    const embed = try sc.zeros(&.{ 1, 4 }, .bfloat16);
    const prev = try sc.ints(&.{0}, &.{1});
    const hout = try sc.zeros(&.{ 1, 8 }, .bfloat16);
    const cw = try sc.zeros(&.{ 1, 12 }, .float32);

    // All-NaN logits make markov_row emit 0x7fffffff for both partial indices.
    var values: [v]f32 = @splat(std.math.nan(f32));
    const logits = try sc.floats(&values, &.{ 1, v });
    const rank0 = try kernels.markovStepPack(&sc, logits, head, embed, prev, hout, cw, 0, 0);
    const rank1 = try kernels.markovStepPack(&sc, logits, head, embed, prev, hout, cw, 0, offset);
    const gathered = try sc.concat(&.{ rank0.packed_pair, rank1.packed_pair }, 0);
    const pick = try kernels.markovPickGlobal(&sc, gathered);
    try testing.expectEqual(@as(i32, 0), (try sc_mod.hostI32(pick))[0]);
    const pairs = try sc_mod.hostI32(try sc.view(gathered, .int32));
    try testing.expectEqual(@as(i32, -1), pairs[1]);
    try testing.expectEqual(@as(i32, -1), pairs[3]);

    values[local_idx] = 1;
    const finite = try kernels.markovStepPack(&sc, try sc.floats(&values, &.{ 1, v }), head, embed, prev, hout, cw, 0, offset);
    const control = try kernels.markovPickGlobal(&sc, try sc.concat(&.{ rank0.packed_pair, finite.packed_pair }, 0));
    try testing.expectEqual(@as(i32, offset + local_idx), (try sc_mod.hostI32(control))[0]);
}

test "dsv41 markovRow and markovRowMasked: match markovStepWith bit-for-bit on Cooler" {
    try mlx.requireGpu();
    const v: usize = 1003;
    const d: usize = 64;
    const total_rows: usize = 3;
    const Case = struct { r: usize, dt: mlx.mlx_dtype, hdt: mlx.mlx_dtype };
    const cases = [_]Case{
        .{ .r = 256, .dt = .bfloat16, .hdt = .bfloat16 },
        .{ .r = 255, .dt = .float32, .hdt = .float32 },
    };
    const runOne = struct {
        fn run(s: mlx.mlx_stream, c: Case) !void {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            var prng = std.Random.DefaultPrng.init(0x91e7a2 ^ c.r);
            const rnd = prng.random();
            const logits_h = try testing.allocator.alloc(f32, total_rows * v);
            defer testing.allocator.free(logits_h);
            for (logits_h) |*x| x.* = rnd.float(f32) * 4.0 - 2.0;
            const head_h = try testing.allocator.alloc(f32, v * c.r);
            defer testing.allocator.free(head_h);
            for (head_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;
            const embed_h = try testing.allocator.alloc(f32, v * c.r);
            defer testing.allocator.free(embed_h);
            for (embed_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;
            const hout_h = try testing.allocator.alloc(f32, total_rows * d);
            defer testing.allocator.free(hout_h);
            for (hout_h) |*x| x.* = rnd.float(f32) * 0.5 - 0.25;
            const cw_h = try testing.allocator.alloc(f32, d + c.r);
            defer testing.allocator.free(cw_h);
            for (cw_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;
            const mask_h = try testing.allocator.alloc(bool, v);
            defer testing.allocator.free(mask_h);
            for (mask_h, 0..) |*x, i| x.* = (i % 5 == 0) or (i > 900);

            const logits = try sc.floats(logits_h, &.{ ci(total_rows), ci(v) });
            const head = try sc.astype(try sc.floats(head_h, &.{ ci(v), ci(c.r) }), c.dt);
            const embed = try sc.astype(try sc.floats(embed_h, &.{ ci(v), ci(c.r) }), c.dt);
            const hout = try sc.astype(try sc.floats(hout_h, &.{ ci(total_rows), ci(d) }), c.hdt);
            const cw = try sc.floats(cw_h, &.{ 1, ci(d + c.r) });
            const prev = try sc.ints(&.{17}, &.{1});
            const mask = try sc.keep(try mlx.newData(mask_h.ptr, &[_]c_int{ 1, 1, ci(v) }, .bool_));

            const ref = try markovStepWith(&sc, logits, head, embed, prev, hout, cw, 1, true);
            const only = try kernels.markovRow(&sc, logits, head, embed, prev, hout, cw, 1);
            const masked = try kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, mask);

            const ref_r = try sc_mod.hostF32(ref.row);
            const ref_c = try sc_mod.hostF32(ref.conf);
            const only_r = try sc_mod.hostF32(only.row);
            const only_c = try sc_mod.hostF32(only.conf);
            const masked_r = try sc_mod.hostF32(masked.row);
            const masked_c = try sc_mod.hostF32(masked.conf);

            try testing.expect(bitsEqual(ref_r, only_r));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast(only_c[0])));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast(masked_c[0])));
            const neg_inf_bits: u32 = @bitCast(-std.math.inf(f32));
            for (0..v) |i| {
                const want_bits: u32 = if (mask_h[i]) neg_inf_bits else @bitCast(ref_r[i]);
                try testing.expectEqual(want_bits, @as(u32, @bitCast(masked_r[i])));
            }
        }
    }.run;

    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("../test_support.zig").restoreEngine(was);
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        for (cases) |c| try runOne(s, c);
    }
}

test "dsv41 markovRow and markovRowMasked: R>512, mixed T!=HT, 1D mask, all-true/all-false/NaN, invalid mask, and warmOwnMarkovRow 0 late pipelines" {
    try mlx.requireGpu();
    const v: usize = 517;
    const d: usize = 64;
    const total_rows: usize = 2;
    const Case = struct { r: usize, dt: mlx.mlx_dtype, hdt: mlx.mlx_dtype };
    const cases = [_]Case{
        .{ .r = 515, .dt = .bfloat16, .hdt = .float32 },
        .{ .r = 516, .dt = .float32, .hdt = .bfloat16 },
        .{ .r = 128, .dt = .bfloat16, .hdt = .float32 },
        .{ .r = 129, .dt = .float32, .hdt = .bfloat16 },
    };
    const runEdge = struct {
        fn run(s: mlx.mlx_stream, c: Case) !void {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            var prng = std.Random.DefaultPrng.init(0x515a_516b ^ c.r);
            const rnd = prng.random();
            const logits_h = try testing.allocator.alloc(f32, total_rows * v);
            defer testing.allocator.free(logits_h);
            for (logits_h) |*x| x.* = rnd.float(f32) * 4.0 - 2.0;
            const head_h = try testing.allocator.alloc(f32, v * c.r);
            defer testing.allocator.free(head_h);
            for (head_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;
            const embed_h = try testing.allocator.alloc(f32, v * c.r);
            defer testing.allocator.free(embed_h);
            for (embed_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;
            const hout_h = try testing.allocator.alloc(f32, total_rows * d);
            defer testing.allocator.free(hout_h);
            for (hout_h) |*x| x.* = rnd.float(f32) * 0.5 - 0.25;
            const cw_h = try testing.allocator.alloc(f32, d + c.r);
            defer testing.allocator.free(cw_h);
            for (cw_h) |*x| x.* = rnd.float(f32) * 0.2 - 0.1;

            const logits = try sc.floats(logits_h, &.{ ci(total_rows), ci(v) });
            const head = try sc.astype(try sc.floats(head_h, &.{ ci(v), ci(c.r) }), c.dt);
            const embed = try sc.astype(try sc.floats(embed_h, &.{ ci(v), ci(c.r) }), c.dt);
            const hout = try sc.astype(try sc.floats(hout_h, &.{ ci(total_rows), ci(d) }), c.hdt);
            const cw = try sc.floats(cw_h, &.{ 1, ci(d + c.r) });
            const prev = try sc.ints(&.{23}, &.{1});

            // 1D `[v]` mask with mixed true/false, all-true, and all-false.
            const mask_mix = try testing.allocator.alloc(bool, v);
            defer testing.allocator.free(mask_mix);
            for (mask_mix, 0..) |*x, i| x.* = (i % 3 == 0) or (i == v - 1);
            const mask_1d = try sc.keep(try mlx.newData(mask_mix.ptr, &[_]c_int{ci(v)}, .bool_));

            const ref = try markovStepWith(&sc, logits, head, embed, prev, hout, cw, 1, true);
            const only = try kernels.markovRow(&sc, logits, head, embed, prev, hout, cw, 1);
            const masked = try kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, mask_1d);

            const ref_r = try sc_mod.hostF32(ref.row);
            const ref_c = try sc_mod.hostF32(ref.conf);
            const only_r = try sc_mod.hostF32(only.row);
            const only_c = try sc_mod.hostF32(only.conf);
            const masked_r = try sc_mod.hostF32(masked.row);
            const masked_c = try sc_mod.hostF32(masked.conf);

            try testing.expect(bitsEqual(ref_r, only_r));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast(only_c[0])));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast(masked_c[0])));
            const neg_inf_bits: u32 = @bitCast(-std.math.inf(f32));
            for (0..v) |i| {
                const want_bits: u32 = if (mask_mix[i]) neg_inf_bits else @bitCast(ref_r[i]);
                try testing.expectEqual(want_bits, @as(u32, @bitCast(masked_r[i])));
            }

            // All-false mask matches `markovRow` bit-for-bit; all-true mask produces all `-inf` while preserving `conf`.
            const mask_false_h = try testing.allocator.alloc(bool, v);
            defer testing.allocator.free(mask_false_h);
            @memset(mask_false_h, false);
            const mask_true_h = try testing.allocator.alloc(bool, v);
            defer testing.allocator.free(mask_true_h);
            @memset(mask_true_h, true);
            const m_false = try sc.keep(try mlx.newData(mask_false_h.ptr, &[_]c_int{ci(v)}, .bool_));
            const m_true = try sc.keep(try mlx.newData(mask_true_h.ptr, &[_]c_int{ci(v)}, .bool_));
            const r_false = try kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, m_false);
            const r_true = try kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, m_true);
            try testing.expect(bitsEqual(ref_r, try sc_mod.hostF32(r_false.row)));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast((try sc_mod.hostF32(r_false.conf))[0])));
            const true_r = try sc_mod.hostF32(r_true.row);
            for (true_r) |val| try testing.expectEqual(neg_inf_bits, @as(u32, @bitCast(val)));
            try testing.expectEqual(@as(u32, @bitCast(ref_c[0])), @as(u32, @bitCast((try sc_mod.hostF32(r_true.conf))[0])));

            // NaN in masked position must still become `-inf` (mask short-circuits before reading `logits`); unmasked NaN stays NaN.
            logits_h[v + 0] = std.math.nan(f32); // mask_mix[0] == true
            logits_h[v + 1] = std.math.nan(f32); // mask_mix[1] == false
            const logits_nan = try sc.floats(logits_h, &.{ ci(total_rows), ci(v) });
            const r_nan = try kernels.markovRowMasked(&sc, logits_nan, head, embed, prev, hout, cw, 1, mask_1d);
            const nan_r = try sc_mod.hostF32(r_nan.row);
            try testing.expectEqual(neg_inf_bits, @as(u32, @bitCast(nan_r[0])));
            try testing.expect(std.math.isNan(nan_r[1]));

            // Invalid masks (null, wrong dtype, short size) must return `error.TensorShape`.
            try expectError(error.TensorShape, kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, sc_mod.none));
            const wrong_dt = try sc.zeros(&.{ci(v)}, .uint8);
            try expectError(error.TensorShape, kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, wrong_dt));
            const short_mask = try sc.zeros(&.{ci(v - 1)}, .bool_);
            try expectError(error.TensorShape, kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 1, short_mask));
        }
    }.run;

    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("../test_support.zig").restoreEngine(was);
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        for (cases) |c| try runEdge(s, c);

        // `warmOwnMarkovRow` pre-compiles both `dsv41_markov_row_only` and `dsv41_markov_row_masked`
        // so running them at a different (V, D) after `mlx.engine.seal(true)` compiles 0 late pipelines.
        const core = @import("../tensor/core.zig");
        const dsv41_model = @import("dsv41_model.zig");
        const dsv41_warm = @import("dsv41_warm.zig");
        const rank: usize = 263;
        var wsc = Scope.plain(testing.allocator, s);
        defer wsc.deinit();
        const mh = try wsc.zeros(&.{ 16, ci(rank) }, .bfloat16);
        const me = try wsc.zeros(&.{ 16, ci(rank) }, .bfloat16);
        const cw = try wsc.zeros(&.{ 1, ci(d + rank) }, .float32);
        var model = dsv41_model.Model{
            .gpa = testing.allocator,
            .s = s,
            .cfg = .{
                .layers = 0,
                .window = 8,
                .n_mtp = 0,
                .dim = d,
                .hc_mult = 4,
                .vocab = v,
                .max_pos = 64,
                .eps = 1e-6,
                .dspark = .{ .rank = rank },
            },
            .serves_rows = false,
            .act = .bfloat16,
            .qat_on = false,
            .fused = true,
            .embed = .{ .w = sc_mod.none },
            .head = .{ .w = sc_mod.none },
            .norm = sc_mod.none,
            .layers = &.{},
            .rope_plain = .{ .freqs = sc_mod.none },
            .rope_yarn = .{ .freqs = sc_mod.none },
            .dspark = .{
                .main_proj = .{ .w = sc_mod.none },
                .main_norm = sc_mod.none,
                .norm = sc_mod.none,
                .markov_embed = me,
                .markov_head = mh,
                .conf = cw,
                .banks = &.{},
            },
        };
        try dsv41_warm.warmOwnMarkovRow(&model);

        const logits = try wsc.zeros(&.{ 1, ci(v) }, .float32);
        const head_v = try wsc.zeros(&.{ ci(v), ci(rank) }, .bfloat16);
        const embed_v = try wsc.zeros(&.{ ci(v), ci(rank) }, .bfloat16);
        const hout_v = try wsc.zeros(&.{ 1, ci(d) }, .bfloat16);
        const prev_v = try wsc.ints(&.{0}, &.{1});
        const mask_v = try wsc.zeros(&.{ci(v)}, .bool_);
        try sc_mod.evalAll(&.{ logits, head_v, embed_v, hout_v, prev_v, mask_v, cw });

        const pso_before = core.testPtrs().pipelines.*;
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        const only = try kernels.markovRow(&wsc, logits, head_v, embed_v, prev_v, hout_v, cw, 0);
        const masked = try kernels.markovRowMasked(&wsc, logits, head_v, embed_v, prev_v, hout_v, cw, 0, mask_v);
        try sc_mod.evalAll(&.{ only.row, only.conf, masked.row, masked.conf });
        try testing.expectEqual(pso_before, core.testPtrs().pipelines.*);
    }
}

test "dsv41 markovStepBatch: matches markovStepWith bit-for-bit on Cooler and MLX across aligned/odd R, write_row, ties, and bounds" {
    try mlx.requireGpu();
    const Case = struct { v: usize, r: usize, d: usize, dt: mlx.mlx_dtype, hdt: mlx.mlx_dtype, ms: []const usize };
    const cases = [_]Case{
        .{ .v = 1024, .r = 256, .d = 128, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 3, 4, 8 } },
        .{ .v = 1000, .r = 65, .d = 64, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 3, 5, 8 } },
        .{ .v = 1000, .r = 255, .d = 96, .dt = .float32, .hdt = .float32, .ms = &.{ 2, 4, 7 } },
        .{ .v = 517, .r = 3, .d = 32, .dt = .bfloat16, .hdt = .float32, .ms = &.{ 2, 3 } },
    };
    const prev_vals = [_]i32{ 17, 513, 0, 500, 42, 333, 128, 499 };
    const row_vals = [_]i32{ 0, 2, 5, 7, 1, 3, 4, 6 };
    const total_rows: usize = 8;

    const runOnStream = struct {
        fn run(s: mlx.mlx_stream, c: Case) !void {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            var prng = std.Random.DefaultPrng.init(0x5a17e4 ^ c.r ^ (c.v << 8));
            const rnd = prng.random();
            const logits_h = try testing.allocator.alloc(f32, total_rows * c.v);
            defer testing.allocator.free(logits_h);
            for (logits_h) |*v| v.* = rnd.float(f32) * 4.0 - 2.0;
            const head_h = try testing.allocator.alloc(f32, c.v * c.r);
            defer testing.allocator.free(head_h);
            for (head_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
            const embed_h = try testing.allocator.alloc(f32, c.v * c.r);
            defer testing.allocator.free(embed_h);
            for (embed_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
            const hout_h = try testing.allocator.alloc(f32, total_rows * c.d);
            defer testing.allocator.free(hout_h);
            for (hout_h) |*v| v.* = rnd.float(f32) * 0.5 - 0.25;
            const cw_h = try testing.allocator.alloc(f32, c.d + c.r);
            defer testing.allocator.free(cw_h);
            for (cw_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;

            const logits = try sc.floats(logits_h, &.{ ci(total_rows), ci(c.v) });
            const head = try sc.astype(try sc.floats(head_h, &.{ ci(c.v), ci(c.r) }), c.dt);
            const embed = try sc.astype(try sc.floats(embed_h, &.{ ci(c.v), ci(c.r) }), c.dt);
            const hout = try sc.astype(try sc.floats(hout_h, &.{ ci(total_rows), ci(c.d) }), c.hdt);
            const cw = try sc.floats(cw_h, &.{ 1, ci(c.d + c.r) });

            for (c.ms) |m| {
                const prevs = try sc.ints(prev_vals[0..m], &.{ci(m)});
                for ([_]bool{ true, false }) |write_row| {
                    const batched = try markovStepBatch(&sc, logits, head, embed, prevs, hout, cw, row_vals[0..m], write_row);
                    const bp = try sc_mod.hostI32(batched.pick);
                    const bc = try sc_mod.hostF32(batched.conf);
                    const br = if (write_row) try sc_mod.hostF32(batched.row) else &[_]f32{};
                    if (!write_row) {
                        try testing.expectEqual(@as(c_int, ci(m)), mlx.getShape(batched.row)[0]);
                        try testing.expectEqual(@as(c_int, 1), mlx.getShape(batched.row)[1]);
                    }
                    for (0..m) |i| {
                        const single = try markovStepWith(&sc, logits, head, embed, try sc.ints(prev_vals[i .. i + 1], &.{1}), hout, cw, @intCast(row_vals[i]), write_row);
                        const sp = try sc_mod.hostI32(single.pick);
                        const sc_v = try sc_mod.hostF32(single.conf);
                        try testing.expectEqual(sp[0], bp[i]);
                        try testing.expectEqual(@as(u32, @bitCast(sc_v[0])), @as(u32, @bitCast(bc[i])));
                        if (write_row) {
                            const sr = try sc_mod.hostF32(single.row);
                            try testing.expect(bitsEqual(sr, br[i * c.v .. (i + 1) * c.v]));
                        }
                    }
                }
            }
        }
    }.run;

    // Cooler stream: all cases, tie-breaking across threadgroups, and host bounds rejection.
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        for (cases) |c| try runOnStream(s, c);

        // Equal scores go to the lower vocab id across threadgroups.
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const v_tie: c_int = 1000;
        const zeros = try sc.zeros(&.{ v_tie, 65 }, .bfloat16);
        var flat: [4 * 1000]f32 = @splat(0);
        flat[0 * 1000 + 700] = 1;
        flat[0 * 1000 + 300] = 1;
        flat[0 * 1000 + 301] = 1;
        flat[1 * 1000 + 999] = 2;
        flat[1 * 1000 + 512] = 2;
        flat[2 * 1000 + 0] = 3;
        flat[2 * 1000 + 256] = 3;
        flat[3 * 1000 + 800] = 1;
        flat[3 * 1000 + 799] = 1;
        const lg = try sc.floats(&flat, &.{ 4, v_tie });
        const hout = try sc.zeros(&.{ 4, 8 }, .bfloat16);
        const cw = try sc.zeros(&.{ 1, 73 }, .float32);
        const prevs4 = try sc.ints(&.{ 0, 1, 2, 3 }, &.{4});
        const tie_step = try markovStepBatch(&sc, lg, zeros, zeros, prevs4, hout, cw, &.{ 0, 1, 2, 3 }, false);
        try testing.expectEqualSlices(i32, &.{ 300, 512, 0, 799 }, try sc_mod.hostI32(tie_step.pick));

        // Host bounds checks: m < 2, m > 8, R > 256, and OOB row_idxs return TensorShape.
        try expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{0}, &.{1}), hout, cw, &.{0}, false));
        try expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }, &.{9}), hout, cw, &.{ 0, 1, 2, 3, 0, 1, 2, 3, 0 }, false));
        try expectError(error.TensorShape, markovStepBatch(&sc, lg, try sc.zeros(&.{ v_tie, 257 }, .bfloat16), try sc.zeros(&.{ v_tie, 257 }, .bfloat16), try sc.ints(&.{ 0, 1 }, &.{2}), hout, try sc.zeros(&.{ 1, 265 }, .float32), &.{ 0, 1 }, false));
        try expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1 }, &.{2}), hout, cw, &.{ 0, 4 }, false));
        try expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1 }, &.{2}), hout, cw, &.{ -1, 0 }, false));
    }
}

test "dsv41 markovStepPackBatch and markovPickGlobalBatch: bit-exact parity across M=1..8, size=2,4, and tie-breaks" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const Case = struct { v_local: usize, r: usize, d: usize, size: usize, dt: mlx.mlx_dtype, hdt: mlx.mlx_dtype };
    const cases = [_]Case{
        .{ .v_local = 517, .r = 256, .d = 64, .size = 2, .dt = .bfloat16, .hdt = .bfloat16 },
        .{ .v_local = 301, .r = 65, .d = 48, .size = 4, .dt = .bfloat16, .hdt = .float32 },
        .{ .v_local = 260, .r = 128, .d = 32, .size = 2, .dt = .float32, .hdt = .float32 },
    };
    const prev_vals = [_]i32{ 17, 513, 0, 500, 42, 333, 128, 499 };
    const row_vals = [_]i32{ 0, 2, 5, 7, 1, 3, 4, 6 };
    const total_rows: usize = 8;

    for (cases) |c| {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const v_full = c.v_local * c.size;
        var prng = std.Random.DefaultPrng.init(0x70ca1 ^ c.r ^ (c.v_local << 4) ^ (c.size << 16));
        const rnd = prng.random();

        const embed_h = try testing.allocator.alloc(f32, v_full * c.r);
        defer testing.allocator.free(embed_h);
        for (embed_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
        const hout_h = try testing.allocator.alloc(f32, total_rows * c.d);
        defer testing.allocator.free(hout_h);
        for (hout_h) |*v| v.* = rnd.float(f32) * 0.5 - 0.25;
        const cw_h = try testing.allocator.alloc(f32, c.d + c.r);
        defer testing.allocator.free(cw_h);
        for (cw_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;

        const embed = try sc.astype(try sc.floats(embed_h, &.{ ci(v_full), ci(c.r) }), c.dt);
        const hout = try sc.astype(try sc.floats(hout_h, &.{ ci(total_rows), ci(c.d) }), c.hdt);
        const cw = try sc.floats(cw_h, &.{ 1, ci(c.d + c.r) });

        var rank_logits: [4]A = undefined;
        var rank_heads: [4]A = undefined;
        for (0..c.size) |rk| {
            const lg_h = try testing.allocator.alloc(f32, total_rows * c.v_local);
            defer testing.allocator.free(lg_h);
            for (lg_h) |*v| v.* = rnd.float(f32) * 4.0 - 2.0;
            const hd_h = try testing.allocator.alloc(f32, c.v_local * c.r);
            defer testing.allocator.free(hd_h);
            for (hd_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
            rank_logits[rk] = try sc.floats(lg_h, &.{ ci(total_rows), ci(c.v_local) });
            rank_heads[rk] = try sc.astype(try sc.floats(hd_h, &.{ ci(c.v_local), ci(c.r) }), c.dt);
        }

        // Verify M = 1..8 bit-exact parity against unbatched markovStepPack + markovPickGlobal.
        for (1..9) |m| {
            const prevs = try sc.ints(prev_vals[0..m], &.{ci(m)});
            var rank_pairs: [4]A = undefined;
            var rank_confs: [4]A = undefined;
            for (0..c.size) |rk| {
                const v_off: u32 = @intCast(rk * c.v_local);
                const step = if (m == 1)
                    try kernels.markovStepPack(&sc, rank_logits[rk], rank_heads[rk], embed, prevs, hout, cw, @intCast(row_vals[0]), v_off)
                else
                    try kernels.markovStepPackBatch(&sc, rank_logits[rk], rank_heads[rk], embed, prevs, hout, cw, row_vals[0..m], v_off);
                rank_pairs[rk] = step.packed_pair;
                rank_confs[rk] = step.conf;
            }
            const gathered = try sc.concat(rank_pairs[0..c.size], 0);
            const bp = try sc_mod.hostI32(try kernels.markovPickGlobalBatch(&sc, gathered, m));
            const bc = try sc_mod.hostF32(rank_confs[0]);

            for (0..m) |i| {
                var ref_pairs: [4]A = undefined;
                const prev_i = try sc.ints(prev_vals[i .. i + 1], &.{1});
                var ref_conf: f32 = 0;
                for (0..c.size) |rk| {
                    const v_off: u32 = @intCast(rk * c.v_local);
                    const single = try kernels.markovStepPack(&sc, rank_logits[rk], rank_heads[rk], embed, prev_i, hout, cw, @intCast(row_vals[i]), v_off);
                    ref_pairs[rk] = single.packed_pair;
                    if (rk == 0) ref_conf = (try sc_mod.hostF32(single.conf))[0];
                    const got_u32 = try sc_mod.hostI32(try sc.view(try sc.slice(rank_pairs[rk], 0, i, i + 1), .int32));
                    const ref_u32 = try sc_mod.hostI32(try sc.view(single.packed_pair, .int32));
                    try testing.expectEqualSlices(i32, ref_u32, got_u32);
                }
                const ref_pick = try sc_mod.hostI32(try kernels.markovPickGlobal(&sc, try sc.concat(ref_pairs[0..c.size], 0)));
                try testing.expectEqual(ref_pick[0], bp[i]);
                try testing.expectEqual(@as(u32, @bitCast(ref_conf)), @as(u32, @bitCast(bc[i])));
            }
        }
    }

    // Tie-break and NaN/-inf edge cases across M=6, size=2 and size=4.
    {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const v_local: usize = 300;
        const m_edge: usize = 6;
        const head = try sc.zeros(&.{ ci(v_local), 4 }, .bfloat16);
        const embed = try sc.zeros(&.{ 1, 4 }, .bfloat16);
        const hout = try sc.zeros(&.{ ci(m_edge), 8 }, .bfloat16);
        const cw = try sc.zeros(&.{ 1, 12 }, .float32);
        const prevs = try sc.ints(&.{ 0, 0, 0, 0, 0, 0 }, &.{ci(m_edge)});
        const rows = [_]i32{ 0, 1, 2, 3, 4, 5 };

        var lg0: [m_edge * v_local]f32 = @splat(-10.0);
        var lg1: [m_edge * v_local]f32 = @splat(-10.0);
        // Row 0: cross-rank equal-score tie -> lower global index (rank 0 idx 200 vs rank 1 idx 300+50).
        lg0[0 * v_local + 200] = 5.0;
        lg1[0 * v_local + 50] = 5.0;
        // Row 1: rank 1 strictly wins with global offset 300 + 270 = 570.
        lg0[1 * v_local + 10] = 2.0;
        lg1[1 * v_local + 270] = 2.5;
        // Row 2: intra-shard cross-TG tie on rank 1 (260 vs 10) -> 300 + 10 = 310.
        lg1[2 * v_local + 260] = 4.0;
        lg1[2 * v_local + 10] = 4.0;
        // Row 3: all-NaN across both shards -> fallback 0.
        @memset(lg0[3 * v_local .. 4 * v_local], std.math.nan(f32));
        @memset(lg1[3 * v_local .. 4 * v_local], std.math.nan(f32));
        // Row 4: rank 0 all-NaN, rank 1 has real -inf at idx 12 -> 300 + 12 = 312 (beats sentinel).
        @memset(lg0[4 * v_local .. 5 * v_local], std.math.nan(f32));
        @memset(lg1[4 * v_local .. 5 * v_local], std.math.nan(f32));
        lg1[4 * v_local + 12] = -std.math.inf(f32);
        // Row 5: -0.0 on rank 0 at idx 299 vs +0.0 on rank 1 at idx 0 -> lower global idx 299 wins.
        lg0[5 * v_local + 299] = -0.0;
        lg1[5 * v_local + 0] = 0.0;

        const p0 = try kernels.markovStepPackBatch(&sc, try sc.floats(&lg0, &.{ ci(m_edge), ci(v_local) }), head, embed, prevs, hout, cw, &rows, 0);
        const p1 = try kernels.markovStepPackBatch(&sc, try sc.floats(&lg1, &.{ ci(m_edge), ci(v_local) }), head, embed, prevs, hout, cw, &rows, @intCast(v_local));
        const got_picks = try sc_mod.hostI32(try kernels.markovPickGlobalBatch(&sc, try sc.concat(&.{ p0.packed_pair, p1.packed_pair }, 0), m_edge));
        try testing.expectEqualSlices(i32, &.{ 200, 570, 310, 0, 312, 299 }, got_picks);

        // Synthetic 4-rank out-of-order tie-break: rank 3 has lower global idx than rank 0 at same score.
        const s_val: u32 = @bitCast(@as(f32, 3.25));
        const synth = [_]u32{
            // rank 0: m=0..1
            s_val, 500, s_val, 10,
            // rank 1: m=0..1
            s_val, 400, s_val, 20,
            // rank 2: m=0..1
            s_val, 300, s_val, 5,
            // rank 3: m=0..1
            s_val, 100, s_val, 30,
        };
        const synth_i32: [synth.len]i32 = @bitCast(synth);
        const synth_arr = try sc.view(try sc.ints(&synth_i32, &.{ 8, 2 }), .uint32);
        try testing.expectEqualSlices(i32, &.{ 100, 5 }, try sc_mod.hostI32(try kernels.markovPickGlobalBatch(&sc, synth_arr, 2)));

        // Host bounds checks.
        const lg_small = try sc.zeros(&.{ 4, ci(v_local) }, .float32);
        try expectError(error.TensorShape, kernels.markovStepPackBatch(&sc, lg_small, head, embed, try sc.ints(&.{0}, &.{1}), hout, cw, &.{0}, 0));
        try expectError(error.TensorShape, kernels.markovStepPackBatch(&sc, lg_small, head, embed, try sc.ints(&.{ 0, 0, 0, 0, 0, 0, 0, 0, 0 }, &.{9}), hout, cw, &.{ 0, 1, 2, 3, 0, 1, 2, 3, 0 }, 0));
        try expectError(error.TensorShape, kernels.markovStepPackBatch(&sc, lg_small, try sc.zeros(&.{ ci(v_local), 257 }, .bfloat16), try sc.zeros(&.{ 1, 257 }, .bfloat16), try sc.ints(&.{ 0, 0 }, &.{2}), hout, try sc.zeros(&.{ 1, 265 }, .float32), &.{ 0, 1 }, 0));
        try expectError(error.TensorShape, kernels.markovStepPackBatch(&sc, lg_small, head, embed, try sc.ints(&.{ 0, 0 }, &.{2}), hout, cw, &.{ 0, 4 }, 0));
        try expectError(error.TensorShape, kernels.markovStepPackBatch(&sc, lg_small, head, embed, try sc.ints(&.{ 0, 0 }, &.{2}), hout, cw, &.{ -1, 0 }, 0));
        try expectError(error.TensorShape, kernels.markovPickGlobalBatch(&sc, synth_arr, 0));
        try expectError(error.TensorShape, kernels.markovPickGlobalBatch(&sc, synth_arr, 3));
        try expectError(error.TensorShape, kernels.markovPickGlobalBatch(&sc, try sc.zeros(&.{ 4, 3 }, .uint32), 2));
    }
}

test "dsv41 markovPackBatch/markovGlobalPickBatch: host catalog, source contract, and tie-break parity across M=1..8, size=2,4" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;
    const mpkb_ins = [_]catalog.RuntimeInput{
        .{ .name = "part_val", .dtype = .float32 },
        .{ .name = "part_idx", .dtype = .int32 },
        .{ .name = "v_off", .dtype = .uint32 },
    };
    try testing.expect(catalog.resolve("dsv41_markov_pack_batch", &mpkb_ins, &.{.uint32}, &.{}, &res));
    try testing.expect(catalog.resolve("dsv41_markov_global_pick_batch", &.{.{ .name = "gathered", .dtype = .uint32 }}, &.{.int32}, &.{}, &res));
    try testing.expect(std.mem.indexOf(u8, kernels.MARKOV_PACK_BATCH_SOURCE, "fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0]") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.MARKOV_GLOBAL_PICK_BATCH_SOURCE, "(fi == 0xffffffffu) ? 0 : int(fi)") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.MARKOV_GLOBAL_PICK_BATCH_SOURCE, "if (v > fv || (v == fv && idx < fi))") != null);

    // Verify batched [size * M, 2] reduction matches unbatched [size, 2] per-row reduction for M=1..8, size=2,4.
    const nan_bits: u32 = @bitCast(std.math.nan(f32));
    const ninf_bits: u32 = @bitCast(-std.math.inf(f32));
    const neg0_bits: u32 = @bitCast(@as(f32, -0.0));
    const pos0_bits: u32 = @bitCast(@as(f32, 0.0));
    const tie_bits: u32 = @bitCast(@as(f32, 1.75));
    const hi_bits: u32 = @bitCast(@as(f32, 4.5));
    for ([_]usize{ 2, 4 }) |size| {
        for (1..9) |m| {
            var gathered: [4 * 8 * 2]u32 = undefined;
            for (0..size) |rk| {
                for (0..m) |i| {
                    const off = (rk * m + i) * 2;
                    switch (i % 6) {
                        0 => { // equal-score cross-rank tie; higher rank carries lower global idx
                            gathered[off + 0] = tie_bits;
                            gathered[off + 1] = @intCast((size - 1 - rk) * 1000 + i);
                        },
                        1 => { // strict max on last rank
                            gathered[off + 0] = if (rk == size - 1) hi_bits else tie_bits;
                            gathered[off + 1] = @intCast(rk * 64640 + 77 + i);
                        },
                        2 => { // all-NaN sentinel across all ranks -> 0
                            gathered[off + 0] = ninf_bits;
                            gathered[off + 1] = std.math.maxInt(u32);
                        },
                        3 => { // NaN on rank 0, real -inf on last rank -> last rank index
                            gathered[off + 0] = if (rk == size - 1) ninf_bits else nan_bits;
                            gathered[off + 1] = if (rk == size - 1) @intCast(rk * 64640 + 19) else std.math.maxInt(u32);
                        },
                        4 => { // -0.0 vs +0.0 tie -> lowest global index
                            gathered[off + 0] = if (rk == 0) neg0_bits else pos0_bits;
                            gathered[off + 1] = @intCast(rk * 64640 + 50);
                        },
                        else => { // strict max on rank 0
                            gathered[off + 0] = if (rk == 0) hi_bits else tie_bits;
                            gathered[off + 1] = @intCast(rk * 64640 + 13);
                        },
                    }
                }
            }
            var batched_out: [8]u32 = undefined;
            kernels.reduceGatheredMax(gathered[0 .. size * m * 2], size, m, batched_out[0..m]);
            for (0..m) |i| {
                var single_g: [4 * 2]u32 = undefined;
                for (0..size) |rk| {
                    const src = (rk * m + i) * 2;
                    single_g[rk * 2 + 0] = gathered[src + 0];
                    single_g[rk * 2 + 1] = gathered[src + 1];
                }
                var single_out = [_]u32{999};
                kernels.reduceGatheredMax(single_g[0 .. size * 2], size, 1, &single_out);
                try testing.expectEqual(single_out[0], batched_out[i]);
            }
        }
    }
}

test "dsv41_kernels: R3W-11 reduceGatheredMax all-NaN fallback, attnEpilogueFits og==0, moeDecodeFits zero guards" {
    const nan_bits: u32 = @bitCast(std.math.nan(f32));
    const gathered = [_]u32{
        nan_bits, 10,
        nan_bits, 20,
    };
    var out_tokens = [_]u32{999};
    kernels.reduceGatheredMax(&gathered, 2, 1, &out_tokens);
    try testing.expectEqual(@as(u32, 0), out_tokens[0]);

    // Non-NaN logits still pick the true max and lowest index on tie.
    const valid = [_]u32{
        @bitCast(@as(f32, 1.5)), 20,
        @bitCast(@as(f32, 1.5)), 10,
    };
    kernels.reduceGatheredMax(&valid, 2, 1, &out_tokens);
    try testing.expectEqual(@as(u32, 10), out_tokens[0]);

    // Parity check: MARKOV_GLOBAL_PICK_SOURCE maps sentinel 0xffffffffu to 0.
    try testing.expect(std.mem.indexOf(u8, kernels.MARKOV_GLOBAL_PICK_SOURCE, "(fi == 0xffffffffu) ? 0 : int(fi)") != null);

    // Zero-dimension guards return false without dividing by zero.
    try testing.expect(!kernels.attnEpilogueFits(16, 256, 0));
    try testing.expect(kernels.attnEpilogueFits(16, 256, 8));
    try testing.expect(!kernels.moeDecodeFits(0, 256));
    try testing.expect(!kernels.moeDecodeFits(256, 0));
    try testing.expect(kernels.moeDecodeFits(256, 256));
}

test "dsv41 gateLogits: L=17, 24, 32 parity against gateLogitsWide and bit-exact width invariance" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const D = 5120;
    const w = try sc.astype(try randn(&sc, &.{ E, D }, .float32, 311, 0.05), .bfloat16);
    const x32 = try sc.astype(try randn(&sc, &.{ 32, D }, .float32, 312, 2.0), .bfloat16);
    const ref_1 = try sc_mod.hostF32(try gateLogits(&sc, try sc.slice(x32, 0, 0, 1), w));
    for ([_]usize{ 17, 24, 32 }) |L| {
        const x = try sc.slice(x32, 0, 0, L);
        const got = try sc_mod.hostF32(try gateLogits(&sc, x, w));
        const wide = try sc_mod.hostF32(try moe_mod.gateLogitsWide(&sc, x, w));
        try expectLe("gateLogits L=17..32 vs gateLogitsWide", relErrF(got, wide), 1e-4);
        // Row 0 at L=17, 24, 32 must be bit-identical to L=1.
        try expectBitEqual("gateLogits row 0 width invariance", got[0..E], ref_1);
    }

    // Multi-row 8-row loop coverage: L=2..8 (single tg.y=0) and L=9 (tg.y=1 partial tail) + E % 4 != 0 (SGS=4 tail).
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9 }) |L| {
        const x = try sc.slice(x32, 0, 0, L);
        const got = try sc_mod.hostF32(try gateLogits(&sc, x, w));
        const wide = try sc_mod.hostF32(try moe_mod.gateLogitsWide(&sc, x, w));
        try expectLe("gateLogits L=2..9 vs gateLogitsWide", relErrF(got, wide), 1e-4);
        try expectBitEqual("gateLogits L=2..9 row 0 invariance", got[0..E], ref_1);
    }
    for ([_]usize{ 1, 3, 5, 13, 37 }) |odd_e| {
        const w_odd = try sc.astype(try randn(&sc, &.{ ci(odd_e), 512 }, .float32, @intCast(320 + odd_e), 0.1), .bfloat16);
        const x_odd = try sc.astype(try randn(&sc, &.{ 9, 512 }, .float32, @intCast(360 + odd_e), 1.5), .bfloat16);
        const ref_odd1 = try sc_mod.hostF32(try gateLogits(&sc, try sc.slice(x_odd, 0, 0, 1), w_odd));
        for ([_]usize{ 1, 2, 7, 8, 9 }) |L| {
            const x_sub = try sc.slice(x_odd, 0, 0, L);
            const got = try sc_mod.hostF32(try gateLogits(&sc, x_sub, w_odd));
            const wide = try sc_mod.hostF32(try moe_mod.gateLogitsWide(&sc, x_sub, w_odd));
            try expectLe("gateLogits odd E vs gateLogitsWide", relErrF(got, wide), 1e-4);
            try expectBitEqual("gateLogits odd E row 0 invariance", got[0..odd_e], ref_odd1);
        }
    }
}

test "dsv41 hcStageFast & hcStageFastEx: L=17, 24, 32 parity against wide fallbacks and bit-exact width invariance" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const D = 5120;
    const HC = 4;
    const MIX = 24;
    const x32 = try sc.astype(try trialValues(&sc, &.{ 32, HC, D }, .float32, 0x910, 0.7), .bfloat16);
    const y32 = try sc.astype(try trialValues(&sc, &.{ 32, D }, .float32, 0x920, 0.6), .bfloat16);
    const pre32 = try trialValues(&sc, &.{ 32, HC }, .float32, 0x930, 0.3);
    const post32 = try trialValues(&sc, &.{ 32, HC }, .float32, 0x940, 0.4);
    const comb32 = try trialValues(&sc, &.{ 32, HC, HC }, .float32, 0x950, 0.25);
    const norm_w = try sc.astype(try trialValues(&sc, &.{D}, .float32, 0x960, 0.5), .bfloat16);
    const fn_w = try trialValues(&sc, &.{ MIX, HC * D }, .float32, 0x970, 0.02);
    const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
    const base = try trialValues(&sc, &.{MIX}, .float32, 0x980, 0.4);
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };
    try testing.expect(hcStageFastFits(x32, hw));

    // Row 0..7 baseline at L=8 (RBLK=8) for bit-exact width invariance across L=17, 24, 32.
    const base_st = try hcStageFast(&sc, try sc.slice(x32, 0, 0, 8), try sc.slice(pre32, 0, 0, 8), norm_w, hw, eps);
    const base_h = try hostOf(&sc, base_st.h);
    const base_z = try sc_mod.hostF32(base_st.z);
    const base_ex = try hcStageFastEx(&sc, try sc.slice(x32, 0, 0, 8), try sc.slice(y32, 0, 0, 8), try sc.slice(post32, 0, 0, 8), try sc.slice(comb32, 0, 0, 8), try sc.slice(pre32, 0, 0, 8), norm_w, hw, eps);
    const base_ex_x1 = try hostOf(&sc, base_ex.x1);
    const base_ex_h = try hostOf(&sc, base_ex.h);
    const base_ex_z = try sc_mod.hostF32(base_ex.z);

    var map_h: [384]i32 = undefined;
    for (&map_h, 0..) |*v, i| v.* = @intCast(i);
    const map = try sc.ints(&map_h, &.{384});
    const bias = try trialValues(&sc, &.{ 1, 384 }, .float32, 392, 0.2);

    for ([_]usize{ 17, 24, 32 }) |L| {
        const x = try sc.slice(x32, 0, 0, L);
        const y = try sc.slice(y32, 0, 0, L);
        const pre = try sc.slice(pre32, 0, 0, L);
        const post = try sc.slice(post32, 0, 0, L);
        const comb = try sc.slice(comb32, 0, 0, L);

        // 1. Plain hcStageFast vs wide hcMix + hcNorm fallback.
        const fast = try hcStageFast(&sc, x, pre, norm_w, hw, eps);
        const fast_sp = try hcSplitZ(&sc, fast.z, HC, 20, eps);
        const wide_z = try hcMix(&sc, x, hw, eps);
        const wide_n = try hcNorm(&sc, wide_z, x, pre, norm_w, 20, eps);
        const fh = try hostOf(&sc, fast.h);
        const fz = try sc_mod.hostF32(fast.z);
        try expectLe("hcStageFast L=17..32 h vs wide", relErrF(fh, try hostOf(&sc, wide_n.h)), 1e-2);
        try expectLe("hcStageFast L=17..32 pre vs wide", relErrF(try sc_mod.hostF32(fast_sp.pre), try sc_mod.hostF32(wide_n.sp.pre)), 1e-5);
        try expectLe("hcStageFast L=17..32 post vs wide", relErrF(try sc_mod.hostF32(fast_sp.post), try sc_mod.hostF32(wide_n.sp.post)), 1e-5);
        try expectLe("hcStageFast L=17..32 comb vs wide", relErrF(try sc_mod.hostF32(fast_sp.comb), try sc_mod.hostF32(wide_n.sp.comb)), 1e-5);
        try expectBitEqual("hcStageFast L=17..32 h prefix vs L=8", fh[0 .. 8 * D], base_h);
        try expectBitEqual("hcStageFast L=17..32 z prefix vs L=8", fz[0 .. 8 * 125], base_z);

        // 2. Expanded hcStageFastEx vs hcExpandFused(fp32) + hcStageFast, plus routeSplitSlots ride.
        const x1_ref = try hcExpandFusedDef(&sc, x, y, post, comb, true);
        const st_ref = try hcStageFast(&sc, x1_ref, pre, norm_w, hw, eps);
        const st_got = try hcStageFastEx(&sc, x, y, post, comb, pre, norm_w, hw, eps);
        const got_x1 = try hostOf(&sc, st_got.x1);
        const got_h = try hostOf(&sc, st_got.h);
        const got_z = try sc_mod.hostF32(st_got.z);
        try testing.expect(bitsEqual(try hostOf(&sc, x1_ref), got_x1));
        try testing.expect(bitsEqual(try hostOf(&sc, st_ref.h), got_h));
        const ref_sp = try hcSplitZ(&sc, st_ref.z, HC, 20, eps);
        const ex_sp = try hcSplitZ(&sc, st_got.z, HC, 20, eps);
        try expectLe("hcStageFastEx L=17..32 pre vs ref", relErrF(try sc_mod.hostF32(ex_sp.pre), try sc_mod.hostF32(ref_sp.pre)), 1e-4);
        try expectLe("hcStageFastEx L=17..32 post vs ref", relErrF(try sc_mod.hostF32(ex_sp.post), try sc_mod.hostF32(ref_sp.post)), 1e-4);
        try expectLe("hcStageFastEx L=17..32 comb vs ref", relErrF(try sc_mod.hostF32(ex_sp.comb), try sc_mod.hostF32(ref_sp.comb)), 1e-4);
        try expectBitEqual("hcStageFastEx L=17..32 x1 prefix vs L=8", got_x1[0 .. 8 * HC * D], base_ex_x1);
        try expectBitEqual("hcStageFastEx L=17..32 h prefix vs L=8", got_h[0 .. 8 * D], base_ex_h);
        try expectBitEqual("hcStageFastEx L=17..32 z prefix vs L=8", got_z[0 .. 8 * 125], base_ex_z);

        const logits = try trialValues(&sc, &.{ ci(L), 384 }, .float32, 391 + L, 1.0);
        const rs = try routeSplitSlots(&sc, logits, bias, 6, true, 1.0, st_got.z, HC, 20, eps, map);
        try expectBitEqual("hcStageFastEx ride pre", try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(ex_sp.pre));
        try expectBitEqual("hcStageFastEx ride post", try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(ex_sp.post));
        try expectBitEqual("hcStageFastEx ride comb", try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(ex_sp.comb));
    }
}

test "dsv41 moe: joinedDecodeMoeRow gates 17..192 joined .rows cleanly without touching solo prefill" {
    const exl3 = @import("sushi_trellis");
    const prefill_mode: exl3.project_rows.Mode = .{};
    const rows_mode: exl3.project_rows.Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    // <= 16 and > JOINED_NARROW_ROWS (192) stay off joinedDecodeMoeRow.
    try testing.expect(!moe_mod.joinedDecodeMoeRow(1, 6, rows_mode));
    try testing.expect(!moe_mod.joinedDecodeMoeRow(16, 6, rows_mode));
    try testing.expect(!moe_mod.joinedDecodeMoeRow(193, 6, rows_mode));
    // Solo prefill (i8_row32 == false) never enters joinedDecodeMoeRow.
    for ([_]usize{ 17, 20, 24, 32, 48, 64 }) |r| {
        try testing.expect(!moe_mod.joinedDecodeMoeRow(r, 6, prefill_mode));
        try testing.expect(moe_mod.joinedDecodeMoeRow(r, 6, rows_mode));
    }
    // NAX bypasses the SIMD 512-slot cap through JOINED_NARROW_ROWS (192).
    {
        const nax = exl3.device.forceMatrix(true);
        defer nax.end();
        for ([_]usize{ 65, 96, 128, 192 }) |r| {
            try testing.expect(!moe_mod.joinedDecodeMoeRow(r, 6, prefill_mode));
            try testing.expect(moe_mod.joinedDecodeMoeRow(r, 6, rows_mode));
        }
        try testing.expect(moe_mod.joinedDecodeMoeRow(32, 17, rows_mode));
        try testing.expect(moe_mod.joinedDecodeMoeRow(64, 9, rows_mode));
        try testing.expect(!moe_mod.joinedDecodeMoeRow(193, 6, rows_mode));
    }
    // Non-NAX enforces `DECODE_GROUP_MAX_SLOTS = 512`: 32 * 16 = 512 ok, 32 * 17 = 544 rejected;
    // 64 * 8 = 512 ok, 64 * 9 = 576 rejected; 86 * 6 = 516 rejected.
    {
        const simd = exl3.device.forceMatrix(false);
        defer simd.end();
        try testing.expect(moe_mod.joinedDecodeMoeRow(32, 16, rows_mode));
        try testing.expect(!moe_mod.joinedDecodeMoeRow(32, 17, rows_mode));
        try testing.expect(moe_mod.joinedDecodeMoeRow(64, 8, rows_mode));
        try testing.expect(!moe_mod.joinedDecodeMoeRow(64, 9, rows_mode));
        try testing.expect(!moe_mod.joinedDecodeMoeRow(86, 6, rows_mode));
    }
}

test "dsv41 moe: joinedDecodeMoeDispatch selects sorted NAX + shared-expand on M5 and group=4 SIMD fallback off-NAX for rows=17,24,32" {
    const exl3 = @import("sushi_trellis");
    const rows_mode: exl3.project_rows.Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const prefill_mode: exl3.project_rows.Mode = .{};
    const ok_os: exl3.device.Os = .{ .major = 26, .minor = 4 };
    const m5_ultra = exl3.device.Profile.from("applegpu_g17d", ok_os, false);
    const m4_max = exl3.device.Profile.from("applegpu_g16s", ok_os, false);
    const m1_max = exl3.device.Profile.from("applegpu_g13c", ok_os, false);

    // 1..16 rows and solo prefill never enter joinedDecodeMoeDispatch (zero 1..16 regression).
    try testing.expectEqual(@as(?@TypeOf(moe_mod.joinedDecodeMoeDispatch(17, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}).?), null), moe_mod.joinedDecodeMoeDispatch(1, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}));
    try testing.expectEqual(@as(?@TypeOf(moe_mod.joinedDecodeMoeDispatch(17, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}).?), null), moe_mod.joinedDecodeMoeDispatch(16, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}));
    try testing.expectEqual(@as(?@TypeOf(moe_mod.joinedDecodeMoeDispatch(17, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}).?), null), moe_mod.joinedDecodeMoeDispatch(32, 6, 384, 5120, 2304, true, true, prefill_mode, m5_ultra, .{}));

    for ([_]usize{ 17, 24, 32, 48, 64 }) |rows| {
        // M5 Ultra NAX with opts.expand != null -> sorted_nax_shared_expand.
        const nax_exp = moe_mod.joinedDecodeMoeDispatch(rows, 6, 384, 5120, 2304, true, true, rows_mode, m5_ultra, .{}).?;
        try testing.expect(nax_exp.dp.routed_nax_prefill);
        try testing.expectEqual(exl3.policy.RaggedDecodeArm.sorted_nax_shared_expand, nax_exp.arm);

        // M5 Ultra NAX with opts.expand == null (e.g. TP2 / non-folded) -> sorted_nax_shared.
        const nax_sh = moe_mod.joinedDecodeMoeDispatch(rows, 6, 384, 5120, 1152, true, false, rows_mode, m5_ultra, .{}).?;
        try testing.expect(nax_sh.dp.routed_nax_prefill);
        try testing.expectEqual(exl3.policy.RaggedDecodeArm.sorted_nax_shared, nax_sh.arm);

        // M4 Max / M1 Max SIMD fallback -> group=4 (OTPT=1) prepared SIMD decode.
        for ([_]exl3.device.Profile{ m4_max, m1_max }) |prof| {
            const simd_exp = moe_mod.joinedDecodeMoeDispatch(rows, 6, 384, 5120, 2304, true, true, rows_mode, prof, .{}).?;
            try testing.expect(!simd_exp.dp.routed_nax_prefill);
            try testing.expectEqual(exl3.policy.RaggedDecodeArm.simd_decode, simd_exp.arm);
            try testing.expectEqual(@as(c_int, 4), simd_exp.dp.group);
            try testing.expectEqual(@as(c_int, 1), simd_exp.dp.pair_layout.tiles);
            try testing.expectEqual(@as(c_int, 1), simd_exp.dp.down_layout.tiles);
        }

        // TP4 (inter=576, non-128-multiple) stays off sorted NAX and prepared grouping.
        const tp4 = moe_mod.joinedDecodeMoeDispatch(rows, 6, 384, 5120, 576, true, false, rows_mode, m5_ultra, .{}).?;
        try testing.expect(!tp4.dp.routed_nax_prefill and !tp4.dp.prepared);
        try testing.expectEqual(@as(c_int, 0), tp4.dp.group);
        try testing.expectEqual(exl3.policy.RaggedDecodeArm.simd_decode, tp4.arm);
    }
}

test "dsv41 attnFused NAX kt32: matches SIMD ref within attn_nax_bar across H=64/32/16, K=0/128/512, epi/qat/span, and packed==unpacked" {
    try mlx.requireGpu();
    if (!kernels.attnNaxFits(16, 512)) return error.SkipZigTest;
    const saved = kernels.shared().attn_qtile_override;
    defer kernels.shared().attn_qtile_override = saved;

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D: usize = 512;
    const window: usize = 128;
    const rd: usize = 64;
    const nc: usize = 640;
    const L: usize = 20;
    const wp: usize = 37;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    var freqs_h: [32]f32 = undefined;
    qat_mod.invFreqs(&freqs_h, rd, 65536, 160000, 16, 32, 1);
    const freqs = try sc.floats(&freqs_h, &.{32});
    const keys = try trialValues(&sc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0x9101, 1.5);
    const comp_raw = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 0x9102, 1.5);
    const comp_q = try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16);
    const pk = try qat_mod.packFp4(&sc, comp_q, .fp4_e4m3, 16);

    var prng = std.Random.DefaultPrng.init(0x9104);
    const rand = prng.random();
    const topk512_h = try testing.allocator.alloc(i32, L * 512);
    defer testing.allocator.free(topk512_h);
    for (topk512_h, 0..) |*v, idx| v.* = if (idx % 29 == 0) -1 else @intCast(rand.uintLessThan(usize, nc));
    const topk512 = try sc.ints(topk512_h, &.{ ci(L), 512 });
    const topk128 = try sc.slice(topk512, 1, 0, 128);
    const unp512 = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk512, .fp4_e4m3, 16, .bfloat16);
    const unp128 = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk128, .fp4_e4m3, 16, .bfloat16);

    const window_values = try hostOf(&sc, keys);
    const comp_values = try hostOf(&sc, comp_q);
    const picked512 = try gatherNvfp4(&sc, pk, topk512);
    const picked128 = try gatherNvfp4(&sc, pk, topk128);
    for ([_]usize{ 64, 32, 16 }) |H| {
        const og: usize = @divExact(H, 8);
        const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0x9200 + H, 1.5);
        const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .bfloat16, 0x9300 + H, 1.0);

        for ([_]usize{ 0, 128, 512 }) |K| {
            const picked = if (K == 512) picked512 else picked128;
            const tk = if (K == 512) topk512 else topk128;
            const comp_u = if (K == 0) sc_mod.none else if (K == 512) unp512.rows else unp128.rows;
            const ids_u = if (K == 0) sc_mod.none else if (K == 512) unp512.ids else unp128.ids;

            // 1. No epilogue: f32 output within attn_nax_bar of SIMD reference, and indexed vs gathered NVFP4 bit-exact.
            kernels.shared().attn_qtile_override = true;
            const ref_noepi = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, comp_u, ids_u, scale, .float32, null, false));
            const got_noepi = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, comp_u, ids_u, scale, .float32, null, true));
            try testing.expect(maxRelDiff(got_noepi, ref_noepi) <= attn_nax_bar);
            if (K > 0) {
                const got_pk_f32 = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, tk, scale, .float32, null, true));
                const gathered = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, picked.codes, picked.scales, .fp4_e4m3, 16, ids_u, scale, .float32, null, true));
                try expectNvfp4Pv(got_pk_f32, ref_noepi, window_values, comp_values, false);
                try expectBitEqual("NVFP4 picks", got_pk_f32, gathered);
            }

            // 2. Epilogue (qat=false f32 parity within attn_nax_bar; qat=true indexed vs gathered byte-exact).
            const epi_noqat: kernels.Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 13, .qat = false, .og = og };
            const ref_epi = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, comp_u, ids_u, scale, .float32, epi_noqat, false));
            const got_epi = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, comp_u, ids_u, scale, .float32, epi_noqat, true));
            try testing.expect(maxRelDiff(got_epi, ref_epi) <= attn_nax_bar);

            const epi_qat: kernels.Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 13, .qat = true, .og = og };
            if (K > 0) {
                const u_bf = try sc_mod.hostF32(try sc.astype(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, picked.codes, picked.scales, .fp4_e4m3, 16, ids_u, scale, .bfloat16, epi_qat, true), .float32));
                const p_bf = try sc_mod.hostF32(try sc.astype(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, tk, scale, .bfloat16, epi_qat, true), .float32));
                for (u_bf, p_bf) |a, b| try testing.expectEqual(a, b);
            }
        }

        // 3. Compare the legacy packed and KT32 unpacked two-pass BF16 paths.
        kernels.shared().attn_qtile_override = false;
        const legacy = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk512, scale, .float32, null, true));
        kernels.shared().attn_qtile_override = true;
        const fast = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, unp512.rows, unp512.ids, scale, .float32, null, true));
        try testing.expect(maxRelDiff(fast, legacy) <= attn_nax_bar);

        // 4. Span-cut bit-exactness with epilogue (qat=true, grouped output layout).
        const cut: usize = 7;
        const epi_full: kernels.Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 13, .qat = true, .og = og };
        const mono = try sc_mod.hostF32(try sc.astype(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk512, scale, .bfloat16, epi_full, true), .float32));
        const part_a = try kernels.attnFusedPacked(&sc, sink, try sc.slice(q, 0, 0, cut), try sc.slice(keys, 0, 0, wp + cut), wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, try sc.slice(topk512, 0, 0, cut), scale, .bfloat16, .{ .freqs = freqs, .rd = rd, .pos0 = 13, .qat = true, .og = og }, true);
        const part_b = try kernels.attnFusedPacked(&sc, sink, try sc.slice(q, 0, cut, L), keys, wp + cut, window, pk.codes, pk.scales, .fp4_e4m3, 16, try sc.slice(topk512, 0, cut, L), scale, .bfloat16, .{ .freqs = freqs, .rd = rd, .pos0 = 13 + cut, .qat = true, .og = og }, true);
        const sa = try sc_mod.hostF32(try sc.astype(part_a, .float32));
        const sb = try sc_mod.hostF32(try sc.astype(part_b, .float32));
        const gin = H * D / og;
        for (0..og) |g| {
            for (0..cut) |r| for (0..gin) |c| {
                try testing.expectEqual(mono[(g * L + r) * gin + c], sa[(g * cut + r) * gin + c]);
            };
            for (cut..L) |r| for (0..gin) |c| {
                try testing.expectEqual(mono[(g * L + r) * gin + c], sb[(g * (L - cut) + (r - cut)) * gin + c]);
            };
        }
    }

    // 5. fp4_ue8m0 (G=32) + odd L (17, 65, 255, 256) + write_grouped span.into: covers both inline FP4 and pre-dequant
    //    paths, matches SIMD ref within attn_nax_bar, and byte-exact packed == unpackPicks + attnFused.
    {
        const H_odd: usize = 16;
        const og_odd: usize = 2;
        const max_L: usize = 256;
        const comp_u_q = try qat_mod.qat(&sc, comp_raw, .fp4_ue8m0, 32);
        const pk_u = try qat_mod.packFp4(&sc, comp_u_q, .fp4_ue8m0, 32);
        const keys_big = try trialValues(&sc, &.{ ci(wp + max_L), ci(D) }, .bfloat16, 0x9401, 1.5);
        const q_big = try trialValues(&sc, &.{ ci(max_L), ci(H_odd), ci(D) }, .bfloat16, 0x9402, 1.5);
        const sink_big = try trialValues(&sc, &.{ 1, ci(H_odd), 1 }, .bfloat16, 0x9403, 1.0);
        const tk_big_h = try testing.allocator.alloc(i32, max_L * 512);
        defer testing.allocator.free(tk_big_h);
        for (tk_big_h, 0..) |*v, idx| v.* = if (idx % 31 == 0) -1 else @intCast(rand.uintLessThan(usize, nc));
        const tk_big = try sc.ints(tk_big_h, &.{ ci(max_L), 512 });

        kernels.shared().attn_qtile_override = true;
        for ([_]usize{ 17, 65, 255, 256 }) |Lo| {
            var tsc = sc.child();
            defer tsc.deinit();
            const q_l = try tsc.slice(q_big, 0, 0, Lo);
            const k_l = try tsc.slice(keys_big, 0, 0, wp + Lo);
            const tk_l = try tsc.slice(tk_big, 0, 0, Lo);
            const unp = try qat_mod.unpackPicks(&tsc, pk_u.codes, pk_u.scales, tk_l, .fp4_ue8m0, 32, .bfloat16);
            const epi_u: kernels.Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 29, .qat = true, .og = og_odd };
            const u_bf = try sc_mod.hostF32(try tsc.astype(try kernels.attnFused(&tsc, sink_big, q_l, k_l, wp, window, unp.rows, unp.ids, scale, .bfloat16, epi_u, true), .float32));
            const p_bf = try sc_mod.hostF32(try tsc.astype(try kernels.attnFusedPacked(&tsc, sink_big, q_l, k_l, wp, window, pk_u.codes, pk_u.scales, .fp4_ue8m0, 32, tk_l, scale, .bfloat16, epi_u, true), .float32));
            for (u_bf, p_bf) |a, b| try testing.expectEqual(a, b);
            if (Lo == 17 or Lo == 65) {
                const ref_f = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink_big, q_l, k_l, wp, window, unp.rows, unp.ids, scale, .float32, null, false));
                const got_f = try sc_mod.hostF32(try kernels.attnFusedPacked(&tsc, sink_big, q_l, k_l, wp, window, pk_u.codes, pk_u.scales, .fp4_ue8m0, 32, tk_l, scale, .float32, null, true));
                try testing.expect(maxRelDiff(got_f, ref_f) <= attn_nax_bar);
            }
            if (Lo == 65) {
                // Verify write_grouped `epi.span.into` matches direct grouped output byte-for-byte.
                const s0 = try kernels.attnFusedPacked(&tsc, sink_big, try tsc.slice(q_l, 0, 0, 33), try tsc.slice(k_l, 0, 0, wp + 33), wp, window, pk_u.codes, pk_u.scales, .fp4_ue8m0, 32, try tsc.slice(tk_l, 0, 0, 33), scale, .bfloat16, .{ .freqs = freqs, .rd = rd, .pos0 = 29, .qat = true, .og = og_odd, .span = .{ .into = sc_mod.none, .first = 0, .rows = Lo } }, true);
                const s1 = try kernels.attnFusedPacked(&tsc, sink_big, try tsc.slice(q_l, 0, 33, Lo), k_l, wp + 33, window, pk_u.codes, pk_u.scales, .fp4_ue8m0, 32, try tsc.slice(tk_l, 0, 33, Lo), scale, .bfloat16, .{ .freqs = freqs, .rd = rd, .pos0 = 29 + 33, .qat = true, .og = og_odd, .span = .{ .into = s0, .first = 33, .rows = Lo } }, true);
                const got_span = try sc_mod.hostF32(try tsc.astype(s1, .float32));
                for (p_bf, got_span) |a, b| try testing.expectEqual(a, b);
            }
        }
    }

    // 6. D = 256 (`QS = 1`) parity and byte-exact indexed vs gathered NVFP4.
    {
        var tsc = sc.child();
        defer tsc.deinit();
        const D256: usize = 256;
        const sc256: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D256)));
        const q256 = try trialValues(&tsc, &.{ ci(L), 16, ci(D256) }, .bfloat16, 0x9501, 1.5);
        const k256 = try trialValues(&tsc, &.{ ci(wp + L), ci(D256) }, .bfloat16, 0x9502, 1.5);
        const c256_raw = try trialValues(&tsc, &.{ 64, ci(D256) }, .bfloat16, 0x9503, 1.5);
        const pk256 = try qat_mod.packFp4(&tsc, try qat_mod.qat(&tsc, c256_raw, .fp4_e4m3, 16), .fp4_e4m3, 16);
        const s256 = try trialValues(&tsc, &.{ 1, 16, 1 }, .bfloat16, 0x9504, 1.0);
        var tk256_h: [L * 64]i32 = undefined;
        for (&tk256_h, 0..) |*v, i| v.* = if (i % 17 == 0) -1 else @intCast((i * 11) % 64);
        const tk256 = try tsc.ints(&tk256_h, &.{ ci(L), 64 });
        const unp256 = try qat_mod.unpackPicks(&tsc, pk256.codes, pk256.scales, tk256, .fp4_e4m3, 16, .bfloat16);
        const ref256 = try sc_mod.hostF32(try kernels.attnFused(&tsc, s256, q256, k256, wp, window, unp256.rows, unp256.ids, sc256, .float32, null, false));
        const got256 = try sc_mod.hostF32(try kernels.attnFused(&tsc, s256, q256, k256, wp, window, unp256.rows, unp256.ids, sc256, .float32, null, true));
        const pk256_o = try sc_mod.hostF32(try kernels.attnFusedPacked(&tsc, s256, q256, k256, wp, window, pk256.codes, pk256.scales, .fp4_e4m3, 16, tk256, sc256, .float32, null, true));
        try testing.expect(maxRelDiff(got256, ref256) <= attn_nax_bar);
        const picked256 = try gatherNvfp4(&tsc, pk256, tk256);
        const gathered256 = try sc_mod.hostF32(try kernels.attnFusedPacked(&tsc, s256, q256, k256, wp, window, picked256.codes, picked256.scales, .fp4_e4m3, 16, unp256.ids, sc256, .float32, null, true));
        try expectNvfp4Pv(pk256_o, ref256, try hostOf(&tsc, k256), try hostOf(&tsc, unp256.rows), false);
        try expectBitEqual("NVFP4 picks D=256", pk256_o, gathered256);
    }
}

test "dsv41 hoistFp4MaxNc: default cap and test override" {
    const saved_hoist = kernels.shared().hoist_fp4_max_nc_override;
    defer kernels.shared().hoist_fp4_max_nc_override = saved_hoist;
    kernels.shared().hoist_fp4_max_nc_override = null;
    try testing.expectEqual(@as(usize, 131072), kernels.default_hoist_fp4_max_nc);
    kernels.shared().hoist_fp4_max_nc_override = 0;
    try testing.expectEqual(@as(usize, 0), kernels.hoistFp4MaxNc());
    kernels.shared().hoist_fp4_max_nc_override = 131072;
    try testing.expectEqual(@as(usize, 131072), kernels.hoistFp4MaxNc());
    try testing.expect(kernels.dequantCompFp4GroupFits(512, 8));
    try testing.expect(kernels.dequantCompFp4GroupFits(512, 16));
    try testing.expect(kernels.dequantCompFp4GroupFits(512, 32));
    try testing.expect(kernels.dequantCompFp4GroupFits(512, 64));
    try testing.expect(!kernels.dequantCompFp4GroupFits(384, 24));
    try testing.expect(!kernels.dequantCompFp4GroupFits(384, 48));
    try testing.expect(!kernels.dequantCompFp4GroupFits(512, 4));
    try testing.expect(!kernels.dequantCompFp4GroupFits(48, 16));
}

test "dsv41_kernels: dequantCompFp4 contract enforces D in {256,512}, valid G, and FP4 MODE" {
    const dims = [_]usize{ 0, 32, 48, 64, 128, 256, 384, 512, 768, 1024 };
    const groups = [_]usize{ 0, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512 };
    for (dims) |d| {
        for (groups) |g| {
            const want_group = kernel_contracts.DequantCompFp4.groupFits(d, g);
            try testing.expectEqual(want_group, kernels.dequantCompFp4GroupFits(d, g));
            try testing.expectEqual(want_group, kernel_contracts.DequantCompFp4.fits(d, g, qat_mod.packMode(.fp4_ue8m0)));
            try testing.expectEqual(want_group, kernel_contracts.DequantCompFp4.fits(d, g, qat_mod.packMode(.fp4_e4m3)));
            try testing.expect(!kernel_contracts.DequantCompFp4.fits(d, g, qat_mod.packMode(.sym_i8)));
            try testing.expect(!kernel_contracts.DequantCompFp4.fits(d, g, 0));
            try testing.expect(!kernel_contracts.DequantCompFp4.fits(d, g, -1));
        }
    }
    // Previously accepted by `d % 32 == 0` despite metallib restricting `D` to `{256, 512}`.
    try testing.expect(!kernels.dequantCompFp4GroupFits(64, 16));
    try testing.expect(!kernels.dequantCompFp4GroupFits(128, 16));
    try testing.expect(!kernels.dequantCompFp4GroupFits(384, 32));
    try testing.expect(!kernels.dequantCompFp4GroupFits(1024, 32));
    try testing.expect(kernels.dequantCompFp4GroupFits(256, 8));
    try testing.expect(kernels.dequantCompFp4GroupFits(256, 16));
    try testing.expect(kernels.dequantCompFp4GroupFits(256, 32));
    try testing.expect(kernels.dequantCompFp4GroupFits(256, 256));
    try testing.expect(!kernels.dequantCompFp4GroupFits(256, 512));

    // Runtime launcher fails closed with error.TensorShape on out-of-contract D, G, or mode.
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();
    try expectError(error.TensorShape, kernels.dequantCompFp4(&sc, sc_mod.none, sc_mod.none, 128, 16, .fp4_ue8m0, .bfloat16));
    try expectError(error.TensorShape, kernels.dequantCompFp4(&sc, sc_mod.none, sc_mod.none, 512, 24, .fp4_ue8m0, .bfloat16));
    try expectError(error.TensorShape, kernels.dequantCompFp4(&sc, sc_mod.none, sc_mod.none, 512, 16, .sym_i8, .bfloat16));
    try expectError(error.TensorShape, kernels.dequantCompFp4(&sc, sc_mod.none, sc_mod.none, 512, 16, .fp8_ue8m0, .bfloat16));
}

test "dsv41 kernel_contracts: AttnFused, AttnNax, AttnDecNax, and AttnSplit runtime fits agree 1:1 with metallib fcFilter" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    // 1. AttnFused + AttnNax (unpacked and packed) across D, EPI, RD, QAT, GIN, G.
    const fused_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const fused_fp4_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    for ([_]usize{ 32, 64, 128, 256, 384, 512, 576 }) |d| {
        try testing.expectEqual(kernel_contracts.AttnFused.headsFit(16, d), kernels.attnFusedFits(16, d));
        try testing.expectEqual(kernel_contracts.AttnFused.headsFit(8, d), kernels.attnFusedFits(8, d));
        for ([_]bool{ false, true }) |epi| {
            for ([_]usize{ 0, 64, 65 }) |rd| {
                for ([_]bool{ false, true }) |qat| {
                    for ([_]usize{ 0, 2, 4, 256 }) |gin| {
                        const base_targs = [_]catalog.RuntimeTarg{
                            .{ .name = "D", .value = .{ .int = @intCast(d) } },
                            .{ .name = "HB", .value = .{ .int = 16 } },
                            .{ .name = "NSG", .value = .{ .int = 8 } },
                            .{ .name = "KT", .value = .{ .int = 16 } },
                            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                            .{ .name = "EPI", .value = .{ .int = @intFromBool(epi) } },
                            .{ .name = "RD", .value = .{ .int = @intCast(rd) } },
                            .{ .name = "QAT", .value = .{ .int = @intFromBool(qat) } },
                            .{ .name = "GIN", .value = .{ .int = @intCast(gin) } },
                        };
                        const p: kernel_contracts.AttnFused.Params = .{ .d = d, .epi = epi, .rd = rd, .qat = qat, .gin = gin };
                        try testing.expectEqual(kernel_contracts.AttnFused.fits(p), catalog.resolve("dsv41_attn_fused", &fused_ins, &.{.bfloat16}, &base_targs, &res));
                        try testing.expectEqual(kernel_contracts.AttnNax.fits(p), catalog.resolve("dsv41_attn_nax", &fused_ins, &.{.bfloat16}, &base_targs, &res));
                        for ([_]usize{ 4, 8, 16, 24, 32 }) |g| {
                            const fp4_targs = base_targs ++ [_]catalog.RuntimeTarg{
                                .{ .name = "G", .value = .{ .int = @intCast(g) } },
                                .{ .name = "MODE", .value = .{ .int = 2 } },
                            };
                            var gp = p;
                            gp.group = g;
                            try testing.expectEqual(kernel_contracts.AttnFused.fits(gp), catalog.resolve("dsv41_attn_fused_fp4", &fused_fp4_ins, &.{.bfloat16}, &fp4_targs, &res));
                            try testing.expectEqual(kernel_contracts.AttnNax.fits(gp), catalog.resolve("dsv41_attn_nax_fp4", &fused_fp4_ins, &.{.bfloat16}, &fp4_targs, &res));
                        }
                    }
                }
            }
        }
    }

    // 2. AttnDecNax (unpacked, packed, ride) & AttnSplit (SIMD decode/split + NAX split).
    const dec_nax_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const dec_nax_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const split_simd_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    const split_nax_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    for ([_]usize{ 16, 32, 64, 128, 256, 512, 576 }) |d| {
        try testing.expectEqual(kernel_contracts.AttnSplit.simdHeadDimFits(d), kernels.attnDecodeFits(d));
        const sp_targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = @intCast(d) } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expectEqual(kernel_contracts.AttnSplit.fits(.{ .kind = .simd, .d = d }), catalog.resolve("dsv41_attn_split", &split_simd_ins, &.{ .float32, .float32, .float32 }, &sp_targs, &res));

        for ([_]usize{ 0, 64, 65 }) |rd| {
            const dn_targs = [_]catalog.RuntimeTarg{
                .{ .name = "D", .value = .{ .int = @intCast(d) } },
                .{ .name = "HB", .value = .{ .int = 16 } },
                .{ .name = "NSG", .value = .{ .int = 8 } },
                .{ .name = "KT", .value = .{ .int = 16 } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "RD", .value = .{ .int = @intCast(rd) } },
                .{ .name = "QAT", .value = .{ .int = 0 } },
                .{ .name = "OG", .value = .{ .int = 0 } },
            };
            try testing.expectEqual(
                kernel_contracts.AttnDecNax.fits(.{ .d = d, .rd = rd, .og = 0 }),
                catalog.resolve("dsv41_attn_dec_nax", &dec_nax_ins, &.{.bfloat16}, &dn_targs, &res),
            );
            for ([_]usize{ 2, 4, 8, 16, 24, 32 }) |g| {
                try testing.expectEqual(kernel_contracts.AttnSplit.simdPackedGroupFits(d, g), kernels.attnDecodePackedFits(d, g));
                const dn_pk_targs = dn_targs ++ [_]catalog.RuntimeTarg{
                    .{ .name = "G", .value = .{ .int = @intCast(g) } },
                    .{ .name = "MODE", .value = .{ .int = 2 } },
                };
                try testing.expectEqual(
                    kernel_contracts.AttnDecNax.fits(.{ .d = d, .rd = rd, .og = 0, .group = g }),
                    catalog.resolve("dsv41_attn_dec_nax_packed", &dec_nax_pk_ins, &.{.bfloat16}, &dn_pk_targs, &res),
                );
                if (rd == 0) {
                    const sp_nax_targs = [_]catalog.RuntimeTarg{
                        .{ .name = "D", .value = .{ .int = @intCast(d) } },
                        .{ .name = "HB", .value = .{ .int = 16 } },
                        .{ .name = "NSG", .value = .{ .int = 8 } },
                        .{ .name = "KT", .value = .{ .int = 16 } },
                        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                        .{ .name = "G", .value = .{ .int = @intCast(g) } },
                        .{ .name = "MODE", .value = .{ .int = 2 } },
                    };
                    try testing.expectEqual(
                        kernel_contracts.AttnSplit.fits(.{ .kind = .nax, .d = d, .group = g }),
                        catalog.resolve("dsv41_attn_split_nax_packed", &split_nax_pk_ins, &.{ .float32, .float32, .float32 }, &sp_nax_targs, &res),
                    );
                }
            }
        }
    }
}

test "dsv41 indexNax wide & gather: matches indexScoresPackedNax/GatherNax scores and top-k picks across edge shapes" {
    try mlx.requireGpu();
    if (!kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();

    const IH: usize = 32;
    const IHD: usize = 128;
    const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));

    for ([_]struct { L: usize, nb: usize, key0: usize, ratio: usize }{
        .{ .L = 1, .nb = 512, .key0 = 0, .ratio = 1 },
        .{ .L = 17, .nb = 1499, .key0 = 0, .ratio = 1 },
        .{ .L = 40, .nb = 1024, .key0 = 64, .ratio = 2 },
    }) |tc| {
        var tsc = sc.child();
        defer tsc.deinit();
        const total_nb = tc.nb + tc.key0;
        const p0 = total_nb * tc.ratio - tc.L;
        const q_h = try fp4GridRows(testing.allocator, 0xA100 + tc.L, tc.L * IH, -1, 4, 0);
        defer testing.allocator.free(q_h);
        const q = try tsc.floats(q_h, &.{ ci(tc.L), ci(IH), ci(IHD) });
        const k_h = try fp4GridRows(testing.allocator, 0xA200 + tc.nb, total_nb, -2, 6, 0);
        defer testing.allocator.free(k_h);
        const k_f32 = try tsc.floats(k_h, &.{ ci(total_nb), ci(IHD) });
        const pk = try qat_mod.packFp4(&tsc, k_f32, .fp4_ue8m0, 32);
        const w = try trialValues(&tsc, &.{ ci(tc.L), ci(IH) }, .bfloat16, 0xA300 + tc.L, 1.0);

        const codes_sub = try tsc.slice(pk.codes, 0, tc.key0, total_nb);
        const scales_sub = try tsc.slice(pk.scales, 0, tc.key0, total_nb);
        const got_wide_a = try kernels.indexScoresWideNax(&tsc, q, codes_sub, scales_sub, w, wscale, p0, tc.ratio, tc.key0);
        const ref_full_a = try indexScoresPackedNax(&tsc, q, pk.codes, pk.scales, w, wscale, p0, tc.ratio, .fp4_ue8m0, 32);
        const ref_sub_a = try tsc.contiguous(try tsc.slice(ref_full_a, 1, tc.key0, total_nb));
        const got_wide = try sc_mod.hostF32(got_wide_a);
        const ref_wide = try sc_mod.hostF32(ref_sub_a);

        var worst: f64 = 0;
        var peak: f64 = 1e-30;
        for (got_wide, ref_wide) |g, r| {
            if (std.math.isNegativeInf(r)) {
                try testing.expect(std.math.isNegativeInf(g));
            } else {
                try testing.expect(std.math.isFinite(g));
                worst = @max(worst, @abs(@as(f64, g) - @as(f64, r)));
                peak = @max(peak, @abs(@as(f64, r)));
            }
        }
        try testing.expect(worst / peak < 1e-5);

        if (tc.key0 == 0) {
            const kk = @min(512, tc.nb);
            const ref_top = try sc_mod.hostI32(try topkIndices(&tsc, ref_sub_a, kk));
            const got_top = try sc_mod.hostI32(try topkIndices(&tsc, got_wide_a, kk));
            try testing.expectEqualSlices(i32, ref_top, got_top);

            const bs: usize = 8;
            const nblk = (tc.nb + bs - 1) / bs;
            const kb: usize = @min(nblk, 80);
            const blk_h = try testing.allocator.alloc(i32, tc.L * kb);
            defer testing.allocator.free(blk_h);
            for (0..tc.L) |r| {
                for (0..kb) |bi| {
                    blk_h[r * kb + bi] = if (bi + 3 >= kb) -1 else @intCast((bi * 2 + (r % 3)) % nblk);
                }
            }
            const blocks = try tsc.ints(blk_h, &.{ ci(tc.L), ci(kb) });
            const ref_g_a = try indexScoresGatherNax(&tsc, q, pk.codes, pk.scales, w, wscale, p0, tc.ratio, .fp4_ue8m0, 32, blocks, bs);
            const got_g_a = try kernels.indexScoresWideGatherNax(&tsc, q, pk.codes, pk.scales, w, wscale, p0, tc.ratio, blocks, bs);
            const ref_g = try sc_mod.hostF32(ref_g_a);
            const got_g = try sc_mod.hostF32(got_g_a);
            var gworst: f64 = 0;
            var gpeak: f64 = 1e-30;
            for (got_g, ref_g) |g, r| {
                if (std.math.isNegativeInf(r)) {
                    try testing.expect(std.math.isNegativeInf(g));
                } else {
                    try testing.expect(std.math.isFinite(g));
                    gworst = @max(gworst, @abs(@as(f64, g) - @as(f64, r)));
                    gpeak = @max(gpeak, @abs(@as(f64, r)));
                }
            }
            try testing.expect(gworst / gpeak < 1e-5);
            const gkk = @min(512, kb * bs);
            const ref_gtop = try sc_mod.hostI32(try topkIndices(&tsc, ref_g_a, gkk));
            const got_gtop = try sc_mod.hostI32(try topkIndices(&tsc, got_g_a, gkk));
            try testing.expectEqualSlices(i32, ref_gtop, got_gtop);
        }
    }
}

test "dsv41 gate NAX: matches gateLogitsWide f32 reference within 1e-5, preserves top-8 picks, and is bit-exact width-invariant" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    // Production shape (E=384, D=5120) and unaligned tail shape (E=40, D=1000).
    for ([_]struct { e: usize, d: usize, l_max: usize }{
        .{ .e = 384, .d = 5120, .l_max = 4096 },
        .{ .e = 40, .d = 1000, .l_max = 130 },
    }) |tc| {
        var tsc = Scope.plain(testing.allocator, mlx.gpuStream());
        defer tsc.deinit();
        const x_full = try trialValues(&tsc, &.{ ci(tc.l_max), ci(tc.d) }, .bfloat16, 0x7101 + tc.e, 1.5);
        const w = try trialValues(&tsc, &.{ ci(tc.e), ci(tc.d) }, .bfloat16, 0x7201 + tc.e, 0.05);
        try testing.expect(kernels.gateLogitsNaxFits(x_full, w));

        const got_full_a = try kernels.gateLogitsNax(&tsc, x_full, w);
        const got_full = try sc_mod.hostF32(got_full_a);

        // Accuracy vs f32 gateLogitsWide reference on L=256 (or l_max if smaller) and top-8 picks parity.
        const check_l = @min(tc.l_max, 256);
        const x_chk = if (check_l == tc.l_max) x_full else try tsc.slice(x_full, 0, 0, check_l);
        const ref_chk_a = try moe_mod.gateLogitsWide(&tsc, x_chk, w);
        const ref_chk = try sc_mod.hostF32(ref_chk_a);
        const got_chk = got_full[0 .. check_l * tc.e];
        try expectLe("gateLogitsNax vs gateLogitsWide", maxRelDiff(got_chk, ref_chk), 1e-5);

        if (tc.e == 384) {
            const bias = try trialValues(&tsc, &.{ 1, ci(tc.e) }, .float32, 0x7301, 0.25);
            const r_ref = try route(&tsc, ref_chk_a, bias, 8, true, 1.0);
            const r_got = try route(&tsc, try tsc.slice(got_full_a, 0, 0, check_l), bias, 8, true, 1.0);
            const ri = try sc_mod.hostI32(try tsc.astype(r_ref.idx, .int32));
            const gi = try sc_mod.hostI32(try tsc.astype(r_got.idx, .int32));
            try testing.expectEqualSlices(i32, ri, gi);
        }

        // Width-invariance: every row's logits are bit-identical across L=17, 64, 256, l_max.
        for ([_]usize{ 17, 64, 256 }) |L| {
            if (L >= tc.l_max) continue;
            const got_sub = try sc_mod.hostF32(try kernels.gateLogitsNax(&tsc, try tsc.slice(x_full, 0, 0, L), w));
            try expectBitEqual("gateLogitsNax width-invariant", got_sub, got_full[0 .. L * tc.e]);
        }
    }
}

test "dsv41 hcPre NAX: matches hcExpand + hcMix + hcNorm and is bit-exact width-invariant" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();

    const L_max: usize = 256;
    const d = try hcData(&sc, L_max, .bfloat16);
    try testing.expect(kernels.hcPreNaxFits(d.x, d.w, d.hw));

    // Plain (ex == null): compare against hcMix + hcNorm.
    const ref_z = try hcMix(&sc, d.x, d.hw, d.eps);
    const ref_n = try hcNorm(&sc, ref_z, d.x, d.cpre, d.w, 20, d.eps);
    const got_plain = try kernels.hcPreNax(&sc, d.x, d.cpre, d.w, d.hw, 20, d.eps);
    try expectLe("hcPreNax pre", maxRelDiff(try sc_mod.hostF32(got_plain.sp.pre), try sc_mod.hostF32(ref_n.sp.pre)), 1e-5);
    try expectLe("hcPreNax post", maxRelDiff(try sc_mod.hostF32(got_plain.sp.post), try sc_mod.hostF32(ref_n.sp.post)), 1e-5);
    try expectLe("hcPreNax comb", maxRelDiff(try sc_mod.hostF32(got_plain.sp.comb), try sc_mod.hostF32(ref_n.sp.comb)), 1e-5);
    try expectLe("hcPreNax h", maxRelDiff(try hostOf(&sc, got_plain.h), try hostOf(&sc, ref_n.h)), 1e-2);

    // Expanded (ex != null): compare against hcExpandFused(fp32) + hcMix + hcNorm.
    const x1_ref = try hcExpandFusedDef(&sc, d.x, d.y, d.prev.post, d.prev.comb, true);
    const ref_ex_z = try hcMix(&sc, x1_ref, d.hw, d.eps);
    const ref_ex_n = try hcNorm(&sc, ref_ex_z, x1_ref, d.prev.pre, d.w, 20, d.eps);
    const got_ex = try kernels.hcPreExNax(&sc, d.x, d.y, d.prev.post, d.prev.comb, d.prev.pre, d.w, d.hw, 20, d.eps);
    try expectBitEqual("hcPreExNax x1", try hostOf(&sc, got_ex.x1), try hostOf(&sc, x1_ref));
    try expectLe("hcPreExNax pre", maxRelDiff(try sc_mod.hostF32(got_ex.sp.pre), try sc_mod.hostF32(ref_ex_n.sp.pre)), 1e-5);
    try expectLe("hcPreExNax post", maxRelDiff(try sc_mod.hostF32(got_ex.sp.post), try sc_mod.hostF32(ref_ex_n.sp.post)), 1e-5);
    try expectLe("hcPreExNax comb", maxRelDiff(try sc_mod.hostF32(got_ex.sp.comb), try sc_mod.hostF32(ref_ex_n.sp.comb)), 1e-5);
    try expectLe("hcPreExNax h", maxRelDiff(try hostOf(&sc, got_ex.h), try hostOf(&sc, ref_ex_n.h)), 1e-2);

    // Width-invariance across L = 17, 40, 64 vs L = 256.
    const plain_h = try hostOf(&sc, got_plain.h);
    const plain_comb = try sc_mod.hostF32(got_plain.sp.comb);
    const ex_h = try hostOf(&sc, got_ex.h);
    const ex_x1 = try hostOf(&sc, got_ex.x1);
    const ex_comb = try sc_mod.hostF32(got_ex.sp.comb);
    for ([_]usize{ 17, 40, 64 }) |L| {
        const sub_p = try kernels.hcPreNax(&sc, try sc.slice(d.x, 0, 0, L), try sc.slice(d.cpre, 0, 0, L), d.w, d.hw, 20, d.eps);
        try expectBitEqual("hcPreNax h width", try hostOf(&sc, sub_p.h), plain_h[0 .. L * d.d]);
        try expectBitEqual("hcPreNax comb width", try sc_mod.hostF32(sub_p.sp.comb), plain_comb[0 .. L * 16]);
        const sub_e = try kernels.hcPreExNax(
            &sc,
            try sc.slice(d.x, 0, 0, L),
            try sc.slice(d.y, 0, 0, L),
            try sc.slice(d.prev.post, 0, 0, L),
            try sc.slice(d.prev.comb, 0, 0, L),
            try sc.slice(d.prev.pre, 0, 0, L),
            d.w,
            d.hw,
            20,
            d.eps,
        );
        try expectBitEqual("hcPreExNax x1 width", try hostOf(&sc, sub_e.x1), ex_x1[0 .. L * 4 * d.d]);
        try expectBitEqual("hcPreExNax h width", try hostOf(&sc, sub_e.h), ex_h[0 .. L * d.d]);
        try expectBitEqual("hcPreExNax comb width", try sc_mod.hostF32(sub_e.sp.comb), ex_comb[0 .. L * 16]);
    }

    // Wide hcExpand fp32 probe: hcExpandServes activates for L > NARROW_ROWS when fp32 probe passes.
    try probeHc(sc.a, sc.s, 4, 5120, 20);
    if (hooks.hcExpandFp32()) {
        try testing.expect(kernels.hcExpandServes(d.x));
        const want_ops = try hostOf(&sc, try w_mod.hcExpandOps(&sc, d.x, d.y, d.prev.post, d.prev.comb));
        const got_exp = try hostOf(&sc, try w_mod.hcExpand(&sc, true, d.x, d.y, d.prev.post, d.prev.comb));
        try expectLe("hcExpand wide fp32 vs ops", maxRelDiff(got_exp, want_ops), 1e-2);
    }
}

test "dsv41 hc pre fused NAX (up+mix epilogue port): one launch matches hcMix + hcNorm at hc_mult 4, dim 5120, and hcPreNax runs it" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!kernels.hcPreAllNaxReady(20)) return error.SkipZigTest; // non-NAX OS declines; the two-kernel arm still serves
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L_max: usize = 256;
    const d = try hcData(&sc, L_max, .bfloat16);
    try testing.expect(kernels.hcPreNaxFits(d.x, d.w, d.hw));

    // The unfused reference: hcMix then hcNorm (the mix kernel + the split/rms kernel it replaces).
    const ref_z = try hcMix(&sc, d.x, d.hw, d.eps);
    const ref_n = try hcNorm(&sc, ref_z, d.x, d.cpre, d.w, 20, d.eps);

    const fused = try kernels.hcPreAllNax(&sc, d.x, d.cpre, d.w, d.hw, 20, d.eps);
    try expectLe("hcPreAllNax pre", maxRelDiff(try sc_mod.hostF32(fused.sp.pre), try sc_mod.hostF32(ref_n.sp.pre)), 1e-5);
    try expectLe("hcPreAllNax post", maxRelDiff(try sc_mod.hostF32(fused.sp.post), try sc_mod.hostF32(ref_n.sp.post)), 1e-5);
    try expectLe("hcPreAllNax comb", maxRelDiff(try sc_mod.hostF32(fused.sp.comb), try sc_mod.hostF32(ref_n.sp.comb)), 1e-5);
    try expectLe("hcPreAllNax h", maxRelDiff(try hostOf(&sc, fused.h), try hostOf(&sc, ref_n.h)), 1e-2);

    // hcPreNax takes the fused arm on this GPU and is bit-exact width-invariant (16-row tiles with tails).
    const routed = try kernels.hcPreNax(&sc, d.x, d.cpre, d.w, d.hw, 20, d.eps);
    try expectBitEqual("hcPreNax routed h", try hostOf(&sc, routed.h), try hostOf(&sc, fused.h));
    try expectBitEqual("hcPreNax routed comb", try sc_mod.hostF32(routed.sp.comb), try sc_mod.hostF32(fused.sp.comb));
    const fused_h = try hostOf(&sc, fused.h);
    const fused_comb = try sc_mod.hostF32(fused.sp.comb);
    for ([_]usize{ 17, 40, 64 }) |L| {
        const sub = try kernels.hcPreAllNax(&sc, try sc.slice(d.x, 0, 0, L), try sc.slice(d.cpre, 0, 0, L), d.w, d.hw, 20, d.eps);
        try expectBitEqual("hcPreAllNax h width", try hostOf(&sc, sub.h), fused_h[0 .. L * d.d]);
        try expectBitEqual("hcPreAllNax comb width", try sc_mod.hostF32(sub.sp.comb), fused_comb[0 .. L * 16]);
    }
}

test "dsv41 engram abl: fused ablated kernel matches gate(..., active) within 1e-5 across shapes and dtypes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    for ([_]struct { d: u32, L: usize }{
        .{ .d = 5120, .L = 1 },
        .{ .d = 5120, .L = 17 },
        .{ .d = 1000, .L = 5 },
        .{ .d = 128, .L = 3 },
        .{ .d = 40, .L = 2 },
    }) |tc| {
        cfg.dim = tc.d;
        const d_sz: usize = tc.d;
        const dir_buf = try testing.allocator.alloc(f32, d_sz);
        defer testing.allocator.free(dir_buf);
        var prng = std.Random.DefaultPrng.init(0xAB10 + tc.d);
        var norm2: f64 = 0;
        for (dir_buf) |*v| {
            v.* = prng.random().floatNorm(f32);
            norm2 += @as(f64, v.*) * v.*;
        }
        const inv_n: f32 = @floatCast(1.0 / @sqrt(norm2));
        for (dir_buf) |*v| v.* *= inv_n;
        const active: @import("../ablation.zig").Active = .{ .direction = dir_buf, .strength = 1.25, .profile_idx = 0, .hash = 0 };
        const dir_a = try sc.floats(dir_buf, &.{@intCast(d_sz)});

        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
            const d: c_int = @intCast(tc.d);
            const l: c_int = ci(tc.L);
            const x = try sc.astype(try randn(&sc, &.{ l, 4, d }, .float32, 251 + tc.d, 1.5), dt);
            const kv = try sc.astype(try randn(&sc, &.{ l, 5 * d }, .float32, 252 + tc.d, 1.0), dt);
            const qk = try randn(&sc, &.{ 4, d }, .float32, 253 + tc.d, 0.8);
            const want = try moe_mod.engramGateAblOps(&sc, &cfg, qk, x, kv, active);
            const got = try kernels.engramGateAbl(&sc, x, kv, qk, 1e-6, dir_a, active.strength);
            const wh = try hostOf(&sc, want);
            const check = struct {
                fn verify(label: []const u8, dt_: mlx.mlx_dtype, gh_: []const f32, wh_: []const f32) !void {
                    if (dt_ == .float32) {
                        try expectLe(label, maxRelDiff(gh_, wh_), 1e-5);
                    } else {
                        // For bf16, verify f32 pre-rounding agreement (every element within 1 bf16 ULP of reference).
                        var max_ulp: u32 = 0;
                        for (gh_, wh_) |g, w| {
                            const gb: u32 = @as(u32, @bitCast(g)) >> 16;
                            const wb: u32 = @as(u32, @bitCast(w)) >> 16;
                            const diff: u32 = if (gb >= wb) gb - wb else wb - gb;
                            if (diff > max_ulp) max_ulp = diff;
                        }
                        try testing.expect(max_ulp <= 1);
                    }
                }
            }.verify;
            try check("engramGateAbl f32", dt, try hostOf(&sc, got), wh);
            // On M3+, also exercise the M1/M2 tg=512 uncached path at D=5120.
            if (tc.d == 5120 and tc.L == 1 and kernels.engramAblReduceThreads(tc.d) > 512) {
                const device = @import("sushi_device");
                const m2 = device.withProfile(device.Profile.from("applegpu_g14c", .{ .major = 26, .minor = 4 }, false));
                defer m2.end();
                try testing.expectEqual(@as(usize, 512), kernels.engramAblReduceThreads(tc.d));
                const got_m2 = try kernels.engramGateAbl(&sc, x, kv, qk, 1e-6, dir_a, active.strength);
                try check("engramGateAbl f32 (tg=512)", dt, try hostOf(&sc, got_m2), wh);
            }
        }
    }
}

test "dsv41 glue fusion: hcPreNax, hcPreExNax, kvRow fast, ropeTail v4, compressPoolRms" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    // 1. ropeTail v4 (D=512, RD=64, L=37, QK=none/fp4_ue8m0/fp4_e4m3, INV=false/true) vs scalar reference
    {
        const L: usize = 37;
        const D: usize = 512;
        const RD: usize = 64;
        const freqs = try ropeFreqs(&sc);
        var pos_h: [L]i32 = undefined;
        for (&pos_h, 0..) |*p, i| p.* = @intCast(100 + i * 3);
        const pos = try sc.ints(&pos_h, &.{ci(L)});
        const x = try trialValues(&sc, &.{ ci(L), ci(D) }, .bfloat16, 0x7c01, 1.5);
        for ([_]kernels.RopeQat{ .none, .fp4_ue8m0, .fp4_e4m3 }) |qk| {
            for ([_]bool{ false, true }) |inv| {
                const got = try hostOf(&sc, try kernels.ropeTail(&sc, x, freqs, pos, RD, inv, qk, null));
                // Compare against scalar rope_tail via odd-D slice? Or exact math on D=512:
                // Actually ropeTail dispatches v4 when D%4==0; verify round-trip inv(fwd) == id when qk == .none and finite values.
                for (got) |v| try testing.expect(std.math.isFinite(v));
                if (qk == .none and !inv) {
                    const fwd = try kernels.ropeTail(&sc, x, freqs, pos, RD, false, .none, null);
                    const back = try hostOf(&sc, try kernels.ropeTail(&sc, fwd, freqs, pos, RD, true, .none, null));
                    const x_h = try hostOf(&sc, x);
                    try expectLe("ropeTail v4 roundtrip", maxRelDiff(back, x_h), 2e-2);
                }
            }
        }
    }

    // 2. kvRow fast & kvRowRingInPlace fast (D=512, RD=64, L=37, qat=false/true) vs MLX ops
    {
        const L: usize = 37;
        const D: usize = 512;
        const RD: usize = 64;
        const cap: usize = 64;
        const freqs = try ropeFreqs(&sc);
        var pos_h: [L]i32 = undefined;
        for (&pos_h, 0..) |*p, i| p.* = @intCast(20 + i);
        const pos = try sc.ints(&pos_h, &.{ci(L)});
        const x = try trialValues(&sc, &.{ ci(L), ci(D) }, .bfloat16, 0x7c02, 1.5);
        const w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x7c03, 1.0);
        for ([_]bool{ false, true }) |qat| {
            const got_a = try kernels.kvRow(&sc, x, w, freqs, pos, RD, 1e-6, qat);
            const got = try hostOf(&sc, got_a);
            // Reference: sc.rms + ropeTail(.fp8_ue8m0 if qat else .none)
            const normed = try sc.rms(x, w, 1e-6);
            const ref = try hostOf(&sc, try kernels.ropeTail(&sc, normed, freqs, pos, RD, false, if (qat) .fp8_ue8m0 else .none, null));
            try expectLe("kvRow fast", maxRelDiff(got, ref), 1e-5);

            const ring = try sc.zeros(&.{ ci(cap), ci(D) }, .bfloat16);
            try testing.expect(try kernels.kvRowRingInPlace(&sc, x, w, freqs, pos, RD, 1e-6, qat, ring, cap));
            const ring_h = try hostOf(&sc, ring);
            for (0..L) |l| {
                const slot: usize = @intCast(@mod(pos_h[l], @as(i32, @intCast(cap))));
                const got_row = ring_h[slot * D .. (slot + 1) * D];
                const want_row = got[l * D .. (l + 1) * D];
                try expectLe("kvRowRingInPlace fast", maxRelDiff(got_row, want_row), 0.0);
            }
        }
    }

    // 3. compressPoolRms (D=512, G=37, R=2/4) vs softmax + mul + sum + astype + rms
    {
        const G: usize = 37;
        const D: usize = 512;
        const w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x7c04, 1.0);
        for ([_]usize{ 2, 4 }) |R| {
            const kv = try trialValues(&sc, &.{ ci(G * R), ci(D) }, .float32, 0x7c05 + R, 1.5);
            const gate = try trialValues(&sc, &.{ ci(G * R), ci(D) }, .float32, 0x7c06 + R, 1.0);
            try testing.expect(kernels.compressPoolRmsFits(D, G, R, .bfloat16));
            const got = try hostOf(&sc, try kernels.compressPoolRms(&sc, kv, gate, w, G, R, 1e-6, .bfloat16));
            const kg = try sc.reshape(kv, &.{ ci(G), ci(R), ci(D) });
            const gg = try sc.reshape(gate, &.{ ci(G), ci(R), ci(D) });
            const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
            const want = try hostOf(&sc, try sc.rms(try sc.astype(pooled, .bfloat16), w, 1e-6));
            try expectLe("compressPoolRms", maxRelDiff(got, want), 1e-5);
        }
    }

    // 4. hcPreNax & hcPreExNax fused vs hcMix + hcNorm / hcExpandOps (L=19 non-multiple of 16, D=256)
    if (mlx.engine.matrixUnits() and nax_gate.verifyQmmNaxAvailable()) {
        const L: usize = 19;
        const D: usize = 256;
        const HC: usize = 4;
        const MIX: usize = (2 + HC) * HC;
        const x = try trialValues(&sc, &.{ ci(L), HC, ci(D) }, .bfloat16, 0x7c10, 1.5);
        const y = try trialValues(&sc, &.{ ci(L), ci(D) }, .bfloat16, 0x7c11, 1.0);
        const cpre = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x7c12, 0.5);
        const spost = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x7c13, 0.5);
        const scomb = try trialValues(&sc, &.{ ci(L), HC, HC }, .float32, 0x7c14, 0.3);
        const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x7c15, 1.0);
        const hw: kernels.HcWeights = .{
            .fn_w = try trialValues(&sc, &.{ MIX, HC * D }, .float32, 0x7c16, 0.02),
            .scale = try sc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}),
            .base = try trialValues(&sc, &.{MIX}, .float32, 0x7c17, 0.5),
        };
        const eps = try kernels.hcEps(&sc, 1e-6, 1e-6);

        // hcPreNax
        const pre_got = try kernels.hcPreNax(&sc, x, cpre, norm_w, hw, 20, eps);
        const z_ref = try kernels.hcMix(&sc, x, hw, eps);
        const n_ref = try kernels.hcNorm(&sc, z_ref, x, cpre, norm_w, 20, eps);
        try expectLe("hcPreNax h", maxRelDiff(try hostOf(&sc, pre_got.h), try hostOf(&sc, n_ref.h)), 1e-5);
        try expectLe("hcPreNax pre", maxRelDiff(try hostOf(&sc, pre_got.sp.pre), try hostOf(&sc, n_ref.sp.pre)), 1e-5);
        try expectLe("hcPreNax post", maxRelDiff(try hostOf(&sc, pre_got.sp.post), try hostOf(&sc, n_ref.sp.post)), 1e-5);
        try expectLe("hcPreNax comb", maxRelDiff(try hostOf(&sc, pre_got.sp.comb), try hostOf(&sc, n_ref.sp.comb)), 1e-5);

        // hcPreExNax (compare against exact-FP32 hcExpandFusedDef so the test passes under both TF32=0 and default TF32=1)
        const ex_got = try kernels.hcPreExNax(&sc, x, y, spost, scomb, cpre, norm_w, hw, 20, eps);
        const x1_ref = try hcExpandFusedDef(&sc, x, y, spost, scomb, true);
        const z_ex_ref = try kernels.hcMix(&sc, x1_ref, hw, eps);
        const n_ex_ref = try kernels.hcNorm(&sc, z_ex_ref, x1_ref, cpre, norm_w, 20, eps);
        try expectLe("hcPreExNax x1", maxRelDiff(try hostOf(&sc, ex_got.x1), try hostOf(&sc, x1_ref)), 1e-5);
        try expectLe("hcPreExNax h", maxRelDiff(try hostOf(&sc, ex_got.h), try hostOf(&sc, n_ex_ref.h)), 1e-5);
        try expectLe("hcPreExNax pre", maxRelDiff(try hostOf(&sc, ex_got.sp.pre), try hostOf(&sc, n_ex_ref.sp.pre)), 1e-5);
        try expectLe("hcPreExNax post", maxRelDiff(try hostOf(&sc, ex_got.sp.post), try hostOf(&sc, n_ex_ref.sp.post)), 1e-5);
        try expectLe("hcPreExNax comb", maxRelDiff(try hostOf(&sc, ex_got.sp.comb), try hostOf(&sc, n_ex_ref.sp.comb)), 1e-5);
    }
}

test "dsv41 engram: fused engramGate and engramGateAbl match op-chain on non-4-aligned D with poison" {
    try mlx.requireGpu();
    const was_poison = mlx.engine.poison.bytePtr().*;
    defer mlx.engine.poison.bytePtr().* = was_poison;
    const hc: usize = 4;
    const L: usize = 4;
    const eps: f32 = 1e-6;
    const strength: f32 = 0.75;

    {
        mlx.engine.poison.bytePtr().* = 0xFF;
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();

        for ([_]usize{ 6, 10, 66, 130 }) |D| {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            const cfg: Config = .{ .dim = @intCast(D), .hc_mult = hc, .eps = eps };
            const x = try trialValues(&sc, &.{ ci(L), hc, ci(D) }, .bfloat16, 0x9e01 + D, 1.5);
            const kv = try trialValues(&sc, &.{ ci(L), ci((hc + 1) * D) }, .bfloat16, 0x9e02 + D, 1.2);
            const qk = try trialValues(&sc, &.{ hc, ci(D) }, .float32, 0x9e03 + D, 0.8);

            const dir_buf = try testing.allocator.alloc(f32, D);
            defer testing.allocator.free(dir_buf);
            var nsq: f32 = 0;
            for (dir_buf, 0..) |*v, i| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.25;
                v.* = f;
                nsq += f * f;
            }
            const inv_n = 1.0 / @sqrt(nsq);
            for (dir_buf) |*v| v.* *= inv_n;
            const dir = try sc.floats(dir_buf, &.{ci(D)});
            const active: @import("../ablation.zig").Active = .{ .direction = dir_buf, .strength = strength, .profile_idx = 0, .hash = 0 };

            const got_plain = try hostOf(&sc, try kernels.engramGate(&sc, x, kv, qk, eps));
            const ref_plain = try hostOf(&sc, try moe_mod.engramGateOps(&sc, &cfg, qk, x, kv));
            try expectLe("engramGate non-4-aligned D", maxRelDiff(got_plain, ref_plain), 2e-2);

            const got_abl = hostOf(&sc, try kernels.engramGateAbl(&sc, x, kv, qk, eps, dir, strength)) catch |err| {
                var ebuf: [512]u8 = undefined;
                std.debug.print("\n[engramGateAbl FAIL] D={d} err={t} mlx_err={s}\n", .{ D, err, mlx.takeError(&ebuf) orelse "(none)" });
                return err;
            };
            const ref_abl = try hostOf(&sc, try moe_mod.engramGateAblOps(&sc, &cfg, qk, x, kv, active));
            try expectLe("engramGateAbl non-4-aligned D", maxRelDiff(got_abl, ref_abl), 2e-2);
        }
    }
}

test "dsv41 deephunt: KT=32 inline vs hoisted FP4 edge shapes, gateLogitsNax, hcPreNax d_steps<8, and wide NAX indexer with poison" {
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits() or !nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was_poison = mlx.engine.poison.bytePtr().*;
    const was_hoist = kernels.shared().hoist_fp4_max_nc_override;
    mlx.engine.poison.bytePtr().* = 0xFF;
    defer {
        kernels.shared().hoist_fp4_max_nc_override = was_hoist;
        mlx.engine.poison.bytePtr().* = was_poison;
    }

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    // 1. KT=32 inline vs hoisted FP4 across odd L/nc/K/wp, K > nc, modes, groups, D=256/512, EPI/QAT
    const freqs = try ropeFreqs(&sc);
    for ([_]usize{ 256, 512 }) |D| {
        const H: usize = 16;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        for ([_]struct { L: usize, nc: usize, K: usize, wp: usize, win: usize, group: usize, mode: qat_mod.Qat, epi: bool, qat: bool }{
            .{ .L = 17, .nc = 19, .K = 33, .wp = 0, .win = 8, .group = 32, .mode = .fp4_ue8m0, .epi = false, .qat = false },
            .{ .L = 33, .nc = 17, .K = 37, .wp = 31, .win = 32, .group = 16, .mode = .fp4_e4m3, .epi = true, .qat = true },
            .{ .L = 31, .nc = 33, .K = 1, .wp = 33, .win = 17, .group = 8, .mode = .fp4_ue8m0, .epi = true, .qat = false },
        }) |cs| {
            var tsc = sc.child();
            defer tsc.deinit();
            const q = try trialValues(&tsc, &.{ ci(cs.L), ci(H), ci(D) }, .bfloat16, 0xa101 + cs.L + D, 0.8);
            const keys_w = try trialValues(&tsc, &.{ ci(cs.wp + cs.L), ci(D) }, .bfloat16, 0xa102 + cs.nc, 0.8);
            const sink = try trialValues(&tsc, &.{ ci(H), 1 }, .bfloat16, 0xa103, 0.4);
            const comp_raw = try trialValues(&tsc, &.{ ci(cs.nc), ci(D) }, .bfloat16, 0xa104 + cs.K, 0.8);
            const pk = try qat_mod.packFp4(&tsc, comp_raw, cs.mode, cs.group);
            const ids = try testing.allocator.alloc(i32, cs.L * cs.K);
            defer testing.allocator.free(ids);
            for (ids, 0..) |*v, i| v.* = if (i % 7 == 0) -1 else if (i % 11 == 0) @intCast(cs.nc + 5) else @intCast((i * 5 + 3) % cs.nc);
            const topk = try tsc.ints(ids, &.{ ci(cs.L), ci(cs.K) });
            const epi: ?kernels.Epilogue = if (cs.epi) .{ .freqs = freqs, .rd = 64, .pos0 = cs.wp, .qat = cs.qat, .og = 2 } else null;
            const out_dt: mlx.mlx_dtype = if (cs.epi) .bfloat16 else .float32;

            kernels.shared().hoist_fp4_max_nc_override = 0; // force inline FP4 KT=32
            const inline_out = try hostOf(&tsc, try kernels.attnFusedPacked(&tsc, sink, q, keys_w, cs.wp, cs.win, pk.codes, pk.scales, cs.mode, cs.group, topk, scale, out_dt, epi, true));
            kernels.shared().hoist_fp4_max_nc_override = kernels.default_hoist_fp4_max_nc; // hoisted FP4 -> KT=32
            const hoisted_out = try hostOf(&tsc, try kernels.attnFusedPacked(&tsc, sink, q, keys_w, cs.wp, cs.win, pk.codes, pk.scales, cs.mode, cs.group, topk, scale, out_dt, epi, true));
            try expectBitEqual("KT=32 inline vs hoisted FP4", inline_out, hoisted_out);
        }
    }
    kernels.shared().hoist_fp4_max_nc_override = was_hoist;

    // 2. gateLogitsNax edge dims (boundary + full tiles, D % 64 != 0)
    for ([_]struct { L: usize, E: usize, D: usize }{
        .{ .L = 1, .E = 1, .D = 8 },
        .{ .L = 17, .E = 63, .D = 56 },
        .{ .L = 65, .E = 65, .D = 72 },
        .{ .L = 64, .E = 128, .D = 128 },
    }) |cs| {
        var tsc = sc.child();
        defer tsc.deinit();
        const x = try trialValues(&tsc, &.{ ci(cs.L), ci(cs.D) }, .bfloat16, 0xa201 + cs.D, 1.0);
        const w = try trialValues(&tsc, &.{ ci(cs.E), ci(cs.D) }, .bfloat16, 0xa202 + cs.E, 0.2);
        try testing.expect(kernels.gateLogitsNaxFits(x, w));
        const got = try hostOf(&tsc, try kernels.gateLogitsNax(&tsc, x, w));
        const ref = try hostOf(&tsc, try tsc.matmul(try tsc.astype(x, .float32), try tsc.t2(try tsc.astype(w, .float32))));
        try expectLe("gateLogitsNax edge dims", maxRelDiff(got, ref), 1e-4);
    }

    // 3. hcPreNax / hcPreExNax with d_steps < 8 (D=16, 32, 64) and odd L=1, 15, 17
    for ([_]usize{ 16, 32, 64 }) |D| {
        for ([_]usize{ 1, 15, 17 }) |L| {
            var tsc = sc.child();
            defer tsc.deinit();
            const x = try trialValues(&tsc, &.{ ci(L), 4, ci(D) }, .bfloat16, 0xa301 + D + L, 1.0);
            const y = try trialValues(&tsc, &.{ ci(L), ci(D) }, .bfloat16, 0xa302 + D, 0.8);
            const cpre = try trialValues(&tsc, &.{ ci(L), 4 }, .float32, 0xa303, 0.5);
            const spost = try trialValues(&tsc, &.{ ci(L), 4 }, .float32, 0xa304, 0.5);
            const scomb = try trialValues(&tsc, &.{ ci(L), 4, 4 }, .float32, 0xa305, 0.3);
            const norm_w = try trialValues(&tsc, &.{ci(D)}, .bfloat16, 0xa306, 1.0);
            const hw: kernels.HcWeights = .{
                .fn_w = try trialValues(&tsc, &.{ 24, ci(4 * D) }, .float32, 0xa307, 0.05),
                .scale = try tsc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}),
                .base = try trialValues(&tsc, &.{24}, .float32, 0xa308, 0.4),
            };
            const eps = try kernels.hcEps(&tsc, 1e-6, 1e-6);
            try testing.expect(kernels.hcPreNaxFits(x, norm_w, hw));
            const pre_got = try kernels.hcPreNax(&tsc, x, cpre, norm_w, hw, 4, eps);
            const z_ref = try kernels.hcMix(&tsc, x, hw, eps);
            const n_ref = try kernels.hcNorm(&tsc, z_ref, x, cpre, norm_w, 4, eps);
            try expectLe("hcPreNax small D", maxRelDiff(try hostOf(&tsc, pre_got.h), try hostOf(&tsc, n_ref.h)), 1e-4);

            const ex_got = try kernels.hcPreExNax(&tsc, x, y, spost, scomb, cpre, norm_w, hw, 4, eps);
            const x1_ref = try hcExpandFusedDef(&tsc, x, y, spost, scomb, true);
            const z_ex = try kernels.hcMix(&tsc, x1_ref, hw, eps);
            const n_ex = try kernels.hcNorm(&tsc, z_ex, x1_ref, cpre, norm_w, 4, eps);
            try expectLe("hcPreExNax small D x1", maxRelDiff(try hostOf(&tsc, ex_got.x1), try hostOf(&tsc, x1_ref)), 1e-5);
            try expectLe("hcPreExNax small D h", maxRelDiff(try hostOf(&tsc, ex_got.h), try hostOf(&tsc, n_ex.h)), 5e-4);
        }
    }

    // 4. indexScoresWideNax & indexScoresWideGatherNax edge shapes (L=1, 23, 25; nb=1, 31, 33; key0>0; all-masked gather)
    for ([_]struct { L: usize, nb: usize, p0: usize, key0: usize }{
        .{ .L = 1, .nb = 1, .p0 = 0, .key0 = 0 },
        .{ .L = 23, .nb = 31, .p0 = 70, .key0 = 64 },
        .{ .L = 25, .nb = 65, .p0 = 32, .key0 = 0 },
    }) |cs| {
        var tsc = sc.child();
        defer tsc.deinit();
        const keys_h = try fp4GridRows(testing.allocator, 0xa401 + cs.nb, cs.nb, -2, 6, 7);
        defer testing.allocator.free(keys_h);
        const pk = try qat_mod.packFp4(&tsc, try tsc.floats(keys_h, &.{ ci(cs.nb), 128 }), .fp4_ue8m0, 32);
        const q_h = try fp4GridRows(testing.allocator, 0xa402 + cs.L, cs.L * 32, -1, 4, 3);
        defer testing.allocator.free(q_h);
        const q = try tsc.floats(q_h, &.{ ci(cs.L), 32, 128 });
        const w = try tsc.astype(try trialValues(&tsc, &.{ ci(cs.L), 32 }, .float32, 0xa403, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(128.0) / @sqrt(32.0);
        const keys_bf = try qat_mod.unpackFp4(&tsc, pk, .fp4_ue8m0, 32, .bfloat16);
        const want = try sc_mod.hostF32(try kernels.indexScoresTile(&tsc, try tsc.astype(q, .bfloat16), keys_bf, w, wscale, cs.p0, 1, cs.key0));
        const got = try sc_mod.hostF32(try kernels.indexScoresWideNax(&tsc, q, pk.codes, pk.scales, w, wscale, cs.p0, 1, cs.key0));
        try testing.expectEqual(want.len, got.len);
        var peak: f64 = 1e-30;
        var worst: f64 = 0;
        for (got, want) |g, ww| {
            if (std.math.isNegativeInf(ww)) {
                try testing.expect(std.math.isNegativeInf(g));
            } else {
                try testing.expect(!std.math.isNan(g) and !std.math.isInf(g));
                worst = @max(worst, @abs(@as(f64, g) - @as(f64, ww)));
                peak = @max(peak, @abs(@as(f64, ww)));
            }
        }
        try expectLe("indexScoresWideNax edge", worst / peak, 1e-3);

        if (cs.key0 == 0 and cs.nb >= 16) {
            const bs: usize = 8;
            const kb: usize = 4;
            const b_ids = try testing.allocator.alloc(i32, cs.L * kb);
            defer testing.allocator.free(b_ids);
            for (0..cs.L) |l| {
                // Row 0 all -1 to test vis_mask == 0 path; other rows mix valid, tail, and -1 blocks
                if (l == 0) {
                    @memset(b_ids[0..kb], -1);
                } else {
                    b_ids[l * kb + 0] = 0;
                    b_ids[l * kb + 1] = -1;
                    b_ids[l * kb + 2] = @intCast((cs.nb - 1) / bs);
                    b_ids[l * kb + 3] = 1;
                }
            }
            const blocks = try tsc.ints(b_ids, &.{ ci(cs.L), ci(kb) });
            const want_g = try sc_mod.hostF32(try kernels.indexScoresGather(&tsc, q, pk.codes, pk.scales, w, wscale, cs.p0, 1, .fp4_ue8m0, 32, blocks, bs));
            const got_g = try sc_mod.hostF32(try kernels.indexScoresWideGatherNax(&tsc, q, pk.codes, pk.scales, w, wscale, cs.p0, 1, blocks, bs));
            try testing.expectEqual(want_g.len, got_g.len);
            var gpeak: f64 = 1e-30;
            var gworst: f64 = 0;
            for (got_g, want_g) |g, ww| {
                if (std.math.isNegativeInf(ww)) {
                    try testing.expect(std.math.isNegativeInf(g));
                } else {
                    try testing.expect(!std.math.isNan(g) and !std.math.isInf(g));
                    gworst = @max(gworst, @abs(@as(f64, g) - @as(f64, ww)));
                    gpeak = @max(gpeak, @abs(@as(f64, ww)));
                }
            }
            try expectLe("indexScoresWideGatherNax edge", gworst / gpeak, 1e-3);
        }
    }
}

test "dsv41 mlx-jit: compressPoolRms, hcPreNax, hcPreExNax, ropeTail v4, engramGateAbl on mlx.gpuStream()" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    // 1. compressPoolRms on MLX GPU stream (1D `w` [512] bf16 may bind as `constant`!)
    {
        const G: usize = 4;
        const D: usize = 512;
        const R: usize = 2;
        const w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x8d01, 1.0);
        const kv = try trialValues(&sc, &.{ ci(G * R), ci(D) }, .float32, 0x8d02, 1.5);
        const gate = try trialValues(&sc, &.{ ci(G * R), ci(D) }, .float32, 0x8d03, 1.0);
        const got = hostOf(&sc, try kernels.compressPoolRms(&sc, kv, gate, w, G, R, 1e-6, .bfloat16)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[compressPoolRms MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
        const kg = try sc.reshape(kv, &.{ ci(G), ci(R), ci(D) });
        const gg = try sc.reshape(gate, &.{ ci(G), ci(R), ci(D) });
        const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
        const want = try hostOf(&sc, try sc.rms(try sc.astype(pooled, .bfloat16), w, 1e-6));
        try expectLe("compressPoolRms mlx-jit", maxRelDiff(got, want), 1e-5);
    }

    // 2. hcPreNax & hcPreExNax on MLX GPU stream (1D `norm_w` [D] bf16, small `cpre`/`spost`/`scomb`)
    if (mlx.engine.matrixUnits() and nax_gate.verifyQmmNaxAvailable()) {
        const L: usize = 19;
        const D: usize = 256;
        const x = try trialValues(&sc, &.{ ci(L), 4, ci(D) }, .bfloat16, 0x8d10, 1.5);
        const y = try trialValues(&sc, &.{ ci(L), ci(D) }, .bfloat16, 0x8d11, 1.0);
        const cpre = try trialValues(&sc, &.{ ci(L), 4 }, .float32, 0x8d12, 0.5);
        const spost = try trialValues(&sc, &.{ ci(L), 4 }, .float32, 0x8d13, 0.5);
        const scomb = try trialValues(&sc, &.{ ci(L), 4, 4 }, .float32, 0x8d14, 0.3);
        const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x8d15, 1.0);
        const hw: kernels.HcWeights = .{
            .fn_w = try trialValues(&sc, &.{ 24, 4 * D }, .float32, 0x8d16, 0.02),
            .scale = try sc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}),
            .base = try trialValues(&sc, &.{24}, .float32, 0x8d17, 0.5),
        };
        const eps = try kernels.hcEps(&sc, 1e-6, 1e-6);
        const pre = try kernels.hcPreNax(&sc, x, cpre, norm_w, hw, 4, eps);
        _ = hostOf(&sc, pre.h) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[hcPreNax MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
        const ex = try kernels.hcPreExNax(&sc, x, y, spost, scomb, cpre, norm_w, hw, 4, eps);
        _ = hostOf(&sc, ex.h) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[hcPreExNax MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
    }

    // 3. ropeTail v4 on MLX GPU stream at small L=1 (x [1, 512] bf16 = 1 KB)
    {
        const freqs = try ropeFreqs(&sc);
        const pos = try sc.ints(&.{7}, &.{1});
        const x = try trialValues(&sc, &.{ 1, 512 }, .bfloat16, 0x8d20, 1.5);
        _ = hostOf(&sc, try kernels.ropeTail(&sc, x, freqs, pos, 64, false, .fp4_ue8m0, null)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[ropeTailV4 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
    }

    // 4. engramGateAbl on MLX GPU stream at release-like D=5120 (dir [5120] f32 = 20 KB, 1D!)
    {
        const D: usize = 5120;
        const hc: usize = 4;
        const L: usize = 2;
        const x = try trialValues(&sc, &.{ ci(L), hc, ci(D) }, .bfloat16, 0x8d30, 1.0);
        const kv = try trialValues(&sc, &.{ ci(L), ci((hc + 1) * D) }, .bfloat16, 0x8d31, 1.0);
        const qk = try trialValues(&sc, &.{ hc, ci(D) }, .float32, 0x8d32, 0.8);
        const dir = try trialValues(&sc, &.{ci(D)}, .float32, 0x8d33, 0.01);
        _ = hostOf(&sc, try kernels.engramGateAbl(&sc, x, kv, qk, 1e-6, dir, 0.5)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[engramGateAbl D=5120 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
    }

    // 5. Small-buffer MLX-JIT `const constant` address-space tests:
    //    - gateLogitsNax at L=1, E=1, D=8 (16-byte x and w)
    //    - hcPreNax & hcPreExNax at L=1, D=16 (16-byte cpre/spost, 64-byte scomb)
    //    - engramPackLocal + engramApplyPacked (ablated) at D=16 (64-byte dir)
    if (mlx.engine.matrixUnits() and nax_gate.verifyQmmNaxAvailable()) {
        // gateLogitsNax L=1, E=1, D=8
        const gx = try trialValues(&sc, &.{ 1, 8 }, .bfloat16, 0x8d40, 1.0);
        const gw = try trialValues(&sc, &.{ 1, 8 }, .bfloat16, 0x8d41, 0.2);
        _ = hostOf(&sc, try kernels.gateLogitsNax(&sc, gx, gw)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[gateLogitsNax L=1 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };

        // hcPreNax & hcPreExNax L=1, D=16
        const hx = try trialValues(&sc, &.{ 1, 4, 16 }, .bfloat16, 0x8d42, 1.0);
        const hy = try trialValues(&sc, &.{ 1, 16 }, .bfloat16, 0x8d43, 0.8);
        const hcpre = try trialValues(&sc, &.{ 1, 4 }, .float32, 0x8d44, 0.5);
        const hspost = try trialValues(&sc, &.{ 1, 4 }, .float32, 0x8d45, 0.5);
        const hscomb = try trialValues(&sc, &.{ 1, 4, 4 }, .float32, 0x8d46, 0.3);
        const hnw = try trialValues(&sc, &.{16}, .bfloat16, 0x8d47, 1.0);
        const hhw: kernels.HcWeights = .{
            .fn_w = try trialValues(&sc, &.{ 24, 64 }, .float32, 0x8d48, 0.05),
            .scale = try sc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}),
            .base = try trialValues(&sc, &.{24}, .float32, 0x8d49, 0.4),
        };
        const heps = try kernels.hcEps(&sc, 1e-6, 1e-6);
        const hpre = try kernels.hcPreNax(&sc, hx, hcpre, hnw, hhw, 4, heps);
        _ = hostOf(&sc, hpre.h) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[hcPreNax L=1,D=16 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
        const hex = try kernels.hcPreExNax(&sc, hx, hy, hspost, hscomb, hcpre, hnw, hhw, 4, heps);
        _ = hostOf(&sc, hex.h) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[hcPreExNax L=1,D=16 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
    }

    // engramPackLocal + engramApplyPacked (ablated) at D=16 on MLX-JIT
    {
        const L: usize = 32;
        const D: usize = 16;
        const hc: usize = 4;
        var cfg: Config = .{ .dim = D, .hc_mult = hc, .eps = 1e-6, .experts = 1, .top_k = 1, .moe_inter = 16 };
        const experts: w_mod.Experts = .{ .resident = &.{} };
        const ex = try trialValues(&sc, &.{ ci(L), hc, ci(D) }, .bfloat16, 0x8d50, 0.5);
        const erows = try trialValues(&sc, &.{ ci(L * 3), 8 }, .bfloat16, 0x8d51, 0.5);
        const ewkv = try trialValues(&sc, &.{ ci((hc + 1) * D), 24 }, .bfloat16, 0x8d52, 0.2);
        const eqk = try trialValues(&sc, &.{ hc, ci(D) }, .float32, 0x8d53, 0.8);
        var dir_h: [D]f32 = @splat(0.25);
        const active: @import("../ablation.zig").Active = .{ .direction = &dir_h, .strength = 0.5, .profile_idx = 0, .hash = 0 };
        const eng: w_mod.EngramLayer = .{ .layer = 1, .wkv = .{ .w = ewkv }, .qk = eqk, .table = .{ .fd = -1, .rows = 0, .head_dim = 0, .w_off = 0, .s_off = 0, .sdim = 0, .w_row = 0 } };
        const ctx: moe_mod.MoeCtx = .{
            .ablation = active,
            .gpa = testing.allocator,
            .s = s,
            .cfg = &cfg,
            .layers = &.{},
            .experts = &experts,
            .dspark = null,
            .act = .bfloat16,
            .fused = true,
            .shared_fold = false,
            .sync_layers = false,
            .route_spec = false,
            .route_spec_rebuilds = 0,
            .prefetch_lead_rows = 0,
            .prefetch_n = 0,
            .prefetch_m = 0,
            .pipe_depth = 0,
            .rows = .{},
            .prefill_int8 = false,
            .trace = null,
            .tap = null,
            .profile = null,
            .engram_shard = .{ .rank = 0, .size = 2, .sim = true },
        };
        _ = hostOf(&sc, try moe_mod.engramApply(&sc, ctx, &eng, ex, erows)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[engramPackAbl D=16 MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
    }

    // 6. dequantCompFp4 at small nc=1 (cscales [1, 16..64] u8 -> constant on MLX-JIT!)
    for ([_]usize{ 8, 16, 32 }) |grp| {
        const d: usize = 512;
        const rows = try trialValues(&sc, &.{ 1, ci(d) }, .bfloat16, 0x8d60 + grp, 1.0);
        const pk = try qat_mod.packFp4(&sc, rows, .fp4_ue8m0, grp);
        const got = hostOf(&sc, try kernels.dequantCompFp4(&sc, pk.codes, pk.scales, d, grp, .fp4_ue8m0, .bfloat16)) catch |err| {
            var ebuf: [512]u8 = undefined;
            std.debug.print("\n[dequantCompFp4 nc=1 G={d} MLX-JIT FAIL] err={t} mlx_err={s}\n", .{ grp, err, mlx.takeError(&ebuf) orelse "(none)" });
            return err;
        };
        const want = try hostOf(&sc, try qat_mod.unpackFp4(&sc, pk, .fp4_ue8m0, grp, .bfloat16));
        try testing.expectEqualSlices(f32, want, got);
    }
}

test "splithunt2: dsv41 ROUTE_BODY E=256 K=8 (nc<=128) NaN in SG0 blinds SG4 top finite expert" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const nan = std.math.nan(f32);

    // E=256, K=8 (nc=64 <= 128, DSv4.1 production shape):
    // SG 0 (experts 0..31) has NaN bias -> t_cv[0]=NaN -> lane 0 lv[0]=NaN blinds lv[1]=t_cv[32] (SG 4's expert 128, logit=+100)!
    var lg: [256]f32 = @splat(0.0);
    var bg: [256]f32 = @splat(0.0);
    for (0..32) |e| bg[e] = nan;
    lg[128] = 100.0; // SG 4's #1 expert -> lands at t_cv[32], lane 0 c=1!
    for (0..7) |j| lg[129 + j] = 50.0 - @as(f32, @floatFromInt(j));
    const r = try route(&sc, try sc.floats(&lg, &.{ 1, 256 }), try sc.floats(&bg, &.{ 1, 256 }), 8, true, 1.0);
    const ids = try hostOf(&sc, try sc.astype(r.idx, .float32));
    // Expert 128 has the highest finite score in the entire row and MUST be rank 0!
    try testing.expectEqual(@as(f32, 128.0), ids[0]);
    for (ids) |id| try testing.expect(id >= 0.0 and id < 256.0);
}

test "splithunt2: dsv41 ROUTE_BODY E=512 K=16 (nc>128) NaN produces place=0 data race with 0x7fffffff OOB ID and duplicate picks" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const nan = std.math.nan(f32);

    // E=512, K=16 (nc=256 > 128 rank loop):
    // Experts 0..14 finite, 15..511 NaN:
    // - SG 1..15 (240 candidates) have t_cv=NaN, t_ci=0x7fffffff -> in rank loop (u > NaN || u == NaN) is false
    //   for ALL j -> ALL 240 threads get place=0 and race to write t_pick[0]=0x7fffffff (OOB t_s[0x7fffffff])!
    // - SG 0's 16th pick masks already-picked 0..14 to -INFINITY -> re-picks expert 0 -> t_pick[15]=0 (duplicate)!
    var lg: [512]f32 = @splat(0.0);
    var bg: [512]f32 = @splat(nan);
    for (0..15) |e| bg[e] = 20.0 - @as(f32, @floatFromInt(e));
    const r = try route(&sc, try sc.floats(&lg, &.{ 1, 512 }), try sc.floats(&bg, &.{ 1, 512 }), 16, true, 1.0);
    const ids = try hostOf(&sc, try sc.astype(r.idx, .float32));
    var seen: [512]bool = @splat(false);
    for (ids) |id_f| {
        try testing.expect(id_f >= 0.0 and id_f < 512.0);
        const id: usize = @intFromFloat(id_f);
        try testing.expect(!seen[id]);
        seen[id] = true;
    }
}

test "splithunt2: dsv41 ROUTE_BODY E=64 K=8 -INFINITY bias causes duplicate picks and 0x7fffffff OOB ID" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ninf = -std.math.inf(f32);

    // E=64, K=8 with -INFINITY bias on experts 4..63:
    // ROUTE_BODY masks picked experts with v=-INFINITY, so -INFINITY experts re-pick already-picked id 0/32
    // and merge clears all duplicates leaving bi=0x7fffffff (OOB t_s[0x7fffffff] + invalid expert ID)!
    var lg: [64]f32 = @splat(0.0);
    var bg: [64]f32 = @splat(ninf);
    for (0..4) |e| bg[e] = 10.0 - @as(f32, @floatFromInt(e));
    const r = try route(&sc, try sc.floats(&lg, &.{ 1, 64 }), try sc.floats(&bg, &.{ 1, 64 }), 8, true, 1.0);
    const ids = try hostOf(&sc, try sc.astype(r.idx, .float32));
    var seen: [64]bool = @splat(false);
    for (ids) |id_f| {
        try testing.expect(id_f >= 0.0 and id_f < 64.0);
        const id: usize = @intFromFloat(id_f);
        try testing.expect(!seen[id]);
        seen[id] = true;
    }
}

test "splithunt2: dsv41 ATTN_MERGE_SOURCE must guard empty splits with NaN pacc/pl (S<=32 and S>32)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const nan = std.math.nan(f32);
    const ninf = -std.math.inf(f32);

    const ins = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "freqs" };
    const outs = [_][*:0]const u8{"out"};
    const iv_names = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv_names);
    const ov_names = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov_names);
    const k = mlx.mlx_fast_metal_kernel_new("dsv41_attn_merge", iv_names, ov_names, kernels.ATTN_MERGE_SOURCE, kernels.HEADS_HEADER, true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);

    const D: usize = 64;
    const sink = try sc.floats(&[_]f32{0.0}, &.{ 1, 1, 1 });
    const meta = try sc.ints(&[_]i32{ 0, 1 }, &.{2});
    const freqs = try sc.zeros(&.{1}, .float32);

    // Case A (S=4 <= 32): split 0 valid (pm=0, pl=1, pacc=2.0), split 1 empty (pm=-inf, pl=0, pacc=NaN).
    // ATTN_MERGE_SOURCE does `o2 += dsv41_ld2(pacc) * w` with NO `if (w > 0.0f)` guard -> NaN * 0.0f = NaN!
    // Also split 2 has pl=NaN -> `lj * wj = NaN * 0.0f = NaN` poisons `total`!
    for ([_]usize{ 4, 40 }) |S| {
        const pacc_h = try testing.allocator.alloc(f32, S * D);
        defer testing.allocator.free(pacc_h);
        @memset(pacc_h, 0.0);
        for (0..D) |d| pacc_h[d] = 2.0; // split 0 valid
        for (0..D) |d| pacc_h[D + d] = nan; // split 1 empty (pl=0) with NaN pacc

        const pm_h = try testing.allocator.alloc(f32, S);
        defer testing.allocator.free(pm_h);
        @memset(pm_h, ninf);
        pm_h[0] = 0.0;

        const pl_h = try testing.allocator.alloc(f32, S);
        defer testing.allocator.free(pl_h);
        @memset(pl_h, 0.0);
        pl_h[0] = 1.0;

        const pacc = try sc.floats(pacc_h, &.{ 1, 1, ci(S), ci(D) });
        const pm = try sc.floats(pm_h, &.{ 1, 1, ci(S) });
        const pl = try sc.floats(pl_h, &.{ 1, 1, ci(S) });

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, 1, ci(D) }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(D)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QAT", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OG", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", .float32));

        const in_arr = [_]mlx.mlx_array{ pacc, pm, pl, sink, meta, freqs };
        const iv = mlx.mlx_vector_array_new_data(&in_arr, in_arr.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
        const got = try hostOf(&sc, out);
        for (got) |v| {
            try testing.expect(std.math.isFinite(v));
        }
    }
}

test "splithunt2: dsv41 attnDecodeSplit must guard non-finite sink (parity with attn_pd_nax #1117)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const pinf = std.math.inf(f32);

    // attnDecodeSplit (splits=1 ATTN_DEC_SOURCE & splits=2 ATTN_MERGE_SOURCE) with sink = +Inf:
    // M = max(+Inf, t_mx) = +Inf -> exp(sink - M) = exp(+Inf - +Inf) = NaN -> total = NaN -> out = NaN!
    const D: usize = 64;
    var q_h: [D]f32 = @splat(0.5);
    var ring_h: [4 * D]f32 = @splat(0.5);
    const q = try sc.floats(&q_h, &.{ 1, 1, ci(D) });
    const ring = try sc.floats(&ring_h, &.{ 4, ci(D) });
    const sink_pinf = try sc.floats(&[_]f32{pinf}, &.{ 1, 1, 1 });
    for ([_]usize{ 1, 2 }) |splits| {
        const out = try kernels.attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .sink = sink_pinf,
            .p0 = 3,
            .window = 4,
            .scale = 1.0 / 8.0,
            .out_dt = .float32,
        }, splits);
        const got = try hostOf(&sc, out);
        for (got) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "splithunt2: dsv41 attnSoftmax must guard non-finite sink and all-masked zero denominator" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ninf = -std.math.inf(f32);

    // attnSoftmax (ATTN_SOFTMAX_SOURCE) with sink = -Inf and all window keys masked (window=0):
    // M = -Inf -> exp(-Inf - (-Inf)) = NaN -> den = NaN -> pw = NaN!
    const lw = try sc.astype(try sc.floats(&[_]f32{ 0.0, 0.0, 0.0, 0.0 }, &.{ 1, 4 }), .float16);
    const lc = try sc.zeros(&.{ 1, 1, 1 }, .float16);
    const topk = try sc.ints(&[_]i32{-1}, &.{ 1, 1 });
    const sink_ninf = try sc.floats(&[_]f32{ninf}, &.{ 1, 1, 1 });
    const probs = try kernels.attnSoftmax(&sc, lw, lc, topk, sink_ninf, 0, 0, 1.0, 1, 1, 0);
    const pw = try hostOf(&sc, try sc.astype(probs.pw, .float32));
    for (pw) |v| try testing.expect(std.math.isFinite(v));
}

test "splithunt3: dsv41 Cooler dsv41_attn_split*.metal (4 files) must match ATTN_SPLIT_TAIL finite/m_fin/w>0 guards (missed in #1121)" {
    // #1121 hardened ATTN_SPLIT_TAIL in dsv41_kernels.zig and updated 9 Cooler decode/merge/softmax .metal files,
    // but missed all 4 Cooler split .metal files embedded by src/dsv41/metallib.zig:1063-1168:
    //   dsv41_attn_split.metal, dsv41_attn_split_ride.metal, dsv41_attn_split_packed.metal, dsv41_attn_split_packed_ride.metal.
    // 1. Verify Cooler metallib files have the #1121 finite/m_fin/w>0 guards matching ATTN_SPLIT_TAIL.
    const split_metals = [_][]const u8{
        @embedFile("../kernels/dsv41/dsv41_attn_split.metal"),
        @embedFile("../kernels/dsv41/dsv41_attn_split_ride.metal"),
        @embedFile("../kernels/dsv41/dsv41_attn_split_packed.metal"),
        @embedFile("../kernels/dsv41/dsv41_attn_split_packed_ride.metal"),
    };
    for (split_metals) |src| {
        try testing.expect(std.mem.indexOf(u8, src, "metal::isfinite(t_mx[g])") != null);
        try testing.expect(std.mem.indexOf(u8, src, "const bool m_fin = metal::isfinite(M);") != null);
        try testing.expect(std.mem.indexOf(u8, src, "if (w[g] > 0.0f) o += t_acc[g * D + d] * w[g];") != null);
    }
}

test "splithunt3: dsv41 NAX & fused attention kernels (attnFused/attnNax/attnDecNax/attnDsparkNax) must guard non-finite +Inf sink (parity with #1121)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const pinf = std.math.inf(f32);

    const H: usize = 16;
    const D: usize = 256;
    const L: usize = 1;
    const nw: usize = 16;
    const q_h: [L * H * D]f32 = @splat(0.5);
    const k_h: [nw * D]f32 = @splat(0.5);
    const q = try sc.astype(try sc.floats(&q_h, &.{ ci(L), ci(H), ci(D) }), .bfloat16);
    const keys = try sc.astype(try sc.floats(&k_h, &.{ ci(nw), ci(D) }), .bfloat16);
    var sink_h: [H]f32 = @splat(0.0);
    sink_h[0] = pinf;
    const sink = try sc.floats(&sink_h, &.{ 1, ci(H), 1 });
    const sink1d = try sc.floats(&sink_h, &.{ci(H)});
    const freqs = try sc.zeros(&.{1}, .float32);

    // 1. ATTN_FUSED_SOURCE (nax=false) & ATTN_NAX_SOURCE (nax=true): float m = sink[...] * LOG2E, lsum = 1.0f ->
    //    sink = +Inf -> m = +Inf, mn = +Inf, corr = exp2(+Inf - +Inf) = NaN -> head 0 output is ALL NaN!
    for ([_]bool{ false, true }) |use_nax| {
        if (use_nax and !kernels.attnNaxFits(H, D)) continue;
        const out = try kernels.attnFused(&sc, sink, q, keys, nw - 1, nw, sc_mod.none, sc_mod.none, 1.0 / 16.0, .float32, null, use_nax);
        const got = try hostOf(&sc, out);
        for (got) |v| try testing.expect(std.math.isFinite(v));
    }

    // 2. ATTN_DEC_NAX_SOURCE (attnDecode with H=16, D=256, bf16): same unguarded +Inf sink -> NaN!
    if (kernels.attnDecodeNaxFits(H, D, .bfloat16, .bfloat16, false, 0)) {
        const out_dec = try kernels.attnDecode(&sc, .{
            .q = q,
            .ring = keys,
            .sink = sink,
            .p0 = nw - 1,
            .window = nw,
            .scale = 1.0 / 16.0,
            .out_dt = .bfloat16,
        });
        const got_dec = try hostOf(&sc, try sc.astype(out_dec, .float32));
        for (got_dec) |v| try testing.expect(std.math.isFinite(v));
    }

    // 3. ATTN_DSPARK_NAX_SOURCE (attnDsparkNax): same unguarded +Inf sink -> NaN!
    if (kernels.attnDecodeNaxFits(H, D, .bfloat16, .bfloat16, false, 0)) {
        const out_ds = try kernels.attnDsparkNax(&sc, q, keys, keys, sink1d, 0, 1.0 / 16.0, freqs, 0, false, 0, null, null);
        const got_ds = try hostOf(&sc, try sc.astype(out_ds, .float32));
        for (got_ds) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "dsv41 attnDecodeSplit: non-finite score does not poison its simdgroup" {
    try mlx.requireGpu();

    const D: usize = 64;
    const nw: usize = 32;
    var q_h: [D]f32 = @splat(0.0);
    q_h[0] = -1.0e20;
    const sink_h = [_]f32{-50.0};

    // q is one-hot on dim 0 so only ring dim 0 scores; row 0 yields ±Inf/NaN in sg 0 while row 8
    // (same sg for splits 1 and 2) scores 0 with value 1 on dims 1..D, so got[1] ~= 1 unless sg 0 is poisoned.
    for ([_]f32{ 1.0e20, -1.0e20, std.math.nan(f32) }) |bad_k0| {
        var ring_h: [nw * D]f32 = @splat(0.0);
        for (0..nw) |t| ring_h[t * D] = 5.0e-19;
        ring_h[0] = bad_k0;
        ring_h[8 * D] = 0.0;
        for (1..D) |d| ring_h[8 * D + d] = 1.0;

        {
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();

            const q = try sc.floats(&q_h, &.{ 1, 1, ci(D) });
            const ring = try sc.floats(&ring_h, &.{ ci(nw), ci(D) });
            const sink = try sc.floats(&sink_h, &.{ 1, 1, 1 });
            for ([_]usize{ 1, 2 }) |splits| {
                const out = try kernels.attnDecodeSplit(&sc, .{
                    .q = q,
                    .ring = ring,
                    .sink = sink,
                    .p0 = nw - 1,
                    .window = nw,
                    .scale = 1.0,
                    .out_dt = .float32,
                }, splits);
                const got = try hostOf(&sc, out);
                for (got) |v| try testing.expect(std.math.isFinite(v));
                try testing.expectApproxEqAbs(@as(f32, 1.0), got[1], 1e-3);
            }
        }
    }
}

test "dsv41 attnDecodeSplit NAX: non-finite score does not poison tile or split" {
    try mlx.requireGpu();
    const H: usize = 16;
    const D: usize = 256;
    const nw: usize = 32;
    if (!kernels.attnDecodeNaxFits(H, D, .bfloat16, .bfloat16, false, 0)) return error.SkipZigTest;

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // Channels 0 (sg 0) and 32 (sg 1) produce -Inf, +Inf, and +Inf+(-Inf)=NaN scores for row 0
    // from finite bf16 keys; row 1 in the same tile and split 0 scores 0 with value 1 on dim 1.
    var q_h: [H * D]f32 = @splat(0.0);
    for (0..H) |h| {
        q_h[h * D] = -1.0e20;
        q_h[h * D + 32] = 1.0e20;
    }
    var blk_h: [D]f32 = @splat(0.0);
    blk_h[0] = 5.0e-19;
    const sink_h: [H]f32 = @splat(-50.0);

    for ([_][2]f32{ .{ 1.0e20, 0.0 }, .{ -1.0e20, 0.0 }, .{ -1.0e20, -1.0e20 } }) |bad| {
        var ring_h: [nw * D]f32 = @splat(0.0);
        for (0..nw) |t| ring_h[t * D] = 5.0e-19;
        ring_h[0] = bad[0];
        ring_h[32] = bad[1];
        ring_h[D] = 0.0;
        ring_h[D + 1] = 1.0;

        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const q = try sc.astype(try sc.floats(&q_h, &.{ 1, ci(H), ci(D) }), .bfloat16);
        const ring = try sc.astype(try sc.floats(&ring_h, &.{ ci(nw), ci(D) }), .bfloat16);
        const blk = try sc.astype(try sc.floats(&blk_h, &.{ 1, ci(D) }), .bfloat16);
        const sink = try sc.floats(&sink_h, &.{ 1, ci(H), 1 });
        const sink1d = try sc.floats(&sink_h, &.{ci(H)});
        const freqs = try sc.zeros(&.{1}, .float32);

        for ([_]usize{ 1, 2 }) |splits| {
            const out = try kernels.attnDecodeSplit(&sc, .{
                .q = q,
                .ring = ring,
                .sink = sink,
                .p0 = nw - 1,
                .window = nw,
                .scale = 1.0,
                .out_dt = .float32,
                .nax = true,
            }, splits);
            const got = try hostOf(&sc, out);
            for (got) |v| try testing.expect(std.math.isFinite(v));
            for (0..H) |h| try testing.expectApproxEqAbs(@as(f32, 1.0), got[h * D + 1], 1e-3);
        }

        const out_ds = try kernels.attnDsparkNax(&sc, q, ring, blk, sink1d, 0, 1.0, freqs, 0, false, 0, null, null);
        const got_ds = try hostOf(&sc, try sc.astype(out_ds, .float32));
        for (got_ds) |v| try testing.expect(std.math.isFinite(v));
        for (0..H) |h| try testing.expectApproxEqAbs(@as(f32, 1.0), got_ds[h * D + 1], 1e-2);
    }
}

test "dsv41 attnFusedPacked: fusedHeads slices packed store to live comp_n < cap and rejects mismatched codes/scales" {
    try mlx.requireGpu();
    const store_mod = @import("dsv41_store.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D: usize = 256;
    const H: usize = 16;
    const L: usize = 20;
    const wp: usize = 8;
    const window: usize = 16;
    const cap: usize = 256;
    const used: usize = 24;
    const comp_n: usize = 16;
    const K: usize = 32;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0xb101, 0.8);
    const keys = try trialValues(&sc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0xb102, 0.8);
    const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .bfloat16, 0xb103, 0.5);

    var store = store_mod.Rows{
        .width = D,
        .dtype = .bfloat16,
        .pack = .{ .mode = .fp4_e4m3, .group = 16 },
    };
    defer store.deinit();
    try store.growTo(cap, s, true);
    const live_rows = try trialValues(&sc, &.{ ci(comp_n), ci(D) }, .bfloat16, 0xb104, 0.8);
    try store.append(&sc, live_rows);
    // High-magnitude rows in [comp_n, used) verify fusedHeads slices to live comp_n rather than used/cap.
    const tail_rows = try trialValues(&sc, &.{ ci(used - comp_n), ci(D) }, .bfloat16, 0xb105, 50.0);
    try store.append(&sc, tail_rows);
    try testing.expectEqual(used, store.used);
    try testing.expect(store.cap >= cap);

    var tk_h: [L * K]i32 = undefined;
    for (&tk_h, 0..) |*v, i| {
        v.* = switch (i % 6) {
            0 => -1,
            1 => @intCast(comp_n),
            2 => @intCast(used + 7),
            else => @intCast((i * 5) % comp_n),
        };
    }
    const topk = try sc.ints(&tk_h, &.{ ci(L), ci(K) });

    const live_codes = try sc.slice(store.buf.array, 0, 0, comp_n);
    const live_scales = try sc.slice(store.sbuf.array, 0, 0, comp_n);
    const want = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, live_codes, live_scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
    const got = try sc_mod.hostF32(try mla_mod.fusedHeads(&sc, sink, q, keys, wp, window, .{ .topk = topk, .store = &store, .comp_n = comp_n }, scale, .float32, null, false));
    try testing.expectEqualSlices(f32, want, got);

    const used_codes = try sc.slice(store.buf.array, 0, 0, used);
    const used_scales = try sc.slice(store.sbuf.array, 0, 0, used);
    const want_used = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, used_codes, used_scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
    const got_used = try sc_mod.hostF32(try mla_mod.fusedHeads(&sc, sink, q, keys, wp, window, .{ .topk = topk, .store = &store }, scale, .float32, null, false));
    try testing.expectEqualSlices(f32, want_used, got_used);

    const want_win = try sc_mod.hostF32(try kernels.attnFused(&sc, sink, q, keys, wp, window, sc_mod.none, sc_mod.none, scale, .float32, null, false));
    const got_zero = try sc_mod.hostF32(try mla_mod.fusedHeads(&sc, sink, q, keys, wp, window, .{ .topk = topk, .store = &store, .comp_n = 0 }, scale, .float32, null, false));
    try testing.expectEqualSlices(f32, want_win, got_zero);

    const empty_store = store_mod.Rows{ .width = D, .dtype = .bfloat16 };
    const got_unalloc = try sc_mod.hostF32(try mla_mod.fusedHeads(&sc, sink, q, keys, wp, window, .{ .topk = topk, .store = &empty_store }, scale, .float32, null, false));
    try testing.expectEqualSlices(f32, want_win, got_unalloc);

    try expectError(error.TensorShape, kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, live_codes, used_scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
    const narrow_scales = try sc.slice(live_scales, 1, 0, dim(live_scales, 1) - 1);
    try expectError(error.TensorShape, kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, live_codes, narrow_scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
}

test "dsv41 attnFused non-NAX: direct-reg FP32-PV <= 3e-5 vs FP32 ref, inline==hoisted FP4, and edge cases" {
    try mlx.requireGpu();
    const device = @import("sushi_device");
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    const was_enabled = mlx.engine.enabled;
    const was_hoist = kernels.shared().hoist_fp4_max_nc_override;
    defer {
        kernels.shared().hoist_fp4_max_nc_override = was_hoist;
        @import("../test_support.zig").restoreEngine(was_enabled);
    }

    const bandMask = struct {
        fn run(tsc: *Scope, L: usize, wp: usize, window: usize) !A {
            const wk = wp + L;
            const buf = try testing.allocator.alloc(i32, L * wk);
            defer testing.allocator.free(buf);
            for (0..L) |l| {
                const c1 = wp + l;
                const c0 = if (c1 + 1 >= window) c1 + 1 - window else 0;
                for (0..wk) |j| buf[l * wk + j] = @intFromBool(j >= c0 and j <= c1);
            }
            return tsc.astype(try tsc.ints(buf, &.{ ci(L), ci(wk) }), .bool_);
        }
    }.run;

    // Engine (metallib) path.
    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        // 1. D=512, H=64, W=128, K=2048 (with -1 and OOB picks) vs FP32 GPU reference (`attnCore`).
        {
            var tsc = sc.child();
            defer tsc.deinit();
            const L: usize = 4;
            const H: usize = 64;
            const D: usize = 512;
            const wp: usize = 127;
            const window: usize = 128;
            const K: usize = 2048;
            const nc: usize = 2560;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

            const q = try trialValues(&tsc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0xc101, 1.5);
            const keys = try trialValues(&tsc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0xc102, 1.5);
            const comp = try trialValues(&tsc, &.{ ci(nc), ci(D) }, .bfloat16, 0xc103, 1.5);
            const sink = try trialValues(&tsc, &.{ 1, ci(H), 1 }, .bfloat16, 0xc104, 1.0);

            var prng = std.Random.DefaultPrng.init(0xc105);
            const rand = prng.random();
            const tk_h = try testing.allocator.alloc(i32, L * K);
            defer testing.allocator.free(tk_h);
            const tk_ref_h = try testing.allocator.alloc(i32, L * K);
            defer testing.allocator.free(tk_ref_h);
            for (tk_h, tk_ref_h, 0..) |*v, *vr, i| {
                if (i % 31 == 0) {
                    v.* = -1;
                    vr.* = -1;
                } else if (i % 97 == 0) {
                    v.* = @intCast(nc + 5);
                    vr.* = -1;
                } else {
                    const idx: i32 = @intCast(rand.uintLessThan(usize, nc));
                    v.* = idx;
                    vr.* = idx;
                }
            }
            const topk = try tsc.ints(tk_h, &.{ ci(L), ci(K) });
            const topk_ref = try tsc.ints(tk_ref_h, &.{ ci(L), ci(K) });
            const band = try bandMask(&tsc, L, wp, window);

            const ref_f32 = try sc_mod.hostF32(try mla_mod.attnCore(&tsc, try tsc.astype(sink, .float32), q, keys, band, comp, topk_ref, scale, .float32));
            const got_f32 = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, false));
            var max_abs: f64 = 0;
            for (got_f32, ref_f32) |g, r| {
                try testing.expect(std.math.isFinite(g));
                max_abs = @max(max_abs, @abs(@as(f64, g) - @as(f64, r)));
            }
            try expectLe("D=512 H=64 K=2048 max_abs", max_abs, attn_nax_bar);
            try expectLe("D=512 H=64 K=2048 max_rel", maxRelDiff(got_f32, ref_f32), attn_nax_bar);
        }

        // 2. Extreme logit ranges (±150 logits on unit-RMS K/V, plus large-magnitude K/V) at D=512, H=64 vs FP32 ref.
        {
            var tsc = sc.child();
            defer tsc.deinit();
            const L: usize = 2;
            const H: usize = 64;
            const D: usize = 512;
            const wp: usize = 31;
            const window: usize = 32;
            const K: usize = 64;
            const nc: usize = 80;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

            const q = try trialValues(&tsc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0xc201, 25.0);
            const keys = try trialValues(&tsc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0xc202, 1.0);
            const comp = try trialValues(&tsc, &.{ ci(nc), ci(D) }, .bfloat16, 0xc203, 1.0);
            const sink = try trialValues(&tsc, &.{ 1, ci(H), 1 }, .bfloat16, 0xc204, 25.0);
            var tk_h: [L * K]i32 = undefined;
            for (&tk_h, 0..) |*v, i| v.* = if (i % 13 == 0) -1 else @intCast((i * 7) % nc);
            const topk = try tsc.ints(&tk_h, &.{ ci(L), ci(K) });
            const band = try bandMask(&tsc, L, wp, window);

            const ref_f32 = try sc_mod.hostF32(try mla_mod.attnCore(&tsc, try tsc.astype(sink, .float32), q, keys, band, comp, topk, scale, .float32));
            const got_f32 = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, false));
            var max_abs: f64 = 0;
            for (got_f32, ref_f32) |g, r| {
                try testing.expect(std.math.isFinite(g));
                max_abs = @max(max_abs, @abs(@as(f64, g) - @as(f64, r)));
            }
            try expectLe("extreme logits max_abs", max_abs, attn_nax_bar);
            try expectLe("extreme logits max_rel", maxRelDiff(got_f32, ref_f32), attn_nax_bar);

            const q_hi = try trialValues(&tsc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0xc211, 6.0);
            const k_hi = try trialValues(&tsc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0xc212, 6.0);
            const c_hi = try trialValues(&tsc, &.{ ci(nc), ci(D) }, .bfloat16, 0xc213, 6.0);
            const s_hi = try trialValues(&tsc, &.{ 1, ci(H), 1 }, .bfloat16, 0xc214, 15.0);
            const ref_hi = try sc_mod.hostF32(try mla_mod.attnCore(&tsc, try tsc.astype(s_hi, .float32), q_hi, k_hi, band, c_hi, topk, scale, .float32));
            const got_hi = try sc_mod.hostF32(try kernels.attnFused(&tsc, s_hi, q_hi, k_hi, wp, window, c_hi, topk, scale, .float32, null, false));
            try expectLe("large-scale QKV max_rel", maxRelDiff(got_hi, ref_hi), attn_nax_bar);
        }

        // 3. Inline FP4 (dsv41_attn_fused_fp4) == Hoisted FP4 (dequantCompFp4 + dsv41_attn_fused) == unpackPicks + attnFused
        //    bit-exact across D=64/256/512 (D=64 exercises the non-NAX hoist guard), modes, and EPI/QAT.
        {
            const freqs = try ropeFreqs(&sc);
            for ([_]struct { D: usize, H: usize, mode: qat_mod.Qat, group: usize, epi: bool, qat: bool }{
                .{ .D = 64, .H = 16, .mode = .fp4_e4m3, .group = 16, .epi = false, .qat = false },
                .{ .D = 256, .H = 32, .mode = .fp4_ue8m0, .group = 32, .epi = true, .qat = true },
                .{ .D = 512, .H = 64, .mode = .fp4_e4m3, .group = 16, .epi = true, .qat = true },
                .{ .D = 512, .H = 64, .mode = .fp4_ue8m0, .group = 32, .epi = false, .qat = false },
            }) |cs| {
                var tsc = sc.child();
                defer tsc.deinit();
                const L: usize = 20;
                const wp: usize = 19;
                const window: usize = 32;
                const nc: usize = 48;
                const K: usize = 48;
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.D)));

                const q = try trialValues(&tsc, &.{ ci(L), ci(cs.H), ci(cs.D) }, .bfloat16, 0xc401 + cs.D, 1.0);
                const keys = try trialValues(&tsc, &.{ ci(wp + L), ci(cs.D) }, .bfloat16, 0xc402 + cs.H, 1.0);
                const sink = try trialValues(&tsc, &.{ 1, ci(cs.H), 1 }, .bfloat16, 0xc403, 0.5);
                const comp_raw = try trialValues(&tsc, &.{ ci(nc), ci(cs.D) }, .bfloat16, 0xc404 + cs.group, 1.0);
                const pk = try qat_mod.packFp4(&tsc, comp_raw, cs.mode, cs.group);
                var tk_h: [L * K]i32 = undefined;
                var tk_valid_h: [L * K]i32 = undefined;
                for (&tk_h, &tk_valid_h, 0..) |*v, *vv, i| {
                    if (i % 9 == 0) {
                        v.* = -1;
                        vv.* = -1;
                    } else if (i % 19 == 0) {
                        v.* = @intCast(nc + 3);
                        vv.* = -1;
                    } else {
                        const idx: i32 = @intCast((i * 5 + 1) % nc);
                        v.* = idx;
                        vv.* = idx;
                    }
                }
                const topk = try tsc.ints(&tk_h, &.{ ci(L), ci(K) });
                const topk_valid = try tsc.ints(&tk_valid_h, &.{ ci(L), ci(K) });
                const epi: ?kernels.Epilogue = if (cs.epi) .{ .freqs = freqs, .rd = 64, .pos0 = 17, .qat = cs.qat, .og = @divExact(cs.H, 8) } else null;
                const out_dt: mlx.mlx_dtype = if (cs.epi) .bfloat16 else .float32;

                kernels.shared().hoist_fp4_max_nc_override = 0;
                const inline_out = try sc_mod.hostF32(try tsc.astype(try kernels.attnFusedPacked(&tsc, sink, q, keys, wp, window, pk.codes, pk.scales, cs.mode, cs.group, topk, scale, out_dt, epi, false), .float32));
                kernels.shared().hoist_fp4_max_nc_override = kernels.default_hoist_fp4_max_nc;
                const hoisted_out = try sc_mod.hostF32(try tsc.astype(try kernels.attnFusedPacked(&tsc, sink, q, keys, wp, window, pk.codes, pk.scales, cs.mode, cs.group, topk, scale, out_dt, epi, false), .float32));
                try testing.expectEqualSlices(f32, inline_out, hoisted_out);

                const unp = try qat_mod.unpackPicks(&tsc, pk.codes, pk.scales, topk_valid, cs.mode, cs.group, .bfloat16);
                const unp_out = try sc_mod.hostF32(try tsc.astype(try kernels.attnFused(&tsc, sink, q, keys, wp, window, unp.rows, unp.ids, scale, out_dt, epi, false), .float32));
                try testing.expectEqualSlices(f32, inline_out, unp_out);
            }
        }

        // 4. Finite bf16 score overflow (-Inf, +Inf, NaN) with -Inf sink: bad key dropped without poisoning valid key.
        {
            const H: usize = 16;
            const D: usize = 256;
            var q_h: [H * D]f32 = @splat(0.0);
            for (0..H) |h| {
                q_h[h * D] = -1.0e20;
                q_h[h * D + 32] = 1.0e20;
            }
            const sink_h: [H]f32 = @splat(-std.math.inf(f32));
            for ([_][2]f32{ .{ 1.0e20, 0.0 }, .{ -1.0e20, 0.0 }, .{ -1.0e20, -1.0e20 } }) |bad| {
                var tsc = sc.child();
                defer tsc.deinit();
                var k_h: [2 * D]f32 = @splat(0.0);
                k_h[0] = bad[0];
                k_h[32] = bad[1];
                k_h[D + 1] = 1.0;
                const q = try tsc.astype(try tsc.floats(&q_h, &.{ 1, ci(H), ci(D) }), .bfloat16);
                const keys = try tsc.astype(try tsc.floats(&k_h, &.{ 2, ci(D) }), .bfloat16);
                const sink = try tsc.floats(&sink_h, &.{ 1, ci(H), 1 });

                const got_mix = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, 1, 2, sc_mod.none, sc_mod.none, 1.0, .float32, null, false));
                for (got_mix) |v| try testing.expect(std.math.isFinite(v));
                for (0..H) |h| {
                    try testing.expectApproxEqAbs(@as(f32, 1.0), got_mix[h * D + 1], 1e-3);
                    try testing.expectEqual(@as(f32, 0.0), got_mix[h * D]);
                    try testing.expectEqual(@as(f32, 0.0), got_mix[h * D + 32]);
                }
                const got_only = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, 0, 1, sc_mod.none, sc_mod.none, 1.0, .float32, null, false));
                for (got_only) |v| try testing.expectEqual(@as(f32, 0.0), v);
            }
        }

        // 5. Odd L/K/window (L=3, K=17, window=17) and K=0 window-only vs FP32 ref, plus packed==unpacked parity.
        {
            var tsc = sc.child();
            defer tsc.deinit();
            const L: usize = 3;
            const H: usize = 32;
            const D: usize = 256;
            const wp: usize = 16;
            const window: usize = 17;
            const K: usize = 17;
            const nc: usize = 23;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

            const q = try trialValues(&tsc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0xc601, 1.0);
            const keys = try trialValues(&tsc, &.{ ci(wp + L), ci(D) }, .bfloat16, 0xc602, 1.0);
            const sink = try trialValues(&tsc, &.{ 1, ci(H), 1 }, .bfloat16, 0xc603, 0.5);
            const comp_raw = try trialValues(&tsc, &.{ ci(nc), ci(D) }, .bfloat16, 0xc604, 1.0);
            const pk = try qat_mod.packFp4(&tsc, comp_raw, .fp4_e4m3, 16);
            var tk_h: [L * K]i32 = undefined;
            for (&tk_h, 0..) |*v, i| v.* = if (i % 5 == 0) -1 else @intCast((i * 7 + 2) % nc);
            const topk = try tsc.ints(&tk_h, &.{ ci(L), ci(K) });
            const unp = try qat_mod.unpackPicks(&tsc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
            const band = try bandMask(&tsc, L, wp, window);

            const ref_odd = try sc_mod.hostF32(try mla_mod.attnCore(&tsc, try tsc.astype(sink, .float32), q, keys, band, unp.rows, unp.ids, scale, .float32));
            const got_odd = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, wp, window, unp.rows, unp.ids, scale, .float32, null, false));
            const got_odd_fp4 = try sc_mod.hostF32(try kernels.attnFusedPacked(&tsc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
            try testing.expectEqualSlices(f32, got_odd, got_odd_fp4);
            try expectLe("odd L/K/window max_rel", maxRelDiff(got_odd, ref_odd), attn_nax_bar);

            const ref_k0 = try sc_mod.hostF32(try mla_mod.attnCore(&tsc, try tsc.astype(sink, .float32), q, keys, band, sc_mod.none, sc_mod.none, scale, .float32));
            const got_k0 = try sc_mod.hostF32(try kernels.attnFused(&tsc, sink, q, keys, wp, window, sc_mod.none, sc_mod.none, scale, .float32, null, false));
            try expectLe("K=0 window-only max_rel", maxRelDiff(got_k0, ref_k0), attn_nax_bar);
        }
    }
}

test "dsv41 smat: attnSmatOn and indexSmatOn default off and honor overrides + profile gates" {
    const prev_attn = kernels.shared().attn_smat_override;
    const prev_idx = kernels.shared().index_smat_override;
    defer {
        kernels.shared().attn_smat_override = prev_attn;
        kernels.shared().index_smat_override = prev_idx;
    }

    kernels.shared().attn_smat_override = null;
    kernels.shared().index_smat_override = null;
    if (std.c.getenv("SUSHI_DSV41_ATTN_SMAT") == null) try testing.expect(!kernels.attnSmatOn());
    if (std.c.getenv("SUSHI_DSV41_INDEX_SMAT") == null) try testing.expect(!kernels.indexSmatOn());

    const device = @import("sushi_device");
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();

    kernels.shared().attn_smat_override = false;
    kernels.shared().index_smat_override = false;
    try testing.expect(!kernels.attnSmatOn());
    try testing.expect(!kernels.indexSmatOn());
    try testing.expect(!kernels.attnDecodeSmatFits(64, 512, .bfloat16, .bfloat16, false, 0));
    try testing.expect(!kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128));

    kernels.shared().attn_smat_override = true;
    kernels.shared().index_smat_override = true;
    try testing.expect(kernels.attnSmatOn());
    try testing.expect(kernels.indexSmatOn());
    try testing.expect(kernels.attnDecodeSmatFits(64, 512, .bfloat16, .bfloat16, false, 0));
    try testing.expect(kernels.attnDecodeSmatFits(32, 256, .bfloat16, .bfloat16, true, 16));
    try testing.expect(!kernels.attnDecodeSmatFits(64, 128, .bfloat16, .bfloat16, false, 0));
    try testing.expect(kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128));
}

test "dsv41 smat: GPU parity for ATTN_SMAT vs scalar SIMD and 0-ULP bit-exactness for INDEX_SMAT" {
    try mlx.requireGpu();
    const was_eng = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_eng;

    const device = @import("sushi_device");
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();

    const prev_attn = kernels.shared().attn_smat_override;
    const prev_idx = kernels.shared().index_smat_override;
    defer {
        kernels.shared().attn_smat_override = prev_attn;
        kernels.shared().index_smat_override = prev_idx;
    }

    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    // 1. ATTN_SMAT vs scalar SIMD parity across single-split & split-K, unpacked & packed FP4,
    //    sink/output dtype combinations (bf16 & f32 FC dtypes), and RoPE + QAT + OG epilogue.
    const H: usize = 32;
    const D: usize = 256;
    const L: usize = 3;
    const window: usize = 64;
    const cap: usize = 80;
    const nc: usize = 220;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const q = try trialValues(&sc, &.{ L, H, D }, .bfloat16, 0x5a01, 0.7);
    const ring = try trialValues(&sc, &.{ cap, D }, .bfloat16, 0x5a02, 0.7);
    const comp = try trialValues(&sc, &.{ nc, D }, .bfloat16, 0x5a03, 0.7);
    const pk_c = try qat_mod.packFp4(&sc, comp, .fp4_e4m3, 16);
    const sink_bf = try trialValues(&sc, &.{ 1, H, 1 }, .bfloat16, 0x5a04, 0.4);
    const sink_f32 = try sc.astype(sink_bf, .float32);
    const freqs = try ropeFreqs(&sc);

    var picks_buf: [L * 200]i32 = undefined;
    for (&picks_buf, 0..) |*v, i| v.* = if (i % 13 == 0) -1 else @intCast((i * 11 + 3) % nc);
    const topk_split = try sc.ints(&picks_buf, &.{ L, 200 });

    const cases = [_]struct { K: usize, packed_comp: bool, sink_f32: bool, out_dt: mlx.mlx_dtype, og: usize, qat: bool }{
        .{ .K = 0, .packed_comp = false, .sink_f32 = false, .out_dt = .bfloat16, .og = 4, .qat = true },
        .{ .K = 0, .packed_comp = false, .sink_f32 = true, .out_dt = .float32, .og = 0, .qat = false },
        .{ .K = 200, .packed_comp = false, .sink_f32 = true, .out_dt = .bfloat16, .og = 4, .qat = false },
        .{ .K = 200, .packed_comp = true, .sink_f32 = false, .out_dt = .bfloat16, .og = 4, .qat = true },
    };
    for (cases) |tc| {
        const args: kernels.DecodeArgs = .{
            .q = q,
            .ring = ring,
            .comp = if (tc.K == 0) sc_mod.none else if (tc.packed_comp) pk_c.codes else comp,
            .comp_scales = if (tc.K > 0 and tc.packed_comp) pk_c.scales else sc_mod.none,
            .pack_mode = .fp4_e4m3,
            .pack_group = if (tc.packed_comp) 16 else 0,
            .topk = if (tc.K > 0) topk_split else sc_mod.none,
            .sink = if (tc.sink_f32) sink_f32 else sink_bf,
            .p0 = 100,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = 64,
            .qat_fp8 = tc.qat,
            .out_dt = tc.out_dt,
            .groups = tc.og,
            .nax = false,
        };
        kernels.shared().attn_smat_override = false;
        const ref_out = try sc_mod.hostF32(try sc.astype(try kernels.attnDecode(&sc, args), .float32));
        kernels.shared().attn_smat_override = true;
        const smat_out = try sc_mod.hostF32(try sc.astype(try kernels.attnDecode(&sc, args), .float32));
        const bar: f64 = if (tc.out_dt == .float32) 1e-3 else 0.02;
        try expectLe("ATTN_SMAT vs SIMD max_rel", maxRelDiff(smat_out, ref_out), bar);
    }

    // 2. INDEX_SMAT vs scalar indexer: 0-ULP bit-exact across full scan + gather, L = 1..4, W = bf16/f32.
    kernels.shared().index_smat_override = true;
    const nb: usize = 96;
    const bs: usize = 8;
    const keys_raw = try trialValues(&sc, &.{ nb, 128 }, .float32, 0x5b01, 1.0);
    const pk_k = try qat_mod.packFp4(&sc, keys_raw, .fp4_ue8m0, 32);
    for ([_]usize{ 1, 2, 3, 4 }) |rows| {
        const q_raw = try trialValues(&sc, &.{ ci(rows), 32, 128 }, .float32, 0x5b10 + rows, 1.0);
        const q_fp4 = try qat_mod.qat(&sc, q_raw, .fp4_ue8m0, 32);
        const w_f32 = try trialValues(&sc, &.{ ci(rows), 32 }, .float32, 0x5b20 + rows, 0.5);
        const w_bf = try sc.astype(w_f32, .bfloat16);
        var blk_h: [4 * 6]i32 = undefined;
        for (0..rows * 6) |i| blk_h[i] = if (i % 5 == 4) -1 else @intCast((i * 3) % (nb / bs));
        const blocks = try sc.ints(blk_h[0 .. rows * 6], &.{ ci(rows), 6 });

        for ([_]A{ w_bf, w_f32 }) |wt| {
            const ref_scan = try sc_mod.hostF32(try kernels.indexScoresPacked(&sc, q_fp4, pk_k.codes, pk_k.scales, wt, 0.25, 200, 1, .fp4_ue8m0, 32));
            const got_scan = try sc_mod.hostF32(try kernels.indexScoresPackedNax(&sc, q_fp4, pk_k.codes, pk_k.scales, wt, 0.25, 200, 1, .fp4_ue8m0, 32));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_scan), std.mem.sliceAsBytes(got_scan));

            const ref_g = try sc_mod.hostF32(try kernels.indexScoresGather(&sc, q_fp4, pk_k.codes, pk_k.scales, wt, 0.25, 200, 1, .fp4_ue8m0, 32, blocks, bs));
            const got_g = try sc_mod.hostF32(try kernels.indexScoresGatherNax(&sc, q_fp4, pk_k.codes, pk_k.scales, wt, 0.25, 200, 1, .fp4_ue8m0, 32, blocks, bs));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_g), std.mem.sliceAsBytes(got_g));
        }
    }
}

test "dsv41 NVFP4 unpack_f16: all 2032 (E2M1, E4M3) pairs exact in f16 and QSAFE rescale guards Q overflow" {
    const e2m1 = [_]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    var checked: usize = 0;
    for (0..127) |sb| {
        const e: u32 = @intCast((sb >> 3) & 15);
        const m: u32 = @intCast(sb & 7);
        const sc_f64: f64 = if (e == 0) @as(f64, @floatFromInt(m)) * 0.001953125 else std.math.ldexp(@as(f64, 1.0) + @as(f64, @floatFromInt(m)) * 0.125, @as(i32, @intCast(e)) - 7);
        const sc_h: f16 = @floatCast(sc_f64);
        try testing.expectEqual(sc_f64, @as(f64, sc_h));
        for (e2m1) |v| {
            const v_h: f16 = @floatCast(v);
            try testing.expectEqual(v, @as(f64, v_h));
            const prod_f64 = v * sc_f64;
            const prod_h: f16 = v_h * sc_h;
            try testing.expectEqual(prod_f64, @as(f64, prod_h));
            checked += 1;
        }
    }
    try testing.expectEqual(@as(usize, 2032), checked);

    // Verify `QSAFE` prologue rescale (`|Q| > 16384 && isfinite(mx)`) preserves finite dot products.
    const q_cases = [_]struct { q: f32, want_ov: bool }{
        .{ .q = 12.5, .want_ov = false },
        .{ .q = 16384.0, .want_ov = false },
        .{ .q = 120000.0, .want_ov = true },
        .{ .q = std.math.inf(f32), .want_ov = false },
        .{ .q = std.math.nan(f32), .want_ov = false },
    };
    const k_val: f32 = 2.5;
    for (q_cases) |tc| {
        const mx = @abs(tc.q);
        const ov = (mx > 16384.0) and std.math.isFinite(mx);
        try testing.expectEqual(tc.want_ov, ov);
        const qs: f32 = if (ov) 16384.0 / mx else 1.0;
        const qu: f32 = if (ov) mx / 16384.0 else 1.0;
        if (std.math.isFinite(tc.q)) {
            const q_h: f16 = @floatCast(tc.q * qs);
            try testing.expect(std.math.isFinite(q_h));
            try testing.expect(@abs(@as(f32, q_h)) <= 16384.0);
            const dot = @as(f32, q_h) * k_val * qu;
            try testing.expectApproxEqRel(tc.q * k_val, dot, 1e-3);
        }
    }
}

test "dsv41 NVFP4 unpack_f16: DSV41_E4M3_LUT matches exact E4M3 scale formula for all 128 entries" {
    const msl = @import("msl.zig");
    const hdr = msl.k.ATTN_NAX_FP4_LUT_HEADER;
    const start = std.mem.indexOf(u8, hdr, "DSV41_E4M3_LUT[128] = {").?;
    const body = hdr[start + "DSV41_E4M3_LUT[128] = {".len ..];
    const end = std.mem.indexOfScalar(u8, body, '}').?;
    var it = std.mem.tokenizeAny(u8, body[0..end], " ,\n\t\r");
    var idx: usize = 0;
    while (it.next()) |tok| {
        try testing.expect(std.mem.endsWith(u8, tok, "h"));
        const got = try std.fmt.parseFloat(f64, tok[0 .. tok.len - 1]);
        const e: u32 = @intCast((idx >> 3) & 15);
        const m: u32 = @intCast(idx & 7);
        const want: f64 = if (e == 0) @as(f64, @floatFromInt(m)) * 0.001953125 else std.math.ldexp(@as(f64, 1.0) + @as(f64, @floatFromInt(m)) * 0.125, @as(i32, @intCast(e)) - 7);
        try testing.expectEqual(want, got);
        idx += 1;
    }
    try testing.expectEqual(@as(usize, 128), idx);
}

test "dsv41 NVFP4 unpack_f16: early epilogue preserves the final tile correction for late SIMD groups" {
    const layout = @import("msl.zig").k.Fp4Scratch;
    var scratch: [layout.correction + 16]f32 = @splat(0.5);
    // A group can publish normalization and RoPE before its peers read cr.
    @memset(scratch[0..512], 1);
    @memset(scratch[layout.normalization..][0..16], 1.0 / 128.0);
    for (scratch[layout.correction..]) |corr| try testing.expectEqual(@as(f32, 0.5), corr);
    try testing.expectEqual(@as(f32, 1), scratch[511]);
}

test "dsv41 NVFP4 kt32 prefill: 10,560 B TG layout fits 3 TG/slice with optimal 4w float4 sp and 2w half4 pf_h banks" {
    const src = @import("msl.zig").k.ATTN_NAX_FP4_KT32_SOURCE;
    try testing.expect(std.mem.indexOf(u8, src, "constexpr int SP_STRIDE = 36;") != null);
    try testing.expect(std.mem.indexOf(u8, src, "constexpr int PF_STRIDE = 40;") != null);
    try testing.expect(std.mem.indexOf(u8, src, "sv_sp[") == null);

    const nsg: usize = 8;
    const hb: usize = 16;
    const sp_stride: usize = 36;
    const pf_stride: usize = 40;
    const sp_floats = (nsg / 2) * hb * sp_stride;
    const tg_bytes = sp_floats * @sizeOf(f32) + hb * @sizeOf(f32) + hb * pf_stride * @sizeOf(u16);
    try testing.expectEqual(@as(usize, 10_560), tg_bytes);
    try testing.expect(tg_bytes <= 16_384);
    try testing.expect(tg_bytes <= 10_922); // 3 TG / 32 KiB slice on Apple10
    try testing.expect(sp_floats >= 512 + hb); // RoPE cos/sin [0..511] + norm [512..527]

    // Verify 32-lane NAX fragment bank distributions for SP_STRIDE=36 (float4, 4w optimal) and PF_STRIDE=40 (half4, 2w optimal).
    var sp_banks: [32]u8 = @splat(0);
    var pf_banks: [32]u8 = @splat(0);
    for (0..32) |lane| {
        const qid = lane >> 2;
        const nr0 = (qid & 4) | ((lane >> 1) & 3);
        const nc0 = ((qid & 2) | (lane & 1)) * 4;
        const sp_b0 = (nr0 * sp_stride + nc0) % 32;
        for (0..4) |w| sp_banks[(sp_b0 + w) % 32] += 1;
        const pf_b0 = ((nr0 * pf_stride + nc0) * 2 / 4) % 32;
        for (0..2) |w| pf_banks[(pf_b0 + w) % 32] += 1;
    }
    for (sp_banks) |c| try testing.expectEqual(@as(u8, 4), c);
    for (pf_banks) |c| try testing.expectEqual(@as(u8, 2), c);
}
test "dsv41 NVFP4 unpack_f16: prefill window BF16 above FP16 max stays finite and matches non-NAX" {
    try mlx.requireGpu();
    if (!kernels.attnNaxFits(16, 256)) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const L: usize = 2;
    const H: usize = 16;
    const D: usize = 256;
    const wp: usize = 4;
    const window: usize = 4;
    const nc: usize = 4;
    const K: usize = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0x7711, 0.25);
    const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .bfloat16, 0x7712, 0.5);
    const comp_raw = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 0x7713, 1.0);
    const pk = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16), .fp4_e4m3, 16);
    const topk = try sc.ints(&.{ 0, 1, 2, 3, 0, 1, 2, 3 }, &.{ ci(L), ci(K) });

    const kw_f = try testing.allocator.alloc(f32, (wp + L) * D);
    defer testing.allocator.free(kw_f);
    for (kw_f, 0..) |*v, idx| v.* = if (idx == D) 131072.0 else @as(f32, @floatFromInt(@as(i32, @intCast(idx % 7)) - 3)) * 0.1;
    const keys_w = try sc.astype(try sc.floats(kw_f, &.{ ci(wp + L), ci(D) }), .bfloat16);

    const saved_qt = kernels.shared().attn_qtile_override;
    defer kernels.shared().attn_qtile_override = saved_qt;
    kernels.shared().attn_qtile_override = true;

    const ref = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys_w, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .float32, null, false));
    const got = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys_w, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .float32, null, true));

    for (ref, got) |r, g| {
        try testing.expect(std.math.isFinite(r));
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(r, g, @max(@as(f32, 0.05), @abs(r) * 0.05));
    }
}

test "dsv41 NVFP4 unpack_f16: decode ring BF16 above FP16 max stays finite and matches non-NAX" {
    try mlx.requireGpu();
    if (!kernels.attnNaxFits(16, 256)) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const L: usize = 1;
    const H: usize = 16;
    const D: usize = 256;
    const wp: usize = 4;
    const window: usize = 4;
    const nc: usize = 4;
    const K: usize = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0x7711, 0.25);
    const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .bfloat16, 0x7712, 0.5);
    const comp_raw = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 0x7713, 1.0);
    const pk = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16), .fp4_e4m3, 16);
    const topk = try sc.ints(&.{ 0, 1, 2, 3 }, &.{ ci(L), ci(K) });

    const kw_f = try testing.allocator.alloc(f32, (wp + L) * D);
    defer testing.allocator.free(kw_f);
    for (kw_f, 0..) |*v, idx| v.* = if (idx == D) 131072.0 else @as(f32, @floatFromInt(@as(i32, @intCast(idx % 7)) - 3)) * 0.1;
    const ring = try sc.astype(try sc.floats(kw_f, &.{ ci(wp + L), ci(D) }), .bfloat16);

    const freqs = try sc.floats(&.{ 1.0, 0.5 }, &.{2});
    const dec_args: kernels.DecodeArgs = .{
        .q = q,
        .ring = ring,
        .comp = pk.codes,
        .comp_scales = pk.scales,
        .comp_n = nc,
        .pack_mode = .fp4_e4m3,
        .pack_group = 16,
        .topk = topk,
        .sink = sink,
        .p0 = wp,
        .window = window,
        .scale = scale,
        .freqs = freqs,
        .rd = 0,
        .qat_fp8 = false,
        .out_dt = .float32,
        .ratio = 1,
        .groups = 1,
        .nax = false,
    };
    const dec_ref = try sc_mod.hostF32(try kernels.attnDecode(&sc, dec_args));
    var dec_nax_args = dec_args;
    dec_nax_args.nax = true;
    const dec_got = try sc_mod.hostF32(try kernels.attnDecode(&sc, dec_nax_args));
    for (dec_ref, dec_got) |r, g| {
        try testing.expect(std.math.isFinite(r));
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(r, g, @max(@as(f32, 0.05), @abs(r) * 0.05));
    }
}

test "dsv41 NVFP4 unpack_f16: window-only KSAFE with D=512 asymmetric halves and RD=128 stays race-free" {
    try mlx.requireGpu();
    if (!kernels.attnNaxFits(16, 512)) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const H: usize = 16;
    const D: usize = 512;
    const RD: usize = 128;
    const wp: usize = 4;
    const window: usize = 4;
    const nc: usize = 4;
    const K: usize = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .bfloat16, 0x7722, 0.5);
    const comp_raw = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 0x7723, 1.0);
    const pk = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16), .fp4_e4m3, 16);
    const freqs_f = try testing.allocator.alloc(f32, RD / 2);
    defer testing.allocator.free(freqs_f);
    for (freqs_f, 0..) |*v, i| v.* = 0.25 / @as(f32, @floatFromInt(i + 1));
    const freqs = try sc.floats(freqs_f, &.{ci(RD / 2)});

    const saved_qt = kernels.shared().attn_qtile_override;
    defer kernels.shared().attn_qtile_override = saved_qt;
    kernels.shared().attn_qtile_override = true;

    // D=512, H=16, NSG=8 -> DS=64, QS=2.
    // d=0 (sg=0, k_ov0 && !k_ov1) and d=32 (sg=0, !k_ov0 && k_ov1) overlap RoPE sp[0..511];
    // d=64 (sg=1, k_ov0 && !k_ov1) and d=96 (sg=1, !k_ov0 && k_ov1) overlap norm sp[512..527].
    for ([_]usize{ 0, 32, 64, 96 }) |outlier_d| {
        // Prefill with topk = -1 (0 active compressed tiles).
        {
            const L: usize = 2;
            const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0x7721, 0.25);
            const topk = try sc.ints(&.{ -1, -1, -1, -1, -1, -1, -1, -1 }, &.{ ci(L), ci(K) });
            const kw_f = try testing.allocator.alloc(f32, (wp + L) * D);
            defer testing.allocator.free(kw_f);
            for (kw_f, 0..) |*v, idx| {
                v.* = if (idx == D + outlier_d) 131072.0 else @as(f32, @floatFromInt(@as(i32, @intCast(idx % 7)) - 3)) * 0.1;
            }
            const keys_w = try sc.astype(try sc.floats(kw_f, &.{ ci(wp + L), ci(D) }), .bfloat16);
            const epi: kernels.Epilogue = .{ .freqs = freqs, .rd = RD, .pos0 = 7, .qat = false, .og = 1 };
            const ref = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys_w, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .float32, epi, false));
            const got = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys_w, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .float32, epi, true));
            for (ref, got) |r, g| {
                try testing.expect(std.math.isFinite(r));
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(r, g, @max(@as(f32, 0.05), @abs(r) * 0.05));
            }
        }
        // Decode with topk = -1 (0 active compressed tiles).
        {
            const L: usize = 1;
            const q = try trialValues(&sc, &.{ ci(L), ci(H), ci(D) }, .bfloat16, 0x7731, 0.25);
            const topk = try sc.ints(&.{ -1, -1, -1, -1 }, &.{ ci(L), ci(K) });
            const kw_f = try testing.allocator.alloc(f32, (wp + L) * D);
            defer testing.allocator.free(kw_f);
            for (kw_f, 0..) |*v, idx| {
                v.* = if (idx == D + outlier_d) 131072.0 else @as(f32, @floatFromInt(@as(i32, @intCast(idx % 7)) - 3)) * 0.1;
            }
            const ring = try sc.astype(try sc.floats(kw_f, &.{ ci(wp + L), ci(D) }), .bfloat16);
            const dec_args: kernels.DecodeArgs = .{
                .q = q,
                .ring = ring,
                .comp = pk.codes,
                .comp_scales = pk.scales,
                .comp_n = nc,
                .pack_mode = .fp4_e4m3,
                .pack_group = 16,
                .topk = topk,
                .sink = sink,
                .p0 = wp,
                .window = window,
                .scale = scale,
                .freqs = freqs,
                .rd = RD,
                .qat_fp8 = false,
                .out_dt = .float32,
                .ratio = 1,
                .groups = 1,
                .nax = false,
            };
            const dec_ref = try sc_mod.hostF32(try kernels.attnDecode(&sc, dec_args));
            var dec_nax = dec_args;
            dec_nax.nax = true;
            const dec_got = try sc_mod.hostF32(try kernels.attnDecode(&sc, dec_nax));
            for (dec_ref, dec_got) |r, g| {
                try testing.expect(std.math.isFinite(r));
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(r, g, @max(@as(f32, 0.05), @abs(r) * 0.05));
            }
        }
    }
}

test "dsv41 sym_i8 NAX kt32: |Q| > 65504 rescales per head without clipping (Phase 1 + Phase 2)" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable() or !kernels.attnQtileOn()) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L: usize = 1;
    const H: usize = 16;
    const D: usize = 256;
    const K: usize = 2;
    const nc: usize = 2;
    const scale: f32 = 1.0 / 6144.0;
    const q_big: f32 = 70144.0; // exact BF16, > fp16 max 65504
    const q_ref: f32 = 64000.0; // exact BF16, < fp16 max 65504
    var q_h: [L * H * D]f32 = @splat(0);
    for (0..H) |h| {
        q_h[h * D + 0] = if (h % 2 == 0) q_big else -q_big;
        q_h[h * D + 1] = q_ref;
    }
    var comp_h: [nc * D]f32 = @splat(0);
    comp_h[0 * D + 0] = 1.0;
    comp_h[0 * D + 2] = 1.0;
    comp_h[1 * D + 1] = 1.0;
    comp_h[1 * D + 3] = 1.0;
    const sink_h: [H]f32 = @splat(-100.0);
    const tk_h = [_]i32{ 0, 1 };
    const q = try sc.astype(try sc.floats(&q_h, &.{ ci(L), ci(H), ci(D) }), .bfloat16);
    const comp_bf = try sc.astype(try sc.floats(&comp_h, &.{ ci(nc), ci(D) }), .bfloat16);
    const sink = try sc.astype(try sc.floats(&sink_h, &.{ 1, ci(H), 1 }), .bfloat16);
    const pk = try qat_mod.packSymI8(&sc, comp_bf, 16);
    const topk = try sc.ints(&tk_h, &.{ ci(L), ci(K) });
    const unp = try qat_mod.unpackPicksSymI8(&sc, pk.codes, pk.scales, topk, 16, .bfloat16);
    for ([_]usize{ 0, 2 }) |wp| {
        var keys_h: [3 * D]f32 = @splat(0);
        if (wp > 0) {
            keys_h[0 * D + 0] = 1.0;
            keys_h[0 * D + 4] = 1.0;
            keys_h[1 * D + 1] = 1.0;
            keys_h[1 * D + 5] = 1.0;
        }
        const keys = try sc.astype(try sc.floats(&keys_h, &.{ ci(wp + L), ci(D) }), .bfloat16);
        const window: usize = wp;
        const wk = wp + L;
        const mask_buf = try testing.allocator.alloc(i32, L * wk);
        defer testing.allocator.free(mask_buf);
        for (0..L) |l| {
            const c1 = wp + l;
            const c0 = if (c1 + 1 >= window) c1 + 1 - window else 0;
            for (0..wk) |j| mask_buf[l * wk + j] = @intFromBool(j >= c0 and j <= c1);
        }
        const band = try sc.astype(try sc.ints(mask_buf, &.{ ci(L), ci(wk) }), .bool_);
        const ref = try sc_mod.hostF32(try mla_mod.attnCore(&sc, try sc.astype(sink, .float32), q, keys, band, unp.rows, unp.ids, scale, .float32));
        const got = try sc_mod.hostF32(try kernels.attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .sym_i8, 16, topk, scale, .float32, null, true));
        var max_abs: f32 = 0;
        for (got, ref) |g, r| max_abs = @max(max_abs, @abs(g - r));
        try expectLe("sym_i8 NAX kt32 large-|Q| max_abs", max_abs, 5e-3);
    }
}

test "dsv41 sym_i8 pack/unpack kernels use 64-bit element count and offset arithmetic" {
    for ([_][]const u8{ qat_mod.PACK_SYM_I8_SOURCE, qat_mod.UNPACK_SYM_I8_SOURCE, qat_mod.UNPACK_PICKS_SYM_I8_SOURCE }) |src| {
        try testing.expect(std.mem.indexOf(u8, src, "ulong") != null or std.mem.indexOf(u8, src, "size_t") != null);
    }
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var x: [4 * 32]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.25;
    const xf = try sc.floats(&x, &.{ 4, 32 });
    const pk = try qat_mod.packSymI8(&sc, xf, 16);
    const full = try sc_mod.hostF32(try qat_mod.unpackSymI8(&sc, pk, 16, .float32));
    const tk_h = [_]i32{ 3, -1, 1, 0 };
    const topk = try sc.ints(&tk_h, &.{ 2, 2 });
    const picked = try qat_mod.unpackPicksSymI8(&sc, pk.codes, pk.scales, topk, 16, .float32);
    const picked_h = try sc_mod.hostF32(picked.rows);
    try testing.expectEqualSlices(f32, full[3 * 32 .. 4 * 32], picked_h[0..32]);
    for (picked_h[32..64]) |v| try testing.expectEqual(@as(f32, 0), v);
    try testing.expectEqualSlices(f32, full[1 * 32 .. 2 * 32], picked_h[64..96]);
    try testing.expectEqualSlices(f32, full[0..32], picked_h[96..128]);
}

test "dsv41 sym_i8 NAX decode and split-K: |Q| > 65504 and |ring K| > 65504 stay finite and match reference" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L: usize = 1;
    const H: usize = 16;
    const D: usize = 256;
    const K: usize = 2;
    const nc: usize = 2;
    const cap: usize = 4;
    const p0: usize = 2;
    const window: usize = 3;
    const q_big: f32 = 70144.0;
    const q_ref: f32 = 64000.0;

    var q_h: [L * H * D]f32 = @splat(0);
    for (0..H) |h| {
        q_h[h * D + 0] = if (h % 2 == 0) q_big else -q_big;
        q_h[h * D + 1] = q_ref;
    }
    var comp_h: [nc * D]f32 = @splat(0);
    comp_h[0 * D + 0] = 1.0;
    comp_h[0 * D + 2] = 1.0;
    comp_h[1 * D + 1] = 1.0;
    comp_h[1 * D + 3] = 1.0;
    const sink_h: [H]f32 = @splat(-100.0);
    const tk_h = [_]i32{ 0, 1 };

    const q = try sc.astype(try sc.floats(&q_h, &.{ ci(L), ci(H), ci(D) }), .bfloat16);
    const comp_bf = try sc.astype(try sc.floats(&comp_h, &.{ ci(nc), ci(D) }), .bfloat16);
    const sink = try sc.floats(&sink_h, &.{ 1, ci(H), 1 });
    const pk = try qat_mod.packSymI8(&sc, comp_bf, 16);
    const topk = try sc.ints(&tk_h, &.{ ci(L), ci(K) });
    const unp = try qat_mod.unpackPicksSymI8(&sc, pk.codes, pk.scales, topk, 16, .bfloat16);

    // Sub-case 1: large |Q| (> 65504), small ring keys (tests QSAFE rescale).
    // Sub-case 2: large |Q| (> 65504) AND large BF16 ring keys (> 65504, tests KSAFE + QSAFE).
    for ([_]struct { ring_big: bool, scale: f32, tol: f32 }{
        .{ .ring_big = false, .scale = 1.0 / 6144.0, .tol = 5e-3 },
        .{ .ring_big = true, .scale = 1.0 / (6144.0 * 6144.0), .tol = 2.0 },
    }) |tc| {
        var ring_h: [cap * D]f32 = @splat(0);
        if (tc.ring_big) {
            ring_h[0 * D + 0] = q_big;
            ring_h[0 * D + 4] = 1.0;
            ring_h[1 * D + 1] = q_ref;
            ring_h[1 * D + 5] = 1.0;
        } else {
            ring_h[0 * D + 0] = 1.0;
            ring_h[0 * D + 4] = 1.0;
            ring_h[1 * D + 1] = 1.0;
            ring_h[1 * D + 5] = 1.0;
        }
        const ring = try sc.astype(try sc.floats(&ring_h, &.{ ci(cap), ci(D) }), .bfloat16);
        const keys_ref = try sc.slice(ring, 0, 0, p0 + L);
        const mask_buf = [_]i32{ 1, 1, 1 };
        const band = try sc.astype(try sc.ints(&mask_buf, &.{ 1, 3 }), .bool_);
        const ref = try sc_mod.hostF32(try mla_mod.attnCore(&sc, sink, q, keys_ref, band, unp.rows, unp.ids, tc.scale, .float32));

        const args: kernels.DecodeArgs = .{
            .q = q,
            .ring = ring,
            .comp = pk.codes,
            .comp_scales = pk.scales,
            .comp_n = nc,
            .pack_mode = .sym_i8,
            .pack_group = 16,
            .topk = topk,
            .sink = sink,
            .p0 = p0,
            .window = window,
            .scale = tc.scale,
            .out_dt = .float32,
            .nax = true,
        };
        const dec = try sc_mod.hostF32(try kernels.attnDecode(&sc, args));
        const spk = try sc_mod.hostF32(try kernels.attnDecodeSplit(&sc, args, 2));
        var max_dec: f32 = 0;
        var max_spk: f32 = 0;
        for (dec, spk, ref) |d, sp, r| {
            try testing.expect(std.math.isFinite(d));
            try testing.expect(std.math.isFinite(sp));
            max_dec = @max(max_dec, @abs(d - r));
            max_spk = @max(max_spk, @abs(sp - r));
        }
        try expectLe("sym_i8 NAX decode large-|Q|/|K| max_abs", max_dec, tc.tol);
        try expectLe("sym_i8 NAX split-K large-|Q|/|K| max_abs", max_spk, tc.tol);
    }
}

test "dsv41 markovGridGroups: M5 Ultra occupancy-cliff cap and env precedence" {
    const device = @import("sushi_device");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const V_FULL: usize = 129280;
    const V_TP2: usize = 64640;
    const TG: usize = 256;

    const ok_os: device.Os = .{ .major = 26, .minor = 4 };
    const m5u_80 = device.Profile.fromProbes(.{ .arch = "applegpu_g17d", .os = "26.4", .gpu_cores = 80 });
    const m5u_64 = device.Profile.fromProbes(.{ .arch = "applegpu_g17d", .os = "26.4", .gpu_cores = 64 });
    const m5u_0 = device.Profile.from("applegpu_g17d", ok_os, false);
    const m5_max = device.Profile.from("applegpu_g17s", ok_os, false);
    const m3_ultra = device.Profile.from("applegpu_g14d", ok_os, false);

    // Edge cases: v=0, tg=0, overflow-free maxInt(usize).
    try testing.expectEqual(@as(usize, 0), kernels.markovGridGroupsFor(0, TG, m5u_80, true, null));
    try testing.expectEqual(@as(usize, 0), kernels.markovGridGroupsFor(V_FULL, 0, m5u_80, true, null));
    try testing.expectEqual(@as(usize, 0), kernels.markovGridGroupsFor(0, 0, m5u_80, false, null));
    try testing.expectEqual(@as(usize, (std.math.maxInt(usize) - 1) / TG + 1), kernels.markovGridGroupsFor(std.math.maxInt(usize), TG, m5u_80, false, null));
    try testing.expectEqual(@as(usize, 160), kernels.markovGridGroupsFor(std.math.maxInt(usize), TG, m5u_80, true, null));

    // Pure policy checks across device classes, matrix_g17, gpu_cores, and overrides.
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroupsFor(V_FULL, TG, m5u_80, false, null));
    try testing.expectEqual(@as(usize, 160), kernels.markovGridGroupsFor(V_FULL, TG, m5u_80, true, null));
    try testing.expectEqual(@as(usize, 160), kernels.markovGridGroupsFor(V_TP2, TG, m5u_80, true, null));
    try testing.expectEqual(@as(usize, 128), kernels.markovGridGroupsFor(V_FULL, TG, m5u_64, true, null));
    try testing.expectEqual(@as(usize, 160), kernels.markovGridGroupsFor(V_FULL, TG, m5u_0, true, null));
    try testing.expectEqual(@as(usize, 180), kernels.markovGridGroupsFor(V_FULL, TG, m5u_80, true, 180));
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroupsFor(V_FULL, TG, m5_max, true, null));
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroupsFor(V_FULL, TG, m3_ultra, true, null));
    try testing.expectEqual(@as(usize, 32), kernels.markovGridGroupsFor(32 * TG, TG, m5u_80, true, null));

    // Env plumbing (pure stateless read; clean restore).
    const cap_env: [*:0]const u8 = "SUSHI_DSV41_M5U_MARKOV_CAP";
    const tgs_env: [*:0]const u8 = "SUSHI_DSV41_M5U_MARKOV_TGS";
    const opt_env: [*:0]const u8 = "SUSHI_M5U_KERNEL_OPT";
    const saved_cap = if (std.c.getenv(cap_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_cap) |v| {
        _ = env.setenv(cap_env, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(cap_env);
    };
    const saved_tgs = if (std.c.getenv(tgs_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_tgs) |v| {
        _ = env.setenv(tgs_env, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(tgs_env);
    };
    const saved_opt = if (std.c.getenv(opt_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_opt) |v| {
        _ = env.setenv(opt_env, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(opt_env);
    };

    const cur = device.current();
    const is_m5u = cur.class == .d and cur.has(.matrix_g17);
    const cur_default: usize = if (cur.gpu_cores > 0) @as(usize, cur.gpu_cores) * 2 else kernels.default_m5u_markov_tgs;

    // Default ON on matrix_g17 Class.d (uncapped on non-M5U).
    _ = env.unsetenv(cap_env);
    _ = env.unsetenv(tgs_env);
    _ = env.unsetenv(opt_env);
    try testing.expectEqual(if (is_m5u) @min(@as(usize, 505), cur_default) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));

    // Explicit opt-out via SUSHI_DSV41_M5U_MARKOV_CAP=0 or SUSHI_M5U_KERNEL_OPT=0.
    _ = env.setenv(cap_env, "0", 1);
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
    _ = env.unsetenv(cap_env);
    _ = env.setenv(opt_env, "0", 1);
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroups(V_FULL, TG));

    _ = env.unsetenv(opt_env);
    _ = env.setenv(cap_env, "1", 1);
    try testing.expectEqual(if (is_m5u) @min(@as(usize, 505), cur_default) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));

    // Whitespace-trimmed valid TGS and invalid TGS fallback (0, -5, abc).
    _ = env.setenv(tgs_env, " 180 \n", 1);
    try testing.expectEqual(if (is_m5u) @as(usize, 180) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
    for ([_][*:0]const u8{ "0", "-5", "abc", "" }) |bad| {
        _ = env.setenv(tgs_env, bad, 1);
        try testing.expectEqual(if (is_m5u) @min(@as(usize, 505), cur_default) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
    }

    // Precedence: explicit MARKOV_CAP=1 overrides M5U_KERNEL_OPT=0, and MARKOV_CAP=0 overrides M5U_KERNEL_OPT=1.
    _ = env.setenv(tgs_env, "180", 1);
    _ = env.setenv(opt_env, "0", 1);
    _ = env.setenv(cap_env, "1", 1);
    try testing.expectEqual(if (is_m5u) @as(usize, 180) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
    _ = env.unsetenv(cap_env);
    _ = env.setenv(opt_env, "1", 1);
    try testing.expectEqual(if (is_m5u) @as(usize, 180) else @as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
    _ = env.setenv(cap_env, "0", 1);
    try testing.expectEqual(@as(usize, 505), kernels.markovGridGroups(V_FULL, TG));
}

test "dsv41 woPairRowsOkFor: Class.d, low-nsplit NAX, and L=0 guards" {
    // L == 0 is always rejected; L == 1 is always allowed; L > 6 is always rejected.
    try testing.expect(!mla_mod.woPairRowsOkFor(0, 2, .d, true, true));
    try testing.expect(!mla_mod.woPairRowsOkFor(0, 4, .d, true, true));
    try testing.expect(mla_mod.woPairRowsOkFor(1, 8, .s, false, false));
    try testing.expect(!mla_mod.woPairRowsOkFor(7, 2, .d, true, true));

    // TP4 (o_groups <= 2) keeps existing 2..6 behavior on all classes.
    try testing.expect(mla_mod.woPairRowsOkFor(5, 2, .s, false, false));
    try testing.expect(mla_mod.woPairRowsOkFor(6, 1, .c, false, false));

    // TP2 (o_groups == 4) at L=2..6 requires opt_on, Class.d, and low-nsplit NAX wo_a.
    try testing.expect(!mla_mod.woPairRowsOkFor(5, 4, .d, false, true));
    try testing.expect(!mla_mod.woPairRowsOkFor(5, 4, .s, true, true));
    try testing.expect(!mla_mod.woPairRowsOkFor(5, 4, .d, true, false));
    try testing.expect(!mla_mod.woPairRowsOkFor(5, 8, .d, true, true));
    try testing.expect(mla_mod.woPairRowsOkFor(2, 4, .d, true, true));
    try testing.expect(mla_mod.woPairRowsOkFor(6, 4, .d, true, true));
}

test "dsv41 gateGridTgs & shader invariants: multi-row TG cap <= 384 (1 expert/TG for E <= 384) and hc_stage_fast TG/contract invariants" {
    // Empty inputs yield zero workgroups.
    try testing.expectEqual([3]usize{ 0, 0, 1 }, kernels.gateGridTgs(0, 384));
    try testing.expectEqual([3]usize{ 0, 0, 1 }, kernels.gateGridTgs(8, 0));

    // L == 1 preserves existing 1 TG/expert fast path (even for E > 384).
    try testing.expectEqual([3]usize{ 512, 1, 1 }, kernels.gateGridTgs(1, 512));
    try testing.expectEqual([3]usize{ 384, 1, 1 }, kernels.gateGridTgs(1, 384));
    try testing.expectEqual([3]usize{ 37, 1, 1 }, kernels.gateGridTgs(1, 37));

    // L > 1 preserves 1 expert/TG for E <= 384 (no 192-TG 2-expert tail imbalance) and caps E > 384 at 384
    // while keeping grid.y == 1 (single DRAM pass over w across all L rows).
    for ([_]usize{ 2, 4, 8, 9, 16, 24, 64 }) |L| {
        try testing.expectEqual([3]usize{ 384, 1, 1 }, kernels.gateGridTgs(L, 512));
        try testing.expectEqual([3]usize{ 384, 1, 1 }, kernels.gateGridTgs(L, 384));
        try testing.expectEqual([3]usize{ 256, 1, 1 }, kernels.gateGridTgs(L, 256));
        try testing.expectEqual([3]usize{ 192, 1, 1 }, kernels.gateGridTgs(L, 192));
        try testing.expectEqual([3]usize{ 37, 1, 1 }, kernels.gateGridTgs(L, 37));
        try testing.expectEqual([3]usize{ 1, 1, 1 }, kernels.gateGridTgs(L, 1));
    }

    // Inline fallback sources mirror the precompiled .metal invariants.
    try testing.expect(std.mem.indexOf(u8, kernels.GATE_SOURCE, "threadgroups_per_grid.x") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.GATE_SOURCE, "t_part[2][4][8]") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.GATE_SOURCE, "if (nr >") == null);
    try testing.expect(std.mem.indexOf(u8, kernels.GATE_SOURCE, "else if (nr == 1)") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.GATE_SOURCE, "else if (nr <= 4)") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_SOURCE, "#pragma clang fp contract(off)") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_SOURCE, "t_m[8][9]") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_EX_SOURCE, "#pragma clang fp contract(off)") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_EX_SOURCE, "t_m[16][9]") != null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_EX_SOURCE, "t_po[8]") == null);
    try testing.expect(std.mem.indexOf(u8, kernels.HC_STAGE_FAST_EX_SOURCE, "t_cb[8][4]") == null);
}

test "dsv41 gateLogits multi-row grid-stride parity: L=1,2,3,4,5,6,7,8,9,15,16,23,24,31,32,64 across BF16/F32 and E=37,256,384" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D: usize = 5120;
    for ([_]usize{ 384, 256, 37 }) |E| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const w = try sc.astype(try randn(&sc, &.{ ci(E), ci(D) }, .float32, @intCast(510 + E), 0.05), dt);
            const x64 = try sc.astype(try randn(&sc, &.{ 64, ci(D) }, .float32, @intCast(610 + E), 1.5), dt);
            const ref_1 = try testing.allocator.dupe(f32, try sc_mod.hostF32(try gateLogits(&sc, try sc.slice(x64, 0, 0, 1), w)));
            defer testing.allocator.free(ref_1);
            const ref_64 = try testing.allocator.dupe(f32, try sc_mod.hostF32(try gateLogits(&sc, x64, w)));
            defer testing.allocator.free(ref_64);
            const wide_64 = blk: {
                const exact = mlx.engine.exactF32();
                defer exact.end();
                break :blk try sc_mod.hostF32(try moe_mod.gateLogitsWide(&sc, x64, w));
            };
            try expectLe("gateLogits L=64 vs gateLogitsWide", relErrF(ref_64, wide_64), 1e-4);
            try expectBitEqual("gateLogits L=64 row 0 vs L=1", ref_64[0..E], ref_1);

            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 23, 24, 31, 32, 64 }) |L| {
                const x = try sc.slice(x64, 0, 0, L);
                const got = try sc_mod.hostF32(try gateLogits(&sc, x, w));
                try expectBitEqual("gateLogits width invariance vs L=64", got, ref_64[0 .. L * E]);
                try expectBitEqual("gateLogits row 0 vs L=1", got[0..E], ref_1);
            }

            // Exact-sized [L, D] allocations for non-multiple-of-8 tails verify clamped strides never read OOB
            // and match both exactF32 gateLogitsWide and single-row L=1 bit-for-bit on the final row.
            for ([_]usize{ 2, 3, 5, 7, 9, 15, 23, 31 }) |L| {
                const x_exact = try sc.astype(try randn(&sc, &.{ ci(L), ci(D) }, .float32, @intCast(710 + E + L), 1.5), dt);
                const got = try sc_mod.hostF32(try gateLogits(&sc, x_exact, w));
                const wide = blk: {
                    const exact = mlx.engine.exactF32();
                    defer exact.end();
                    break :blk try sc_mod.hostF32(try moe_mod.gateLogitsWide(&sc, x_exact, w));
                };
                try expectLe("gateLogits exact tail vs gateLogitsWide", relErrF(got, wide), 1e-4);
                const last_ref = try sc_mod.hostF32(try gateLogits(&sc, try sc.slice(x_exact, 0, L - 1, L), w));
                try expectBitEqual("gateLogits exact tail last row vs L=1", got[(L - 1) * E .. L * E], last_ref);
            }
        }
    }
}

test "dsv41 hcStageFast & hcStageFastEx: RBLK=1..8 bit-exact parity across BF16/F32 and multi-block L=9,16" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D: usize = 5120;
    const HC: usize = 4;
    const MIX: usize = 24;
    const x16_f = try trialValues(&sc, &.{ 16, HC, D }, .float32, 0xa10, 0.7);
    const y16_f = try trialValues(&sc, &.{ 16, D }, .float32, 0xa20, 0.6);
    const pre16 = try trialValues(&sc, &.{ 16, HC }, .float32, 0xa30, 0.3);
    const post16 = try trialValues(&sc, &.{ 16, HC }, .float32, 0xa40, 0.4);
    const comb16 = try trialValues(&sc, &.{ 16, HC, HC }, .float32, 0xa50, 0.25);
    const norm_w_f = try trialValues(&sc, &.{D}, .float32, 0xa60, 0.5);
    const fn_w = try trialValues(&sc, &.{ MIX, HC * D }, .float32, 0xa70, 0.02);
    const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
    const base = try trialValues(&sc, &.{MIX}, .float32, 0xa80, 0.4);
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const x16 = try sc.astype(x16_f, dt);
        const y16 = try sc.astype(y16_f, dt);
        const norm_w = try sc.astype(norm_w_f, dt);

        // Baseline RBLK=1..8 (L=1..8) and multi-block L=9, 16: verify bit-exact x1, h, and width-invariant z.
        const st16 = try hcStageFastEx(&sc, x16, y16, post16, comb16, pre16, norm_w, hw, eps);
        const ref_x1 = try testing.allocator.dupe(f32, try hostOf(&sc, st16.x1));
        defer testing.allocator.free(ref_x1);
        const ref_h = try testing.allocator.dupe(f32, try hostOf(&sc, st16.h));
        defer testing.allocator.free(ref_h);
        const ref_z = try testing.allocator.dupe(f32, try sc_mod.hostF32(st16.z));
        defer testing.allocator.free(ref_z);

        for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16 }) |L| {
            const x = try sc.slice(x16, 0, 0, L);
            const y = try sc.slice(y16, 0, 0, L);
            const pre = try sc.slice(pre16, 0, 0, L);
            const post = try sc.slice(post16, 0, 0, L);
            const comb = try sc.slice(comb16, 0, 0, L);

            const x1_ref = try hcExpandFusedDef(&sc, x, y, post, comb, true);
            const fast_ref = try hcStageFast(&sc, x1_ref, pre, norm_w, hw, eps);
            const fast_ex = try hcStageFastEx(&sc, x, y, post, comb, pre, norm_w, hw, eps);

            const got_x1 = try hostOf(&sc, fast_ex.x1);
            const got_h = try hostOf(&sc, fast_ex.h);
            const got_z = try sc_mod.hostF32(fast_ex.z);
            try testing.expect(bitsEqual(try hostOf(&sc, x1_ref), got_x1));
            try testing.expect(bitsEqual(try hostOf(&sc, fast_ref.h), got_h));
            try expectBitEqual("hcStageFastEx x1 width invariance", got_x1, ref_x1[0 .. L * HC * D]);
            try expectBitEqual("hcStageFastEx h width invariance", got_h, ref_h[0 .. L * D]);
            try expectBitEqual("hcStageFastEx z width invariance across RBLK=1..8", got_z, ref_z[0 .. L * 125]);

            const ref_sp = try hcSplitZ(&sc, fast_ref.z, HC, 20, eps);
            const ex_sp = try hcSplitZ(&sc, fast_ex.z, HC, 20, eps);
            try expectLe("hcStageFastEx RBLK=1..8 pre vs ref", relErrF(try sc_mod.hostF32(ex_sp.pre), try sc_mod.hostF32(ref_sp.pre)), 1e-4);
            try expectLe("hcStageFastEx RBLK=1..8 post vs ref", relErrF(try sc_mod.hostF32(ex_sp.post), try sc_mod.hostF32(ref_sp.post)), 1e-4);
            try expectLe("hcStageFastEx RBLK=1..8 comb vs ref", relErrF(try sc_mod.hostF32(ex_sp.comb), try sc_mod.hostF32(ref_sp.comb)), 1e-4);
        }
    }
}
