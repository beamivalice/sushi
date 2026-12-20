//! Flash-Next hyper-connections and the n-gram PLE table.

const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const hc_d8_pick = @import("qwen4_hc_pick.zig");
const hc_d8_builtin = @import("builtin");
const hc_d8_device = @import("sushi_device");
const hc_d8_metal = @import("../metal.zig");
const hc_d8_catalog = @import("../metallib_catalog.zig");
const hc_d8_stock = @import("../tensor/stock.zig");
const hc_d8_core = @import("../tensor/core.zig");
const hc_d8_plan_api = @import("../tensor/plan/plan_api.zig");
const trunk = @import("../trunk.zig");
const kv_cache = @import("../kv_cache.zig");
const io_util_mod = @import("../io_util.zig");
const Trunk = trunk.Trunk;
const std = @import("std");
const sushi_exl3 = @import("sushi_exl3");
const expert_exl3_kernels = sushi_exl3.kernels;
const chains = @import("../tensor/chains.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const mlx = @import("../mlx.zig");
const linear_mod = @import("../linear.zig");
const affine_int8 = @import("../affine_int8_nax.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const nax_gate = @import("../nax_gate.zig");
const hc_prefill = @import("../hc_prefill.zig");
const qwen4_common = @import("qwen4_common.zig");

const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;
const testing = std.testing;
const test_support = @import("../test_support.zig");
const expectError = @import("../test_expect.zig").expectError;
const testTrunk = test_support.testTrunk;
const attn256MaxDiff = test_support.attn256MaxDiff;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
const testReadF32 = test_support.testReadF32;

const ForwardCtx = trunk.ForwardCtx;
const HcWeights = trunk.HcWeights;
const KVCache = trunk.KVCache;
const ModelConfig = trunk.ModelConfig;
const PleWeights = trunk.PleWeights;
const SSMCacheEntry = trunk.SSMCacheEntry;
const bf16Scalar = trunk.bf16Scalar;
const MAX_BATCH_ROWS = trunk.MAX_BATCH_ROWS;
const ProfClock = trunk.ProfClock;
const diagEnvOnCached = trunk.diagEnvOnCached;
const log = trunk.log;
const materializedOwnedCopy = trunk.materializedOwnedCopy;
const qmatmulBits = trunk.qmatmulBits;
const scalarOf = trunk.scalarOf;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
const standinOnes = trunk.standinOnes;
const standinRef = trunk.standinRef;
const verifySharedHardware = trunk.verifySharedHardware;

pub fn claimPleSpecCapture(entry: *SSMCacheEntry, n: usize, ctx_len: usize, capturing: bool) bool {
    if (capturing and ctx_len + n <= entry.spec_ple_tokens.len) {
        entry.spec_ple_len = @intCast(ctx_len + n);
        return true;
    }
    entry.spec_ple_len = 0;
    return false;
}

/// qwen4_exp: compile the four hyper-connection elementwise tails.
pub fn compileQwen4Hc(self: *Trunk) void {
    // The KLD loader calls this beside model_load.compileClosures: a Cooler load applies no MLX closure.
    if (mlx.engine.isStream(self.s)) return;
    const specs = .{
        .{ &self.arch_state.qwen4.compiled_hc_silu, &hcSiluCallback, true },
        .{ &self.arch_state.qwen4.compiled_hc_mix, &hcMixCallback, false },
        .{ &self.arch_state.qwen4.compiled_hc_inj, &hcInjCallback, true },
        .{ &self.arch_state.qwen4.compiled_hc_write, &hcWriteCallback, true },
    };
    var n: usize = 0;
    inline for (specs) |sp| {
        const raw = mlx.mlx_closure_new_func_payload(sp[1], @ptrCast(self), null);
        var compiled = mlx.mlx_closure{ .ctx = null };
        const rc = mlx.mlx_compile(&compiled, raw, sp[2]);
        _ = mlx.mlx_closure_free(raw);
        if (rc == 0 and compiled.ctx != null) {
            sp[0].* = compiled;
            n += 1;
        }
    }
    if (n > 0) log.info("[qwen4] hyper-connection tails compiled ({d}/4 kernels)\n", .{n});
}

pub fn hcSiluCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    const x = qwen4_common.closureIn(input, 0) orelse return -1;
    defer _ = mlx.mlx_array_free(x);
    const y = self.silu(x) catch return -1;
    return qwen4_common.closureOut(res, y);
}

pub fn hcMixCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    const up4 = qwen4_common.closureIn(input, 0) orelse return -1;
    defer _ = mlx.mlx_array_free(up4);
    const n4 = qwen4_common.closureIn(input, 1) orelse return -1;
    defer _ = mlx.mlx_array_free(n4);
    return qwen4_common.closureOut(res, hcMixChain(self, up4, n4) catch return -1);
}

pub fn hcInjCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    const x = qwen4_common.closureIn(input, 0) orelse return -1;
    defer _ = mlx.mlx_array_free(x);
    return qwen4_common.closureOut(res, hcInjChain(self, x) catch return -1);
}

pub fn hcWriteCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    const stream4 = qwen4_common.closureIn(input, 0) orelse return -1;
    defer _ = mlx.mlx_array_free(stream4);
    const out4 = qwen4_common.closureIn(input, 1) orelse return -1;
    defer _ = mlx.mlx_array_free(out4);
    const inj = qwen4_common.closureIn(input, 2) orelse return -1;
    defer _ = mlx.mlx_array_free(inj);
    return qwen4_common.closureOut(res, hcWriteChain(self, stream4, out4, inj) catch return -1);
}

/// `mean(sigmoid(up4) * n4, axis 2)`: the mix closure's body and the forward's chain where it is not compiled.
pub fn hcMixChain(self: *const Trunk, up4: mlx.mlx_array, n4: mlx.mlx_array) !mlx.mlx_array {
    var mix = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mix);
    try mlx.check(mlx.mlx_sigmoid(&mix, up4, self.s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, mix, n4, self.s));
    var mixed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mixed);
    try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, self.s));
    return mixed;
}

/// `2 * sigmoid(raw)` in raw's dtype: the inject closure's body and the forward's chain.
pub fn hcInjChain(self: *const Trunk, raw: mlx.mlx_array) !mlx.mlx_array {
    if (try mlx.engine.fusedChain(chains.twice_sigmoid, self.s, &.{raw})) |g| return g;
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, raw, self.s));
    const two = try scalarOf(2.0, mlx.mlx_array_dtype(raw), self.s);
    defer _ = mlx.mlx_array_free(two);
    var g = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_multiply(&g, sig, two, self.s));
    return g;
}

/// `stream4 + out4 * inj`: the write closure's body and the forward's chain.
pub fn hcWriteChain(self: *const Trunk, stream4: mlx.mlx_array, out4: mlx.mlx_array, inj: mlx.mlx_array) !mlx.mlx_array {
    if (try mlx.engine.fusedChain(chains.multiply_add, self.s, &.{ stream4, out4, inj })) |next| return next;
    var add4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(add4);
    try mlx.check(mlx.mlx_multiply(&add4, out4, inj, self.s));
    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_add(&next, stream4, add4, self.s));
    return next;
}

pub const HcRead = struct {
    mixed: mlx.mlx_array, // [B, S, hidden]
    inj: mlx.mlx_array, // [B, S, hc, 1] (null-ctx on the mixer)
    pub fn deinit(self: *@This()) void {
        _ = mlx.mlx_array_free(self.mixed);
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
    }
};

pub const HcReadPreQuant = struct {
    qa: ?PreQuantActivation,
    inj: mlx.mlx_array, // [B, S, hc, 1] (null-ctx on the mixer)

    pub fn deinit(self: *@This()) void {
        if (self.qa) |q| q.deinit();
        self.qa = null;
        if (self.inj.ctx != null) _ = mlx.mlx_array_free(self.inj);
        self.inj = .{};
    }

    pub fn xqArray(self: *const @This()) mlx.mlx_array {
        const q = self.qa orelse return .{};
        return switch (q) {
            .affine => |a| a.xq,
            .fp8 => |f| f.xq,
        };
    }
};

/// Fused hyper-connection prefill mix -> symmetric `int8` (`GS in {32, 64, 128}`, `WITH_QSUM in {0, 1}`).
/// Mirrors `hc_prefill_mix.metal`'s exact BF16 rounding (`sigtab[up] * normed`, sequential BF16 sum,
/// multiply by `T(1/HC)`), quantizing directly to `(xq, xs)` with zero BF16 `[B, S, H]` materialization.
pub const HC_MIX_INT8_HEADER: [:0]const u8 = affine_int8.QUANT_HEADER ++ fp8_int8.QUANT_HEADER;

pub const HC_MIX_INT8_SOURCE: [:0]const u8 =
    \\const int M = normed_shape[0] * normed_shape[1];
    \\const int K = H;
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? (K >> 7) : ((GS == 64) ? (K >> 6) : (K >> 5));
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int k = int(thread_position_in_grid.x) * 8;
    \\const int row = int(thread_position_in_grid.y);
    \\const bool valid = k < K;
    \\vec<T, 8> v = vec<T, 8>(0);
    \\if (valid && row < M) {
    \\  const T inv_hc = T(1.0f / float(HC));
    \\  const float inv_hc_f = float(inv_hc);
    \\  for (int h = 0; h < HC; h++) {
    \\    const int64_t off = (int64_t(row) * HC + h) * K + k;
    \\    const vec<T, 8> uv = *(const device vec<T, 8>*)(up + off);
    \\    const vec<T, 8> nv = *(const device vec<T, 8>*)(normed + off);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const T sig = sigtab[as_type<ushort>(uv[j])];
    \\      const T product = T(float(sig) * float(nv[j]));
    \\      v[j] = (h == 0) ? product : T(float(product) + float(v[j]));
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 0; j < 8; j++) {
    \\    v[j] = T(float(v[j]) * inv_hc_f);
    \\  }
    \\}
    \\if (WITH_QSUM != 0) {
    \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
    \\} else {
    \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, 0, K, RPAD, KG, GS, simd_lid, xq, xs);
    \\}
;

pub var hc_mix_int8_calls: u64 = 0;

var hc_mix_int8_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getHcMixInt8Kernel() !mlx.mlx_fast_metal_kernel {
    if (hc_mix_int8_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "up", "normed", "sigtab" };
    const output_names = [_][*:0]const u8{ "xq", "xs" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_qwen4_hc_mix_int8", in_vec, out_vec, HC_MIX_INT8_SOURCE, HC_MIX_INT8_HEADER, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_mix_int8_kernel = kernel;
    return kernel;
}

pub fn hcMixPreQuantEligible(batch: c_int, seq_len: c_int, hc: u32, hidden: u32, dt: mlx.mlx_dtype, plan: PreQuantPlan) bool {
    if (plan == .none or dt != .bfloat16 or !nax_gate.verifyQmmNaxAvailable()) return false;
    return batch >= 1 and seq_len >= 1 and hc >= 1 and hc <= 8 and hidden >= 128 and hidden <= 4096 and hidden % 128 == 0;
}

/// Fused `mean(sigmoid(up4) * n4, axis 2)` -> `PreQuantActivation` `(xq, xs)`.
pub const HcMixInt8CfgKey = struct {
    rpad: c_int,
    hidden: c_int,
    kg: c_int,
    tx: c_int,
    hc: c_int,
    gs_c: c_int,
    with_qsum: bool,
};
var hc_mix_int8_cfgs = trunk.QsaCfgCache(HcMixInt8CfgKey, 1){};

fn getHcMixInt8Cfg(key: HcMixInt8CfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (hc_mix_int8_cfgs.get(key)) |hit| return hit[0];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (key.with_qsum) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.rpad, key.hidden }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.rpad, 2 * key.kg }, 2, .float32));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.rpad, key.hidden }, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.rpad, key.kg }, 3, .float32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, key.tx, key.rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(key.tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ints = .{
        .{ "HC", key.hc },
        .{ "H", key.hidden },
        .{ "GS", key.gs_c },
        .{ "WITH_QSUM", @as(c_int, @intFromBool(key.with_qsum)) },
    };
    inline for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    hc_mix_int8_cfgs.put(key, .{cfg});
    return cfg;
}

pub fn hcMixPreQuant(s: mlx.mlx_stream, up4: mlx.mlx_array, n4: mlx.mlx_array, batch: c_int, seq_len: c_int, plan: PreQuantPlan) !?PreQuantActivation {
    if (plan == .none or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (up4.ctx == null or n4.ctx == null or mlx.mlx_array_dtype(up4) != .bfloat16 or mlx.mlx_array_dtype(n4) != .bfloat16) return null;
    const shape4 = mlx.getShape(n4);
    if (shape4.len != 4 or batch <= 0 or seq_len <= 0 or shape4[0] != batch or shape4[1] != seq_len) return null;
    const hc = shape4[2];
    const hidden = shape4[3];
    if (hc < 1 or hc > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
    const total_rows = std.math.mul(c_int, batch, seq_len) catch return null;
    const count = std.math.mul(usize, @intCast(total_rows), @as(usize, @intCast(hc)) * @as(usize, @intCast(hidden))) catch return null;
    if (mlx.mlx_array_size(up4) != count or mlx.mlx_array_size(n4) != count) return null;

    const gs: u32 = switch (plan) {
        .none => return null,
        .affine_g64 => 64,
        .affine_g128, .fp8_block_g128 => 128,
        .mxfp8_g32 => 32,
    };
    const gs_c: c_int = @intCast(gs);
    const with_qsum = plan == .affine_g64 or plan == .affine_g128;
    const kg: c_int = @divExact(hidden, gs_c);
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, total_rows) + 63, 64) * 64) orelse return null;
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(hidden, 8)) + 31, 32) * 32) orelse return null;

    const cfg = try getHcMixInt8Cfg(.{
        .rpad = rpad,
        .hidden = hidden,
        .kg = kg,
        .tx = tx,
        .hc = hc,
        .gs_c = gs_c,
        .with_qsum = with_qsum,
    });

    const kernel = try getHcMixInt8Kernel();
    const ins = mlx.mlx_vector_array_new_data(&.{ up4, n4, try hc_prefill.sigmoidTable(s) }, 3);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel, ins, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 2) return error.MetalKernelBadOutputCount;
    var xq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xq);
    var xs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_vector_array_get(&xq, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&xs, outs, 1));
    hc_mix_int8_calls +%= 1;
    return if (with_qsum)
        .{ .affine = .{ .xq = xq, .xs = xs, .rows = total_rows, .k = hidden, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } }
    else
        .{ .fp8 = .{ .xq = xq, .xs = xs, .batch = 1, .rows = total_rows, .k = hidden, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } };
}

fn hcReadNormedPreQuant(self: *Trunk, n4: mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int, raw_inject: ?mlx.mlx_array, plan: PreQuantPlan) !HcReadPreQuant {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const flat_shape = [_]c_int{ batch, seq_len, hc * hidden };
    var n_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n_flat);
    try mlx.check(mlx.mlx_reshape(&n_flat, n4, &flat_shape, 3, self.s));

    const qa = blk_qa: {
        const down = try self.qmatmul(n_flat, &w.down);
        defer _ = mlx.mlx_array_free(down);
        const act = (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_silu, &.{down})) orelse try self.silu(down);
        defer _ = mlx.mlx_array_free(act);
        const up = try self.qmatmul(act, &w.up);
        defer _ = mlx.mlx_array_free(up);
        const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &shape4, 4, self.s));
        break :blk_qa (try hcMixPreQuant(self.s, up4, n4, batch, seq_len, plan)) orelse return error.PreQuantApplyFailed;
    };
    errdefer qa.deinit();

    var inj = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inj);
    if (w.inject != .absent) {
        const raw = if (raw_inject) |r| try standinRef(r) else try self.qmatmul(n_flat, &w.inject);
        defer _ = mlx.mlx_array_free(raw);
        const g = (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_inj, &.{raw})) orelse try hcInjChain(self, raw);
        defer _ = mlx.mlx_array_free(g);
        const inj_shape = [_]c_int{ batch, seq_len, hc, 1 };
        try mlx.check(mlx.mlx_reshape(&inj, g, &inj_shape, 4, self.s));
    }
    return .{ .qa = qa, .inj = inj };
}

/// Prefill `hcReadPending` emitting `PreQuantActivation` directly via `sushi_qwen4_hc_mix_int8`,
/// bypassing `[B, S, hidden]` BF16 `mixed` materialization. Returns `null` without mutating `h`
/// or `pending` when ineligible.
pub fn hcReadPendingPreQuant(self: *Trunk, h: *mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int, pending: *?HcPending, plan: PreQuantPlan) !?HcReadPreQuant {
    if (!mlx.streamIsGpu(self.s) or w.norm_w.ctx == null or mlx.mlx_array_dtype(w.norm_w) != .bfloat16 or
        !hcMixPreQuantEligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, mlx.mlx_array_dtype(h.*), plan))
    {
        return null;
    }
    if (self.scalars.rms_eps_arr.ctx != null and hc_prefill.eligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, w.inject_flat, mlx.mlx_array_dtype(h.*))) {
        const pend_in: ?hc_prefill.Pending = if (pending.*) |p| .{ .out = p.out, .inj = p.inj } else null;
        if (try hc_prefill.norm(self.s, h.*, w.norm_w, w.inject_flat, self.scalars.rms_eps_arr, batch, seq_len, pend_in)) |n| {
            defer n.deinit();
            if (pending.*) |*pd| {
                const next_stream = try standinRef(n.stream);
                pd.deinit();
                pending.* = null;
                _ = mlx.mlx_array_free(h.*);
                h.* = next_stream;
            }
            return try hcReadNormedPreQuant(self, n.normalized, w, batch, seq_len, n.raw_inject, plan);
        }
    }
    if (pending.*) |*pd| {
        defer pending.* = null;
        defer pd.deinit();
        h.* = try hcWrite(self, h.*, pd.out, pd.inj, batch, seq_len);
    }
    const n4 = try hcGroupNorm(self, h.*, w.norm_w, batch, seq_len);
    defer _ = mlx.mlx_array_free(n4);
    return try hcReadNormedPreQuant(self, n4, w, batch, seq_len, null, plan);
}

/// `hcRead` that first applies a deferred write (`*pending`, consumed):
/// fused when the N kernel takes it, else the chain's hcWrite. `h` is
/// replaced by the written stream either way.
/// Diagnostic (`QWEN4_STANDIN=hc`): stream 0 as the block input, unit
/// gates — the read kernels drop out, the writes stay live.
pub fn hcReadStandin(self: *Trunk, h: mlx.mlx_array, batch: c_int, seq_len: c_int) !HcRead {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const start = [_]c_int{ 0, 0, 0 };
    const stop = [_]c_int{ batch, seq_len, hidden };
    const strides = [_]c_int{ 1, 1, 1 };
    var mixed = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&mixed, h, &start, 3, &stop, 3, &strides, 3, self.s));
    errdefer _ = mlx.mlx_array_free(mixed);
    const inj_shape = [_]c_int{ batch, seq_len, hc, 1 };
    return .{ .mixed = mixed, .inj = try standinOnes(&inj_shape, self.s) };
}

pub fn hcReadPending(self: *Trunk, h: *mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int, pending: *?HcPending) !HcRead {
    if (pending.*) |*pd| {
        defer pending.* = null;
        defer pd.deinit();
        if (try hcReadFusedFor(self, h.*, w, batch, seq_len, pd.*)) |o| {
            _ = mlx.mlx_array_free(h.*);
            h.* = o.stream;
            return .{ .mixed = o.mixed, .inj = o.inj };
        }
        h.* = try hcWrite(self, h.*, pd.out, pd.inj, batch, seq_len);
    }
    return hcRead(self, h.*, w, batch, seq_len);
}

/// The (bits, group size) the fused hyper-connection kernels run `w` at: down and up affine at one shape, else null.
pub fn fusedQuant(self: *const Trunk, w: *const HcWeights) ?trunk.QuantParams {
    const dqp, const uqp = solvedAtLoad(w) orelse probe: {
        // A read built by hand solves its banks per call.
        const hc: u32 = @intCast(self.config.hc_count);
        break :probe .{
            self.quantParamsHinted(w.down_w, w.down_s, hc * @as(u32, @intCast(self.config.hidden_size))) catch return null,
            self.quantParamsFor(w.up_w, w.up_s) catch return null,
        };
    };
    if (dqp.bits != uqp.bits or dqp.group_size != uqp.group_size or dqp.mode != .affine or uqp.mode != .affine) return null;
    return dqp;
}

fn solvedAtLoad(w: *const HcWeights) ?struct { trunk.QuantParams, trunk.QuantParams } {
    if (w.down != .affine or w.up != .affine) return null;
    return .{ w.down.affine.solvedParams() orelse return null, w.up.affine.solvedParams() orelse return null };
}

pub fn hcReadFusedFor(self: *Trunk, stream: mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int, pend: ?HcPending) !?HcFusedOut {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const hp = @import("../hc_prefill.zig");
    if (self.scalars.rms_eps_arr.ctx != null and hp.eligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, w.inject_flat, mlx.mlx_array_dtype(stream))) {
        if (try hp.norm(self.s, stream, w.norm_w, w.inject_flat, self.scalars.rms_eps_arr, batch, seq_len, if (pend) |p| .{ .out = p.out, .inj = p.inj } else null)) |n| {
            defer n.deinit();
            var read = try hcReadNormed(self, n.normalized, w, batch, seq_len, n.raw_inject);
            errdefer read.deinit();
            return .{ .stream = try standinRef(n.stream), .mixed = read.mixed, .inj = read.inj };
        }
    }
    if (trunk.linear_tap != null or batch * seq_len > hcFusedMaxRows(self.s) or w.down_s.ctx == null or w.up_s.ctx == null or (w.inject != .absent and w.inject_flat.ctx == null)) return null;
    const dqp = fusedQuant(self, w) orelse return null;
    if (self.verifyFeatureEnabled(.hc_graph, qwen4_common.mtp_verify_hc_prepared_active, batch, seq_len) and batch == 1 and hc == 4 and dqp.bits == 8 and dqp.group_size == 64) {
        if (try hcReadPrepared(self.s, stream, w.*, seq_len, self.config.rms_norm_eps, pend)) |result| {
            qwen4_common.mtp_verify_hc_prepared_calls +%= 1;
            const Once = struct {
                var logged = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[mtp-verify] prepared hyper-connection verifier graphs engaged\n", .{});
            }
            return result;
        }
    }
    return hcReadFused(self.s, stream, batch, seq_len, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, self.config.rms_norm_eps, hc, hidden, dqp.bits, dqp.group_size, pend);
}

pub fn addVerifyPle(self: *Trunk, row: anytype, pw: *const PleWeights, layer: usize, index: usize) !void {
    try hcFlush(self, &row.h, 1, row.seq, &row.pending);
    const add = try pleForward(self, row.ctx, row.h, row.tokens, pw, &row.entries[layer], layer, 1, row.seq);
    defer _ = mlx.mlx_array_free(add);
    var with_ple = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(with_ple);
    if (comptime @import("builtin").is_test) {
        if (qwen4_common.verify_fault_after_ple_row == index) mlx.fault.arm(1);
    }
    try mlx.check(mlx.mlx_add(&with_ple, row.h, add, self.s));
    _ = mlx.mlx_array_free(row.h);
    row.h = with_ple;
}

/// Batched `addVerifyPle` for every live verify/decode row: ONE wait for all slots' ids,
/// ONE `NgramTable` gather fan-out (`BatchPool.runNarrow` when `<= MAX_ROWS`, `runWide` /
/// chunked pool rounds when `> MAX_ROWS`) across all slots' hashed rows, then each slot's
/// own state commit + `pleForwardFromEmb` + `h += add` in slot order (bit-identical to the
/// serial loop).
/// Eager-only: if any slot uses inherit-and-defer PLE (`lazy_ids` off-engine and per-row
/// `pleDeferrable`) or falls outside the stack-staged bounds (`rows.len > MAX_BATCH_ROWS` or
/// `seq` not in `1..16`), falls back to the serial loop.
/// Rollback: entries are never mutated before the per-row commit loop (after `mlx.newData`),
/// so any host-read, allocation, or gather failure leaves all entries untouched, and a
/// mid-loop fault on row `i` leaves rows `i+1..rows.len-1` untouched (matching serial).
pub fn addVerifyPleBatch(self: *Trunk, rows: anytype, pw: *const PleWeights, layer: usize) !void {
    if (rows.len == 0) return;
    if (rows.len == 1) {
        self.fwd_gen = rows[0].generation;
        try addVerifyPle(self, &rows[0], pw, layer, 0);
        return;
    }
    const st = self.arch_state.qwen4.model orelse {
        for (rows, 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try addVerifyPle(self, row, pw, layer, i);
        }
        return;
    };
    const is_engine = mlx.engine.isStream(self.s);
    if (rows.len > MAX_BATCH_ROWS) {
        for (rows, 0..) |*r2, i| {
            self.fwd_gen = r2.generation;
            try addVerifyPle(self, r2, pw, layer, i);
        }
        return;
    }
    var total_n: usize = 0;
    for (rows) |row| {
        if (row.seq <= 0 or row.seq > 16 or (row.ctx.lazy_ids and !is_engine and pleDeferrable(&self.config, @intCast(row.seq)))) {
            for (rows, 0..) |*r2, i| {
                self.fwd_gen = r2.generation;
                try addVerifyPle(self, r2, pw, layer, i);
            }
            return;
        }
        total_n += @intCast(row.seq);
    }
    const nh: usize = st.hash.n_heads;
    const ctx_len: usize = st.hash.ngram_size - 1;
    const emb_dim: usize = st.table.dim * nh;
    for (rows) |*row| {
        self.fwd_gen = row.generation;
        try hcFlush(self, &row.h, 1, row.seq, &row.pending);
    }
    const ids_c = try self.allocator.alloc(mlx.mlx_array, rows.len);
    defer self.allocator.free(ids_c);
    var n_prep: usize = 0;
    defer for (ids_c[0..n_prep]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (rows, 0..) |row, i| {
        self.fwd_gen = row.generation;
        ids_c[i] = try plePrepareIds(self, row.tokens);
        n_prep += 1;
    }
    var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    if (is_engine) {
        // On SSD-backed PLE tables, hand Layer 0 (and any prior encoded ops) to the GPU
        // immediately so it runs in parallel with waiting for token IDs and reading PLE rows.
        // Skip the extra handover when the table is RAM-backed (mmap/inline) to avoid splitting CBs.
        if (hc_d8_plan_api.session.mode != .dry and !st.table.isRamBacked() and mlx.engine.openDispatches() > 0) {
            try mlx.engine.submit();
        }
        for (ids_c[0..n_prep]) |a| {
            if (mlx.engine.isOurs(a)) {
                try mlx.engine.waitWritten(a);
            } else {
                try mlx.check(mlx.mlx_array_eval(a));
            }
        }
    } else {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (ids_c[0..n_prep]) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
        try mlx.check(mlx.mlx_eval(vec));
    }
    self.spec.verify_laps.ple_sync_ns = sync_lap.read();
    const RowPle = struct {
        prev: [8]u32,
        ids: [16]u32,
        n: usize,
        tok_off: usize,
    };
    var meta: [MAX_BATCH_ROWS]RowPle = undefined;
    const vocab_bound: ?u32 = if (self.config.vocab_size > 0) @intCast(self.config.vocab_size) else null;
    var tok_off: usize = 0;
    for (rows, 0..) |row, i| {
        const entry = &row.entries[layer];
        var prev: [8]u32 = @splat(st.hash.eos);
        if (entry.ple_prev_valid) prev = entry.ple_prev;
        const n: usize = @intCast(row.seq);
        const src = try mlx.hostResult(i32, ids_c[i], vocab_bound);
        std.debug.assert(src.len == n);
        var ids: [16]u32 = undefined;
        for (0..n) |j| ids[j] = @intCast(src[j]);
        meta[i] = .{ .prev = prev, .ids = ids, .n = n, .tok_off = tok_off };
        tok_off += n;
    }
    const all_rows = try self.allocator.alloc(i64, total_n * nh);
    defer self.allocator.free(all_rows);
    for (rows, 0..) |_, i| {
        const m = &meta[i];
        st.hash.rowIds(m.prev[0..ctx_len], m.ids[0..m.n], all_rows[m.tok_off * nh ..][0 .. m.n * nh]);
    }
    const all_pk = try self.allocator.alloc(u16, total_n * emb_dim);
    defer self.allocator.free(all_pk);
    const raw_bf16 = st.table.bits == 16;
    const direct_quant_bf16 = st.table.bf16 == null and st.table.bits < 16;
    const need_host = !raw_bf16 and !direct_quant_bf16;
    const host: []f32 = if (need_host) try self.allocator.alloc(f32, total_n * emb_dim) else &.{};
    defer if (need_host) self.allocator.free(host);
    if (raw_bf16) {
        try st.table.gatherBf16Checked(self.allocator, all_rows, all_pk);
    } else if (direct_quant_bf16) {
        try st.table.gatherQuantToBf16Checked(all_rows, all_pk);
    } else {
        try st.table.gatherChecked(all_rows, host);
    }
    if (need_host) f32SliceToBf16Rne(host, all_pk);
    for (rows, 0..) |*row, i| {
        self.fwd_gen = row.generation;
        const entry = &row.entries[layer];
        const m = &meta[i];
        const pk_i = all_pk[m.tok_off * emb_dim ..][0 .. m.n * emb_dim];
        const emb = try mlx.newData(pk_i.ptr, &.{ 1, @as(c_int, @intCast(m.n)), @intCast(emb_dim) }, .bfloat16);
        defer _ = mlx.mlx_array_free(emb);
        const capture = pleClaimSpecCapture(self, entry, m.n);
        if (capture) {
            fillPleSpecTokens(entry, m.prev[0..ctx_len], m.ids[0..m.n]);
            entry.spec_ple_len = @intCast(ctx_len + m.n);
        }
        advancePlePrev(entry, m.prev, m.ids[0..m.n], ctx_len);
        const add = try pleForwardFromEmb(self, row.ctx, row.h, emb, pw, entry, layer, 1, row.seq);
        defer _ = mlx.mlx_array_free(add);
        var with_ple = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(with_ple);
        if (comptime @import("builtin").is_test) {
            if (qwen4_common.verify_fault_after_ple_row == i) mlx.fault.arm(1);
        }
        try mlx.check(mlx.mlx_add(&with_ple, row.h, add, self.s));
        _ = mlx.mlx_array_free(row.h);
        row.h = with_ple;
    }
}

pub fn hcReadVerifyRows(self: *Trunk, rows: anytype, w: *const HcWeights) !?[]HcRead {
    if (self.arch_state.qwen4.model == null or self.config.hc_count != 4 or rows.len < 2 or rows.len > @as(usize, @intCast(hcFusedMaxRows(self.s)))) return null;
    const has_pending = rows[0].pending != null;
    var inputs: [@intCast(HC_FUSED_MAX_ROWS)]mlx.mlx_array = undefined;
    var widths: [@intCast(HC_FUSED_MAX_ROWS)]c_int = undefined;
    var pending: [@intCast(HC_FUSED_MAX_ROWS)]HcPending = undefined;
    for (rows, 0..) |row, i| {
        if (row.seq < 1 or (row.pending != null) != has_pending) return null;
        inputs[i] = row.h;
        widths[i] = row.seq;
        if (row.pending) |p| pending[i] = p;
    }
    const qp = fusedQuant(self, w) orelse return null;
    if (qp.bits != 8 or qp.group_size != 64) return null;
    const joined = (try hcReadJoinedWidths(self.allocator, self.s, inputs[0..rows.len], w.*, widths[0..rows.len], self.config.rms_norm_eps, if (has_pending) pending[0..rows.len] else null)) orelse return null;
    defer self.allocator.free(joined);
    errdefer for (joined) |value| inline for (.{ "mixed", "inj", "stream" }) |name| {
        if (@field(value, name).ctx != null) _ = mlx.mlx_array_free(@field(value, name));
    };
    const result = try self.allocator.alloc(HcRead, rows.len);
    for (rows, joined, result) |*row, value, *read| {
        read.* = .{ .mixed = value.mixed, .inj = value.inj };
        if (has_pending) {
            _ = mlx.mlx_array_free(row.h);
            row.h = value.stream;
            row.pending.?.deinit();
            row.pending = null;
        }
    }
    trunk.mtp_verify_kernel_calls[1] +%= 1;
    const Once = struct {
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] joined hyper-connection verify reads engaged\n", .{});
    }
    return result;
}

/// Defer `stream += out * inj` to the next read when the fused read will
/// take it (decode/verify/batched widths); otherwise write now.
pub fn hcWriteOrDefer(self: *Trunk, h: *mlx.mlx_array, out: mlx.mlx_array, inj: mlx.mlx_array, batch: c_int, seq_len: c_int, inject_flat: mlx.mlx_array, pending: *?HcPending) !void {
    std.debug.assert(pending.* == null);
    const prefill = @import("../hc_prefill.zig").eligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, inject_flat, mlx.mlx_array_dtype(h.*)) and mlx.mlx_array_dtype(inj) == .bfloat16;
    if ((prefill or (batch * seq_len <= hcFusedMaxRows(self.s))) and mlx.mlx_array_dtype(h.*) == mlx.mlx_array_dtype(out)) {
        var pd: HcPending = undefined;
        pd.out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pd.out);
        try mlx.check(mlx.mlx_array_set(&pd.out, out));
        pd.inj = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pd.inj);
        try mlx.check(mlx.mlx_array_set(&pd.inj, inj));
        pending.* = pd;
        return;
    }
    h.* = try hcWrite(self, h.*, out, inj, batch, seq_len);
}

pub fn hcFlush(self: *Trunk, h: *mlx.mlx_array, batch: c_int, seq_len: c_int, pending: *?HcPending) !void {
    if (pending.*) |*pd| {
        defer pending.* = null;
        defer pd.deinit();
        h.* = try hcWrite(self, h.*, pd.out, pd.inj, batch, seq_len);
    }
}

/// Grouped RMS norm over the last `hidden` of each of the `hc` streams:
/// `x [B,S,hc*hidden]` → `[B,S,hc,hidden]`, weight `[hc,hidden]` (already
/// carrying the reference's +1). Caller frees.
pub fn hcGroupNorm(self: *Trunk, x: mlx.mlx_array, w: mlx.mlx_array, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
    var x4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x4);
    try mlx.check(mlx.mlx_reshape(&x4, x, &shape4, 4, self.s));
    var n4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4);
    try mlx.check(mlx.mlx_fast_rms_norm(&n4, x4, self.arch_state.qwen4.ones_hidden.?, self.config.rms_norm_eps, self.s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, n4, w, self.s));
    return out;
}

/// Qwen4ExpTextGatedResidual.forward: the block input is a sigmoid-mixed
/// mean of the normalized streams; the write gates are `2·σ(inject/hc)`.
pub fn hcRead(self: *Trunk, stream: mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int) !HcRead {
    if (try hcReadFusedFor(self, stream, w, batch, seq_len, null)) |o| {
        if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
        return .{ .mixed = o.mixed, .inj = o.inj };
    }
    const n4 = try hcGroupNorm(self, stream, w.norm_w, batch, seq_len);
    defer _ = mlx.mlx_array_free(n4);
    return hcReadNormed(self, n4, w, batch, seq_len, null);
}

/// The NAX fused up projection + mix epilogue for a prefill-width read: bit-equal to `qmatmul(act, up)` then
/// `hc_prefill.mix`, with the `[rows, 4 * hidden]` product never written. Null → the projection then mix chain.
fn hcReadUpMix(self: *Trunk, act: mlx.mlx_array, n4: mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int) !?mlx.mlx_array {
    const hp = @import("../hc_prefill.zig");
    const up = switch (w.up) {
        .affine => |a| a,
        else => return null,
    };
    if (!hp.eligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, w.inject_flat, mlx.mlx_array_dtype(n4))) return null;
    const as = mlx.getShape(act);
    if (as.len < 2 or as[as.len - 1] <= 0) return null;
    // The bank's own (bits, group): solved on the first projection, else solved now from the activation's inner dim.
    const qp = try up.solve(&self.config, @intCast(as[as.len - 1]));
    return hp.upMix(self.s, act, up.w, up.s, up.b, n4, qp.bits, qp.group_size, batch, seq_len);
}

pub fn hcReadNormed(self: *Trunk, n4: mlx.mlx_array, w: *const HcWeights, batch: c_int, seq_len: c_int, raw_inject: ?mlx.mlx_array) !HcRead {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const flat_shape = [_]c_int{ batch, seq_len, hc * hidden };
    var n_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n_flat);
    try mlx.check(mlx.mlx_reshape(&n_flat, n4, &flat_shape, 3, self.s));

    // down/inject carry the reference's `/hc` in their weights (load-time fold).
    const down = try self.qmatmul(n_flat, &w.down);
    defer _ = mlx.mlx_array_free(down);
    const act = (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_silu, &.{down})) orelse try self.silu(down);
    defer _ = mlx.mlx_array_free(act);
    const hp = @import("../hc_prefill.zig");
    const up_mix = try hcReadUpMix(self, act, n4, w, batch, seq_len);
    var mixed: mlx.mlx_array = undefined;
    if (up_mix) |m| {
        mixed = m;
    } else {
        const up = try self.qmatmul(act, &w.up);
        defer _ = mlx.mlx_array_free(up);
        const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &shape4, 4, self.s));
        const prefill_mix = if (hp.eligible(batch, seq_len, self.config.hc_count, self.config.hidden_size, w.inject_flat, mlx.mlx_array_dtype(n4))) try hp.mix(self.s, up4, n4, batch, seq_len) else null;
        if (prefill_mix) |m| {
            mixed = m;
        } else if (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_mix, &.{ up4, n4 })) |m| {
            mixed = m;
        } else {
            mixed = try hcMixChain(self, up4, n4);
        }
    }
    errdefer _ = mlx.mlx_array_free(mixed);

    var inj = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inj);
    if (w.inject != .absent) {
        const raw = if (raw_inject) |r| try standinRef(r) else try self.qmatmul(n_flat, &w.inject);
        defer _ = mlx.mlx_array_free(raw);
        const g = (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_inj, &.{raw})) orelse try hcInjChain(self, raw);
        defer _ = mlx.mlx_array_free(g);
        const inj_shape = [_]c_int{ batch, seq_len, hc, 1 };
        try mlx.check(mlx.mlx_reshape(&inj, g, &inj_shape, 4, self.s));
    }
    return .{ .mixed = mixed, .inj = inj };
}

/// `stream + flatten(out[..., None, :] * inj)`. Consumes `stream`.
pub fn hcWrite(self: *Trunk, stream: mlx.mlx_array, out: mlx.mlx_array, inj: mlx.mlx_array, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    const hc: c_int = @intCast(self.config.hc_count);
    const hidden: c_int = @intCast(self.config.hidden_size);
    const out_shape = [_]c_int{ batch, seq_len, 1, hidden };
    var out4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out4);
    try mlx.check(mlx.mlx_reshape(&out4, out, &out_shape, 4, self.s));
    const flat_shape = [_]c_int{ batch, seq_len, hc * hidden };
    const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
    var stream4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream4);
    try mlx.check(mlx.mlx_reshape(&stream4, stream, &shape4, 4, self.s));
    var next4: mlx.mlx_array = undefined;
    if (try qwen4_common.applyClosure(self.arch_state.qwen4.compiled_hc_write, &.{ stream4, out4, inj })) |n| {
        next4 = n;
    } else {
        next4 = try hcWriteChain(self, stream4, out4, inj);
    }
    defer _ = mlx.mlx_array_free(next4);
    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_reshape(&next, next4, &flat_shape, 3, self.s));
    _ = mlx.mlx_array_free(stream);
    return next;
}

/// Host-side n-gram gather: `[B, S, ple_embed_dim]` bf16 for this chunk's
/// token ids, advancing the token history. Serial: `entry`'s history over
/// `[1, S]`. Batched (`ctx.batch_slots`): `[N, 1]`, each row hashed
/// against ITS slot's history (`slots[i].ssm_entries[layer]`), ONE gather
/// for all N·heads rows.
pub fn pleEmbedding(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int) !mlx.mlx_array {
    const st = self.arch_state.qwen4.model.?;
    const emb_dim: usize = st.table.dim * st.hash.n_heads;
    const n: usize = mlx.mlx_array_size(token_ids);
    const batch: c_int = @intCast(n / @as(usize, @intCast(seq_len)));
    const shape = [_]c_int{ batch, seq_len, @intCast(emb_dim) };
    // Packed bf16 on the host (RNE) so the upload is one copy — no
    // mid-graph eval, no GPU sync inside the layer loop.
    const pk = try self.allocator.alloc(u16, n * emb_dim);
    defer self.allocator.free(pk);
    const capture = blk: {
        if (ctx.batch_slots) |slots| {
            if (!self.spec_capture_ssm) break :blk false;
            const per: usize = @intCast(seq_len);
            var any = false;
            for (slots) |sc| {
                if (pleClaimSpecCapture(self, &sc.ssm_entries.?[layer], per)) any = true;
            }
            if (any) _ = pleClaimSpecCapture(self, entry, per);
            break :blk any;
        }
        break :blk pleClaimSpecCapture(self, entry, n);
    };
    // The engine of our own runs each op as it is built: a leaf filled after the build would already have been read.
    if (ctx.lazy_ids and !mlx.engine.isStream(self.s) and pleDeferrable(&self.config, n)) {
        if (ctx.arch_ctx.qwen4.ple_pending != null) return error.PlePendingAlreadySet;
        @memset(pk, 0);
        const emb = try mlx.newData(pk.ptr, &shape, .bfloat16);
        errdefer _ = mlx.mlx_array_free(emb);
        var emb_ref = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(emb_ref);
        try mlx.check(mlx.mlx_array_set(&emb_ref, emb));
        var ids_ref = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids_ref);
        try mlx.check(mlx.mlx_array_set(&ids_ref, token_ids));
        ctx.arch_ctx.qwen4.ple_pending = .{ .emb = emb_ref, .token_ids = ids_ref, .entry = entry, .layer = layer, .seq_len = seq_len, .capture = capture };
        return emb;
    }
    try pleGatherBf16(self, ctx, token_ids, entry, layer, seq_len, pk, capture);
    return try mlx.newData(pk.ptr, &shape, .bfloat16);
}

/// A build that reads its routing back on the HOST cannot carry a deferred
/// leaf: that read evaluates the stream, and an evaluated node never sees
/// the fill. The EXL3 sorted GEMM builds its window table from the expert
/// ids past `DECODE_ROWS_MAX` rows, so those widths gather eagerly.
pub fn pleDeferrable(cfg: *const ModelConfig, rows: usize) bool {
    if (cfg.expert_layout != .exl3_k4) return true;
    return rows <= expert_exl3_kernels.DECODE_ROWS_MAX;
}

/// Claim (or clear) `entry`'s fixed spec-PLE token slot for a gather of
/// `n` ids, reporting whether the verify history fits it. ONE predicate
/// for the eager and the deferred arm: with `ple_defer` the gather that
/// would set `spec_ple_len` runs AFTER the PLE layer's conv capture, which
/// keys on it — so the length is claimed here, at build time, and the
/// gather only fills the tokens.
pub fn pleClaimSpecCapture(self: *Trunk, entry: *SSMCacheEntry, n: usize) bool {
    const ctx_len: usize = self.arch_state.qwen4.model.?.hash.ngram_size - 1;
    return claimPleSpecCapture(entry, n, ctx_len, self.spec_capture_ssm);
}

/// Every eval inside a `ple_defer` build reads the leaf as it stands, and
/// an evaluated node is never recomputed when the leaf's buffer is filled:
/// a capture the MTP head consumes, and anything a cadence or profiler eval
/// freezes on the way to it, must be materialized on a FILLED leaf.
pub fn plePreEval(self: *Trunk, ctx: *ForwardCtx) !void {
    if (ctx.arch_ctx.qwen4.ple_pending == null) return;
    try flushDeferredPle(self, ctx);
}

/// Qwen4ExpTextPLELayer.forward → the `[B,S,hc*hidden]` addend. Batched
/// decode hands in the MERGED conv window as `entry.aux_state`.
/// The PLE gate, `sigmoid(sqrt(max(|g / sqrt(hidden)|, 1e-6)) * sign(g / sqrt(hidden)))` over `gate` `[B,S,hc,1]`,
/// each step rounded to the activation dtype as its op rounds. On the engine it is one kernel of the same bytes.
pub fn pleGate(self: *Trunk, gate: mlx.mlx_array, hidden: c_int) !mlx.mlx_array {
    // Scalars in the activation dtype: an f32 scalar promotes the gate
    // and, through the value product, the whole residual stream.
    const gate_dt = mlx.mlx_array_dtype(gate);
    const inv_sqrt_h = try scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))), gate_dt, self.s);
    defer _ = mlx.mlx_array_free(inv_sqrt_h);
    if (try mlx.engine.fusedChain(mlx.engine.chains.ple_gate, self.s, &.{ gate, inv_sqrt_h })) |g| return g;
    var gate_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sc);
    try mlx.check(mlx.mlx_multiply(&gate_sc, gate, inv_sqrt_h, self.s));
    // sqrt(max(|g|, 1e-6)) · sign(g)
    var g_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_abs);
    try mlx.check(mlx.mlx_abs(&g_abs, gate_sc, self.s));
    const floor = try scalarOf(1e-6, gate_dt, self.s);
    defer _ = mlx.mlx_array_free(floor);
    var g_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_max);
    try mlx.check(mlx.mlx_maximum(&g_max, g_abs, floor, self.s));
    var g_sqrt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sqrt);
    try mlx.check(mlx.mlx_sqrt(&g_sqrt, g_max, self.s));
    var g_sign = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sign);
    try mlx.check(mlx.mlx_sign(&g_sign, gate_sc, self.s));
    var g_signed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_signed);
    try mlx.check(mlx.mlx_multiply(&g_signed, g_sqrt, g_sign, self.s));
    var g_sig = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g_sig);
    try mlx.check(mlx.mlx_sigmoid(&g_sig, g_signed, self.s));
    return g_sig;
}

pub fn pleForward(self: *Trunk, ctx: *ForwardCtx, stream: mlx.mlx_array, token_ids: mlx.mlx_array, pw: *const PleWeights, entry: *SSMCacheEntry, layer: usize, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    const emb = try pleEmbedding(self, ctx, token_ids, entry, layer, seq_len);
    defer _ = mlx.mlx_array_free(emb);
    return pleForwardFromEmb(self, ctx, stream, emb, pw, entry, layer, batch, seq_len);
}

/// `pleForward` with the embedding already gathered: everything after `emb` creation
/// (key/value projections, gate, dilated conv, aux/spec state writes) is shared verbatim.
/// The caller owns `emb` and frees it.
pub fn pleForwardFromEmb(self: *Trunk, ctx: *ForwardCtx, stream: mlx.mlx_array, emb: mlx.mlx_array, pw: *const PleWeights, entry: *SSMCacheEntry, layer: usize, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    _ = ctx;
    _ = layer;
    const cfg = &self.config;
    const hc: c_int = @intCast(cfg.hc_count);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const flat_shape = [_]c_int{ batch, seq_len, hc * hidden };

    // Scope each wide `[B, S, hc*H]` stage tightly so dead 80 MB intermediates release before the next stage allocates.
    const gv = blk_gv: {
        const value = blk_val: {
            if (qwen4_common.qwen4_trace) |tr| qwen4_common.Qwen4Trace.set(&tr.ple_emb, emb);

            const total_rows: usize = if (batch > 0 and seq_len > 0) @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len)) else 0;
            var key_raw: mlx.mlx_array = undefined;
            var v: mlx.mlx_array = undefined;
            if (total_rows >= @min(affine_int8.MIN_M, @min(fp8_int8.block_min_m, fp8_int8.mxfp8_min_m))) {
                var kv_pair: [2]mlx.mlx_array = undefined;
                try self.qmatmulShared(emb, &.{ &pw.key, &pw.value }, &kv_pair);
                key_raw = kv_pair[0];
                v = kv_pair[1];
            } else {
                key_raw = try self.qmatmul(emb, &pw.key);
                errdefer _ = mlx.mlx_array_free(key_raw);
                v = try self.qmatmul(emb, &pw.value);
            }
            break :blk_val .{ .key_raw = key_raw, .value = v };
        };
        defer _ = mlx.mlx_array_free(value.value);

        const g_sig = blk_gate: {
            var key_raw = value.key_raw;
            defer if (key_raw.ctx != null) {
                _ = mlx.mlx_array_free(key_raw);
            };
            const gate = blk_kq: {
                const key4 = try hcGroupNorm(self, key_raw, pw.norm_key, batch, seq_len);
                _ = mlx.mlx_array_free(key_raw);
                key_raw = .{ .ctx = null };
                defer _ = mlx.mlx_array_free(key4);
                const query4 = try hcGroupNorm(self, stream, pw.norm_query, batch, seq_len);
                defer _ = mlx.mlx_array_free(query4);
                var kq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kq);
                try mlx.check(mlx.mlx_multiply(&kq, key4, query4, self.s));
                var g = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(g);
                try mlx.check(mlx.mlx_sum_axis(&g, kq, -1, true, self.s)); // [B,S,hc,1]
                break :blk_kq g;
            };
            defer _ = mlx.mlx_array_free(gate);
            break :blk_gate try pleGate(self, gate, hidden);
        };
        defer _ = mlx.mlx_array_free(g_sig);

        const v_shape = [_]c_int{ batch, seq_len, 1, hidden };
        var value4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(value4);
        try mlx.check(mlx.mlx_reshape(&value4, value.value, &v_shape, 4, self.s));
        var gv4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gv4);
        try mlx.check(mlx.mlx_multiply(&gv4, g_sig, value4, self.s)); // [B,S,hc,hidden]
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, gv4, &flat_shape, 3, self.s));
        break :blk_gv flat;
    };
    defer _ = mlx.mlx_array_free(gv);

    const conv_act = blk_act: {
        const conv = blk_conv: {
            // Dilated depthwise causal conv over [state | gvn].
            const dilation: c_int = @intCast(cfg.ngram_size);
            const state_len: c_int = (@as(c_int, @intCast(cfg.ple_conv_kernel)) - 1) * dilation;
            const cat = blk_cat: {
                const gvn = blk_gvn: {
                    const gvn4 = try hcGroupNorm(self, gv, pw.norm_conv, batch, seq_len);
                    defer _ = mlx.mlx_array_free(gvn4);
                    var g = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(g);
                    try mlx.check(mlx.mlx_reshape(&g, gvn4, &flat_shape, 3, self.s));
                    break :blk_gvn g;
                };
                defer _ = mlx.mlx_array_free(gvn);
                var prev_state = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(prev_state);
                if (entry.aux_state.ctx != null) {
                    try mlx.check(mlx.mlx_array_set(&prev_state, entry.aux_state));
                } else {
                    const zshape = [_]c_int{ batch, state_len, hc * hidden };
                    try mlx.check(mlx.mlx_zeros(&prev_state, &zshape, 3, .bfloat16, self.s));
                }
                const parts = [_]mlx.mlx_array{ prev_state, gvn };
                const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                var c = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(c);
                try mlx.check(mlx.mlx_concatenate_axis(&c, vec, 1, self.s));
                break :blk_cat c;
            };
            defer _ = mlx.mlx_array_free(cat);
            var c_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(c_out);
            try mlx.check(mlx.mlx_conv1d(&c_out, cat, pw.conv_w, 1, 0, dilation, hc * hidden, self.s));
            // New state = the last state_len rows of the concat (materialized —
            // a view outliving `cat` pins the whole buffer).
            {
                const total: c_int = state_len + seq_len;
                const start = [_]c_int{ 0, total - state_len, 0 };
                const stop = [_]c_int{ batch, total, hc * hidden };
                const strides = [_]c_int{ 1, 1, 1 };
                var view = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(view);
                try mlx.check(mlx.mlx_slice(&view, cat, &start, 3, &stop, 3, &strides, 3, self.s));
                if (entry.ple_fixed[0] != null) {
                    if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
                    entry.aux_state = .{ .ctx = null };
                    entry.aux_state = try fixed_ring.storeFixedPair(&entry.ple_fixed, &entry.ple_turn, view, @intCast(mlx.mlx_array_size(view)), self.s);
                } else {
                    if (mlx.engine.isStream(self.s) and mlx.engine.arenaActive()) {
                        mlx.engine.setRefusal("qwen4_hc.pleForward: ple_fixed missing during an active arena execution");
                        return error.FixedBlocksHeld;
                    }
                    const owned = try materializedOwnedCopy(self.s, view);
                    if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
                    entry.aux_state = owned;
                }
            }
            if (self.spec_capture_ssm and entry.spec_ple_len > 0) {
                if (entry.spec_ple_fixed == null and mlx.engine.isStream(self.s) and mlx.engine.arenaActive()) {
                    mlx.engine.setRefusal("qwen4_hc.pleForward: spec_ple_fixed missing during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                if (entry.spec_ple_input.ctx != null) _ = mlx.mlx_array_free(entry.spec_ple_input);
                entry.spec_ple_input = .{ .ctx = null };
                if (entry.spec_ple_fixed != null) {
                    entry.spec_ple_input = try fixed_ring.storeFixed(&entry.spec_ple_fixed, cat, @intCast(mlx.mlx_array_size(cat)), self.s);
                } else {
                    entry.spec_ple_input = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&entry.spec_ple_input, cat));
                }
            }
            break :blk_conv c_out;
        };
        defer _ = mlx.mlx_array_free(conv);
        break :blk_act try self.silu(conv);
    };
    defer _ = mlx.mlx_array_free(conv_act);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, gv, conv_act, self.s));
    if (qwen4_common.qwen4_trace) |tr| qwen4_common.Qwen4Trace.set(&tr.ple_out, out);
    return out;
}

/// `HcRead` for every row: one joined kernel pass when it serves, else each row's own read.
pub fn hcReadRows(self: *Trunk, rows: anytype, w: *const HcWeights, out: []HcRead) !void {
    if (try hcReadVerifyRows(self, rows, w)) |joined| {
        defer self.allocator.free(joined);
        @memcpy(out[0..rows.len], joined);
        return;
    }
    var built: usize = 0;
    errdefer for (out[0..built]) |*read| read.deinit();
    for (rows, out[0..rows.len]) |*row, *read| {
        self.fwd_gen = row.generation;
        read.* = try hcReadPending(self, &row.h, w, 1, row.seq, &row.pending);
        built += 1;
    }
}

// ── qwen4_exp fused hyper-connection READ at decode width ──
// Copyright (c) 2026 David Dalcu. Original kernels (sushi_hc_read_n/d/u),
// written for sushi; MIT licensed like the rest of the project — keep
// this notice when copying.
// hcRead at B*S == 1 is ~11 dispatches over 10240-wide tensors (group RMS
// norm, weight multiply, down qmv, silu, up qmv, sigmoid-mix + mean, inject
// matvec, 2·sigmoid), ×2 per layer. Three kernels: N = stats + normalized
// stream `xn` + inject gates (one threadgroup), D = down matvec + silu (one
// simdgroup per output row, gateup-shaped), U = up matvec + sigmoid-mix (one
// threadgroup per hidden column, one simdgroup per stream). Rounding sites
// mirror the chain (norm → T, ×w → T, matvec → T); only accumulation order
// differs, so the bar is per-element parity. A first cut kept `xn` in 20 KB
// of threadgroup memory inside the down kernel and cost 146 us per call
// in-situ — the device-memory `xn` is load-bearing.
pub const HC_FUSED_N_SOURCE =
    \\uint tid = thread_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint h = threadgroup_position_in_grid.x;
    \\uint row = threadgroup_position_in_grid.y;
    \\threadgroup float tgs[8];
    \\#ifdef SUSHI_METALLIB
    \\threadgroup float tgi[64];
    \\#else
    \\threadgroup float tgi[8 * HC];
    \\#endif
    \\const int base = int(h) * H;
    \\const int PER = H / 256;
    \\// Rows (batch*seq) are independent: every per-row buffer is offset here once.
    \\const device T* x = x_in + (size_t)row * (size_t)(HC * H);
    \\device T* xn = xn_out + (size_t)row * (size_t)(HC * H);
    \\device T* xs = xs_out + (WR ? (size_t)row * (size_t)(HC * H) : 0);
    \\device float* ipart = ipart_out + (size_t)row * (size_t)(HC * HC);
    \\const device T* wo = wo_in + (size_t)row * (size_t)H;
    \\#ifdef SUSHI_METALLIB
    \\float xv[16];
    \\#else
    \\float xv[PER];
    \\#endif
    \\if (WR) {
    \\  // Pending hcWrite: stream' = T(stream + T(out * inj)), the chain's two roundings.
    \\  // (`wi_in` can be < 8 elements and land in `constant`: no pointer rebind.)
    \\  float g = float(wi_in[(size_t)row * (size_t)HC + h]);
    \\  for (int i = 0; i < PER; ++i) {
    \\    int k = base + int(tid) + 256 * i;
    \\    T v = T(float(x[k]) + float(T(float(wo[k - base]) * g)));
    \\    xs[k] = v;
    \\    xv[i] = float(v);
    \\  }
    \\} else {
    \\  for (int i = 0; i < PER; ++i) xv[i] = float(x[base + int(tid) + 256 * i]);
    \\}
    \\float a = 0.0f;
    \\for (int i = 0; i < PER; ++i) a += xv[i] * xv[i];
    \\a = simd_sum(a);
    \\if (lane == 0) tgs[sg] = a;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float t = 0.0f;
    \\for (int g = 0; g < 8; ++g) t += tgs[g];
    \\float rsh = rsqrt(t / float(H) + eps[0]);
    \\#ifdef SUSHI_METALLIB
    \\float ip[8];
    \\#else
    \\float ip[HC];
    \\#endif
    \\for (int c = 0; c < HC; ++c) ip[c] = 0.0f;
    \\for (int i = 0; i < PER; ++i) {
    \\  int k = base + int(tid) + 256 * i;
    \\  T v = T(float(T(xv[i] * rsh)) * float(nw[k]));
    \\  xn[k] = v;
    \\  if (INJ) { for (int c = 0; c < HC; ++c) ip[c] += float(v) * float(iw[(size_t)k * (size_t)HC + (size_t)c]); }
    \\}
    \\if (INJ) {
    \\  for (int c = 0; c < HC; ++c) { float pa = simd_sum(ip[c]); if (lane == 0) tgi[sg * HC + c] = pa; }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid < uint(HC)) {
    \\    float tt = 0.0f;
    \\    for (int g = 0; g < 8; ++g) tt += tgi[g * HC + tid];
    \\    ipart[h * HC + tid] = tt;
    \\  }
    \\}
;

// One threadgroup per output row, its 8 simdgroups split K, and per group of
// ROWS input rows sharing each weight word; inject rows (n >= R) just reduce
// N's partials.
pub const HC_FUSED_D_SOURCE =
    \\#ifdef SUSHI_METALLIB
    \\uint tid = thread_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint n = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\threadgroup float part[64];
    \\const int K = HC * H;
    \\const int VPW = 32 / BITS;
    \\const int K_by_p = K / VPW;
    \\const int K_by_gs = K / GS;
    \\const int SLICE = K_by_p / 8;
    \\const int ITERS = SLICE / 32;
    \\const uint mask = (1u << BITS) - 1u;
    \\if (n < uint(R)) {
    \\  const size_t wbase = (size_t)n * (size_t)K_by_p;
    \\  const size_t gbase = (size_t)n * (size_t)K_by_gs;
    \\  const int p0 = int(sg) * SLICE + int(lane);
    \\  uint32_t pw[16];
    \\  for (int i = 0; i < ITERS; ++i) pw[i] = dw_q[wbase + (size_t)(p0 + 32 * i)];
    \\  float a0[8], a1[8], a2[8], a3[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
    \\  }
    \\  for (int i = 0; i < ITERS; ++i) {
    \\    const int k_base = (p0 + 32 * i) * VPW;
    \\    const int gi = k_base / GS;
    \\    const float sj = sushi_fc_ld(dw_s, gbase + (size_t)gi, T_DT);
    \\    const float bj = sushi_fc_ld(dw_b, gbase + (size_t)gi, T_DT);
    \\    const uint32_t word = pw[i];
    \\    for (int ki = 0; ki < VPW; ki += 4) {
    \\      const int k = k_base + ki;
    \\      const uint32_t q = word >> (ki * BITS);
    \\      const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\      const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\      const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\      const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 8; ++r) {
    \\        if (r >= ROWS) break;
    \\        const int rr = metal::min(int(row0) + r, NROWS - 1);
    \\        const float4 xv = sushi_fc_ld4(xn_in, (size_t)rr * K + (size_t)k, T_DT);
    \\        a0[r] += xv.x * w0;
    \\        a1[r] += xv.y * w1;
    \\        a2[r] += xv.z * w2;
    \\        a3[r] += xv.w * w3;
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
    \\    if (lane == 0) part[r * 8 + int(sg)] = acc;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
    \\    float t = 0.0f;
    \\    for (int g = 0; g < 8; ++g) t += part[tid * 8 + uint(g)];
    \\    const float v = sushi_fc_round(t, T_DT);
    \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
    \\    sushi_fc_st(act_out, (size_t)(row0 + tid) * (size_t)R + n, sushi_fc_round(v * sig, T_DT), T_DT);
    \\  }
    \\} else if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
    \\  const uint row = row0 + tid;
    \\  const device float* ipart = ipart_in + (size_t)row * (size_t)(HC * HC);
    \\  int c = int(n) - R;
    \\  float t = 0.0f;
    \\  for (int hh = 0; hh < HC; ++hh) t += ipart[hh * HC + c];
    \\  const float v = sushi_fc_round(t, T_DT);
    \\  const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
    \\  sushi_fc_st(inj_out, (size_t)row * (size_t)HC + c, sushi_fc_round(sig * 2.0f, T_DT), T_DT);
    \\}
    \\#else
    \\uint tid = thread_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint n = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\threadgroup float part[8 * ROWS];
    \\const int K = HC * H;
    \\const int VPW = 32 / BITS;
    \\const int K_by_p = K / VPW;
    \\const int K_by_gs = K / GS;
    \\const int SLICE = K_by_p / 8;
    \\const int ITERS = SLICE / 32;
    \\uint mask = (1u << BITS) - 1u;
    \\if (n < uint(R)) {
    \\  size_t wbase = (size_t)n * (size_t)K_by_p;
    \\  size_t gbase = (size_t)n * (size_t)K_by_gs;
    \\  int p0 = int(sg) * SLICE + int(lane);
    \\  #ifdef SUSHI_METALLIB
    \\  uint32_t pw[16];
    \\  #else
    \\  uint32_t pw[ITERS];
    \\  #endif
    \\  for (int i = 0; i < ITERS; ++i) pw[i] = dw_q[wbase + (size_t)(p0 + 32 * i)];
    \\  float a0[ROWS], a1[ROWS], a2[ROWS], a3[ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f; }
    \\  for (int i = 0; i < ITERS; ++i) {
    \\    const int k_base = (p0 + 32 * i) * VPW;
    \\    const int gi = k_base / GS;
    \\    const float sj = float(dw_s[gbase + (size_t)gi]);
    \\    const float bj = float(dw_b[gbase + (size_t)gi]);
    \\    const uint32_t word = pw[i];
    \\    for (int ki = 0; ki < VPW; ki += 4) {
    \\      const int k = k_base + ki;
    \\      const uint32_t q = word >> (ki * BITS);
    \\      const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\      const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\      const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\      const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < ROWS; ++r) {
    \\        const device T* xn = xn_in + (size_t)min(row0 + uint(r), uint(NROWS - 1)) * (size_t)K;
    \\        const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xn + k);
    \\        a0[r] += float(xv.x) * w0;
    \\        a1[r] += float(xv.y) * w1;
    \\        a2[r] += float(xv.z) * w2;
    \\        a3[r] += float(xv.w) * w3;
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) {
    \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
    \\    if (lane == 0) part[r * 8 + int(sg)] = acc;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
    \\    float t = 0.0f;
    \\    for (int g = 0; g < 8; ++g) t += part[tid * 8 + uint(g)];
    \\    T v = T(t);
    \\    T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
    \\    act_out[(size_t)(row0 + tid) * (size_t)R + n] = v * sig;
    \\  }
    \\} else if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
    \\  const uint row = row0 + tid;
    \\  const device float* ipart = ipart_in + (size_t)row * (size_t)(HC * HC);
    \\  int c = int(n) - R;
    \\  float t = 0.0f;
    \\  for (int hh = 0; hh < HC; ++hh) t += ipart[hh * HC + c];
    \\  T v = T(t);
    \\  T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
    \\  inj_out[(size_t)row * (size_t)HC + c] = sig * T(2.0f);
    \\}
    \\#endif
;

// One simdgroup per hidden column j and per group of ROWS rows sharing each
// weight word, the HC streams unrolled.
pub const HC_FUSED_U_SOURCE =
    \\#ifdef SUSHI_METALLIB
    \\uint lane = thread_index_in_simdgroup;
    \\uint j = thread_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\const int VPW = 32 / BITS;
    \\const int R_by_p = R / VPW;
    \\const int R_by_gs = R / GS;
    \\const int RIT = (R_by_p + 31) / 32;
    \\const uint mask = (1u << BITS) - 1u;
    \\float sum[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r >= ROWS) break;
    \\  sum[r] = 0.0f;
    \\}
    \\for (int h = 0; h < HC; ++h) {
    \\  const size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\  const size_t wbase = row * (size_t)R_by_p;
    \\  const size_t gbase = row * (size_t)R_by_gs;
    \\  float a0[8], a1[8], a2[8], a3[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
    \\  }
    \\  if (RIT <= 4) {
    \\    uint32_t pw_buf[4];
    \\    float sj_buf[4], bj_buf[4];
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= RIT) break;
    \\      const int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        pw_buf[i] = uw_q[wbase + (size_t)pack];
    \\        const int gi = (pack * VPW) / GS;
    \\        sj_buf[i] = sushi_fc_ld(uw_s, gbase + (size_t)gi, T_DT);
    \\        bj_buf[i] = sushi_fc_ld(uw_b, gbase + (size_t)gi, T_DT);
    \\      }
    \\    }
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= RIT) break;
    \\      const int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        const uint32_t pw = pw_buf[i];
    \\        const float sj = sj_buf[i];
    \\        const float bj = bj_buf[i];
    \\        const int k_base = pack * VPW;
    \\        for (int ki = 0; ki < VPW; ki += 4) {
    \\          const int k = k_base + ki;
    \\          const uint32_t q = pw >> (ki * BITS);
    \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 8; ++r) {
    \\            if (r >= ROWS) break;
    \\            const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
    \\            const float4 xv = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k, T_DT);
    \\            a0[r] += xv.x * w0;
    \\            a1[r] += xv.y * w1;
    \\            a2[r] += xv.z * w2;
    \\            a3[r] += xv.w * w3;
    \\          }
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    for (int i = 0; i < RIT; ++i) {
    \\      const int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        const uint32_t pw = uw_q[wbase + (size_t)pack];
    \\        const int k_base = pack * VPW;
    \\        const int gi = k_base / GS;
    \\        const float sj = sushi_fc_ld(uw_s, gbase + (size_t)gi, T_DT);
    \\        const float bj = sushi_fc_ld(uw_b, gbase + (size_t)gi, T_DT);
    \\        for (int ki = 0; ki < VPW; ki += 4) {
    \\          const int k = k_base + ki;
    \\          const uint32_t q = pw >> (ki * BITS);
    \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 8; ++r) {
    \\            if (r >= ROWS) break;
    \\            const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
    \\            const float4 xv = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k, T_DT);
    \\            a0[r] += xv.x * w0;
    \\            a1[r] += xv.y * w1;
    \\            a2[r] += xv.z * w2;
    \\            a3[r] += xv.w * w3;
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
    \\    const float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
    \\    const float sg = sushi_fc_round(acc, T_DT);
    \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-sg)), T_DT);
    \\    sum[r] += sushi_fc_round(sig * sushi_fc_ld(xn_in, (size_t)rr * (size_t)(HC * H) + (size_t)(h * H + int(j)), T_DT), T_DT);
    \\  }
    \\}
    \\if (lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    if (row0 + uint(r) < uint(NROWS)) {
    \\      const float sv = sushi_fc_round(sum[r], T_DT);
    \\      const float inv = sushi_fc_round(1.0f / float(HC), T_DT);
    \\      sushi_fc_st(mixed_out, (size_t)(row0 + uint(r)) * (size_t)H + j, sushi_fc_round(sv * inv, T_DT), T_DT);
    \\    }
    \\  }
    \\}
    \\#else
    \\uint lane = thread_index_in_simdgroup;
    \\uint j = thread_position_in_grid.y;
    \\const uint row0 = thread_position_in_grid.z * uint(ROWS);
    \\const int VPW = 32 / BITS;
    \\const int R_by_p = R / VPW;
    \\const int R_by_gs = R / GS;
    \\const int RIT = (R_by_p + 31) / 32;
    \\uint mask = (1u << BITS) - 1u;
    \\float sum[ROWS];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
    \\for (int h = 0; h < HC; ++h) {
    \\  size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\  size_t wbase = row * (size_t)R_by_p;
    \\  size_t gbase = row * (size_t)R_by_gs;
    \\  float a0[ROWS], a1[ROWS], a2[ROWS], a3[ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f; }
    \\  if (RIT <= 4) {
    \\    // Preload all weight words and group scale/bias for this stream up front
    \\    // (full MLP across RIT), then hoist weight dequantization across ROWS.
    \\    uint32_t pw_buf[4];
    \\    T sj_buf[4], bj_buf[4];
    \\    for (int i = 0; i < RIT; ++i) {
    \\      int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        pw_buf[i] = uw_q[wbase + (size_t)pack];
    \\        int gi = (pack * VPW) / GS;
    \\        sj_buf[i] = uw_s[gbase + (size_t)gi];
    \\        bj_buf[i] = uw_b[gbase + (size_t)gi];
    \\      }
    \\    }
    \\    for (int i = 0; i < RIT; ++i) {
    \\      int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        const uint32_t pw = pw_buf[i];
    \\        const float sj = float(sj_buf[i]);
    \\        const float bj = float(bj_buf[i]);
    \\        const int k_base = pack * VPW;
    \\        for (int ki = 0; ki < VPW; ki += 4) {
    \\          const int k = k_base + ki;
    \\          const uint32_t q = pw >> (ki * BITS);
    \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < ROWS; ++r) {
    \\            const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
    \\            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(act_in + (size_t)rr * (size_t)R + (size_t)k);
    \\            a0[r] += float(xv.x) * w0;
    \\            a1[r] += float(xv.y) * w1;
    \\            a2[r] += float(xv.z) * w2;
    \\            a3[r] += float(xv.w) * w3;
    \\          }
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    for (int i = 0; i < RIT; ++i) {
    \\      int pack = int(lane) + 32 * i;
    \\      if (pack < R_by_p) {
    \\        uint32_t pw = uw_q[wbase + (size_t)pack];
    \\        int k_base = pack * VPW;
    \\        int gi = k_base / GS;
    \\        float sj = float(uw_s[gbase + (size_t)gi]);
    \\        float bj = float(uw_b[gbase + (size_t)gi]);
    \\        for (int ki = 0; ki < VPW; ki += 4) {
    \\          int k = k_base + ki;
    \\          uint32_t q = pw >> (ki * BITS);
    \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
    \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
    \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
    \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < ROWS; ++r) {
    \\            const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
    \\            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(act_in + (size_t)rr * (size_t)R + (size_t)k);
    \\            a0[r] += float(xv.x) * w0;
    \\            a1[r] += float(xv.y) * w1;
    \\            a2[r] += float(xv.z) * w2;
    \\            a3[r] += float(xv.w) * w3;
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  // Keep sum[r] simdgroup-uniform (no lane==0 guard here) so it stays in uniform
    \\  // scalar registers rather than consuming ROWS vector registers across HC.
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) {
    \\    const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
    \\    const device T* xn = xn_in + (size_t)rr * (size_t)(HC * H);
    \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
    \\    T u = T(acc);
    \\    T sg = T(1.0f / (1.0f + metal::exp(-float(u))));
    \\    sum[r] += float(T(float(sg) * float(xn[row])));
    \\  }
    \\}
    \\if (lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) {
    \\    if (row0 + uint(r) < uint(NROWS)) mixed_out[(size_t)(row0 + uint(r)) * (size_t)H + j] = T(float(T(sum[r])) * float(T(1.0f / float(HC))));
    \\  }
    \\}
    \\#endif
;

// ── Fast 8-bit HC=4 fused decode (vectorized 1-pass N8 -> uint4 D8 with zero-tail distributed INJ -> 8-lane U8) ──
pub const HC_FUSED8_HEADER =
    \\template <typename T>
    \\static inline float4 hc8_load_f4(const device T* p) {
    \\  const metal::vec<T, 4> v = *(const device metal::vec<T, 4>*)p;
    \\  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
    \\}
    \\template <typename T>
    \\static inline metal::vec<T, 4> hc8_wr4(float4 v, float4 wo, float g) {
    \\  return metal::vec<T, 4>(
    \\    T(v.x + float(T(wo.x * g))),
    \\    T(v.y + float(T(wo.y * g))),
    \\    T(v.z + float(T(wo.z * g))),
    \\    T(v.w + float(T(wo.w * g))));
    \\}
    \\template <typename T>
    \\static inline metal::vec<T, 4> hc8_norm4(float4 v, float4 nw, float rsh) {
    \\  return metal::vec<T, 4>(
    \\    T(float(T(v.x * rsh)) * nw.x),
    \\    T(float(T(v.y * rsh)) * nw.y),
    \\    T(float(T(v.z * rsh)) * nw.z),
    \\    T(float(T(v.w * rsh)) * nw.w));
    \\}
    \\template <typename T>
    \\static inline float4 hc8_f4(metal::vec<T, 4> v) {
    \\  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
    \\}
    \\static inline float4 hc8_inj_dot4(float4 nv, float4 w0, float4 w1, float4 w2, float4 w3) {
    \\  return float4(
    \\    metal::fma(nv.x, w0.x, metal::fma(nv.y, w1.x, metal::fma(nv.z, w2.x, nv.w * w3.x))),
    \\    metal::fma(nv.x, w0.y, metal::fma(nv.y, w1.y, metal::fma(nv.z, w2.y, nv.w * w3.y))),
    \\    metal::fma(nv.x, w0.z, metal::fma(nv.y, w1.z, metal::fma(nv.z, w2.z, nv.w * w3.z))),
    \\    metal::fma(nv.x, w0.w, metal::fma(nv.y, w1.w, metal::fma(nv.z, w2.w, nv.w * w3.w))));
    \\}
;

// 1-pass vectorized N for HC=4, H in [512,4096] step 512 (128 threads/stream, caches bs[0..NSTEPS-1] in registers).
// Grid: (128 * 4, rows, 1), TG: (128, 1, 1). Moves iw projection into D8 so N8 only touches x/wo/nw.
pub const HC_FUSED8_N_SOURCE =
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int h = int(threadgroup_position_in_grid.x);
    \\const uint row = threadgroup_position_in_grid.y;
    \\const int h_base = h * H;
    \\const int NSTEPS = H / 512;
    \\const device T* xr = x_in + (size_t)row * (size_t)(4 * H) + h_base;
    \\const device T* wor = wo_in + (size_t)row * (size_t)H;
    \\device T* xnr = xn_out + (size_t)row * (size_t)(4 * H) + h_base;
    \\device T* xsr = xs_out + (WR ? (size_t)row * (size_t)(4 * H) + h_base : 0);
    \\const float g_wr = WR ? float(wi_in[(size_t)row * 4u + uint(h)]) : 0.0f;
    \\metal::vec<T, 4> bs[8];
    \\float ss = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int s = 0; s < 8; ++s) {
    \\  if (s < NSTEPS) {
    \\    const int col = (s * 128 + int(tid)) * 4;
    \\    float4 v = hc8_load_f4<T>(xr + col);
    \\    if (WR) {
    \\      bs[s] = hc8_wr4<T>(v, hc8_load_f4<T>(wor + col), g_wr);
    \\      *(device metal::vec<T, 4>*)(xsr + col) = bs[s];
    \\      v = hc8_f4<T>(bs[s]);
    \\    } else {
    \\      bs[s] = *(const device metal::vec<T, 4>*)(xr + col);
    \\    }
    \\    ss += metal::dot(v, v);
    \\  }
    \\}
    \\threadgroup float tgs[4];
    \\ss = metal::simd_sum(ss);
    \\if (lane == 0) tgs[sg] = ss;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float rsh = metal::rsqrt(((tgs[0] + tgs[1]) + (tgs[2] + tgs[3])) / float(H) + eps[0]);
    \\#pragma clang loop unroll(full)
    \\for (int s = 0; s < 8; ++s) {
    \\  if (s < NSTEPS) {
    \\    const int col = (s * 128 + int(tid)) * 4;
    \\    *(device metal::vec<T, 4>*)(xnr + col) = hc8_norm4<T>(hc8_f4<T>(bs[s]), hc8_load_f4<T>(nw + h_base + col), rsh);
    \\  }
    \\}
;

// Fast uint4 D + zero-tail distributed INJ for HC=4, BITS=8, H%512==0, R%64==0, R*16>=H, GS%16==0, ROWS in 1..8.
// ROWS==1: Grid (128, R/2, 1), TG (128, 1, 1) -> 2 down rows/TG.
// ROWS>=2: Grid (128, R, groups), TG (128, 1, 1) -> 1 down row/TG sharing dw_q and iw across ROWS.
// Both paths use the exact same 128-thread uint4 reduction tree so ROWS==1 and ROWS>=2 are bit-identical.
fn hcFused8DSource(comptime unroll_rows: bool) [:0]const u8 {
    const metallib_row_loop = if (unroll_rows)
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 8; ++r) {
        \\      if (r >= ROWS) break;
    else
        \\    #pragma clang loop unroll(disable)
        \\    for (int r = 0; r < ROWS; ++r) {
    ;
    const jit_row_loop = if (unroll_rows)
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < ROWS; ++r) {
    else
        \\    #pragma clang loop unroll(disable)
        \\    for (int r = 0; r < ROWS; ++r) {
    ;
    return
    \\#ifdef SUSHI_METALLIB
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint blk = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\const int K = 4 * H;
    \\const int K_by_p = K / 4;
    \\const int K_by_gs = K / GS;
    \\const int NSTEPS = H / 512;
    \\const int NIPART = NSTEPS * 16;
    \\const int inj_sg = int(blk & 3u);
    \\const int inj_q = int((blk >> 2) & 3u);
    \\const int inj_s = int(blk >> 4);
    \\if (ROWS == 1) {
    \\  if (row0 >= uint(NROWS)) return;
    \\  const size_t xn_off = (size_t)row0 * (size_t)K;
    \\  const uint n0 = blk * 2u;
    \\  float acc0 = 0.0f, acc1 = 0.0f;
    \\  for (int s = 0; s < NSTEPS; ++s) {
    \\    const int k = (s * 128 + int(tid)) * 16;
    \\    const int p = k / 4;
    \\    const int gi = k / GS;
    \\    const float4 xa0 = sushi_fc_ld4(xn_in, xn_off + (size_t)k, T_DT);
    \\    const float4 xa1 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 4u, T_DT);
    \\    const float4 xa2 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 8u, T_DT);
    \\    const float4 xa3 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 12u, T_DT);
    \\    if (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s) {
    \\      const size_t iw_off = (size_t)(k + inj_q * 4) * 4;
    \\      const float4 w0 = sushi_fc_ld4(iw, iw_off, T_DT);
    \\      const float4 w1 = sushi_fc_ld4(iw, iw_off + 4u, T_DT);
    \\      const float4 w2 = sushi_fc_ld4(iw, iw_off + 8u, T_DT);
    \\      const float4 w3 = sushi_fc_ld4(iw, iw_off + 12u, T_DT);
    \\      const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
    \\      const float4 ip = hc8_inj_dot4(nv, w0, w1, w2, w3);
    \\      const float s0 = metal::simd_sum(ip.x);
    \\      const float s1 = metal::simd_sum(ip.y);
    \\      const float s2 = metal::simd_sum(ip.z);
    \\      const float s3 = metal::simd_sum(ip.w);
    \\      if (lane == 0) {
    \\        const size_t base_ip = (size_t)row0 * (size_t)(NIPART * 4) + (size_t)blk * 4u;
    \\        ipart_out[base_ip + 0u] = s0;
    \\        ipart_out[base_ip + 1u] = s1;
    \\        ipart_out[base_ip + 2u] = s2;
    \\        ipart_out[base_ip + 3u] = s3;
    \\      }
    \\    }
    \\    const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
    \\                     + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
    \\    {
    \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 0u) * (size_t)K_by_p + (size_t)p);
    \\      const size_t go = (size_t)(n0 + 0u) * (size_t)K_by_gs + (size_t)gi;
    \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
    \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
    \\      acc0 = metal::fma(dq, sushi_fc_ld(dw_s, go, T_DT), metal::fma(xsum, sushi_fc_ld(dw_b, go, T_DT), acc0));
    \\    }
    \\    {
    \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 1u) * (size_t)K_by_p + (size_t)p);
    \\      const size_t go = (size_t)(n0 + 1u) * (size_t)K_by_gs + (size_t)gi;
    \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
    \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
    \\      acc1 = metal::fma(dq, sushi_fc_ld(dw_s, go, T_DT), metal::fma(xsum, sushi_fc_ld(dw_b, go, T_DT), acc1));
    \\    }
    \\  }
    \\  threadgroup float part[8];
    \\  const float r0 = metal::simd_sum(acc0);
    \\  const float r1 = metal::simd_sum(acc1);
    \\  if (lane == 0) {
    \\    part[0 * 4 + int(sg)] = r0;
    \\    part[1 * 4 + int(sg)] = r1;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < 2u) {
    \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
    \\    const float v = sushi_fc_round(tt, T_DT);
    \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
    \\    sushi_fc_st(act_out, (size_t)row0 * (size_t)R + n0 + tid, sushi_fc_round(v * sig, T_DT), T_DT);
    \\  }
    \\} else {
    \\  const size_t wbase = (size_t)blk * (size_t)K_by_p;
    \\  const size_t gbase = (size_t)blk * (size_t)K_by_gs;
    \\  float acc[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    acc[r] = 0.0f;
    \\  }
    \\  for (int s = 0; s < NSTEPS; ++s) {
    \\    const int k = (s * 128 + int(tid)) * 16;
    \\    const int p = k / 4;
    \\    const int gi = k / GS;
    \\    const uint4 w = *(const device uint4*)(dw_q + wbase + (size_t)p);
    \\    const float sj = sushi_fc_ld(dw_s, gbase + (size_t)gi, T_DT);
    \\    const float bj = sushi_fc_ld(dw_b, gbase + (size_t)gi, T_DT);
    \\    const float4 q0 = float4(as_type<uchar4>(w.x));
    \\    const float4 q1 = float4(as_type<uchar4>(w.y));
    \\    const float4 q2 = float4(as_type<uchar4>(w.z));
    \\    const float4 q3 = float4(as_type<uchar4>(w.w));
    \\    const bool do_inj = (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s);
    \\    float4 iw0, iw1, iw2, iw3;
    \\    if (do_inj) {
    \\      const size_t iw_off = (size_t)(k + inj_q * 4) * 4;
    \\      iw0 = sushi_fc_ld4(iw, iw_off, T_DT);
    \\      iw1 = sushi_fc_ld4(iw, iw_off + 4u, T_DT);
    \\      iw2 = sushi_fc_ld4(iw, iw_off + 8u, T_DT);
    \\      iw3 = sushi_fc_ld4(iw, iw_off + 12u, T_DT);
    \\    }
    \\
    ++ metallib_row_loop ++ "\n" ++
        \\      const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
        \\      const size_t xp_off = (size_t)rr * (size_t)K + (size_t)k;
        \\      const float4 xa0 = sushi_fc_ld4(xn_in, xp_off, T_DT);
        \\      const float4 xa1 = sushi_fc_ld4(xn_in, xp_off + 4u, T_DT);
        \\      const float4 xa2 = sushi_fc_ld4(xn_in, xp_off + 8u, T_DT);
        \\      const float4 xa3 = sushi_fc_ld4(xn_in, xp_off + 12u, T_DT);
        \\      if (do_inj) {
        \\        const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
        \\        const float4 ip = hc8_inj_dot4(nv, iw0, iw1, iw2, iw3);
        \\        const float s0 = metal::simd_sum(ip.x);
        \\        const float s1 = metal::simd_sum(ip.y);
        \\        const float s2 = metal::simd_sum(ip.z);
        \\        const float s3 = metal::simd_sum(ip.w);
        \\        if (lane == 0 && row0 + uint(r) < uint(NROWS)) {
        \\          const size_t base_ip = (size_t)(row0 + uint(r)) * (size_t)(NIPART * 4) + (size_t)blk * 4u;
        \\          ipart_out[base_ip + 0u] = s0;
        \\          ipart_out[base_ip + 1u] = s1;
        \\          ipart_out[base_ip + 2u] = s2;
        \\          ipart_out[base_ip + 3u] = s3;
        \\        }
        \\      }
        \\      const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
        \\                       + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
        \\      const float dq = metal::dot(xa0, q0) + metal::dot(xa1, q1) + metal::dot(xa2, q2) + metal::dot(xa3, q3);
        \\      acc[r] = metal::fma(dq, sj, metal::fma(xsum, bj, acc[r]));
        \\    }
        \\  }
        \\  threadgroup float part[64];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    const float v = metal::simd_sum(acc[r]);
        \\    if (lane == 0) part[r * 4 + int(sg)] = v;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
        \\    const float v = sushi_fc_round(tt, T_DT);
        \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
        \\    sushi_fc_st(act_out, (size_t)(row0 + tid) * (size_t)R + blk, sushi_fc_round(v * sig, T_DT), T_DT);
        \\  }
        \\}
        \\#else
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint blk = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\const int K = 4 * H;
        \\const int K_by_p = K / 4;
        \\const int K_by_gs = K / GS;
        \\const int NSTEPS = H / 512;
        \\const int NIPART = NSTEPS * 16;
        \\const int inj_sg = int(blk & 3u);
        \\const int inj_q = int((blk >> 2) & 3u);
        \\const int inj_s = int(blk >> 4);
        \\if (ROWS == 1) {
        \\  if (row0 >= uint(NROWS)) return;
        \\  const device T* xn = xn_in + (size_t)row0 * (size_t)K;
        \\  const uint n0 = blk * 2u;
        \\  float acc0 = 0.0f, acc1 = 0.0f;
        \\  for (int s = 0; s < NSTEPS; ++s) {
        \\    const int k = (s * 128 + int(tid)) * 16;
        \\    const int p = k / 4;
        \\    const int gi = k / GS;
        \\    const float4 xa0 = hc8_load_f4<T>(xn + k);
        \\    const float4 xa1 = hc8_load_f4<T>(xn + k + 4);
        \\    const float4 xa2 = hc8_load_f4<T>(xn + k + 8);
        \\    const float4 xa3 = hc8_load_f4<T>(xn + k + 12);
        \\    if (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s) {
        \\      const device T* iwp = iw + (size_t)(k + inj_q * 4) * 4;
        \\      const float4 w0 = hc8_load_f4<T>(iwp);
        \\      const float4 w1 = hc8_load_f4<T>(iwp + 4);
        \\      const float4 w2 = hc8_load_f4<T>(iwp + 8);
        \\      const float4 w3 = hc8_load_f4<T>(iwp + 12);
        \\      const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
        \\      const float4 ip = hc8_inj_dot4(nv, w0, w1, w2, w3);
        \\      const float s0 = metal::simd_sum(ip.x);
        \\      const float s1 = metal::simd_sum(ip.y);
        \\      const float s2 = metal::simd_sum(ip.z);
        \\      const float s3 = metal::simd_sum(ip.w);
        \\      if (lane == 0) {
        \\        const size_t base_ip = (size_t)row0 * (size_t)(NIPART * 4) + (size_t)blk * 4u;
        \\        ipart_out[base_ip + 0u] = s0;
        \\        ipart_out[base_ip + 1u] = s1;
        \\        ipart_out[base_ip + 2u] = s2;
        \\        ipart_out[base_ip + 3u] = s3;
        \\      }
        \\    }
        \\    const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
        \\                     + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
        \\    {
        \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 0u) * (size_t)K_by_p + (size_t)p);
        \\      const size_t go = (size_t)(n0 + 0u) * (size_t)K_by_gs + (size_t)gi;
        \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
        \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
        \\      acc0 = metal::fma(dq, float(dw_s[go]), metal::fma(xsum, float(dw_b[go]), acc0));
        \\    }
        \\    {
        \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 1u) * (size_t)K_by_p + (size_t)p);
        \\      const size_t go = (size_t)(n0 + 1u) * (size_t)K_by_gs + (size_t)gi;
        \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
        \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
        \\      acc1 = metal::fma(dq, float(dw_s[go]), metal::fma(xsum, float(dw_b[go]), acc1));
        \\    }
        \\  }
        \\  threadgroup float part[8];
        \\  const float r0 = metal::simd_sum(acc0);
        \\  const float r1 = metal::simd_sum(acc1);
        \\  if (lane == 0) {
        \\    part[0 * 4 + int(sg)] = r0;
        \\    part[1 * 4 + int(sg)] = r1;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (tid < 2u) {
        \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
        \\    const T v = T(tt);
        \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
        \\    act_out[(size_t)row0 * (size_t)R + n0 + tid] = v * sig;
        \\  }
        \\} else {
        \\  const size_t wbase = (size_t)blk * (size_t)K_by_p;
        \\  const size_t gbase = (size_t)blk * (size_t)K_by_gs;
        \\  float acc[ROWS];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        \\  for (int s = 0; s < NSTEPS; ++s) {
        \\    const int k = (s * 128 + int(tid)) * 16;
        \\    const int p = k / 4;
        \\    const int gi = k / GS;
        \\    const uint4 w = *(const device uint4*)(dw_q + wbase + (size_t)p);
        \\    const float sj = float(dw_s[gbase + (size_t)gi]);
        \\    const float bj = float(dw_b[gbase + (size_t)gi]);
        \\    const float4 q0 = float4(as_type<uchar4>(w.x));
        \\    const float4 q1 = float4(as_type<uchar4>(w.y));
        \\    const float4 q2 = float4(as_type<uchar4>(w.z));
        \\    const float4 q3 = float4(as_type<uchar4>(w.w));
        \\    const bool do_inj = (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s);
        \\    float4 iw0, iw1, iw2, iw3;
        \\    if (do_inj) {
        \\      const device T* iwp = iw + (size_t)(k + inj_q * 4) * 4;
        \\      iw0 = hc8_load_f4<T>(iwp);
        \\      iw1 = hc8_load_f4<T>(iwp + 4);
        \\      iw2 = hc8_load_f4<T>(iwp + 8);
        \\      iw3 = hc8_load_f4<T>(iwp + 12);
        \\    }
        \\
    ++ jit_row_loop ++ "\n" ++
        \\      const uint rr = metal::min(row0 + uint(r), uint(NROWS - 1));
        \\      const device T* xp = xn_in + (size_t)rr * (size_t)K + k;
        \\      const float4 xa0 = hc8_load_f4<T>(xp);
        \\      const float4 xa1 = hc8_load_f4<T>(xp + 4);
        \\      const float4 xa2 = hc8_load_f4<T>(xp + 8);
        \\      const float4 xa3 = hc8_load_f4<T>(xp + 12);
        \\      if (do_inj) {
        \\        const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
        \\        const float4 ip = hc8_inj_dot4(nv, iw0, iw1, iw2, iw3);
        \\        const float s0 = metal::simd_sum(ip.x);
        \\        const float s1 = metal::simd_sum(ip.y);
        \\        const float s2 = metal::simd_sum(ip.z);
        \\        const float s3 = metal::simd_sum(ip.w);
        \\        if (lane == 0 && row0 + uint(r) < uint(NROWS)) {
        \\          const size_t base_ip = (size_t)(row0 + uint(r)) * (size_t)(NIPART * 4) + (size_t)blk * 4u;
        \\          ipart_out[base_ip + 0u] = s0;
        \\          ipart_out[base_ip + 1u] = s1;
        \\          ipart_out[base_ip + 2u] = s2;
        \\          ipart_out[base_ip + 3u] = s3;
        \\        }
        \\      }
        \\      const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
        \\                       + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
        \\      const float dq = metal::dot(xa0, q0) + metal::dot(xa1, q1) + metal::dot(xa2, q2) + metal::dot(xa3, q3);
        \\      acc[r] = metal::fma(dq, sj, metal::fma(xsum, bj, acc[r]));
        \\    }
        \\  }
        \\  threadgroup float part[ROWS * 4];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) {
        \\    const float v = metal::simd_sum(acc[r]);
        \\    if (lane == 0) part[r * 4 + int(sg)] = v;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
        \\    const T v = T(tt);
        \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
        \\    act_out[(size_t)(row0 + tid) * (size_t)R + blk] = v * sig;
        \\  }
        \\}
        \\#endif
    ;
}

pub const HC_FUSED8_D_SOURCE = hcFused8DSource(true);
pub const HC_FUSED8_D_NOUNROLL_SOURCE = hcFused8DSource(false);

// Fast 8-lane-per-column U + ipart->inj_out reduction for HC=4, BITS=8, H%512==0, R%64==0, ROWS in 1..8.
// Grid: (32, H/4, groups), TG: (32, 4, 1) (4 sgs/TG, 4 cols/sg = 16 cols/TG).
pub const HC_FUSED8_U_SOURCE =
    \\#ifdef SUSHI_METALLIB
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tg_y = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\const int NIPART = H / 32;
    \\if (INJ && tg_y == 0 && tid < uint(ROWS * 4)) {
    \\  const uint r = tid >> 2;
    \\  const uint c = tid & 3u;
    \\  if (ROWS == 1 || row0 + r < uint(NROWS)) {
    \\    const uint rr = (ROWS == 1) ? row0 : (row0 + r);
    \\    const size_t base_ip = (size_t)rr * (size_t)(NIPART * 4);
    \\    float tt = 0.0f;
    \\    for (int b = 0; b < NIPART; ++b) tt += ipart_in[base_ip + (size_t)b * 4u + c];
    \\    const float v = sushi_fc_round(tt, T_DT);
    \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
    \\    sushi_fc_st(inj_out, (size_t)rr * 4u + c, sushi_fc_round(sig * 2.0f, T_DT), T_DT);
    \\  }
    \\}
    \\const int R_by_p = R / 4;
    \\const int R_by_gs = R / GS;
    \\const int NSTEPS = R / 64;
    \\const int sub_col = int(lane) >> 3;
    \\const int sub_lane = int(lane) & 7;
    \\const uint j = (tg_y * 4u + sg) * 4u + uint(sub_col);
    \\if (j >= uint(H)) return;
    \\float sum[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r >= ROWS) break;
    \\  sum[r] = 0.0f;
    \\}
    \\if (ROWS == 1 && NSTEPS <= 5) {
    \\  float4 a0[5], a1[5];
    \\  float asum[5];
    \\  #pragma clang loop unroll(full)
    \\  for (int s = 0; s < 5; ++s) {
    \\    if (s < NSTEPS) {
    \\      const int k0 = (s * 8 + sub_lane) * 8;
    \\      a0[s] = sushi_fc_ld4(act_in, (size_t)row0 * (size_t)R + (size_t)k0, T_DT);
    \\      a1[s] = sushi_fc_ld4(act_in, (size_t)row0 * (size_t)R + (size_t)k0 + 4u, T_DT);
    \\      asum[s] = (a0[s].x + a0[s].y + a0[s].z + a0[s].w) + (a1[s].x + a1[s].y + a1[s].z + a1[s].w);
    \\    }
    \\  }
    \\  for (int h = 0; h < 4; ++h) {
    \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
    \\    float acc = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int s = 0; s < 5; ++s) {
    \\      if (s < NSTEPS) {
    \\        const int p2 = s * 8 + sub_lane;
    \\        const int gi = (p2 * 8) / GS;
    \\        const uint2 w = wq2[p2];
    \\        const float dq = metal::dot(a0[s], float4(as_type<uchar4>(w.x))) + metal::dot(a1[s], float4(as_type<uchar4>(w.y)));
    \\        acc = metal::fma(dq, sushi_fc_ld(uw_s, row * (size_t)R_by_gs + (size_t)gi, T_DT), metal::fma(asum[s], sushi_fc_ld(uw_b, row * (size_t)R_by_gs + (size_t)gi, T_DT), acc));
    \\      }
    \\    }
    \\    acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\    acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\    acc += metal::simd_shuffle_xor(acc, ushort(1));
    \\    if (sub_lane == 0) {
    \\      const float u = sushi_fc_round(acc, T_DT);
    \\      const float sgv = sushi_fc_round(1.0f / (1.0f + metal::exp(-u)), T_DT);
    \\      sum[0] += sushi_fc_round(sgv * sushi_fc_ld(xn_in, (size_t)row0 * (size_t)(4 * H) + row, T_DT), T_DT);
    \\    }
    \\  }
    \\} else {
    \\  for (int h = 0; h < 4; ++h) {
    \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
    \\    float acc[8];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; ++r) {
    \\      if (r >= ROWS) break;
    \\      acc[r] = 0.0f;
    \\    }
    \\    for (int s = 0; s < NSTEPS; ++s) {
    \\      const int p2 = s * 8 + sub_lane;
    \\      const int k0 = p2 * 8;
    \\      const int gi = k0 / GS;
    \\      const uint2 w = wq2[p2];
    \\      const float sj = sushi_fc_ld(uw_s, row * (size_t)R_by_gs + (size_t)gi, T_DT);
    \\      const float bj = sushi_fc_ld(uw_b, row * (size_t)R_by_gs + (size_t)gi, T_DT);
    \\      const float4 q0 = float4(as_type<uchar4>(w.x));
    \\      const float4 q1 = float4(as_type<uchar4>(w.y));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 8; ++r) {
    \\        if (r >= ROWS) break;
    \\        const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
    \\        const float4 x0 = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k0, T_DT);
    \\        const float4 x1 = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k0 + 4u, T_DT);
    \\        const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    \\        acc[r] = metal::fma(metal::dot(x0, q0) + metal::dot(x1, q1), sj, metal::fma(xs, bj, acc[r]));
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; ++r) {
    \\      if (r >= ROWS) break;
    \\      float a = acc[r];
    \\      a += metal::simd_shuffle_xor(a, ushort(4));
    \\      a += metal::simd_shuffle_xor(a, ushort(2));
    \\      a += metal::simd_shuffle_xor(a, ushort(1));
    \\      if (sub_lane == 0) {
    \\        const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
    \\        const float u = sushi_fc_round(a, T_DT);
    \\        const float sgv = sushi_fc_round(1.0f / (1.0f + metal::exp(-u)), T_DT);
    \\        sum[r] += sushi_fc_round(sgv * sushi_fc_ld(xn_in, (size_t)rr * (size_t)(4 * H) + row, T_DT), T_DT);
    \\      }
    \\    }
    \\  }
    \\}
    \\if (sub_lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= ROWS) break;
    \\    if (ROWS == 1 || row0 + uint(r) < uint(NROWS)) {
    \\      const float sv = sushi_fc_round(sum[r], T_DT);
    \\      const float inv = sushi_fc_round(0.25f, T_DT);
    \\      sushi_fc_st(mixed_out, (size_t)(row0 + uint(r)) * (size_t)H + j, sushi_fc_round(sv * inv, T_DT), T_DT);
    \\    }
    \\  }
    \\}
    \\#else
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tg_y = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
    \\const int NIPART = H / 32;
    \\if (INJ && tg_y == 0 && tid < uint(ROWS * 4)) {
    \\  const uint r = tid >> 2;
    \\  const uint c = tid & 3u;
    \\  if (ROWS == 1 || row0 + r < uint(NROWS)) {
    \\    const uint rr = (ROWS == 1) ? row0 : (row0 + r);
    \\    const size_t base_ip = (size_t)rr * (size_t)(NIPART * 4);
    \\    float tt = 0.0f;
    \\    for (int b = 0; b < NIPART; ++b) tt += ipart_in[base_ip + (size_t)b * 4u + c];
    \\    const T v = T(tt);
    \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
    \\    inj_out[(size_t)rr * 4u + c] = sig * T(2.0f);
    \\  }
    \\}
    \\const int R_by_p = R / 4;
    \\const int R_by_gs = R / GS;
    \\const int NSTEPS = R / 64;
    \\const int sub_col = int(lane) >> 3;
    \\const int sub_lane = int(lane) & 7;
    \\const uint j = (tg_y * 4u + sg) * 4u + uint(sub_col);
    \\if (j >= uint(H)) return;
    \\float sum[ROWS];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
    \\if (ROWS == 1 && NSTEPS <= 5) {
    \\  float4 a0[5], a1[5];
    \\  float asum[5];
    \\  #pragma clang loop unroll(full)
    \\  for (int s = 0; s < 5; ++s) {
    \\    if (s < NSTEPS) {
    \\      const int k0 = (s * 8 + sub_lane) * 8;
    \\      const device T* ap = act_in + (size_t)row0 * (size_t)R + (size_t)k0;
    \\      a0[s] = hc8_load_f4<T>(ap);
    \\      a1[s] = hc8_load_f4<T>(ap + 4);
    \\      asum[s] = (a0[s].x + a0[s].y + a0[s].z + a0[s].w) + (a1[s].x + a1[s].y + a1[s].z + a1[s].w);
    \\    }
    \\  }
    \\  for (int h = 0; h < 4; ++h) {
    \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
    \\    const device T* ws = uw_s + row * (size_t)R_by_gs;
    \\    const device T* wb = uw_b + row * (size_t)R_by_gs;
    \\    float acc = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int s = 0; s < 5; ++s) {
    \\      if (s < NSTEPS) {
    \\        const int p2 = s * 8 + sub_lane;
    \\        const int gi = (p2 * 8) / GS;
    \\        const uint2 w = wq2[p2];
    \\        const float dq = metal::dot(a0[s], float4(as_type<uchar4>(w.x))) + metal::dot(a1[s], float4(as_type<uchar4>(w.y)));
    \\        acc = metal::fma(dq, float(ws[gi]), metal::fma(asum[s], float(wb[gi]), acc));
    \\      }
    \\    }
    \\    acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\    acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\    acc += metal::simd_shuffle_xor(acc, ushort(1));
    \\    if (sub_lane == 0) {
    \\      const T u = T(acc);
    \\      const T sg_v = T(1.0f / (1.0f + metal::exp(-float(u))));
    \\      sum[0] += float(T(float(sg_v) * float(xn_in[(size_t)row0 * (size_t)(4 * H) + row])));
    \\    }
    \\  }
    \\} else {
    \\  for (int h = 0; h < 4; ++h) {
    \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
    \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
    \\    const device T* ws = uw_s + row * (size_t)R_by_gs;
    \\    const device T* wb = uw_b + row * (size_t)R_by_gs;
    \\    float acc[ROWS];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    \\    for (int s = 0; s < NSTEPS; ++s) {
    \\      const int p2 = s * 8 + sub_lane;
    \\      const int k0 = p2 * 8;
    \\      const int gi = k0 / GS;
    \\      const uint2 w = wq2[p2];
    \\      const float sj = float(ws[gi]);
    \\      const float bj = float(wb[gi]);
    \\      const float4 q0 = float4(as_type<uchar4>(w.x));
    \\      const float4 q1 = float4(as_type<uchar4>(w.y));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < ROWS; ++r) {
    \\        const uint rr = (ROWS == 1) ? row0 : metal::min(row0 + uint(r), uint(NROWS - 1));
    \\        const device T* ap = act_in + (size_t)rr * (size_t)R + (size_t)k0;
    \\        const float4 x0 = hc8_load_f4<T>(ap);
    \\        const float4 x1 = hc8_load_f4<T>(ap + 4);
    \\        const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    \\        acc[r] = metal::fma(metal::dot(x0, q0) + metal::dot(x1, q1), sj, metal::fma(xs, bj, acc[r]));
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < ROWS; ++r) {
    \\      float a = acc[r];
    \\      a += metal::simd_shuffle_xor(a, ushort(4));
    \\      a += metal::simd_shuffle_xor(a, ushort(2));
    \\      a += metal::simd_shuffle_xor(a, ushort(1));
    \\      if (sub_lane == 0) {
    \\        const uint rr = (ROWS == 1) ? row0 : metal::min(row0 + uint(r), uint(NROWS - 1));
    \\        const T u = T(a);
    \\        const T sg_v = T(1.0f / (1.0f + metal::exp(-float(u))));
    \\        sum[r] += float(T(float(sg_v) * float(xn_in[(size_t)rr * (size_t)(4 * H) + row])));
    \\      }
    \\    }
    \\  }
    \\}
    \\if (sub_lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < ROWS; ++r) {
    \\    if (ROWS == 1 || row0 + uint(r) < uint(NROWS)) {
    \\      mixed_out[(size_t)(row0 + uint(r)) * (size_t)H + j] = T(float(T(sum[r])) * float(T(0.25f)));
    \\    }
    \\  }
    \\}
    \\#endif
;

pub const HcFusedKey = struct { cooler: bool = false, hc: c_int, h: c_int, r: c_int, inj: c_int, wr: c_int, bits: u32, gs: u32, dtype: mlx.mlx_dtype, rows: c_int, u8_nax: bool = false, d8_nax: bool = false };

pub const HcD8Variant = hc_d8_pick.HcD8Variant;

pub var hc_fused_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
pub var hc_fused8_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
pub var hc_fused8_d_nu_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var hc_fused8_u_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var hc_fused8_d_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn hcFused8Eligible(hc: c_int, hidden: c_int, r: c_int, bits: u32, gs: c_int) bool {
    return hc == 4 and bits == 8 and hidden >= 512 and hidden <= 4096 and @rem(hidden, 512) == 0 and
        r >= 64 and @rem(r, 64) == 0 and @as(i64, r) * 16 >= @as(i64, hidden) and
        gs >= 16 and @rem(gs, 16) == 0 and @rem(4 * hidden, gs) == 0 and @rem(r, gs) == 0;
}

fn hcNaxAvailable() bool {
    return nax_gate.verifyQmmNaxAvailable() and nax_gate.qsaNaxOsOk();
}

fn hcD8NaxFits(r: c_int, rows: c_int) bool {
    const tiles: usize = @intCast(@divExact(r, 16) * @divTrunc(rows + 15, 16));
    return mlx.engine.enabled and tiles <= mlx.engine.counter_words;
}

pub fn hcFused8U8NaxEligible(hc: c_int, hidden: c_int, r: c_int, bits: u32, gs: c_int, xd: mlx.mlx_dtype) bool {
    return xd == .bfloat16 and gs == 64 and hcFused8Eligible(hc, hidden, r, bits, gs) and hcNaxAvailable();
}

pub fn getHcFused8Kernel(which: usize) !mlx.mlx_fast_metal_kernel {
    if (hc_fused8_kernels[which]) |k| return k;
    const n_inputs = [_][*:0]const u8{ "x_in", "nw", "eps", "wo_in", "wi_in" };
    const n_outputs = [_][*:0]const u8{ "xn_out", "xs_out" };
    const d_inputs = [_][*:0]const u8{ "xn_in", "dw_q", "dw_s", "dw_b", "iw" };
    const d_outputs = [_][*:0]const u8{ "act_out", "ipart_out" };
    const u_inputs = [_][*:0]const u8{ "xn_in", "act_in", "uw_q", "uw_s", "uw_b", "ipart_in" };
    const u_outputs = [_][*:0]const u8{ "mixed_out", "inj_out" };
    const inputs: []const [*:0]const u8 = switch (which) {
        0 => &n_inputs,
        1 => &d_inputs,
        else => &u_inputs,
    };
    const outputs: []const [*:0]const u8 = switch (which) {
        0 => &n_outputs,
        1 => &d_outputs,
        else => &u_outputs,
    };
    const in_vec = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        switch (which) {
            0 => "sushi_hc_read_n8",
            1 => "sushi_hc_read_d8",
            else => "sushi_hc_read_u8",
        },
        in_vec,
        out_vec,
        switch (which) {
            0 => HC_FUSED8_N_SOURCE,
            1 => HC_FUSED8_D_SOURCE,
            else => HC_FUSED8_U_SOURCE,
        },
        HC_FUSED8_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_fused8_kernels[which] = kernel;
    return kernel;
}

pub fn getHcFused8UNaxKernel() !mlx.mlx_fast_metal_kernel {
    if (hc_fused8_u_nax_kernel) |k| return k;
    const u_inputs = [_][*:0]const u8{ "xn_in", "act_in", "uw_q", "uw_s", "uw_b", "ipart_in" };
    const u_outputs = [_][*:0]const u8{ "mixed_out", "inj_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&u_inputs, u_inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&u_outputs, u_outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_hc_read_u8_nax",
        in_vec,
        out_vec,
        @embedFile("../kernels/hc_read_u8_nax.metal"),
        @embedFile("../kernels/hc_prefill_nax_header.metal"),
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_fused8_u_nax_kernel = kernel;
    return kernel;
}

pub fn getHcFused8DNaxKernel() !mlx.mlx_fast_metal_kernel {
    if (hc_fused8_d_nax_kernel) |k| return k;
    const d_inputs = [_][*:0]const u8{ "xn_in", "dw_q", "dw_s", "dw_b", "iw" };
    const d_outputs = [_][*:0]const u8{ "act_out", "ipart_out", "dpart_out", "cnt" };
    const in_vec = mlx.mlx_vector_string_new_data(&d_inputs, d_inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&d_outputs, d_outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_hc_read_d8_nax",
        in_vec,
        out_vec,
        @embedFile("../kernels/hc_read_d8_nax.metal"),
        @embedFile("../kernels/hc_prefill_nax_header.metal"),
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_fused8_d_nax_kernel = kernel;
    return kernel;
}

pub fn getHcFused8DKernel(variant: HcD8Variant) !mlx.mlx_fast_metal_kernel {
    if (variant == .unroll_full) return getHcFused8Kernel(1);
    if (hc_fused8_d_nu_kernel) |k| return k;
    const d_inputs = [_][*:0]const u8{ "xn_in", "dw_q", "dw_s", "dw_b", "iw" };
    const d_outputs = [_][*:0]const u8{ "act_out", "ipart_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&d_inputs, d_inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&d_outputs, d_outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_hc_read_d8_nu",
        in_vec,
        out_vec,
        HC_FUSED8_D_NOUNROLL_SOURCE,
        HC_FUSED8_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_fused8_d_nu_kernel = kernel;
    return kernel;
}

pub fn getHcFusedKernel(which: usize) !mlx.mlx_fast_metal_kernel {
    if (hc_fused_kernels[which]) |k| return k;
    const n_inputs = [_][*:0]const u8{ "x_in", "nw", "iw", "eps", "wo_in", "wi_in" };
    const n_outputs = [_][*:0]const u8{ "xn_out", "ipart_out", "xs_out" };
    const d_inputs = [_][*:0]const u8{ "xn_in", "dw_q", "dw_s", "dw_b", "ipart_in" };
    const d_outputs = [_][*:0]const u8{ "act_out", "inj_out" };
    const u_inputs = [_][*:0]const u8{ "xn_in", "act_in", "uw_q", "uw_s", "uw_b" };
    const u_outputs = [_][*:0]const u8{"mixed_out"};
    const inputs: []const [*:0]const u8 = switch (which) {
        0 => &n_inputs,
        1 => &d_inputs,
        else => &u_inputs,
    };
    const outputs: []const [*:0]const u8 = switch (which) {
        0 => &n_outputs,
        1 => &d_outputs,
        else => &u_outputs,
    };
    const in_vec = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        switch (which) {
            0 => "sushi_hc_read_n",
            1 => "sushi_hc_read_d",
            else => "sushi_hc_read_u",
        },
        in_vec,
        out_vec,
        switch (which) {
            0 => HC_FUSED_N_SOURCE,
            1 => HC_FUSED_D_SOURCE,
            else => HC_FUSED_U_SOURCE,
        },
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    hc_fused_kernels[which] = kernel;
    return kernel;
}

/// One config set per row count, inject and pending write: MTP alternates widths every round, a
/// forward's first read and any read after a flush have no pending write, and the mixer no inject.
pub const HcFusedSlot = struct {
    key: HcFusedKey,
    cfgs: [3]mlx.mlx_fast_metal_kernel_config,
    d8_variant: HcD8Variant = .unroll_full,
};

pub var hc_fused_slots: [2][HC_FUSED_MAX_ROWS + 1][2][2]?HcFusedSlot = @splat(@splat(@splat(@splat(null))));

var hc_d8_mu: std.c.pthread_mutex_t = .{};
var hc_d8_pick_cursor: usize = 0;

const hc_d8_cooler_pipelines = @import("../arch/cooler_pipelines.zig");

fn hcD8EngineDigest() []const u8 {
    return hc_d8_cooler_pipelines.engineDigestFor("qwen4");
}

const HcD8PickKey = struct {
    cooler: bool,
    h: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
};

const HcD8PsoCaps = hc_d8_pick.HcD8PsoCaps;

const HcD8PickSlot = struct {
    key: HcD8PickKey,
    variant: HcD8Variant,
    authoritative: bool = true,
};

const hc_d8_max_pick_slots: usize = 64;
var hc_d8_picks: [hc_d8_max_pick_slots]?HcD8PickSlot = @splat(null);
var hc_d8_forced_variant: ?HcD8Variant = null;
var hc_d8_test_cache_path: ?[]const u8 = null;
var hc_d8_use_shipped_in_test: bool = true;
pub var hc_d8_live_probes: usize = 0;

fn clearHcFusedSlotsLocked() void {
    for (&hc_fused_slots) |*by_side| {
        for (by_side) |*by_rows| {
            for (by_rows) |*by_inj| {
                for (by_inj) |*slot| {
                    if (slot.*) |old| {
                        for (old.cfgs) |cfg| {
                            if (cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                        }
                        slot.* = null;
                    }
                }
            }
        }
    }
}

pub fn forceHcD8VariantForTest(v: ?HcD8Variant) void {
    _ = std.c.pthread_mutex_lock(&hc_d8_mu);
    defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
    hc_d8_forced_variant = v;
    clearHcFusedSlotsLocked();
}

pub fn setHcD8TestCacheForTest(path: ?[]const u8, use_shipped: bool) void {
    _ = std.c.pthread_mutex_lock(&hc_d8_mu);
    defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
    hc_d8_test_cache_path = path;
    hc_d8_use_shipped_in_test = use_shipped;
}

pub fn clearHcD8MemorySlotsForTest() void {
    _ = std.c.pthread_mutex_lock(&hc_d8_mu);
    defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
    hc_d8_picks = @splat(null);
    hc_d8_pick_cursor = 0;
    clearHcFusedSlotsLocked();
}

pub fn resetHcD8PickStateForTest() void {
    _ = std.c.pthread_mutex_lock(&hc_d8_mu);
    defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
    hc_d8_forced_variant = null;
    hc_d8_test_cache_path = null;
    hc_d8_use_shipped_in_test = true;
    @atomicStore(usize, &hc_d8_live_probes, 0, .monotonic);
    hc_d8_picks = @splat(null);
    hc_d8_pick_cursor = 0;
    clearHcFusedSlotsLocked();
}

fn hcD8DeviceRegistryId(dev: *const hc_d8_metal.Device) u64 {
    return dev.registryId();
}

pub fn readHcD8PickFromJson(
    a: std.mem.Allocator,
    json_bytes: []const u8,
    want_id: []const u8,
    want_registry_id: u64,
    want_generation: u32,
    want_full_max_threads: ?usize,
    want_nu_max_threads: ?usize,
    require_registry_id: bool,
) ?HcD8Variant {
    return hc_d8_pick.readPickFromJson(
        a,
        json_bytes,
        want_id,
        want_registry_id,
        want_generation,
        hcD8EngineDigest(),
        want_full_max_threads,
        want_nu_max_threads,
        require_registry_id,
    );
}

fn formatHcD8PickId(buf: []u8, hidden: c_int, r: c_int, gs: c_int, inj: c_int, dtype: mlx.mlx_dtype, rows_per: c_int) ![]const u8 {
    return hc_d8_pick.formatPickId(buf, hidden, r, gs, inj, dtype == .float16, rows_per);
}

fn hcD8CatalogDtype(dtype: mlx.mlx_dtype) ?hc_d8_catalog.Dtype {
    return switch (dtype) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        else => null,
    };
}

fn queryHcD8CoolerPsoCap(
    variant: HcD8Variant,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    nrows: c_int,
) !usize {
    const cat_dt = hcD8CatalogDtype(dtype) orelse return error.MetalKernelBadDtype;
    const d8_in = [_]hc_d8_catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = cat_dt },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = cat_dt },
        .{ .name = "dw_b", .dtype = cat_dt },
        .{ .name = "iw", .dtype = cat_dt },
    };
    const d8_out = [_]hc_d8_catalog.Dtype{ cat_dt, .float32 };
    const targs = [_]hc_d8_catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = cat_dt } },
        .{ .name = "GS", .value = .{ .int = gs } },
        .{ .name = "H", .value = .{ .int = hidden } },
        .{ .name = "R", .value = .{ .int = r } },
        .{ .name = "INJ", .value = .{ .int = inj } },
        .{ .name = "ROWS", .value = .{ .int = rows_per } },
        .{ .name = "NROWS", .value = .{ .int = nrows } },
    };
    var res: hc_d8_catalog.Resolved = .{};
    const kname = if (variant == .unroll_disable) "sushi_hc_read_d8_nu" else "sushi_hc_read_d8";
    if (!hc_d8_catalog.resolve(kname, &d8_in, &d8_out, &targs, &res)) return error.MetalKernelCompileFailed;

    const dev = try hc_d8_metal.device();
    const lib = try hc_d8_stock.lib(dev);
    var fn_buf: [256]u8 = undefined;
    const fn_s = res.fnName();
    if (fn_s.len >= fn_buf.len) return error.NameTooLong;
    @memcpy(fn_buf[0..fn_s.len], fn_s);
    fn_buf[fn_s.len] = 0;
    const fn_z: [:0]const u8 = fn_buf[0..fn_s.len :0];
    var ints: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
    for (res.intSlice(), 0..) |ci, i| ints[i] = .{ .index = ci.index, .value = ci.value };
    const p = try dev.pipelineOfConstants(lib, fn_z, &.{}, ints[0..res.n_ints]);
    defer p.release();
    return p.max_threads;
}

fn queryHcD8CoolerPsoCaps(
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    nrows: c_int,
    has_user_cache: bool,
) !HcD8PsoCaps {
    const full = try queryHcD8CoolerPsoCap(.unroll_full, hidden, r, gs, inj, dtype, rows_per, nrows);
    if (hc_d8_pick.shouldSkipNuProbe(full, has_user_cache)) return .{ .full = full, .nu = full };
    const nu = try queryHcD8CoolerPsoCap(.unroll_disable, hidden, r, gs, inj, dtype, rows_per, nrows);
    return .{ .full = full, .nu = nu };
}

fn warmHcD8CoolerPso(
    variant: HcD8Variant,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    nrows: c_int,
) !void {
    if (hc_d8_core.sealed or hc_d8_core.dryNoPipeline() or hc_d8_stock.noting != null) return;
    const cat_dt = hcD8CatalogDtype(dtype) orelse return;
    const d8_in = [_]hc_d8_catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = cat_dt },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = cat_dt },
        .{ .name = "dw_b", .dtype = cat_dt },
        .{ .name = "iw", .dtype = cat_dt },
    };
    const d8_out = [_]hc_d8_catalog.Dtype{ cat_dt, .float32 };
    const targs = [_]hc_d8_catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = cat_dt } },
        .{ .name = "GS", .value = .{ .int = gs } },
        .{ .name = "H", .value = .{ .int = hidden } },
        .{ .name = "R", .value = .{ .int = r } },
        .{ .name = "INJ", .value = .{ .int = inj } },
        .{ .name = "ROWS", .value = .{ .int = rows_per } },
        .{ .name = "NROWS", .value = .{ .int = nrows } },
    };
    var res: hc_d8_catalog.Resolved = .{};
    const kname = if (variant == .unroll_disable) "sushi_hc_read_d8_nu" else "sushi_hc_read_d8";
    if (!hc_d8_catalog.resolve(kname, &d8_in, &d8_out, &targs, &res)) return;
    var ints: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
    for (res.intSlice(), 0..) |ci, i| ints[i] = .{ .index = ci.index, .value = ci.value };
    _ = try hc_d8_stock.kernelConstantsMade(res.fnName(), res.hashKey(), &.{}, ints[0..res.n_ints]);
}

/// Pre-warms both `sushi_hc_read_u8_nax` and `sushi_hc_read_d8_nax` Cooler PSOs for `(hidden, r, inj, dtype)`.
fn warmHcU8NaxCoolerPso(hidden: c_int, r: c_int, inj: c_int, dtype: mlx.mlx_dtype) !void {
    if (hc_d8_core.sealed or hc_d8_core.dryNoPipeline() or hc_d8_stock.noting != null) return;
    const cat_dt = hcD8CatalogDtype(dtype) orelse return;
    const u_in = [_]hc_d8_catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = cat_dt },
        .{ .name = "act_in", .dtype = cat_dt },
        .{ .name = "uw_q", .dtype = .uint32 },
        .{ .name = "uw_s", .dtype = cat_dt },
        .{ .name = "uw_b", .dtype = cat_dt },
        .{ .name = "ipart_in", .dtype = .float32 },
    };
    const u_out = [_]hc_d8_catalog.Dtype{ cat_dt, cat_dt };
    const targs = [_]hc_d8_catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = cat_dt } },
        .{ .name = "H", .value = .{ .int = hidden } },
        .{ .name = "R", .value = .{ .int = r } },
        .{ .name = "INJ", .value = .{ .int = inj } },
    };
    var res: hc_d8_catalog.Resolved = .{};
    if (hc_d8_catalog.resolve("sushi_hc_read_u8_nax", &u_in, &u_out, &targs, &res)) {
        var ints: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints[i] = .{ .index = ci.index, .value = ci.value };
        _ = try hc_d8_stock.kernelConstantsMade(res.fnName(), res.hashKey(), &.{}, ints[0..res.n_ints]);
    }
    const d_in = [_]hc_d8_catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = cat_dt },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = cat_dt },
        .{ .name = "dw_b", .dtype = cat_dt },
        .{ .name = "iw", .dtype = cat_dt },
    };
    const d_out = [_]hc_d8_catalog.Dtype{ cat_dt, .float32, .float32, .uint32 };
    res = .{};
    if (hc_d8_catalog.resolve("sushi_hc_read_d8_nax", &d_in, &d_out, &targs, &res)) {
        var ints: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints[i] = .{ .index = ci.index, .value = ci.value };
        _ = try hc_d8_stock.kernelConstantsMade(res.fnName(), res.hashKey(), &.{}, ints[0..res.n_ints]);
    }
}

fn readHcD8Pick(
    s: mlx.mlx_stream,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    test_cache_path: ?[]const u8,
    use_shipped_in_test: bool,
    out_caps: *?HcD8PsoCaps,
) ?HcD8Variant {
    const reg_id = hc_d8_metal.rawRegistryId() orelse return null;
    const gen = hc_d8_device.current().generation;

    var id_buf: [128]u8 = undefined;
    const want_id = formatHcD8PickId(&id_buf, hidden, r, gs, inj, dtype, rows_per) catch return null;

    const a = std.heap.c_allocator;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const user_bytes: ?[]u8 = if (hc_d8_pick.resolveUserCachePath(&path_buf, test_cache_path)) |cache_path| blk: {
        const io = std.Io.Threaded.global_single_threaded.io();
        break :blk std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(16 << 20)) catch null;
    } else null;
    defer if (user_bytes) |ub| a.free(ub);

    const can_query_pso = mlx.engine.isStream(s) and !hc_d8_core.sealed and !hc_d8_core.dryNoPipeline() and hc_d8_stock.noting == null;
    const caps: ?HcD8PsoCaps = if (can_query_pso)
        (queryHcD8CoolerPsoCaps(hidden, r, gs, inj, dtype, rows_per, rows_per, user_bytes != null) catch null)
    else
        null;
    out_caps.* = caps;
    const want_full = if (caps) |c| c.full else null;
    const want_nu = if (caps) |c| c.nu else null;

    if (user_bytes) |bytes| {
        if (readHcD8PickFromJson(a, bytes, want_id, reg_id, gen, want_full, want_nu, true)) |v| return v;
    }

    const allow_shipped = if (comptime hc_d8_builtin.is_test) use_shipped_in_test else true;
    if (allow_shipped) {
        if (readHcD8PickFromJson(a, hc_d8_pick.shipped_picks_json, want_id, reg_id, gen, want_full, want_nu, false)) |v| return v;
    }
    return null;
}

fn hcD8ArrayBytesEqual(a: mlx.mlx_array, b: mlx.mlx_array, dtype: mlx.mlx_dtype, elems: usize) !bool {
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    switch (dtype) {
        .bfloat16 => {
            const pa = mlx.mlx_array_data_bfloat16(a) orelse return false;
            const pb = mlx.mlx_array_data_bfloat16(b) orelse return false;
            return std.mem.eql(u16, pa[0..elems], pb[0..elems]);
        },
        .float16 => {
            const pa: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(a) orelse return false);
            const pb: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b) orelse return false);
            return std.mem.eql(u16, pa[0..elems], pb[0..elems]);
        },
        .float32 => {
            const pa: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(a) orelse return false);
            const pb: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(b) orelse return false);
            return std.mem.eql(u32, pa[0..elems], pb[0..elems]);
        },
        else => return false,
    }
}

fn probeAndRecordHcD8Variant(
    s: mlx.mlx_stream,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    known_caps: ?HcD8PsoCaps,
    test_cache_path: ?[]const u8,
) !HcD8Variant {
    if (!mlx.engine.isStream(s) or hc_d8_plan_api.planned() or hc_d8_stock.noting != null or hc_d8_core.sealed or hc_d8_core.dryOn() or hc_d8_core.dryNoPipeline()) {
        return hc_d8_pick.staticFallback(known_caps);
    }
    const caps_now = known_caps orelse (queryHcD8CoolerPsoCaps(hidden, r, gs, inj, dtype, rows_per, rows_per, true) catch null);
    if (caps_now) |c| {
        if (c.full >= c.nu) return .unroll_full;
    }
    _ = @atomicRmw(usize, &hc_d8_live_probes, .Add, 1, .monotonic);
    const a = std.heap.c_allocator;
    const K: c_int = 4 * hidden;
    const k_by_p: c_int = @divExact(K, 4);
    const k_by_gs: c_int = @divExact(K, gs);
    const nip_blks: c_int = @divExact(hidden, 32);
    const act_elems: usize = @intCast(rows_per * r);
    const ipart_elems: usize = @intCast(if (inj == 1) rows_per * nip_blks * 4 else 1);

    const scope = mlx.engine.enter(s);
    defer scope.end();

    const makeDetermHalf = struct {
        fn f(alloc: std.mem.Allocator, st: mlx.mlx_stream, dt: mlx.mlx_dtype, shape: []const c_int, seed: u64, scale: f32) !mlx.mlx_array {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const host = try alloc.alloc(f32, n);
            defer alloc.free(host);
            for (host) |*v| v.* = (rnd.float(f32) - 0.5) * scale;
            const f_arr = try mlx.newData(host.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, f_arr, dt, st));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
    }.f;

    const xn = try makeDetermHalf(a, s, dtype, &.{rows_per * K}, 0x4843_d801 ^ @as(u64, @intCast(rows_per)), 1.0);
    defer _ = mlx.mlx_array_free(xn);
    const dw_n: usize = @intCast(r * k_by_p);
    const dw_host = try a.alloc(u32, dw_n);
    defer a.free(dw_host);
    {
        var prng = std.Random.DefaultPrng.init(0x4843_d802);
        const rnd = prng.random();
        for (dw_host) |*w| w.* = rnd.int(u32);
    }
    const dw = try mlx.newData(dw_host.ptr, &[_]c_int{ r, k_by_p }, .uint32);
    defer _ = mlx.mlx_array_free(dw);
    try mlx.check(mlx.mlx_array_eval(dw));

    const ds = try makeDetermHalf(a, s, dtype, &.{ r, k_by_gs }, 0x4843_d803, 0.125);
    defer _ = mlx.mlx_array_free(ds);
    const db = try makeDetermHalf(a, s, dtype, &.{ r, k_by_gs }, 0x4843_d804, 0.125);
    defer _ = mlx.mlx_array_free(db);
    const iw = try makeDetermHalf(a, s, dtype, &.{ if (inj == 1) K else 4, 4 }, 0x4843_d805, 0.25);
    defer _ = mlx.mlx_array_free(iw);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const act_shape = [_]c_int{rows_per * r};
    const ipart_shape = [_]c_int{@intCast(ipart_elems)};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &act_shape, 1, dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ipart_shape, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, r, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", r));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INJ", inj));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", rows_per));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NROWS", rows_per));

    const k_full = try getHcFused8DKernel(.unroll_full);
    const k_nu = try getHcFused8DKernel(.unroll_disable);
    const ins = [_]mlx.mlx_array{ xn, dw, ds, db, iw };

    const runOnce = struct {
        fn f(st: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, c: mlx.mlx_fast_metal_kernel_config, inputs: []const mlx.mlx_array) !struct { act: mlx.mlx_array, ipart: mlx.mlx_array } {
            const vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var res = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(res);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&res, kern, vec, c, st));
            var act = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act);
            try mlx.check(mlx.mlx_vector_array_get(&act, res, 0));
            var ipart = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ipart);
            try mlx.check(mlx.mlx_vector_array_get(&ipart, res, 1));
            return .{ .act = act, .ipart = ipart };
        }
    }.f;

    // 1. Bit-exactness gate on both output buffers (`act` and `ipart`).
    const ref_out = try runOnce(s, k_full, cfg, &ins);
    defer {
        _ = mlx.mlx_array_free(ref_out.act);
        _ = mlx.mlx_array_free(ref_out.ipart);
    }
    const nu_out = try runOnce(s, k_nu, cfg, &ins);
    defer {
        _ = mlx.mlx_array_free(nu_out.act);
        _ = mlx.mlx_array_free(nu_out.ipart);
    }
    const act_ok = try hcD8ArrayBytesEqual(ref_out.act, nu_out.act, dtype, act_elems);
    const ipart_ok = if (inj == 1) try hcD8ArrayBytesEqual(ref_out.ipart, nu_out.ipart, .float32, ipart_elems) else true;
    if (!act_ok or !ipart_ok) return .unroll_full;

    // 2. Paired ABBA timing (3 rounds, 4 dispatches per sample, median per arm).
    const timeSample = struct {
        fn f(st: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, c: mlx.mlx_fast_metal_kernel_config, inputs: []const mlx.mlx_array) !u64 {
            const t0 = hc_d8_core.nowNs();
            var last: mlx.mlx_array = .{ .ctx = null };
            defer if (last.ctx != null) {
                _ = mlx.mlx_array_free(last);
            };
            for (0..4) |_| {
                const o = try runOnce(st, kern, c, inputs);
                _ = mlx.mlx_array_free(o.ipart);
                if (last.ctx != null) _ = mlx.mlx_array_free(last);
                last = o.act;
            }
            try mlx.check(mlx.mlx_array_eval(last));
            return (hc_d8_core.nowNs() - t0) / 4;
        }
    }.f;

    // Warm GPU clocks before timed paired ABBA rounds.
    _ = try timeSample(s, k_full, cfg, &ins);
    _ = try timeSample(s, k_nu, cfg, &ins);

    var samples_full: [6]u64 = undefined;
    var samples_nu: [6]u64 = undefined;
    for (0..3) |round| {
        samples_full[round * 2 + 0] = try timeSample(s, k_full, cfg, &ins);
        samples_nu[round * 2 + 0] = try timeSample(s, k_nu, cfg, &ins);
        samples_nu[round * 2 + 1] = try timeSample(s, k_nu, cfg, &ins);
        samples_full[round * 2 + 1] = try timeSample(s, k_full, cfg, &ins);
    }
    std.mem.sort(u64, &samples_full, {}, std.sort.asc(u64));
    std.mem.sort(u64, &samples_nu, {}, std.sort.asc(u64));
    const med_full = (samples_full[2] + samples_full[3]) / 2;
    const med_nu = (samples_nu[2] + samples_nu[3]) / 2;
    const winner = hc_d8_pick.decideWinner(med_full, med_nu);

    // 3. Persist to user/test pick.json when a cache path is active and PSO caps are known.
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (hc_d8_pick.resolveUserCachePath(&path_buf, test_cache_path)) |cache_path| {
        if (caps_now) |c| {
            if (hc_d8_metal.rawRegistryId()) |reg_id| {
                var id_buf: [128]u8 = undefined;
                if (formatHcD8PickId(&id_buf, hidden, r, gs, inj, dtype, rows_per)) |id_str| {
                    hc_d8_pick.recordPickToCache(cache_path, id_str, reg_id, hc_d8_device.current().generation, hcD8EngineDigest(), winner, c.full, c.nu, med_full, med_nu);
                } else |_| {}
            }
        }
    }
    return winner;
}

fn chooseHcFused8DVariantImpl(
    s: mlx.mlx_stream,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
    allow_live_probe: bool,
) !HcD8Variant {
    if (rows_per <= 1 or !hcFused8Eligible(4, hidden, r, 8, gs)) return .unroll_full;

    const pkey = HcD8PickKey{
        .cooler = mlx.engine.isStream(s),
        .h = hidden,
        .r = r,
        .gs = gs,
        .inj = inj,
        .dtype = dtype,
        .rows_per = rows_per,
    };
    const test_cache_path, const use_shipped_in_test = blk_snap: {
        _ = std.c.pthread_mutex_lock(&hc_d8_mu);
        defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
        if (hc_d8_forced_variant) |forced| return forced;
        for (hc_d8_picks) |entry_opt| {
            if (entry_opt) |entry| {
                if (std.meta.eql(entry.key, pkey) and (entry.authoritative or !allow_live_probe)) {
                    return entry.variant;
                }
            }
        }
        break :blk_snap .{ hc_d8_test_cache_path, hc_d8_use_shipped_in_test };
    };

    var caps: ?HcD8PsoCaps = null;
    var authoritative = true;
    const chosen: HcD8Variant = if (readHcD8Pick(s, hidden, r, gs, inj, dtype, rows_per, test_cache_path, use_shipped_in_test, &caps)) |cached| blk_cached: {
        if (pkey.cooler and caps == null) {
            if (hc_d8_core.sealed or hc_d8_core.dryNoPipeline() or hc_d8_stock.noting != null) return cached;
            authoritative = false;
        }
        break :blk_cached cached;
    } else if (caps != null and caps.?.full >= caps.?.nu)
        .unroll_full
    else if (!allow_live_probe) blk_static: {
        const fb = hc_d8_pick.staticFallback(caps);
        if (hc_d8_core.sealed or hc_d8_core.dryNoPipeline() or hc_d8_stock.noting != null) return fb;
        authoritative = false;
        break :blk_static fb;
    } else blk_probe: {
        if (!mlx.engine.isStream(s) or hc_d8_plan_api.planned() or hc_d8_stock.noting != null or hc_d8_core.sealed or hc_d8_core.dryOn() or hc_d8_core.dryNoPipeline()) {
            return hc_d8_pick.staticFallback(caps);
        }
        break :blk_probe try probeAndRecordHcD8Variant(s, hidden, r, gs, inj, dtype, rows_per, caps, test_cache_path);
    };

    {
        _ = std.c.pthread_mutex_lock(&hc_d8_mu);
        defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
        if (hc_d8_forced_variant) |forced| return forced;
        for (&hc_d8_picks) |*slot| {
            if (slot.*) |*existing| {
                if (std.meta.eql(existing.key, pkey)) {
                    if (!authoritative and existing.authoritative) return existing.variant;
                    const changed = existing.variant != chosen;
                    existing.variant = chosen;
                    existing.authoritative = authoritative;
                    if (changed) clearHcFusedSlotsLocked();
                    return chosen;
                }
            }
        }
        var stored = false;
        for (&hc_d8_picks) |*slot| {
            if (slot.* == null) {
                slot.* = .{ .key = pkey, .variant = chosen, .authoritative = authoritative };
                stored = true;
                break;
            }
        }
        if (!stored) {
            hc_d8_picks[hc_d8_pick_cursor % hc_d8_max_pick_slots] = .{ .key = pkey, .variant = chosen, .authoritative = authoritative };
            hc_d8_pick_cursor +%= 1;
        }
    }
    return chosen;
}

pub fn chooseHcFused8DVariant(
    s: mlx.mlx_stream,
    hidden: c_int,
    r: c_int,
    gs: c_int,
    inj: c_int,
    dtype: mlx.mlx_dtype,
    rows_per: c_int,
) !HcD8Variant {
    return chooseHcFused8DVariantImpl(s, hidden, r, gs, inj, dtype, rows_per, true);
}

const HcD8SettleShape = struct {
    r: c_int,
    gs: c_int,
    dt: mlx.mlx_dtype,
    inj: c_int,
};

fn collectHcD8SettleShape(
    xfm: *const Trunk,
    hc: c_int,
    hidden: c_int,
    hw: *const HcWeights,
    shapes: *[16]HcD8SettleShape,
    n_shapes: *usize,
) void {
    if (hw.down_w.ctx == null or hw.up_w.ctx == null or hw.norm_w.ctx == null or hw.down_s.ctx == null or hw.down_b.ctx == null or hw.up_s.ctx == null or hw.up_b.ctx == null) return;
    if (hw.inject != .absent and hw.inject_flat.ctx == null) return;
    const dsh = mlx.getShape(hw.down_w);
    if (dsh.len != 2) return;
    const r: c_int = dsh[0];
    const dqp = fusedQuant(xfm, hw) orelse return;
    const gs: c_int = @intCast(dqp.group_size);
    if (!hcFused8Eligible(hc, hidden, r, dqp.bits, gs)) return;
    const norm_dt = mlx.mlx_array_dtype(hw.norm_w);
    if (norm_dt != .bfloat16 and norm_dt != .float16) return;
    const item: HcD8SettleShape = .{
        .r = r,
        .gs = gs,
        .dt = norm_dt,
        .inj = @intFromBool(hw.inject_flat.ctx != null),
    };
    for (shapes[0..n_shapes.*]) |existing| {
        if (std.meta.eql(existing, item)) return;
    }
    if (n_shapes.* < shapes.len) {
        shapes[n_shapes.*] = item;
        n_shapes.* += 1;
    }
}

/// Settles per-device `sushi_hc_read_d8` vs `sushi_hc_read_d8_nu` across group widths `2..8`
/// before D97 plan recording / envelope restore so dry pipeline discovery and sealed live
/// execution always choose the identical pre-warmed Cooler pipeline (`latePipelines() == 0`).
pub fn settleHcFused8D(xfm: *Trunk) !void {
    if (!mlx.streamIsGpu(xfm.s) or !mlx.engine.isStream(xfm.s)) return;
    const hc: c_int = @intCast(xfm.config.hc_count);
    const hidden: c_int = @intCast(xfm.config.hidden_size);

    var shapes: [16]HcD8SettleShape = undefined;
    var n_shapes: usize = 0;
    if (xfm.moe_layers) |layers| {
        for (layers) |*lw| {
            if (lw.hc_attn) |*hw| collectHcD8SettleShape(xfm, hc, hidden, hw, &shapes, &n_shapes);
            if (lw.hc_mlp) |*hw| collectHcD8SettleShape(xfm, hc, hidden, hw, &shapes, &n_shapes);
        }
    }
    if (xfm.arch_state.qwen4.mixer) |*mx| {
        collectHcD8SettleShape(xfm, hc, hidden, mx, &shapes, &n_shapes);
    }
    if (xfm.arch_state.qwen4.mtp) |*mtp| {
        if (mtp.layer.hc_attn) |*hw| collectHcD8SettleShape(xfm, hc, hidden, hw, &shapes, &n_shapes);
        if (mtp.layer.hc_mlp) |*hw| collectHcD8SettleShape(xfm, hc, hidden, hw, &shapes, &n_shapes);
        collectHcD8SettleShape(xfm, hc, hidden, &mtp.mixer, &shapes, &n_shapes);
    }

    for (shapes[0..n_shapes]) |sh| {
        if (hcFused8U8NaxEligible(hc, hidden, sh.r, 8, sh.gs, sh.dt)) {
            try warmHcU8NaxCoolerPso(hidden, sh.r, sh.inj, sh.dt);
            if (hcD8NaxFits(sh.r, HC_FUSED_MAX_ROWS)) {
                _ = std.c.pthread_mutex_lock(&hc_d8_mu);
                defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
                if (hc_d8_forced_variant == null) continue;
            }
        }
        var chosen_by_rp: [HC_ROW_GROUP + 1]HcD8Variant = @splat(.unroll_full);
        var rows_per: c_int = 2;
        while (rows_per <= HC_ROW_GROUP) : (rows_per += 1) {
            chosen_by_rp[@intCast(rows_per)] = try chooseHcFused8DVariant(xfm.s, hidden, sh.r, sh.gs, sh.inj, sh.dt, rows_per);
        }
        var nrows: c_int = 2;
        while (nrows <= HC_FUSED_SIMD_MAX_ROWS) : (nrows += 1) {
            const groups = @divTrunc(nrows + HC_ROW_GROUP - 1, HC_ROW_GROUP);
            const rp = @divTrunc(nrows + groups - 1, groups);
            try warmHcD8CoolerPso(chosen_by_rp[@intCast(rp)], hidden, sh.r, sh.gs, sh.inj, sh.dt, rp, nrows);
        }
    }
}

/// Config sets built, for the slot test.
pub var hc_fused_cfg_builds: usize = 0;

/// Rows one D/U dispatch group carries (each lane holds four accumulators per row).
pub const HC_ROW_GROUP: c_int = 8;

/// One a side: an array belongs to the side that made it (1 the engine's, 0 MLX's).
var hc_fused_eps: @import("sushi_exl3").side_cache.SideCache(f32, 1) = .{};

pub fn prepareSharedCache(s: mlx.mlx_stream, eps: f32) !void {
    const side: u1 = @intFromBool(mlx.engine.isStream(s));
    if (hc_fused_eps.get(side, eps) != null) return;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    _ = try hc_fused_eps.put(side, eps, mlx.mlx_array_new_data(&eps, &[_]c_int{1}, 1, .float32));
}

pub var hc_fused_engaged = false;

pub const HcFusedOut = struct { mixed: mlx.mlx_array, inj: mlx.mlx_array, stream: mlx.mlx_array };

/// A deferred `hcWrite`: the next read's N kernel applies `stream + out*inj`
/// itself (one dispatch fewer per block). Handles are retained copies.
pub const HcPending = struct {
    out: mlx.mlx_array, // [B,S,hidden]
    inj: mlx.mlx_array, // [B,S,hc,1]
    pub fn deinit(self: *HcPending) void {
        _ = mlx.mlx_array_free(self.out);
        _ = mlx.mlx_array_free(self.inj);
    }
};

/// Fused decode-width hyper-connection read over `batch*seq` rows (1..
/// HC_FUSED_MAX_ROWS: decode, verify widths, batched slots — rows are
/// independent, tiled by 16 on NAX or grouped by HC_ROW_GROUP on SIMD).
/// `x` holds `batch*seq*hc*hidden` elements; `iw` is the row-major dense
/// `[hc*hidden, hc]` inject weight or null-ctx (mixer). With `pend`, the read
/// first applies that pending write and returns the written stream in
/// `.stream` (null-ctx otherwise). Returns `mixed [B,S,hidden]` +
/// `inj [B,S,hc,1]`, or null when the geometry/quant is outside the kernel
/// (caller keeps the chain).
pub const HC_FUSED_MAX_ROWS: c_int = 64;
pub const HC_FUSED_SIMD_MAX_ROWS: c_int = 32;

/// Above the SIMD ceiling both projections must also qualify for NAX.
pub inline fn hcFusedMaxRows(s: mlx.mlx_stream) c_int {
    if (!mlx.engine.isStream(s)) return qwen4_common.MLX_JOINED_MAX_ROWS;
    return if (hcNaxAvailable()) HC_FUSED_MAX_ROWS else HC_FUSED_SIMD_MAX_ROWS;
}

pub const HcPrepared = struct {
    // Mutable tensors stay explicit inputs so the cached graph can outlive a model.
    const Key = struct { width: c_int, eps: f32, hidden: c_int, lowrank: c_int, pending: bool, u8_nax: bool = false };
    key: Key = .{ .width = 0, .eps = 0, .hidden = 0, .lowrank = 0, .pending = false, .u8_nax = false },
    stream: mlx.mlx_stream = .{},
    closure: mlx.mlx_closure = .{},
    traces: usize = 0,
    stamp: u64 = 0,

    pub fn callback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
        const self: *HcPrepared = @ptrCast(@alignCast(payload.?));
        self.traces += 1;
        var arrays: [11]mlx.mlx_array = @splat(.{});
        defer for (arrays) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        const n: usize = if (self.key.pending) 11 else 9;
        for (arrays[0..n], 0..) |*v, i| {
            v.* = mlx.mlx_array_new();
            if (mlx.mlx_vector_array_get(v, input, i) != 0) return -1;
        }
        const pd: ?HcPending = if (self.key.pending) .{ .out = arrays[9], .inj = arrays[10] } else null;
        const result = (hcReadFused(self.stream, arrays[0], 1, self.key.width, arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], arrays[6], arrays[7], arrays[8], self.key.eps, 4, self.key.hidden, 8, 64, pd) catch return -1) orelse return -1;
        defer {
            _ = mlx.mlx_array_free(result.mixed);
            _ = mlx.mlx_array_free(result.inj);
            if (result.stream.ctx != null) _ = mlx.mlx_array_free(result.stream);
        }
        const outputs = [_]mlx.mlx_array{ result.mixed, result.inj, result.stream };
        res.* = mlx.mlx_vector_array_new_data(&outputs, if (self.key.pending) 3 else 2);
        return 0;
    }
};

pub var hc_prepared_entries: [16]HcPrepared = @splat(.{});

pub var hc_prepared_clock: u64 = 0;

pub fn hcReadPrepared(s: mlx.mlx_stream, x: mlx.mlx_array, w: HcWeights, width: c_int, eps: f32, pending: ?HcPending) !?HcFusedOut {
    return hcReadPreparedWidth(s, x, w, width, eps, pending, trunk.SINGLE_VERIFY_ROWS_MAX);
}

pub fn hcReadPreparedWidth(s: mlx.mlx_stream, x: mlx.mlx_array, w: HcWeights, width: c_int, eps: f32, pending: ?HcPending, max_width: c_int) !?HcFusedOut {
    // An MLX closure would leave the engine of our own; the caller's fallback is the closure's own body.
    if (!mlx.streamIsGpu(s) or mlx.engine.isStream(s) or !verifySharedHardware() or width < 2 or width > max_width) return null;
    // Derive geometry from `norm_w` `[4, hidden]` and packed 8-bit `down_w` `[R, hidden]`.
    const nw_shape = mlx.getShape(w.norm_w);
    if (nw_shape.len != 2 or nw_shape[0] != 4) return null;
    const hidden: c_int = nw_shape[1];
    if (hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) return null;
    const K: c_int = 4 * hidden;
    const dw_shape = mlx.getShape(w.down_w);
    if (dw_shape.len != 2) return null;
    const R: c_int = dw_shape[0];
    if (R < 64 or @rem(R, 64) != 0) return null;
    if (x.ctx == null or mlx.mlx_array_dtype(x) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(x), &.{ 1, width, K })) return null;
    const arrays = [_]mlx.mlx_array{ x, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, if (pending) |pd| pd.out else x, if (pending) |pd| pd.inj else x };
    const shapes = .{
        &[_]c_int{ 4, hidden },
        &[_]c_int{ R, hidden },
        &[_]c_int{ R, @divExact(K, 64) },
        &[_]c_int{ R, @divExact(K, 64) },
        &[_]c_int{ K, @divExact(R, 4) },
        &[_]c_int{ K, @divExact(R, 64) },
        &[_]c_int{ K, @divExact(R, 64) },
        &[_]c_int{ K, 4 },
    };
    inline for (shapes, 1..) |shape, i| {
        if (arrays[i].ctx == null or !std.mem.eql(c_int, mlx.getShape(arrays[i]), shape)) return null;
        if (mlx.mlx_array_dtype(arrays[i]) != (if (i == 2 or i == 5) mlx.mlx_dtype.uint32 else .bfloat16)) return null;
    }
    if (pending) |pd| {
        if (pd.out.ctx == null or pd.inj.ctx == null or mlx.mlx_array_dtype(pd.out) != .bfloat16 or mlx.mlx_array_dtype(pd.inj) != .bfloat16 or
            !std.mem.eql(c_int, mlx.getShape(pd.out), &.{ 1, width, hidden }) or !std.mem.eql(c_int, mlx.getShape(pd.inj), &.{ 1, width, 4, 1 })) return null;
    }
    const key = HcPrepared.Key{
        .width = width,
        .eps = eps,
        .hidden = hidden,
        .lowrank = R,
        .pending = pending != null,
        .u8_nax = hcFused8U8NaxEligible(4, hidden, R, 8, 64, .bfloat16),
    };
    var chosen: ?*HcPrepared = null;
    var victim = &hc_prepared_entries[0];
    for (&hc_prepared_entries) |*entry| {
        if (entry.closure.ctx != null and std.meta.eql(entry.key, key) and mlx.mlx_stream_equal(entry.stream, s)) {
            chosen = entry;
            break;
        }
        if (entry.stamp < victim.stamp) victim = entry;
    }
    const entry = chosen orelse blk: {
        if (victim.closure.ctx != null) _ = mlx.mlx_closure_free(victim.closure);
        if (victim.stream.ctx != null) _ = mlx.mlx_stream_free(victim.stream);
        victim.* = .{ .key = key };
        try mlx.check(mlx.mlx_stream_set(&victim.stream, s));
        const raw = mlx.mlx_closure_new_func_payload(&HcPrepared.callback, victim, null);
        defer _ = mlx.mlx_closure_free(raw);
        try mlx.check(mlx.mlx_compile(&victim.closure, raw, false));
        break :blk victim;
    };
    hc_prepared_clock +%= 1;
    entry.stamp = hc_prepared_clock;
    const input = mlx.mlx_vector_array_new_data(&arrays, if (pending != null) 11 else 9);
    defer _ = mlx.mlx_vector_array_free(input);
    var output = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(output);
    try mlx.check(mlx.mlx_closure_apply(&output, entry.closure, input));
    var result: HcFusedOut = .{ .mixed = .{}, .inj = .{}, .stream = .{} };
    errdefer inline for (.{ "mixed", "inj", "stream" }) |name| {
        if (@field(result, name).ctx != null) _ = mlx.mlx_array_free(@field(result, name));
    };
    inline for (.{ "mixed", "inj", "stream" }, 0..) |name, i| {
        if (i < 2 or pending != null) {
            @field(result, name) = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&@field(result, name), output, i));
        }
    }
    return result;
}

pub fn hcReadJoined(a: std.mem.Allocator, s: mlx.mlx_stream, inputs: []const mlx.mlx_array, w: HcWeights, width: c_int, eps: f32, pending: ?[]const HcPending) !?[]HcFusedOut {
    const max_rows = hcFusedMaxRows(s);
    if (inputs.len < 2 or inputs.len > @as(usize, @intCast(max_rows)) or width < 1) return null;
    var widths: [@intCast(HC_FUSED_MAX_ROWS)]c_int = @splat(width);
    return hcReadJoinedWidths(a, s, inputs, w, widths[0..inputs.len], eps, pending);
}

/// Variable-width joined hyper-connection read across `inputs[0..N]` (`widths[i] >= 1`,
/// `sum(widths) <= hcFusedMaxRows(s)`): runs ONE fused kernel over all slots (supporting mixed
/// plain `seq=1` + verify `seq=2..9` batches up to 64 rows on NAX Cooler) and slices each slot back.
pub fn hcReadJoinedWidths(a: std.mem.Allocator, s: mlx.mlx_stream, inputs: []const mlx.mlx_array, w: HcWeights, widths: []const c_int, eps: f32, pending: ?[]const HcPending) !?[]HcFusedOut {
    const max_rows = hcFusedMaxRows(s);
    if (!mlx.streamIsGpu(s) or !verifySharedHardware() or inputs.len < 2 or inputs.len != widths.len or inputs.len > @as(usize, @intCast(max_rows))) return null;
    if (w.inject_flat.ctx == null) return null;
    var total: c_int = 0;
    // Derive geometry from `norm_w` `[4, hidden]`.
    const nw_shape = mlx.getShape(w.norm_w);
    if (nw_shape.len != 2 or nw_shape[0] != 4) return null;
    const hidden: c_int = nw_shape[1];
    if (hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) return null;
    const K: c_int = 4 * hidden;
    for (inputs, widths) |input, width| {
        if (width < 1 or width > max_rows - total or input.ctx == null or mlx.mlx_array_dtype(input) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(input), &.{ 1, width, K })) return null;
        total += width;
    }
    if (pending) |values| {
        if (values.len != inputs.len) return null;
        for (values, widths) |p, width| {
            if (p.out.ctx == null or p.inj.ctx == null or mlx.mlx_array_dtype(p.out) != .bfloat16 or mlx.mlx_array_dtype(p.inj) != .bfloat16 or
                !std.mem.eql(c_int, mlx.getShape(p.out), &.{ 1, width, hidden }) or !std.mem.eql(c_int, mlx.getShape(p.inj), &.{ 1, width, 4, 1 })) return null;
        }
    }
    const Join = struct {
        fn array(st: mlx.mlx_stream, values: []const mlx.mlx_array) !mlx.mlx_array {
            const vec = mlx.mlx_vector_array_new_data(values.ptr, values.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, st));
            return out;
        }
    };
    const joined = try Join.array(s, inputs);
    defer _ = mlx.mlx_array_free(joined);
    var joined_pending: ?HcPending = null;
    defer if (joined_pending) |p| {
        _ = mlx.mlx_array_free(p.out);
        _ = mlx.mlx_array_free(p.inj);
    };
    if (pending) |values| {
        var outs: [@intCast(HC_FUSED_MAX_ROWS)]mlx.mlx_array = undefined;
        var injs: [@intCast(HC_FUSED_MAX_ROWS)]mlx.mlx_array = undefined;
        for (values, 0..) |p, i| {
            outs[i] = p.out;
            injs[i] = p.inj;
        }
        const out = try Join.array(s, outs[0..values.len]);
        errdefer _ = mlx.mlx_array_free(out);
        joined_pending = .{ .out = out, .inj = try Join.array(s, injs[0..values.len]) };
    }
    // On the engine of our own the prepared closure declines; the fused read takes every request's rows in one launch.
    const full = (try hcReadPreparedWidth(s, joined, w, total, eps, joined_pending, max_rows)) orelse
        (try hcReadFused(s, joined, 1, total, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, eps, 4, hidden, 8, 64, joined_pending)) orelse return null;
    defer inline for (.{ "mixed", "inj", "stream" }) |name| {
        if (@field(full, name).ctx != null) _ = mlx.mlx_array_free(@field(full, name));
    };
    const result = try a.alloc(HcFusedOut, inputs.len);
    @memset(result, .{ .mixed = .{}, .inj = .{}, .stream = .{} });
    errdefer {
        for (result) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
            if (@field(r, name).ctx != null) _ = mlx.mlx_array_free(@field(r, name));
        };
        a.free(result);
    }
    var off: c_int = 0;
    for (result, widths) |*r, width| {
        inline for (.{ "mixed", "inj", "stream" }) |name| {
            const value = @field(full, name);
            if (value.ctx != null) {
                const shape = mlx.getShape(value);
                var start: [4]c_int = @splat(0);
                var end: [4]c_int = @splat(1);
                @memcpy(end[0..shape.len], shape);
                start[1] = off;
                end[1] = off + width;
                @field(r, name) = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&@field(r, name), value, &start, shape.len, &end, shape.len, &[_]c_int{ 1, 1, 1, 1 }, shape.len, s));
            }
        }
        off += width;
    }
    return result;
}

pub fn hcReadFused(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    batch: c_int,
    seq: c_int,
    nw: mlx.mlx_array,
    dw: mlx.mlx_array,
    ds: mlx.mlx_array,
    db: mlx.mlx_array,
    uw: mlx.mlx_array,
    us: mlx.mlx_array,
    ub: mlx.mlx_array,
    iw: mlx.mlx_array,
    eps: f32,
    hc: c_int,
    hidden: c_int,
    bits: u32,
    group_size: u32,
    pend: ?HcPending,
) !?HcFusedOut {
    if (!mlx.streamIsGpu(s)) return null;
    if (bits != 2 and bits != 4 and bits != 8) return null;
    const rows = batch * seq;
    if (rows < 1 or rows > hcFusedMaxRows(s)) return null;
    const vpw: c_int = @intCast(32 / bits);
    if (@rem(@as(c_int, @intCast(group_size)), vpw) != 0) return null;
    if (ds.ctx == null or db.ctx == null or us.ctx == null or ub.ctx == null) return null;
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float16) return null;
    if (mlx.mlx_array_dtype(nw) != xd) return null;
    const K: c_int = hc * hidden;
    if (hc < 1 or hc > 8 or hidden < 8 or @rem(hidden, 8) != 0 or @rem(hidden, vpw) != 0) return null;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(rows * K)) or mlx.mlx_array_size(nw) != @as(usize, @intCast(K))) return null;
    const dsh = mlx.getShape(dw);
    const ush = mlx.getShape(uw);
    if (dsh.len != 2 or ush.len != 2) return null;
    const R: c_int = dsh[0];
    if (dsh[1] * vpw != K) return null;
    if (ush[0] != K or ush[1] * vpw != R) return null;
    const gsi: c_int = @intCast(group_size);
    if (@rem(K, gsi) != 0 or @rem(R, gsi) != 0) return null;
    // N: 256 threads per stream (`xv[16]` caps hidden <= 4096); D: 8 simdgroups × 32 lanes (`pw[16]` caps dsh[1] <= 4096).
    if (@rem(hidden, 256) != 0 or hidden > 4096 or @rem(dsh[1], 256) != 0 or dsh[1] > 4096 or @rem(R, vpw) != 0) return null;
    const inj: c_int = @intFromBool(iw.ctx != null);
    const wr: c_int = @intFromBool(pend != null);
    if (pend) |pd| {
        if (mlx.mlx_array_dtype(pd.out) != xd or mlx.mlx_array_dtype(pd.inj) != xd) return null;
        if (mlx.mlx_array_size(pd.out) != @as(usize, @intCast(rows * hidden)) or mlx.mlx_array_size(pd.inj) != @as(usize, @intCast(rows * hc))) return null;
    }
    if (inj == 1) {
        if (mlx.mlx_array_dtype(iw) != xd) return null;
        const ish = mlx.getShape(iw);
        if (ish.len != 2 or ish[0] != K or ish[1] != hc) return null;
    }

    const is_cooler = mlx.engine.isStream(s);
    const side: u1 = @intFromBool(is_cooler);
    const fast8 = hcFused8Eligible(hc, hidden, R, bits, gsi);
    const use_u8_nax = fast8 and hcFused8U8NaxEligible(hc, hidden, R, bits, gsi, xd);
    const d8_nax_eligible = use_u8_nax and is_cooler and hcD8NaxFits(R, rows);
    const groups = @divTrunc(rows + HC_ROW_GROUP - 1, HC_ROW_GROUP);
    const rows_per = @divTrunc(rows + groups - 1, groups);
    const slot = &hc_fused_slots[side][@intCast(rows)][@intCast(inj)][@intCast(wr)];
    const active_slot: HcFusedSlot = blk_slot: {
        var use_d8_nax = false;
        {
            _ = std.c.pthread_mutex_lock(&hc_d8_mu);
            defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
            use_d8_nax = d8_nax_eligible and hc_d8_forced_variant == null;
            if (rows > HC_FUSED_SIMD_MAX_ROWS and !use_d8_nax) return null;
            const hit_key = HcFusedKey{ .cooler = is_cooler, .hc = hc, .h = hidden, .r = R, .inj = inj, .wr = wr, .bits = bits, .gs = group_size, .dtype = xd, .rows = rows, .u8_nax = use_u8_nax, .d8_nax = use_d8_nax };
            if (slot.*) |existing| {
                if (std.meta.eql(existing.key, hit_key)) break :blk_slot existing;
            }
        }
        var d8_variant: HcD8Variant = if (fast8 and !use_d8_nax)
            try chooseHcFused8DVariantImpl(s, hidden, R, gsi, inj, xd, rows_per, false)
        else
            .unroll_full;

        _ = std.c.pthread_mutex_lock(&hc_d8_mu);
        defer _ = std.c.pthread_mutex_unlock(&hc_d8_mu);
        use_d8_nax = d8_nax_eligible and hc_d8_forced_variant == null;
        if (rows > HC_FUSED_SIMD_MAX_ROWS and !use_d8_nax) return null;
        const key = HcFusedKey{ .cooler = is_cooler, .hc = hc, .h = hidden, .r = R, .inj = inj, .wr = wr, .bits = bits, .gs = group_size, .dtype = xd, .rows = rows, .u8_nax = use_u8_nax, .d8_nax = use_d8_nax };
        if (fast8 and !use_d8_nax and rows_per > 1) {
            if (hc_d8_forced_variant) |forced| {
                d8_variant = forced;
            } else {
                const pkey = HcD8PickKey{ .cooler = is_cooler, .h = hidden, .r = R, .gs = gsi, .inj = inj, .dtype = xd, .rows_per = rows_per };
                for (hc_d8_picks) |entry_opt| {
                    if (entry_opt) |entry| {
                        if (std.meta.eql(entry.key, pkey)) {
                            d8_variant = entry.variant;
                            break;
                        }
                    }
                }
            }
        }
        if (slot.*) |existing| {
            if (std.meta.eql(existing.key, key)) break :blk_slot existing;
            for (existing.cfgs) |cfg| {
                if (cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            }
            slot.* = null;
        }
        const k_shape = [_]c_int{rows * K};
        const hc_shape = [_]c_int{rows * hc};
        const xs_shape = [_]c_int{if (wr == 1) rows * K else 1};
        const act_shape = [_]c_int{rows * R};
        const mixed_shape = [_]c_int{rows * hidden};
        if (fast8) {
            const nip_blks = @divExact(hidden, 32);
            const ipart_shape = [_]c_int{if (inj == 1) rows * nip_blks * 4 else 1};
            const inj_shape = [_]c_int{if (inj == 1) rows * 4 else 1};

            const cn = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cn);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cn, &k_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cn, &xs_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cn, 128 * 4, rows, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cn, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cn, "T", xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "H", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "WR", wr));

            const cd = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cd);
            if (use_d8_nax) {
                const dpart_shape = [_]c_int{rows * 4 * R};
                const cnt_shape = [_]c_int{mlx.engine.counter_page_words};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &act_shape, 1, xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &ipart_shape, 1, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &dpart_shape, 1, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &cnt_shape, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cd, 256 * @divExact(R, 16), 4, @divTrunc(rows + 15, 16)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cd, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cd, "T", xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "H", hidden));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "R", R));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "INJ", inj));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &act_shape, 1, xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &ipart_shape, 1, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cd, 128, if (rows == 1) @divExact(R, 2) else R, groups));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cd, 128, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cd, "T", xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "GS", gsi));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "H", hidden));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "R", R));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "INJ", inj));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "ROWS", rows_per));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "NROWS", rows));
            }

            const cu = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cu);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cu, &mixed_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cu, &inj_shape, 1, xd));
            if (use_u8_nax) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cu, 128 * @divExact(hidden, 16), @divTrunc(rows + 15, 16), 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cu, 128, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cu, "T", xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "H", hidden));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "R", R));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "INJ", inj));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cu, 32, @divExact(hidden, 4), groups));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cu, 32, 4, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cu, "T", xd));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "GS", gsi));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "H", hidden));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "R", R));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "INJ", inj));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "ROWS", rows_per));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "NROWS", rows));
            }

            slot.* = .{ .key = key, .cfgs = .{ cn, cd, cu }, .d8_variant = d8_variant };
        } else {
            const cn = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cn);
            const hchc_shape = [_]c_int{rows * hc * hc};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cn, &k_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cn, &hchc_shape, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cn, &xs_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cn, 256 * hc, rows, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cn, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cn, "T", xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "H", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "INJ", inj));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cn, "WR", wr));
            const cd = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cd);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &act_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cd, &hc_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cd, 256, R + inj * hc, groups));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cd, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cd, "T", xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "GS", gsi));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "BITS", @intCast(bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "H", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "R", R));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "ROWS", rows_per));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cd, "NROWS", rows));
            const cu = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cu);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cu, &mixed_shape, 1, xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cu, 32, hidden, groups));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cu, 32, 8, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cu, "T", xd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "GS", gsi));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "BITS", @intCast(bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "HC", hc));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "H", hidden));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "R", R));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "ROWS", rows_per));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cu, "NROWS", rows));
            slot.* = .{ .key = key, .cfgs = .{ cn, cd, cu } };
        }
        hc_fused_cfg_builds += 1;
        break :blk_slot slot.*.?;
    };
    const cfgs = active_slot.cfgs;
    const eps_arr = hc_fused_eps.get(side, eps) orelse blk: {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        break :blk try hc_fused_eps.put(side, eps, mlx.mlx_array_new_data(&eps, &[_]c_int{1}, 1, .float32));
    };

    const applyK = struct {
        fn f(st: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, n_out: usize, outs: []mlx.mlx_array) !void {
            const vec = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var res = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(res);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&res, kern, vec, cfg, st));
            if (mlx.mlx_vector_array_size(res) != n_out) return error.MetalKernelBadOutputCount;
            var got: usize = 0;
            errdefer {
                for (outs[0..got]) |a| _ = mlx.mlx_array_free(a);
            }
            for (0..n_out) |i| {
                outs[i] = mlx.mlx_array_new();
                got = i + 1;
                try mlx.check(mlx.mlx_vector_array_get(&outs[i], res, i));
            }
        }
    }.f;

    const applyKCounted = struct {
        fn f(st: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, n_out: usize, outs: []mlx.mlx_array) !void {
            const vec = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var res = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(res);
            const rc = mlx.kernelApplyCounted(&res, kern, vec, cfg, st) orelse return error.MetalKernelCompileFailed;
            try mlx.check(rc);
            if (mlx.mlx_vector_array_size(res) != n_out) return error.MetalKernelBadOutputCount;
            var got: usize = 0;
            errdefer {
                for (outs[0..got]) |a| _ = mlx.mlx_array_free(a);
            }
            for (0..n_out) |i| {
                outs[i] = mlx.mlx_array_new();
                got = i + 1;
                try mlx.check(mlx.mlx_vector_array_get(&outs[i], res, i));
            }
        }
    }.f;

    const wo = if (pend) |pd| pd.out else nw;
    const wi = if (pend) |pd| pd.inj else nw;
    const iw_in = if (inj == 1) iw else nw;

    var stream_out: mlx.mlx_array = .{ .ctx = null };
    errdefer if (stream_out.ctx != null) {
        _ = mlx.mlx_array_free(stream_out);
    };
    var mixed_flat: mlx.mlx_array = .{ .ctx = null };
    defer if (mixed_flat.ctx != null) {
        _ = mlx.mlx_array_free(mixed_flat);
    };
    var inj_flat: mlx.mlx_array = .{ .ctx = null };
    defer if (inj_flat.ctx != null) {
        _ = mlx.mlx_array_free(inj_flat);
    };

    if (fast8) {
        var n_out: [2]mlx.mlx_array = undefined;
        try applyK(s, try getHcFused8Kernel(0), cfgs[0], &.{ x, nw, eps_arr, wo, wi }, 2, &n_out);
        const xn = n_out[0];
        defer _ = mlx.mlx_array_free(xn);
        stream_out = n_out[1];
        if (wr == 0) {
            _ = mlx.mlx_array_free(stream_out);
            stream_out = .{ .ctx = null };
        } else {
            const xsh = mlx.getShape(x);
            var shaped = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(shaped);
            try mlx.check(mlx.mlx_reshape(&shaped, stream_out, xsh.ptr, @intCast(xsh.len), s));
            _ = mlx.mlx_array_free(stream_out);
            stream_out = shaped;
        }
        var act: mlx.mlx_array = .{ .ctx = null };
        defer if (act.ctx != null) {
            _ = mlx.mlx_array_free(act);
        };
        var ipart: mlx.mlx_array = .{ .ctx = null };
        defer if (ipart.ctx != null) {
            _ = mlx.mlx_array_free(ipart);
        };
        if (active_slot.key.d8_nax) {
            var d_out: [4]mlx.mlx_array = undefined;
            try applyKCounted(s, try getHcFused8DNaxKernel(), cfgs[1], &.{ xn, dw, ds, db, iw_in }, 4, &d_out);
            act = d_out[0];
            ipart = d_out[1];
            _ = mlx.mlx_array_free(d_out[2]);
            _ = mlx.mlx_array_free(d_out[3]);
        } else {
            var d_out: [2]mlx.mlx_array = undefined;
            try applyK(s, try getHcFused8DKernel(active_slot.d8_variant), cfgs[1], &.{ xn, dw, ds, db, iw_in }, 2, &d_out);
            act = d_out[0];
            ipart = d_out[1];
        }
        var u_out: [2]mlx.mlx_array = undefined;
        const u_kern = if (active_slot.key.u8_nax) try getHcFused8UNaxKernel() else try getHcFused8Kernel(2);
        try applyK(s, u_kern, cfgs[2], &.{ xn, act, uw, us, ub, ipart }, 2, &u_out);
        mixed_flat = u_out[0];
        inj_flat = u_out[1];
    } else {
        var n_out: [3]mlx.mlx_array = undefined;
        try applyK(s, try getHcFusedKernel(0), cfgs[0], &.{ x, nw, iw_in, eps_arr, wo, wi }, 3, &n_out);
        const xn = n_out[0];
        defer _ = mlx.mlx_array_free(xn);
        const ipart = n_out[1];
        defer _ = mlx.mlx_array_free(ipart);
        stream_out = n_out[2];
        if (wr == 0) {
            _ = mlx.mlx_array_free(stream_out);
            stream_out = .{ .ctx = null };
        } else {
            const xsh = mlx.getShape(x);
            var shaped = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(shaped);
            try mlx.check(mlx.mlx_reshape(&shaped, stream_out, xsh.ptr, @intCast(xsh.len), s));
            _ = mlx.mlx_array_free(stream_out);
            stream_out = shaped;
        }
        var d_out: [2]mlx.mlx_array = undefined;
        try applyK(s, try getHcFusedKernel(1), cfgs[1], &.{ xn, dw, ds, db, ipart }, 2, &d_out);
        const act = d_out[0];
        defer _ = mlx.mlx_array_free(act);
        inj_flat = d_out[1];
        var u_out: [1]mlx.mlx_array = undefined;
        try applyK(s, try getHcFusedKernel(2), cfgs[2], &.{ xn, act, uw, us, ub }, 1, &u_out);
        mixed_flat = u_out[0];
    }

    const mshape = [_]c_int{ batch, seq, hidden };
    var mixed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mixed);
    try mlx.check(mlx.mlx_reshape(&mixed, mixed_flat, &mshape, 3, s));
    var inj_out = mlx.mlx_array{ .ctx = null };
    if (inj == 1) {
        const ishape = [_]c_int{ batch, seq, hc, 1 };
        inj_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(inj_out);
        try mlx.check(mlx.mlx_reshape(&inj_out, inj_flat, &ishape, 4, s));
    }
    if (!hc_fused_engaged) {
        hc_fused_engaged = true;
        log.info("[qwen4] fused hyper-connection read engaged: hc={d} hidden={d} lowrank={d} {d}-bit g{d}\n", .{ hc, hidden, R, bits, group_size });
    }
    return .{ .mixed = mixed, .inj = inj_out, .stream = stream_out };
}

pub fn fillPleSpecTokens(entry: *SSMCacheEntry, prev: []const u32, ids: []const u32) void {
    const ctx_len = prev.len;
    for (0..ctx_len) |i| entry.spec_ple_tokens[i] = prev[i];
    for (ids, 0..) |id, j| entry.spec_ple_tokens[ctx_len + j] = id;
}

pub const PlePending = struct {
    emb: mlx.mlx_array,
    token_ids: mlx.mlx_array,
    entry: *SSMCacheEntry,
    layer: usize,
    seq_len: c_int,
    /// Whether the gather owes `entry.spec_ple_tokens` the verify history.
    /// Decided (and `spec_ple_len` claimed) at BUILD time: the PLE layer's own
    /// conv capture, later in the same forward, keys on `spec_ple_len` while
    /// this gather has not run yet, and `spec_capture_ssm` is already back to
    /// false by the time the flush happens.
    capture: bool,
};

/// Advance a PLE entry's (ngram_size-1)-token history past `ids`.
pub fn advancePlePrev(entry: *SSMCacheEntry, prev: [8]u32, ids: []const u32, ctx_len: usize) void {
    const n = ids.len;
    const tail_from: usize = if (n >= ctx_len) n - ctx_len else 0;
    var k: usize = 0;
    if (n < ctx_len) {
        // Shift the old history left and append everything.
        for (0..ctx_len - n) |i| entry.ple_prev[i] = prev[n + i];
        k = ctx_len - n;
    }
    for (tail_from..n) |i| {
        entry.ple_prev[k] = ids[i];
        k += 1;
    }
    entry.ple_prev_valid = true;
}

/// Fill the leaf a `ple_defer` forward was built on: the token ids are
/// read NOW (this is the one host sync of a pipelined qwen4 step), the
/// rows gathered straight into the leaf's buffer, and the per-entry
/// n-gram history advanced. No-op without a pending leaf.
pub fn flushDeferredPle(self: *Trunk, ctx: *ForwardCtx) !void {
    const p = ctx.arch_ctx.qwen4.ple_pending orelse return;
    const dst = mlx.mlx_array_data_bfloat16(p.emb) orelse return error.PleLeafUnreadable;
    const out: [*]u16 = @constCast(dst);
    try pleGatherBf16(self, ctx, p.token_ids, p.entry, p.layer, p.seq_len, out[0..mlx.mlx_array_size(p.emb)], p.capture);
    ctx.arch_ctx.qwen4.ple_pending = null;
    _ = mlx.mlx_array_free(p.emb);
    _ = mlx.mlx_array_free(p.token_ids);
}

/// Fill every pending deferred-PLE leaf of a group in ONE pass. The caller retains
/// rollback state until the whole round succeeds.
pub fn flushDeferredPleGroup(self: *Trunk, ctxs: []const *ForwardCtx) !void {
    var ids: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (ids[0..n]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (ctxs.len > ids.len) return error.PleGroupTooWide;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (ctxs) |ctx| {
        const p = ctx.arch_ctx.qwen4.ple_pending orelse continue;
        ids[n] = try plePrepareIds(self, p.token_ids);
        _ = mlx.mlx_vector_array_append_value(vec, ids[n]);
        n += 1;
    }
    if (n == 0) return;
    var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    try mlx.check(mlx.mlx_eval(vec));
    self.spec.verify_laps.ple_sync_ns = sync_lap.read();
    kv_cache.deferred_ple_group_syncs += 1;
    var k: usize = 0;
    for (ctxs) |ctx| {
        const p = ctx.arch_ctx.qwen4.ple_pending orelse continue;
        const dst = mlx.mlx_array_data_bfloat16(p.emb) orelse return error.PleLeafUnreadable;
        const out: [*]u16 = @constCast(dst);
        try pleFillFromIds(self, ctx, ids[k], p.entry, p.layer, p.seq_len, out[0..mlx.mlx_array_size(p.emb)], p.capture);
        k += 1;
        ctx.arch_ctx.qwen4.ple_pending = null;
        _ = mlx.mlx_array_free(p.emb);
        _ = mlx.mlx_array_free(p.token_ids);
        if (@import("builtin").is_test) {
            if (kv_cache.verify_fail_after_flush == k) return error.InjectedGroupFlushFailure;
        }
    }
}

/// Drop a pending leaf without filling it (the forward that built on it
/// is being abandoned). The spec-PLE slot the build claimed is released
/// too — no gather ever filled its tokens.
pub fn discardDeferredPle(_: *Trunk, ctx: *ForwardCtx) void {
    const p = ctx.arch_ctx.qwen4.ple_pending orelse return;
    ctx.arch_ctx.qwen4.ple_pending = null;
    p.entry.spec_ple_len = 0;
    if (ctx.batch_slots) |slots| {
        for (slots) |sc| sc.ssm_entries.?[p.layer].spec_ple_len = 0;
    }
    _ = mlx.mlx_array_free(p.emb);
    _ = mlx.mlx_array_free(p.token_ids);
}

/// The host side of the n-gram PLE embedding: token ids → hashed rows →
/// gathered + bf16-packed into `pk` (`[n][emb_dim]`), advancing the
/// entry's n-gram history. `capture` comes from `pleClaimSpecCapture` at
/// BUILD time (never re-read off `spec_capture_ssm`, which a deferred
/// flush sees already cleared).
pub fn pleGatherBf16(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, pk: []u16, capture: bool) !void {
    const ids_c = try plePrepareIds(self, token_ids);
    defer _ = mlx.mlx_array_free(ids_c);
    var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    // On the engine, wait only on the pass that wrote `ids_c`: `mlx_array_eval` also runs
    // `evalPoint()`, which drains the entire open pass (Layer 0) whenever the arena is active.
    // For SSD-backed PLE tables, submit open Layer-0 ops first so GPU executes Layer 0 in parallel
    // with SSD PLE reads; for RAM-backed tables (mmap/inline), keep Layer 0 open without an extra handover.
    const unmapped_ple = if (self.arch_state.qwen4.model) |st| !st.table.isRamBacked() else false;
    if (mlx.engine.isStream(self.s) and mlx.engine.isOurs(ids_c)) {
        if (hc_d8_plan_api.session.mode != .dry and unmapped_ple and mlx.engine.openDispatches() > 0) {
            try mlx.engine.submit();
        }
        try mlx.engine.waitWritten(ids_c);
    } else {
        try mlx.check(mlx.mlx_array_eval(ids_c));
    }
    self.spec.verify_laps.ple_sync_ns = sync_lap.read();
    return pleFillFromIds(self, ctx, ids_c, entry, layer, seq_len, pk, capture);
}

/// The gather ids as one contiguous int32 array, still LAZY: a group evaluates every
/// row's ids together so the flush costs ONE host sync, not one per row.
/// On the engine, hands the pass that writes `token_ids` (a sampled token) to the GPU before a forward encodes on it:
/// the PLE's host read of the ids then waits for that pass alone, as MLX waits for the sample's graph alone.
pub fn handOverIdsWriter(s: mlx.mlx_stream, token_ids: mlx.mlx_array) !void {
    if (!mlx.engine.isStream(s)) return;
    var ready = false;
    try mlx.check(mlx._mlx_array_is_available(&ready, token_ids));
    if (!ready) try mlx.engine.submit();
}

/// Batched counterpart to `handOverIdsWriter`: hands the pass writing any not-yet-ready
/// row's token IDs (e.g. `concat(t1, drafts)` after `mtp_draft`) to the GPU BEFORE Layer 0
/// encodes on top of it, so Layer 1's `waitWritten` wakes as soon as token IDs are ready
/// while Layer 0 runs on the GPU in parallel with SSD PLE reads.
pub fn handOverIdsWriterBatch(s: mlx.mlx_stream, token_rows: []const mlx.mlx_array) !void {
    if (!mlx.engine.isStream(s)) return;
    for (token_rows) |tok| {
        var ready = false;
        try mlx.check(mlx._mlx_array_is_available(&ready, tok));
        if (!ready) {
            try mlx.engine.submit();
            return;
        }
    }
}

/// Non-blocking async PLE warm for known tokens (`t1` + any prompt-lookup drafts) right after
/// GPU `mtp_draft` launches, overlapping their SSD `pread`s behind the 4-7 ms MTP draft pass.
pub fn warmDraftPle(self: *Trunk, ctxs: []const *ForwardCtx, tokens: []const []const u32) void {
    if (ctxs.len == 0 or ctxs.len != tokens.len or hc_d8_plan_api.session.mode == .dry) return;
    const st = self.arch_state.qwen4.model orelse return;
    if (st.table.bits != 16 or st.table.isRamBacked() or st.table.warm_rows == null) return;
    const qwen4_exp = @import("qwen4_exp.zig");
    if (st.hash.ngram_size < 2 or st.hash.ngram_size > qwen4_exp.MAX_NGRAM_SIZE) return;
    if (st.hash.n_heads == 0 or st.hash.n_heads > qwen4_exp.MAX_HEADS) return;
    if (st.hash.heads_per_ngram == 0 or st.hash.n_heads != (st.hash.ngram_size - 1) * st.hash.heads_per_ngram) return;
    const ml = self.moe_layers orelse return;
    var ple_layer: ?usize = null;
    for (ml, 0..) |lw, li| {
        if (lw.ple != null) {
            ple_layer = li;
            break;
        }
    }
    const li = ple_layer orelse return;
    const nh: usize = st.hash.n_heads;
    const ctx_len: usize = st.hash.ngram_size - 1;
    var warm_ids: [qwen4_exp.NgramTable.MAX_WARM_ROWS]i64 = undefined;
    var n_warm: usize = 0;
    for (ctxs, tokens) |ctx, toks| {
        if (toks.len == 0 or ctx.arch_ctx.qwen4.skip_ple) continue;
        const entries = ctx.ssm_entries orelse continue;
        if (li >= entries.len) continue;
        const entry = &entries[li];
        var prev: [8]u32 = @splat(st.hash.eos);
        if (entry.ple_prev_valid) prev = entry.ple_prev;
        const avail_toks = (warm_ids.len - n_warm) / nh;
        if (avail_toks == 0) break;
        const take = @min(toks.len, avail_toks);
        st.hash.rowIds(prev[0..ctx_len], toks[0..take], warm_ids[n_warm..][0 .. take * nh]);
        n_warm += take * nh;
    }
    if (n_warm > 0) _ = st.table.warmRowsAsync(warm_ids[0..n_warm]);
}

pub fn plePrepareIds(self: *Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    var ids_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_i32);
    try mlx.check(mlx.mlx_astype(&ids_i32, token_ids, .int32, self.s));
    var ids_c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ids_c);
    try mlx.check(mlx.mlx_contiguous(&ids_c, ids_i32, false, self.s));
    return ids_c;
}

/// Host-only half of the gather: `ids_c` must already be evaluated. Everything that
/// MOVES state (the spec token slot, the n-gram history) happens here.
pub fn pleFillFromIds(self: *Trunk, ctx: *ForwardCtx, ids_c: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, pk: []u16, capture: bool) !void {
    const st = self.arch_state.qwen4.model.?;
    const ctx_len: usize = st.hash.ngram_size - 1;
    const n: usize = mlx.mlx_array_size(ids_c);
    var ids_stack: [16]u32 = undefined;
    const ids_heap = n > ids_stack.len;
    const ids = if (ids_heap) try self.allocator.alloc(u32, n) else ids_stack[0..n];
    defer if (ids_heap) self.allocator.free(ids);
    const vocab_bound: ?u32 = if (self.config.vocab_size > 0) @intCast(self.config.vocab_size) else null;
    const src = try mlx.hostResult(i32, ids_c, vocab_bound);
    for (0..n) |i| ids[i] = @intCast(src[i]);
    const nh = st.hash.n_heads;
    var rows_stack: [16 * @import("qwen4_exp.zig").MAX_HEADS]i64 = undefined;
    const rows_heap = n * nh > rows_stack.len;
    const rows = if (rows_heap) try self.allocator.alloc(i64, n * nh) else rows_stack[0 .. n * nh];
    defer if (rows_heap) self.allocator.free(rows);
    if (ctx.batch_slots) |slots| {
        const S: usize = @intCast(seq_len);
        std.debug.assert(n == slots.len * S);
        for (slots, 0..) |sc, i| {
            const e = &sc.ssm_entries.?[layer];
            std.debug.assert(e.ple_prev_valid); // batchedGdnReady
            const prev = e.ple_prev;
            const ids_i = ids[i * S .. (i + 1) * S];
            if (capture) {
                std.debug.assert(ctx_len + S <= e.spec_ple_tokens.len);
                fillPleSpecTokens(e, prev[0..ctx_len], ids_i);
                e.spec_ple_len = @intCast(ctx_len + S);
            } else e.spec_ple_len = 0;
            st.hash.rowIds(prev[0..ctx_len], ids_i, rows[i * S * nh ..][0 .. S * nh]);
            advancePlePrev(e, prev, ids_i, ctx_len);
        }
    } else {
        var prev: [8]u32 = @splat(st.hash.eos);
        if (entry.ple_prev_valid) prev = entry.ple_prev;
        if (capture) {
            std.debug.assert(ctx_len + n <= entry.spec_ple_tokens.len);
            fillPleSpecTokens(entry, prev[0..ctx_len], ids);
            entry.spec_ple_len = @intCast(ctx_len + n);
        } else entry.spec_ple_len = 0;
        st.hash.rowIds(prev[0..ctx_len], ids, rows);
        advancePlePrev(entry, prev, ids, ctx_len);
    }
    const emb_dim: usize = st.table.dim * nh;
    const raw_bf16 = st.table.bits == 16;
    const direct_quant_bf16 = st.table.bf16 == null and st.table.bits < 16;
    const need_host = !raw_bf16 and !direct_quant_bf16;
    const host: []f32 = if (need_host) try self.allocator.alloc(f32, n * emb_dim) else &.{};
    defer if (need_host) self.allocator.free(host);
    var gclk: ProfClock = if (diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) ProfClock.init() else undefined;
    if (raw_bf16) {
        try st.table.gatherBf16Checked(self.allocator, rows, pk);
    } else if (direct_quant_bf16) {
        try st.table.gatherQuantToBf16Checked(rows, pk);
    } else {
        try st.table.gatherChecked(rows, host);
    }
    if (diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) log.info("[qwen4-prof] ple gather S={d}: {d:.2} ms\n", .{ seq_len, @as(f64, @floatFromInt(gclk.lap())) / 1e6 });
    if (need_host) {
        f32SliceToBf16Rne(host, pk);
    }
}

/// Converts `src` float32 values to round-to-nearest-even BF16 words in `dst` using 8-lane SIMD.
fn f32SliceToBf16Rne(src: []const f32, dst: []u16) void {
    std.debug.assert(dst.len == src.len);
    const V8u32 = @Vector(8, u32);
    const V8u16 = @Vector(8, u16);
    const shift16: @Vector(8, u5) = @splat(16);
    const bias: V8u32 = @splat(0x7FFF);
    const ones: V8u32 = @splat(1);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const u: V8u32 = @bitCast(src[i..][0..8].*);
        const rounded = u +% bias +% ((u >> shift16) & ones);
        dst[i..][0..8].* = @as(V8u16, @intCast(rounded >> shift16));
    }
    while (i < src.len) : (i += 1) {
        const u: u32 = @bitCast(src[i]);
        const rounded = u +% 0x7FFF +% ((u >> 16) & 1);
        dst[i] = @intCast(rounded >> 16);
    }
}

test "f32SliceToBf16Rne: SIMD matches scalar across lengths, lanes, and IEEE-754 edge cases" {
    const t = std.testing;
    const scalar = struct {
        fn run(v: f32) u16 {
            const u: u32 = @bitCast(v);
            const rounded = u +% 0x7FFF +% ((u >> 16) & 1);
            return @intCast(rounded >> 16);
        }
    }.run;

    const edges = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x3F80_8000, // exact midpoint -> even (0x3F80)
        0x3F81_8000, // exact midpoint -> even (0x3F82)
        0x3F80_8001, // just above midpoint -> round up (0x3F81)
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x7FC0_0000, // qNaN
        0x7FFF_FFFF, // max NaN payload (wrapping u32 add)
        0xFFFF_FFFF, // max negative NaN payload (wrapping u32 add)
        0x0000_0001, // min positive subnormal
        0x7F7F_FFFF, // max finite f32 -> rounds to +Inf
    };
    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 37 };
    var prng = std.Random.DefaultPrng.init(0xBF16_1234);
    const rnd = prng.random();

    for (lengths) |len| {
        const src = try t.allocator.alloc(f32, len);
        defer t.allocator.free(src);
        const got = try t.allocator.alloc(u16, len);
        defer t.allocator.free(got);
        for (src, 0..) |*x, i| {
            x.* = if (i < edges.len) @bitCast(edges[i]) else (rnd.float(f32) - 0.5) * 1000.0;
        }
        f32SliceToBf16Rne(src, got);
        for (src, got) |v, g| try t.expectEqual(scalar(v), g);
    }

    // Exercise every edge pattern at every SIMD lane offset 0..7.
    for (edges) |bits| {
        for (0..8) |lane| {
            var src: [16]f32 = @splat(1.25);
            src[lane] = @bitCast(bits);
            src[8 + lane] = @bitCast(bits);
            var got: [16]u16 = undefined;
            f32SliceToBf16Rne(&src, &got);
            for (src, got) |v, g| try t.expectEqual(scalar(v), g);
        }
    }
}

test "pleClaimSpecCapture: two S>1 entries keep their own prev ++ ids" {
    const t = std.testing;
    var a: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    var b: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    const ctx_len: usize = 2;
    const ids_a = [_]u32{ 11, 12, 13, 14 };
    const ids_b = [_]u32{ 21, 22, 23, 24 };
    const prev_a = [_]u32{ 1, 2 };
    const prev_b = [_]u32{ 8, 9 };
    try t.expect(claimPleSpecCapture(&a, ids_a.len, ctx_len, true));
    try t.expect(claimPleSpecCapture(&b, ids_b.len, ctx_len, true));
    try t.expectEqual(@as(u32, @intCast(ctx_len + ids_a.len)), a.spec_ple_len);
    try t.expectEqual(@as(u32, @intCast(ctx_len + ids_b.len)), b.spec_ple_len);
    fillPleSpecTokens(&a, &prev_a, &ids_a);
    fillPleSpecTokens(&b, &prev_b, &ids_b);
    try t.expectEqualSlices(u32, &.{ 1, 2, 11, 12, 13, 14 }, a.spec_ple_tokens[0..a.spec_ple_len]);
    try t.expectEqualSlices(u32, &.{ 8, 9, 21, 22, 23, 24 }, b.spec_ple_tokens[0..b.spec_ple_len]);
    try t.expect(!claimPleSpecCapture(&a, 40, ctx_len, true));
    try t.expectEqual(@as(u32, 0), a.spec_ple_len);
}

test "fused hyper-connection read keeps one config set per row count, inject and pending write" {
    // Reads that differ only in inject or pending write keep their own configs: alternating
    // them builds nothing after the first pass.
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const HC: c_int = 4;
    const H: c_int = 512;
    const K: c_int = HC * H;
    const R: c_int = 64;
    const filled = struct {
        fn f(st: mlx.mlx_stream, shape: []const c_int) !mlx.mlx_array {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_ones(&out, shape.ptr, shape.len, .bfloat16, st));
            return out;
        }
    }.f;
    const quantized = struct {
        fn f(st: mlx.mlx_stream, r: c_int, c: c_int) ![3]mlx.mlx_array {
            const w = try filled(st, &.{ r, c });
            defer _ = mlx.mlx_array_free(w);
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, st));
            var q: [3]mlx.mlx_array = undefined;
            for (&q, 0..) |*a, i| {
                a.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(a, triple, i));
            }
            return q;
        }
    }.f;
    const down = try quantized(s, R, K);
    defer for (down) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const up = try quantized(s, K, R);
    defer for (up) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const nw = try filled(s, &.{ HC, H });
    defer _ = mlx.mlx_array_free(nw);
    const iw = try filled(s, &.{ K, HC });
    defer _ = mlx.mlx_array_free(iw);

    var builds_after_warm: usize = 0;
    for (0..3) |pass| {
        if (pass == 1) builds_after_warm = hc_fused_cfg_builds;
        for ([_]c_int{ 3, 11 }) |rows| {
            const x = try filled(s, &.{ 1, rows, K });
            defer _ = mlx.mlx_array_free(x);
            const wo = try filled(s, &.{ 1, rows, H });
            defer _ = mlx.mlx_array_free(wo);
            const wi = try filled(s, &.{ 1, rows, HC, 1 });
            defer _ = mlx.mlx_array_free(wi);
            for ([_][2]bool{ .{ true, true }, .{ true, false }, .{ false, true }, .{ false, false } }) |arm| {
                const pend: ?HcPending = if (arm[1]) .{ .out = wo, .inj = wi } else null;
                const out = (try hcReadFused(s, x, 1, rows, nw, down[0], down[1], down[2], up[0], up[1], up[2], if (arm[0]) iw else .{ .ctx = null }, 1e-6, HC, H, 4, 64, pend)) orelse return error.HcFusedDeclined;
                _ = mlx.mlx_array_free(out.mixed);
                if (out.inj.ctx != null) _ = mlx.mlx_array_free(out.inj);
                if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
            }
        }
    }
    try testing.expectEqual(builds_after_warm, hc_fused_cfg_builds);
}

test "fused hyper-connection read matches unfused hcRead with weights only in the fifth rank iteration" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const h = 512;
    const gs = 64;
    const bf16 = struct {
        fn filled(shape: []const c_int, value: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(u16, n);
            defer testing.allocator.free(buf);
            @memset(buf, @truncate(@as(u32, @bitCast(value)) >> 16));
            return mlx.newData(buf.ptr, shape, .bfloat16);
        }
    }.filled;
    const ones = try bf16(&.{h}, 1);
    defer _ = mlx.mlx_array_free(ones);
    inline for (.{ .{ 8, 2, 640 }, .{ 4, 4, 1152 } }) |case| {
        const bits, const hc, const rank = case;
        const k = hc * h;
        const vpw = 32 / bits;
        const unit = if (bits == 8) 0x01010101 else 0x11111111;
        const x = try bf16(&.{ 1, 1, k }, 1);
        defer _ = mlx.mlx_array_free(x);
        const nw = try bf16(&.{ hc, h }, 1);
        defer _ = mlx.mlx_array_free(nw);

        // Down projects ones to one. Only packs after the first four SIMD passes contribute to up.
        const words = try testing.allocator.alloc(u32, rank * k / vpw);
        defer testing.allocator.free(words);
        @memset(words, unit);
        const dw = try mlx.newData(words.ptr, &.{ rank, k / vpw }, .uint32);
        defer _ = mlx.mlx_array_free(dw);
        for (0..k) |row| @memset(words[row * (rank / vpw) ..][0 .. 4 * 32], 0);
        const uw = try mlx.newData(words.ptr, &.{ k, rank / vpw }, .uint32);
        defer _ = mlx.mlx_array_free(uw);
        const ds = try bf16(&.{ rank, k / gs }, 1.0 / @as(f32, k));
        defer _ = mlx.mlx_array_free(ds);
        const db = try bf16(&.{ rank, k / gs }, 0);
        defer _ = mlx.mlx_array_free(db);
        const us = try bf16(&.{ k, rank / gs }, 1.0 / 128.0);
        defer _ = mlx.mlx_array_free(us);
        const ub = try bf16(&.{ k, rank / gs }, 0);
        defer _ = mlx.mlx_array_free(ub);

        var xfm = testTrunk("qwen4_exp");
        xfm.s = s;
        xfm.spec_capture_ssm = false;
        xfm.wide_rows = false;
        xfm.config = .{ .hc_count = hc, .hidden_size = h, .hc_lowrank = rank, .quant_bits = bits, .quant_group_size = gs, .rms_norm_eps = 1e-6 };
        xfm.arch_state.qwen4.ones_hidden = ones;
        xfm.scalars.rms_eps_arr = .{ .ctx = null };
        var w: HcWeights = .{ .norm_w = nw, .down_w = dw, .down_s = ds, .down_b = db, .up_w = uw, .up_s = us, .up_b = ub };
        try @import("../layer_weights.zig").bindHcLinears(&w, &xfm.config);
        // Keep the bound affine linear but disable hcRead's fused shortcut.
        w.down_s = .{ .ctx = null };
        var ref = try hcRead(&xfm, x, &w, 1, 1);
        defer ref.deinit();
        const got = (try hcReadFused(s, x, 1, 1, nw, dw, ds, db, uw, us, ub, .{ .ctx = null }, xfm.config.rms_norm_eps, hc, h, bits, gs, null)) orelse return error.HcFusedDeclined;
        defer _ = mlx.mlx_array_free(got.mixed);
        var expected: [h]f32 = undefined;
        var actual: [h]f32 = undefined;
        try testReadF32(ref.mixed, &expected, s);
        try testReadF32(got.mixed, &actual, s);
        for (expected, actual) |e, a| {
            try testing.expect(e > 0.6);
            try testing.expect(@abs(e - a) < 1e-2);
        }
    }
}

test "fused hyper-connection read matches the op chain per element" {
    try mlx.requireGpu();
    // Reference = the unfused hcRead chain spelled in raw ops (grouped rms
    // norm with a ones weight, ×w, down qmm, silu, up qmm, sigmoid·n4 mean;
    // inject matvec, 2·sigmoid). Accumulation order differs, so the bar is
    // per-element within a few bf16 ulps, on every output of both kernels.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4C0FFEE);
    const rnd = prng.random();

    const HC: c_int = 4;
    const H: c_int = 512;
    const K: c_int = HC * H;
    const R: c_int = 64;
    const bits: u32 = 4;
    const gs: u32 = 64;
    const eps: f32 = 1e-6;

    const Q = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };
    const quantRandom = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, rows: c_int, cols: c_int, b: c_int) !Q {
            const buf = try a.alloc(f32, @intCast(rows * cols));
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
            const sh = [_]c_int{ rows, cols };
            const w32 = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wb);
            try mlx.check(mlx.mlx_astype(&wb, w32, .bfloat16, st));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, wb, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(b), "affine", .{}, st));
            var q: Q = undefined;
            q.w = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.w, triple, 0));
            q.sc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.sc, triple, 1));
            q.bi = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.bi, triple, 2));
            return q;
        }
    }.f;
    const bf16Random = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, shape: []const c_int, scale: f32, offset: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale + offset;
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, .bfloat16, st));
            return out;
        }
    }.f;

    const down = try quantRandom(allocator, rnd, s, R, K, @intCast(bits));
    defer {
        _ = mlx.mlx_array_free(down.w);
        _ = mlx.mlx_array_free(down.sc);
        _ = mlx.mlx_array_free(down.bi);
    }
    const up = try quantRandom(allocator, rnd, s, K, R, @intCast(bits));
    defer {
        _ = mlx.mlx_array_free(up.w);
        _ = mlx.mlx_array_free(up.sc);
        _ = mlx.mlx_array_free(up.bi);
    }
    const x = try bf16Random(allocator, rnd, s, &.{ 1, 1, K }, 4.0, 0.0);
    defer _ = mlx.mlx_array_free(x);
    const nw = try bf16Random(allocator, rnd, s, &.{ HC, H }, 1.0, 1.0);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try bf16Random(allocator, rnd, s, &.{ K, HC }, 0.1, 0.0);
    defer _ = mlx.mlx_array_free(iw);
    const ones = try bf16Random(allocator, rnd, s, &.{H}, 0.0, 1.0);
    defer _ = mlx.mlx_array_free(ones);

    // Reference chain.
    const shape4 = [_]c_int{ 1, 1, HC, H };
    var x4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x4);
    try mlx.check(mlx.mlx_reshape(&x4, x, &shape4, 4, s));
    var n4raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4raw);
    try mlx.check(mlx.mlx_fast_rms_norm(&n4raw, x4, ones, eps, s));
    var n4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4);
    try mlx.check(mlx.mlx_multiply(&n4, n4raw, nw, s));
    const flat_shape = [_]c_int{ 1, 1, K };
    var n_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n_flat);
    try mlx.check(mlx.mlx_reshape(&n_flat, n4, &flat_shape, 3, s));
    const d = try qmatmulBits(n_flat, down.w, down.sc, down.bi, bits, gs, .affine, s);
    defer _ = mlx.mlx_array_free(d);
    var dsig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dsig);
    try mlx.check(mlx.mlx_sigmoid(&dsig, d, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, d, dsig, s));
    const u = try qmatmulBits(act, up.w, up.sc, up.bi, bits, gs, .affine, s);
    defer _ = mlx.mlx_array_free(u);
    var uu4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uu4);
    try mlx.check(mlx.mlx_reshape(&uu4, u, &shape4, 4, s));
    var usig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(usig);
    try mlx.check(mlx.mlx_sigmoid(&usig, uu4, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, usig, n4, s));
    var ref_mixed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_mixed);
    try mlx.check(mlx.mlx_mean_axis(&ref_mixed, prod, 2, false, s));
    var iraw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iraw);
    try mlx.check(mlx.mlx_matmul(&iraw, n_flat, iw, s));
    var isig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(isig);
    try mlx.check(mlx.mlx_sigmoid(&isig, iraw, s));
    const two = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(two);
    var ref_inj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_inj);
    try mlx.check(mlx.mlx_multiply(&ref_inj, isig, two, s));

    const got = (try hcReadFused(s, x, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, H, bits, gs, null)) orelse return error.HcFusedDeclined;
    defer {
        _ = mlx.mlx_array_free(got.mixed);
        _ = mlx.mlx_array_free(got.inj);
    }

    const checkClose = struct {
        fn f(a: std.mem.Allocator, st: mlx.mlx_stream, ref: mlx.mlx_array, val: mlx.mlx_array, n: usize) !void {
            const rh = try a.alloc(f32, n);
            defer a.free(rh);
            const gh = try a.alloc(f32, n);
            defer a.free(gh);
            try testReadF32(ref, rh, st);
            try testReadF32(val, gh, st);
            var worst: f32 = 0;
            var wr: f32 = 0;
            var wg: f32 = 0;
            var dot: f64 = 0;
            var nr: f64 = 0;
            var ng: f64 = 0;
            for (rh, gh) |r, g| {
                dot += @as(f64, r) * g;
                nr += @as(f64, r) * r;
                ng += @as(f64, g) * g;
                // Outputs are means/gates of O(1) bf16 terms: the floor is
                // one bf16 ulp at 1.0, so re-ordered accumulation of a
                // cancelling mean cannot fail on a small output.
                const tol = 0.02 * @abs(r) + 0.008;
                const diff = @abs(r - g);
                if (diff > tol and diff / tol > worst) {
                    worst = diff / tol;
                    wr = r;
                    wg = g;
                }
            }
            if (worst > 0 or dot / @sqrt(nr * ng) < 0.9999) {
                std.debug.print("fused hc read: n={d} cos={d:.6} worst diff/tol={d:.2} ref={d:.5} got={d:.5}\n", .{ n, dot / @sqrt(nr * ng), worst, wr, wg });
                return error.HcFusedParity;
            }
        }
    }.f;
    try checkClose(allocator, s, ref_mixed, got.mixed, @intCast(H));
    try checkClose(allocator, s, ref_inj, got.inj, @intCast(HC));

    // Pending-write arm: the read applies `x + out*inj` first and hands the
    // written stream back; feeding that stream to the plain read must agree.
    const wo = try bf16Random(allocator, rnd, s, &.{ 1, 1, H }, 2.0, 0.0);
    defer _ = mlx.mlx_array_free(wo);
    const wi = try bf16Random(allocator, rnd, s, &.{ 1, 1, HC, 1 }, 1.0, 1.0);
    defer _ = mlx.mlx_array_free(wi);
    var out4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out4);
    const o4 = [_]c_int{ 1, 1, 1, H };
    try mlx.check(mlx.mlx_reshape(&out4, wo, &o4, 4, s));
    var prod4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod4);
    try mlx.check(mlx.mlx_multiply(&prod4, out4, wi, s));
    var sum4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum4);
    try mlx.check(mlx.mlx_add(&sum4, x4, prod4, s));
    var ref_stream = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_stream);
    try mlx.check(mlx.mlx_reshape(&ref_stream, sum4, &flat_shape, 3, s));
    const plain = (try hcReadFused(s, ref_stream, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, H, bits, gs, null)) orelse return error.HcFusedDeclined;
    defer {
        _ = mlx.mlx_array_free(plain.mixed);
        _ = mlx.mlx_array_free(plain.inj);
    }
    const pend = (try hcReadFused(s, x, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, H, bits, gs, .{ .out = wo, .inj = wi })) orelse return error.HcFusedDeclined;
    defer {
        _ = mlx.mlx_array_free(pend.mixed);
        _ = mlx.mlx_array_free(pend.inj);
        _ = mlx.mlx_array_free(pend.stream);
    }
    try testing.expect(pend.stream.ctx != null);
    try checkClose(allocator, s, ref_stream, pend.stream, @intCast(K));
    try checkClose(allocator, s, plain.mixed, pend.mixed, @intCast(H));
    try checkClose(allocator, s, plain.inj, pend.inj, @intCast(HC));

    // Multi-row arm (verify widths / batched slots): an N-row read is
    // BIT-identical to N single-row reads stacked, plain and pending, so an
    // N>1 forward never changes what the N=1 path computed.
    const expectRowsExact = struct {
        fn f(a: std.mem.Allocator, st: mlx.mlx_stream, stacked: mlx.mlx_array, single: mlx.mlx_array, rows: usize, row: usize, n: usize) !void {
            const all = try a.alloc(f32, n * rows);
            defer a.free(all);
            const one = try a.alloc(f32, n);
            defer a.free(one);
            try testReadF32(stacked, all, st);
            try testReadF32(single, one, st);
            for (0..n) |i| if (all[row * n + i] != one[i]) {
                std.debug.print("fused hc read rows={d}: row {d} elem {d}: {d} vs {d}\n", .{ rows, row, i, all[row * n + i], one[i] });
                return error.HcFusedRowsNotBitIdentical;
            };
        }
    }.f;
    // Widths 9 and 13 leave a ragged last row group; the second geometry is
    // the served one (hc 4, hidden 2560, lowrank 320, 8-bit g64).
    const served_nw = try bf16Random(allocator, rnd, s, &.{ HC, 2560 }, 1.0, 1.0);
    defer _ = mlx.mlx_array_free(served_nw);
    const served_iw = try bf16Random(allocator, rnd, s, &.{ HC * 2560, HC }, 0.1, 0.0);
    defer _ = mlx.mlx_array_free(served_iw);
    const served_down = try quantRandom(allocator, rnd, s, 320, HC * 2560, 8);
    defer {
        _ = mlx.mlx_array_free(served_down.w);
        _ = mlx.mlx_array_free(served_down.sc);
        _ = mlx.mlx_array_free(served_down.bi);
    }
    const served_up = try quantRandom(allocator, rnd, s, HC * 2560, 320, 8);
    defer {
        _ = mlx.mlx_array_free(served_up.w);
        _ = mlx.mlx_array_free(served_up.sc);
        _ = mlx.mlx_array_free(served_up.bi);
    }
    const Geometry = struct { nw: mlx.mlx_array, down: Q, up: Q, iw: mlx.mlx_array, h: c_int, bits: u32 };
    const geometries = [_]Geometry{
        .{ .nw = nw, .down = down, .up = up, .iw = iw, .h = H, .bits = bits },
        .{ .nw = served_nw, .down = served_down, .up = served_up, .iw = served_iw, .h = 2560, .bits = 8 },
    };
    for (geometries) |g| for ([_]c_int{ 2, 3, 7, 9, 13, 16 }) |width| {
        const k = HC * g.h;
        const xw = try bf16Random(allocator, rnd, s, &.{ 1, width, k }, 4.0, 0.0);
        defer _ = mlx.mlx_array_free(xw);
        const wow = try bf16Random(allocator, rnd, s, &.{ 1, width, g.h }, 2.0, 0.0);
        defer _ = mlx.mlx_array_free(wow);
        const wiw = try bf16Random(allocator, rnd, s, &.{ 1, width, HC, 1 }, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(wiw);
        const rowsw = (try hcReadFused(s, xw, 1, width, g.nw, g.down.w, g.down.sc, g.down.bi, g.up.w, g.up.sc, g.up.bi, g.iw, eps, HC, g.h, g.bits, gs, .{ .out = wow, .inj = wiw })) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(rowsw.mixed);
            _ = mlx.mlx_array_free(rowsw.inj);
            _ = mlx.mlx_array_free(rowsw.stream);
        }
        for (0..@intCast(width)) |r| {
            const rc: c_int = @intCast(r);
            const st3 = [_]c_int{ 1, 1, 1 };
            var xr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_slice(&xr, xw, &[_]c_int{ 0, rc, 0 }, 3, &[_]c_int{ 1, rc + 1, k }, 3, &st3, 3, s));
            var wor = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wor);
            try mlx.check(mlx.mlx_slice(&wor, wow, &[_]c_int{ 0, rc, 0 }, 3, &[_]c_int{ 1, rc + 1, g.h }, 3, &st3, 3, s));
            var wir = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wir);
            const st4 = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&wir, wiw, &[_]c_int{ 0, rc, 0, 0 }, 4, &[_]c_int{ 1, rc + 1, HC, 1 }, 4, &st4, 4, s));
            const one = (try hcReadFused(s, xr, 1, 1, g.nw, g.down.w, g.down.sc, g.down.bi, g.up.w, g.up.sc, g.up.bi, g.iw, eps, HC, g.h, g.bits, gs, .{ .out = wor, .inj = wir })) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(one.mixed);
                _ = mlx.mlx_array_free(one.inj);
                _ = mlx.mlx_array_free(one.stream);
            }
            const w: usize = @intCast(width);
            try expectRowsExact(allocator, s, rowsw.mixed, one.mixed, w, r, @intCast(g.h));
            try expectRowsExact(allocator, s, rowsw.inj, one.inj, w, r, @intCast(HC));
            try expectRowsExact(allocator, s, rowsw.stream, one.stream, w, r, @intCast(k));
        }
    };
    const x3 = try bf16Random(allocator, rnd, s, &.{ 1, 3, K }, 4.0, 0.0);
    defer _ = mlx.mlx_array_free(x3);
    try testing.expect((try hcReadFused(s, x3, 1, 17, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, H, bits, gs, null)) == null);
}

test "deferred PLE at N rows: every row's capacity is checked against its OWN width" {
    const ctx_len: usize = 7;
    var a: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    var b: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    try testing.expect(claimPleSpecCapture(&a, 9, ctx_len, true));
    try testing.expect(claimPleSpecCapture(&b, 2, ctx_len, true));
    try testing.expectEqual(@as(u32, 16), a.spec_ple_len);
    try testing.expectEqual(@as(u32, 9), b.spec_ple_len);
    try testing.expect(!claimPleSpecCapture(&a, 26, ctx_len, true));
    try testing.expectEqual(@as(u32, 0), a.spec_ple_len);
    try testing.expectEqual(@as(u32, 9), b.spec_ple_len);
    try testing.expect(!claimPleSpecCapture(&b, 2, ctx_len, false));
    try testing.expectEqual(@as(u32, 0), b.spec_ple_len);
}

test "hc prefill: incompatible read writes immediately" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 128;
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        var h0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h0);
        try mlx.check(mlx.mlx_ones(&h0, &.{ 1, 17, 512 }, 3, dtype, s));
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_ones(&out, &.{ 1, 17, 128 }, 3, dtype, s));
        var inj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inj);
        try mlx.check(mlx.mlx_ones(&inj, &.{ 1, 17, 4, 1 }, 4, dtype, s));
        for ([_]?mlx.mlx_dtype{ null, .uint32, .float32, .bfloat16 }) |inject_dtype| {
            var iw = mlx.mlx_array{ .ctx = null };
            defer if (iw.ctx != null) {
                _ = mlx.mlx_array_free(iw);
            };
            if (inject_dtype) |dt| {
                iw = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_ones(&iw, &.{ 512, 4 }, 2, dt, s));
            }
            var h = try standinRef(h0);
            defer _ = mlx.mlx_array_free(h);
            var pending: ?HcPending = null;
            defer if (pending) |*p| p.deinit();
            try hcWriteOrDefer(&xfm, &h, out, inj, 1, 17, iw, &pending);
            const can_defer = dtype == .bfloat16 and inject_dtype == .bfloat16;
            try testing.expectEqual(can_defer, pending != null);
            try hcFlush(&xfm, &h, 1, 17, &pending);
            const expected = try hcWrite(&xfm, try standinRef(h0), out, inj, 1, 17);
            defer _ = mlx.mlx_array_free(expected);
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(h, expected, s));
        }
    }
}

test "hc write compilation preserves the serial pending-write rounding" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 2560;
    xfm.arch_state.qwen4.compiled_hc_write = null;
    const raw = mlx.mlx_closure_new_func_payload(&hcWriteCallback, @ptrCast(&xfm), null);
    defer _ = mlx.mlx_closure_free(raw);
    var compiled = mlx.mlx_closure{ .ctx = null };
    try mlx.check(mlx.mlx_compile(&compiled, raw, true));
    defer _ = mlx.mlx_closure_free(compiled);
    const base = try bf16Scalar(-1.015625, s);
    defer _ = mlx.mlx_array_free(base);
    const val = try bf16Scalar(1.0078125, s);
    defer _ = mlx.mlx_array_free(val);
    for ([_]c_int{ 1, 2, 3, 8 }) |rows| {
        var stream = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream);
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        var inj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inj);
        try mlx.check(mlx.mlx_full(&stream, &[_]c_int{ 1, rows, 10240 }, 3, base, .bfloat16, s));
        try mlx.check(mlx.mlx_full(&out, &[_]c_int{ 1, rows, 2560 }, 3, val, .bfloat16, s));
        try mlx.check(mlx.mlx_full(&inj, &[_]c_int{ 1, rows, 4, 1 }, 4, val, .bfloat16, s));
        xfm.arch_state.qwen4.compiled_hc_write = null;
        const separate = try hcWrite(&xfm, try standinRef(stream), out, inj, 1, rows);
        defer _ = mlx.mlx_array_free(separate);
        xfm.arch_state.qwen4.compiled_hc_write = compiled;
        const together = try hcWrite(&xfm, try standinRef(stream), out, inj, 1, rows);
        defer _ = mlx.mlx_array_free(together);
        try qkvExpectBitsEqual(s, separate, together);
    }
}

fn quantizedHc(s: mlx.mlx_stream, rnd: std.Random, rows: c_int, cols: c_int, bits: u32) ![3]mlx.mlx_array {
    const dense = try @import("../test_support.zig").attn256RandBf16(rnd, &.{ rows, cols }, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
    }
    return out;
}

test "fused hyper-connection gate: banks solved at load decide as the per-call solve does, with no query" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x4C0A7E);
    const rnd = prng.random();
    var xfm: Trunk = undefined;
    xfm.config = .{ .hc_count = 4, .hidden_size = 512, .quant_bits = 4, .quant_group_size = 64 };
    xfm.cells = .{};
    for ([_][2]u32{ .{ 8, 8 }, .{ 4, 4 }, .{ 8, 4 } }) |b| {
        const down = try quantizedHc(s, rnd, 128, 4 * 512, b[0]);
        const up = try quantizedHc(s, rnd, 4 * 512, 128, b[1]);
        defer for ([_][3]mlx.mlx_array{ down, up }) |t| for (t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const none = mlx.mlx_array{ .ctx = null };
        var w: HcWeights = .{ .norm_w = none, .down_w = down[0], .down_s = down[1], .down_b = down[2], .up_w = up[0], .up_s = up[1], .up_b = up[2] };
        const probed = fusedQuant(&xfm, &w);
        try @import("../layer_weights.zig").bindHcLinears(&w, &xfm.config);
        const before = mlx.query_count;
        const bound = fusedQuant(&xfm, &w);
        try testing.expectEqual(@as(u64, 0), mlx.query_count - before);
        try testing.expectEqual(probed, bound);
        try testing.expectEqual(b[0] == b[1], bound != null);
    }
}

test "qwen4 hc: on the engine's stream the prepared verify read declines, so no MLX closure is compiled or applied mid-forward" {
    try mlx.requireGpu();
    if (!verifySharedHardware()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const gpu = mlx.gpuStream();
    var owned: [9]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (owned[0..made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const specs = [_]struct { shape: []const c_int, dtype: mlx.mlx_dtype }{
        .{ .shape = &.{ 1, 4, 10240 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 4, 2560 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 320, 2560 }, .dtype = .uint32 },
        .{ .shape = &.{ 320, 160 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 320, 160 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 10240, 80 }, .dtype = .uint32 },
        .{ .shape = &.{ 10240, 5 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 10240, 5 }, .dtype = .bfloat16 },
        .{ .shape = &.{ 10240, 4 }, .dtype = .bfloat16 },
    };
    for (specs, &owned) |spec, *o| {
        o.* = mlx.mlx_array_new();
        made += 1;
        try mlx.check(mlx.mlx_zeros(o, spec.shape.ptr, spec.shape.len, spec.dtype, gpu));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    const w: HcWeights = .{ .norm_w = owned[1], .down_w = owned[2], .down_s = owned[3], .down_b = owned[4], .up_w = owned[5], .up_s = owned[6], .up_b = owned[7], .inject_flat = owned[8] };
    const calls = mlx.engine.mlxCalls();
    try std.testing.expect((try hcReadPreparedWidth(mlx.engine.stream(), owned[0], w, 4, 1e-6, null, 16)) == null);
    try std.testing.expectEqual(calls, mlx.engine.mlxCalls());
    for (hc_prepared_entries) |e| try std.testing.expect(e.stream.ctx == null or !mlx.engine.isStream(e.stream));
}

test "a closure's op chain gives MLX's bytes on the engine's stream with no MLX op; compiled, its bf16 tails keep those bytes" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = gpu;
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 64;
    @import("qwen4_gdn.zig").compileGdnGate(&xfm);
    compileQwen4Hc(&xfm);
    defer xfm.arch_state.qwen4.clearCompiled();
    const st = &xfm.arch_state.qwen4;

    var prng = std.Random.DefaultPrng.init(0x0C3);
    const rnd = prng.random();
    const Input = struct { shape: []const c_int, scale: f32 = 4 };
    // `exact`: the compiled closure has the chain's bytes. The f32 gate's compiled kernel is ulps off MLX's own chain
    // (the bar of "gdn gate at f32"); a bf16 output rounds that away.
    const Case = struct { name: []const u8, closure: ?mlx.mlx_closure, inputs: []const Input, exact: bool = true };
    const cases = [_]Case{
        .{ .name = "gdn gate", .closure = st.compiled_gdn_gate, .inputs = &.{ .{ .shape = &.{48} }, .{ .shape = &.{ 1, 3, 48 }, .scale = 16 }, .{ .shape = &.{48} } }, .exact = false },
        .{ .name = "hc silu", .closure = st.compiled_hc_silu, .inputs = &.{.{ .shape = &.{ 1, 3, 40 } }} },
        .{ .name = "hc mix", .closure = st.compiled_hc_mix, .inputs = &.{ .{ .shape = &.{ 1, 3, 4, 64 } }, .{ .shape = &.{ 1, 3, 4, 64 } } } },
        .{ .name = "hc inj", .closure = st.compiled_hc_inj, .inputs = &.{.{ .shape = &.{ 1, 3, 4 } }} },
        .{ .name = "hc write", .closure = st.compiled_hc_write, .inputs = &.{ .{ .shape = &.{ 1, 3, 4, 64 } }, .{ .shape = &.{ 1, 3, 1, 64 } }, .{ .shape = &.{ 1, 3, 4, 1 } } } },
    };
    for (cases) |c| {
        var in: [3]mlx.mlx_array = undefined;
        for (c.inputs, 0..) |spec, i| in[i] = try test_support.attn256RandBf16Scaled(rnd, spec.shape, spec.scale, gpu);
        defer for (in[0..c.inputs.len]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const args = in[0..c.inputs.len];
        xfm.s = gpu;
        const want = try closureChain(&xfm, c.name, args);
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_array_eval(want));
        if (c.exact) {
            const fused = (try qwen4_common.applyClosure(c.closure, args)) orelse return error.ClosureNotCompiled;
            defer _ = mlx.mlx_array_free(fused);
            try mlx.check(mlx.mlx_array_eval(fused));
            errdefer std.debug.print("closure {s}: compiled\n", .{c.name});
            try expectSameBytes(want, fused);
        }

        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer mlx.engine.enabled = was;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        xfm.s = es;
        const ops_before = mlx.engine.mlx_ops;
        const got = try closureChain(&xfm, c.name, args);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));
        errdefer std.debug.print("closure {s}: engine\n", .{c.name});
        try testing.expectEqual(ops_before, mlx.engine.mlx_ops);
        try testing.expect(mlx.engine.isOurs(got) and !mlx.engine.isOurs(want));
        try expectSameBytes(want, got);
    }
}

fn expectSameBytes(want: mlx.mlx_array, got: mlx.mlx_array) !void {
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    const n = mlx.mlx_array_size(want) * mlx.mlx_array_itemsize(want);
    try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want).?[0..n], mlx.mlx_array_data_uint8(got).?[0..n]);
}

/// The op chain the forward runs where a closure is not compiled, by the closure's name.
fn closureChain(xfm: *Trunk, name: []const u8, in: []const mlx.mlx_array) !mlx.mlx_array {
    if (std.mem.eql(u8, name, "gdn gate")) return @import("qwen4_gdn.zig").gdnGateChain(in[0], in[1], in[2], xfm.config.gdnGateDtype(), xfm.s);
    if (std.mem.eql(u8, name, "hc silu")) return xfm.silu(in[0]);
    if (std.mem.eql(u8, name, "hc mix")) return hcMixChain(xfm, in[0], in[1]);
    if (std.mem.eql(u8, name, "hc inj")) return hcInjChain(xfm, in[0]);
    if (std.mem.eql(u8, name, "hc write")) return hcWriteChain(xfm, in[0], in[1], in[2]);
    unreachable;
}

test "a forward's PLE read of a sampled token waits for the sample's pass, not for the forward's layers encoded after it" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var xfm = test_support.testTrunk("qwen4_exp");
    xfm.s = mlx.engine.stream();
    const vals = [_]f32{ 0.5, 3.0, -1.0, 2.0 };
    const host = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(host);
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_add(&logits, host, host, xfm.s));
    try mlx.check(mlx.mlx_array_eval(logits));
    var token = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(token);
    try mlx.check(mlx.mlx_argmax_axis(&token, logits, -1, false, xfm.s));
    try handOverIdsWriter(xfm.s, token);
    // The forward's first layers, encoded before the PLE layer reads the ids.
    var layer = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(layer);
    try mlx.check(mlx.mlx_multiply(&layer, logits, logits, xfm.s));
    const ids = try plePrepareIds(&xfm, token);
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_array_eval(ids));
    try t.expectEqual(@as(i32, 1), mlx.mlx_array_data_int32(ids).?[0]);
    try t.expect(mlx.engine.openDispatches() > 0);
}

test "the PLE gate on the engine is one dispatch with MLX's bytes, at decode and prefill widths" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var xfm = test_support.testTrunk("qwen4_exp");
    var rng = std.Random.DefaultPrng.init(0x91e);
    for ([_]c_int{ 1, 7, 4096 }) |rows| {
        const n: usize = @intCast(rows * 4);
        const host = try t.allocator.alloc(u16, n);
        defer t.allocator.free(host);
        for (host, 0..) |*v, i| v.* = switch (i % 8) {
            0 => 0,
            1 => 0x8000,
            2 => 0x3380, // about 6e-8: under the floor once scaled
            else => @truncate(@as(u32, @bitCast((rng.random().float(f32) - 0.5) * 400.0)) >> 16),
        };
        var bytes: [2][]u8 = undefined;
        var made: usize = 0;
        defer for (bytes[0..made]) |b| t.allocator.free(b);
        for ([_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() }, 0..) |s, side| {
            xfm.s = s;
            const scope = if (side == 1) mlx.engine.enter(s) else null;
            defer if (scope) |sc| sc.end();
            const h = try mlx.newData(host.ptr, &.{ 1, rows, 4, 1 }, .bfloat16);
            defer _ = mlx.mlx_array_free(h);
            var gate = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate);
            try mlx.check(mlx.mlx_contiguous(&gate, h, false, s));
            try mlx.check(mlx.mlx_array_eval(gate));
            const d0 = mlx.engine.stats().dispatches;
            const out = try pleGate(&xfm, gate, 2560);
            defer _ = mlx.mlx_array_free(out);
            if (side == 1) try t.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - d0);
            try mlx.check(mlx.mlx_array_eval(out));
            bytes[side] = try t.allocator.dupe(u8, mlx.mlx_array_data_uint8(out).?[0 .. n * 2]);
            made += 1;
        }
        try t.expectEqualSlices(u8, bytes[0], bytes[1]);
    }
}

test "qwen4 hc: a joined verify read on the engine's stream reads every request's rows at once, each with its own read's bytes" {
    try mlx.requireGpu();
    // A verify of four requests' rows, as the joined forward sets it.
    const verify_moe = @import("../verify_moe.zig");
    verify_moe.group_rows = 4;
    defer verify_moe.group_rows = 1;
    if (!verifySharedHardware()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4843_4a4e);
    const rnd = prng.random();
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(a);
    }
    const Make = struct {
        fn bf16(al: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), r: std.Random, st: mlx.mlx_stream, shape: []const c_int, scale: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const host = try al.alloc(f32, n);
            defer al.free(host);
            for (host) |*v| v.* = scale * r.floatNorm(f32);
            const f = mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(out));
            try list.append(al, out);
            return out;
        }
        fn quant8(al: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), r: std.Random, st: mlx.mlx_stream, rows: c_int, cols: c_int) ![3]mlx.mlx_array {
            const w = try bf16(al, list, r, st, &.{ rows, cols }, 0.05);
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
            var q: [3]mlx.mlx_array = undefined;
            for (&q, 0..) |*x, i| {
                x.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(x, triple, i));
                try mlx.check(mlx.mlx_array_eval(x.*));
                try list.append(al, x.*);
            }
            return q;
        }
    };
    const down = try Make.quant8(a, &owned, rnd, s, 320, 10240);
    const up = try Make.quant8(a, &owned, rnd, s, 10240, 320);
    const w: HcWeights = .{ .norm_w = try Make.bf16(a, &owned, rnd, s, &.{ 4, 2560 }, 1), .down_w = down[0], .down_s = down[1], .down_b = down[2], .up_w = up[0], .up_s = up[1], .up_b = up[2], .inject_flat = try Make.bf16(a, &owned, rnd, s, &.{ 10240, 4 }, 0.05) };
    const width: c_int = 3;
    for ([_]bool{ false, true }) |with_pending| {
        var inputs: [4]mlx.mlx_array = undefined;
        var pending: [4]HcPending = undefined;
        for (&inputs, &pending) |*x, *p| {
            x.* = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 10240 }, 1);
            p.* = .{ .out = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 2560 }, 1), .inj = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 4, 1 }, 1) };
        }
        const calls = mlx.engine.mlxCalls();
        const joined = (try hcReadJoined(a, s, &inputs, w, width, 1e-6, if (with_pending) &pending else null)) orelse return error.JoinedReadDeclined;
        defer {
            for (joined) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
                if (@field(r, name).ctx != null) _ = mlx.mlx_array_free(@field(r, name));
            };
            a.free(joined);
        }
        try testing.expectEqual(calls, mlx.engine.mlxCalls());
        for (inputs, pending, joined) |x, p, got| {
            const want = (try hcReadFused(s, x, 1, width, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, 1e-6, 4, 2560, 8, 64, if (with_pending) p else null)) orelse return error.HcFusedDeclined;
            defer inline for (.{ "mixed", "inj", "stream" }) |name| {
                if (@field(want, name).ctx != null) _ = mlx.mlx_array_free(@field(want, name));
            };
            inline for (.{ "mixed", "inj", "stream" }) |name| {
                const wv = @field(want, name);
                const gv = @field(got, name);
                try testing.expectEqual(wv.ctx != null, gv.ctx != null);
                if (wv.ctx != null) {
                    var gc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gc);
                    try mlx.check(mlx.mlx_contiguous(&gc, gv, false, s));
                    try mlx.check(mlx.mlx_array_eval(wv));
                    try mlx.check(mlx.mlx_array_eval(gc));
                    const wb = mlx.mlx_array_data_bfloat16(wv) orelse return error.MlxArrayDataNull;
                    const gb = mlx.mlx_array_data_bfloat16(gc) orelse return error.MlxArrayDataNull;
                    const n = mlx.mlx_array_size(wv);
                    try testing.expectEqual(n, mlx.mlx_array_size(gc));
                    try testing.expectEqualSlices(u16, wb[0..n], gb[0..n]);
                }
            }
        }
    }
}

test "qwen4 hc: Cooler joined read scales to 32 total rows (8x4) bit-identically while legacy MLX declines >16 rows" {
    try mlx.requireGpu();
    const verify_moe = @import("../verify_moe.zig");
    verify_moe.group_rows = 8;
    defer verify_moe.group_rows = 1;
    if (!verifySharedHardware()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4843_3232);
    const rnd = prng.random();
    const Make = struct {
        fn bf16(al: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), r: std.Random, st: mlx.mlx_stream, shape: []const c_int, scale: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const host = try al.alloc(f32, n);
            defer al.free(host);
            for (host) |*v| v.* = scale * r.floatNorm(f32);
            const f = mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(out));
            try list.append(al, out);
            return out;
        }
        fn quant8(al: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), r: std.Random, st: mlx.mlx_stream, rows: c_int, cols: c_int) ![3]mlx.mlx_array {
            const w = try bf16(al, list, r, st, &.{ rows, cols }, 0.05);
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
            var q: [3]mlx.mlx_array = undefined;
            for (&q, 0..) |*x, i| {
                x.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(x, triple, i));
                try mlx.check(mlx.mlx_array_eval(x.*));
                try list.append(al, x.*);
            }
            return q;
        }
    };

    // 1. Cooler stream: 8 requests x width 4 = 32 total rows matches per-slot hcReadFused bit-for-bit.
    {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        var owned: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (owned.items) |x| _ = mlx.mlx_array_free(x);
            owned.deinit(a);
        }
        const down = try Make.quant8(a, &owned, rnd, s, 320, 10240);
        const up = try Make.quant8(a, &owned, rnd, s, 10240, 320);
        const w: HcWeights = .{
            .norm_w = try Make.bf16(a, &owned, rnd, s, &.{ 4, 2560 }, 1),
            .down_w = down[0],
            .down_s = down[1],
            .down_b = down[2],
            .up_w = up[0],
            .up_s = up[1],
            .up_b = up[2],
            .inject_flat = try Make.bf16(a, &owned, rnd, s, &.{ 10240, 4 }, 0.05),
        };
        const width: c_int = 4;
        var inputs: [8]mlx.mlx_array = undefined;
        var pending: [8]HcPending = undefined;
        for (&inputs, &pending) |*x, *p| {
            x.* = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 10240 }, 1);
            p.* = .{
                .out = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 2560 }, 1),
                .inj = try Make.bf16(a, &owned, rnd, s, &.{ 1, width, 4, 1 }, 1),
            };
        }
        const joined = (try hcReadJoined(a, s, &inputs, w, width, 1e-6, &pending)) orelse return error.JoinedRead32Declined;
        defer {
            for (joined) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
                if (@field(r, name).ctx != null) _ = mlx.mlx_array_free(@field(r, name));
            };
            a.free(joined);
        }
        if (hcFusedMaxRows(s) == 64) {
            var wide_inputs: [16]mlx.mlx_array = undefined;
            var wide_pending: [16]HcPending = undefined;
            for (&wide_inputs, &wide_pending, 0..) |*x, *p, i| {
                x.* = inputs[i % inputs.len];
                p.* = pending[i % pending.len];
            }
            const wide = (try hcReadJoined(a, s, &wide_inputs, w, width, 1e-6, &wide_pending)) orelse return error.JoinedRead64Declined;
            defer {
                for (wide) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
                    _ = mlx.mlx_array_free(@field(r, name));
                };
                a.free(wide);
            }
            inline for (.{ "mixed", "inj", "stream" }) |name| {
                try qkvExpectBitsEqual(s, @field(joined[7], name), @field(wide[15], name));
            }
            forceHcD8VariantForTest(.unroll_full);
            defer forceHcD8VariantForTest(null);
            try testing.expect((try hcReadJoined(a, s, &wide_inputs, w, width, 1e-6, &wide_pending)) == null);
        }
        // Verify off-NAX (`forceMatrix(false)`) also engages pure-SIMD `hcReadJoined` bit-identically
        // against per-slot SIMD `hcReadFused`, while NAX matches SIMD (`stream` bit-exact, `mixed`/`inj` tight BF16 parity).
        {
            const simd = sushi_exl3.device.forceMatrix(false);
            defer simd.end();
            const joined_simd = (try hcReadJoined(a, s, &inputs, w, width, 1e-6, &pending)) orelse return error.JoinedRead32SimdDeclined;
            defer {
                for (joined_simd) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
                    if (@field(r, name).ctx != null) _ = mlx.mlx_array_free(@field(r, name));
                };
                a.free(joined_simd);
            }
            for ([_]usize{ 0, 7 }) |idx| {
                try testing.expect((try attn256MaxDiff(joined[idx].inj, joined_simd[idx].inj, s)) <= 0.01);
                try qkvExpectBitsEqual(s, joined[idx].stream, joined_simd[idx].stream);
                try testing.expect((try attn256MaxDiff(joined[idx].mixed, joined_simd[idx].mixed, s)) <= 0.02);
                const want_simd = (try hcReadFused(s, inputs[idx], 1, width, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, 1e-6, 4, 2560, 8, 64, pending[idx])) orelse return error.HcFusedDeclined;
                defer inline for (.{ "mixed", "inj", "stream" }) |name| {
                    if (@field(want_simd, name).ctx != null) _ = mlx.mlx_array_free(@field(want_simd, name));
                };
                inline for (.{ "mixed", "inj", "stream" }) |name| {
                    try qkvExpectBitsEqual(s, @field(want_simd, name), @field(joined_simd[idx], name));
                }
            }
        }
        for ([_]usize{ 0, 5, 7 }) |idx| {
            const want = (try hcReadFused(s, inputs[idx], 1, width, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, 1e-6, 4, 2560, 8, 64, pending[idx])) orelse return error.HcFusedDeclined;
            defer inline for (.{ "mixed", "inj", "stream" }) |name| {
                if (@field(want, name).ctx != null) _ = mlx.mlx_array_free(@field(want, name));
            };
            inline for (.{ "mixed", "inj", "stream" }) |name| {
                const wv = @field(want, name);
                const gv = @field(joined[idx], name);
                var gc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gc);
                try mlx.check(mlx.mlx_contiguous(&gc, gv, false, s));
                try mlx.check(mlx.mlx_array_eval(wv));
                try mlx.check(mlx.mlx_array_eval(gc));
                const wb = mlx.mlx_array_data_bfloat16(wv) orelse return error.MlxArrayDataNull;
                const gb = mlx.mlx_array_data_bfloat16(gc) orelse return error.MlxArrayDataNull;
                const n = mlx.mlx_array_size(wv);
                try testing.expectEqualSlices(u16, wb[0..n], gb[0..n]);
            }
        }

        // 1b. Variable-width mixed plain (`seq=1`) + verify (`seq=7`, `4`, `6`, total=18 > 16) matches per-slot `hcReadFused` bit-for-bit.
        const mix_widths = [_]c_int{ 1, 7, 4, 6 };
        var mix_inputs: [mix_widths.len]mlx.mlx_array = undefined;
        var mix_pending: [mix_widths.len]HcPending = undefined;
        for (&mix_inputs, &mix_pending, mix_widths) |*x, *p, mw| {
            x.* = try Make.bf16(a, &owned, rnd, s, &.{ 1, mw, 10240 }, 1);
            p.* = .{
                .out = try Make.bf16(a, &owned, rnd, s, &.{ 1, mw, 2560 }, 1),
                .inj = try Make.bf16(a, &owned, rnd, s, &.{ 1, mw, 4, 1 }, 1),
            };
        }
        for ([_]bool{ false, true }) |with_pend| {
            const joined_mix = (try hcReadJoinedWidths(a, s, &mix_inputs, w, &mix_widths, 1e-6, if (with_pend) &mix_pending else null)) orelse return error.JoinedReadMixedDeclined;
            defer {
                for (joined_mix) |r| inline for (.{ "mixed", "inj", "stream" }) |name| {
                    if (@field(r, name).ctx != null) _ = mlx.mlx_array_free(@field(r, name));
                };
                a.free(joined_mix);
            }
            for (mix_widths, 0..) |mw, idx| {
                const want = (try hcReadFused(s, mix_inputs[idx], 1, mw, w.norm_w, w.down_w, w.down_s, w.down_b, w.up_w, w.up_s, w.up_b, w.inject_flat, 1e-6, 4, 2560, 8, 64, if (with_pend) mix_pending[idx] else null)) orelse return error.HcFusedDeclined;
                defer inline for (.{ "mixed", "inj", "stream" }) |name| {
                    if (@field(want, name).ctx != null) _ = mlx.mlx_array_free(@field(want, name));
                };
                inline for (.{ "mixed", "inj", "stream" }) |name| {
                    const wv = @field(want, name);
                    if (wv.ctx != null) {
                        const gv = @field(joined_mix[idx], name);
                        var gc = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gc);
                        try mlx.check(mlx.mlx_contiguous(&gc, gv, false, s));
                        try mlx.check(mlx.mlx_array_eval(wv));
                        try mlx.check(mlx.mlx_array_eval(gc));
                        const wb = mlx.mlx_array_data_bfloat16(wv) orelse return error.MlxArrayDataNull;
                        const gb = mlx.mlx_array_data_bfloat16(gc) orelse return error.MlxArrayDataNull;
                        const n = mlx.mlx_array_size(wv);
                        try testing.expectEqualSlices(u16, wb[0..n], gb[0..n]);
                    }
                }
            }
        }
    }

    // 2. Legacy MLX stream: >16 rows stays declined.
    {
        const s = mlx.gpuStream();
        var owned: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (owned.items) |x| _ = mlx.mlx_array_free(x);
            owned.deinit(a);
        }
        const down = try Make.quant8(a, &owned, rnd, s, 320, 10240);
        const up = try Make.quant8(a, &owned, rnd, s, 10240, 320);
        const norm_w = try Make.bf16(a, &owned, rnd, s, &.{ 4, 2560 }, 1);
        const inj_w = try Make.bf16(a, &owned, rnd, s, &.{ 10240, 4 }, 0.05);
        try testing.expectEqual(@as(c_int, 16), hcFusedMaxRows(s));
        const x17 = try Make.bf16(a, &owned, rnd, s, &.{ 1, 17, 10240 }, 1);
        try testing.expect((try hcReadFused(s, x17, 1, 17, norm_w, down[0], down[1], down[2], up[0], up[1], up[2], inj_w, 1e-6, 4, 2560, 8, 64, null)) == null);
    }
}

test "qwen4 metallib FC bounds: resolver rejects OOB static TG/register parameters and accepts valid specs" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = .{};

    // sushi_hc_read_n: H <= 4096, H % 256 == 0, HC in 1..8, INJ/WR in {0, 1}.
    const n_in = [_]catalog.RuntimeInput{
        .{ .name = "x_in", .dtype = .bfloat16 },
        .{ .name = "nw", .dtype = .bfloat16 },
        .{ .name = "iw", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "wo_in", .dtype = .bfloat16 },
        .{ .name = "wi_in", .dtype = .bfloat16 },
    };
    const n_out = [_]catalog.Dtype{ .bfloat16, .float32, .bfloat16 };
    try testing.expect(catalog.resolve("sushi_hc_read_n", &n_in, &n_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "WR", .value = .{ .int = 0 } },
    }, &res));
    try testing.expectEqualStrings("sushi_k_sushi_hc_read_n_bf16__bf16_bf16_bf16_f32_bf16_bf16__bf16_f32_bf16", res.fnName());
    try testing.expect(!catalog.resolve("sushi_hc_read_n", &n_in, &n_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HC", .value = .{ .int = 9 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "WR", .value = .{ .int = 0 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_n", &n_in, &n_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 4352 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "WR", .value = .{ .int = 0 } },
    }, &res));

    // sushi_hc_read_d: ROWS in 1..8, BITS in {2,4,8}, HC in 1..8, ITERS = HC*H/(256*VPW) <= 16.
    const d_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .bfloat16 },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = .bfloat16 },
        .{ .name = "dw_b", .dtype = .bfloat16 },
        .{ .name = "ipart_in", .dtype = .float32 },
    };
    const d_out = [_]catalog.Dtype{ .bfloat16, .bfloat16 };
    try testing.expect(catalog.resolve("sushi_hc_read_d", &d_in, &d_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 8 } },
        .{ .name = "NROWS", .value = .{ .int = 320 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d", &d_in, &d_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 9 } },
        .{ .name = "NROWS", .value = .{ .int = 320 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d", &d_in, &d_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 6 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 4 } },
        .{ .name = "NROWS", .value = .{ .int = 320 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d", &d_in, &d_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "HC", .value = .{ .int = 8 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 4 } },
        .{ .name = "NROWS", .value = .{ .int = 320 } },
    }, &res));

    // sushi_hc_read_u: ROWS in 1..8, BITS in {2,4,8}, R % GS == 0.
    const u_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .bfloat16 },
        .{ .name = "act_in", .dtype = .bfloat16 },
        .{ .name = "uw_q", .dtype = .uint32 },
        .{ .name = "uw_s", .dtype = .bfloat16 },
        .{ .name = "uw_b", .dtype = .bfloat16 },
    };
    const u_out = [_]catalog.Dtype{.bfloat16};
    try testing.expect(catalog.resolve("sushi_hc_read_u", &u_in, &u_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 4 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 8 } },
        .{ .name = "NROWS", .value = .{ .int = 10240 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_u", &u_in, &u_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 4 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "ROWS", .value = .{ .int = 9 } },
        .{ .name = "NROWS", .value = .{ .int = 10240 } },
    }, &res));

    // sushi_hc_read_n8: H in [512,4096] step 512, WR in {0,1}.
    const n8_in = [_]catalog.RuntimeInput{
        .{ .name = "x_in", .dtype = .bfloat16 },
        .{ .name = "nw", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "wo_in", .dtype = .bfloat16 },
        .{ .name = "wi_in", .dtype = .bfloat16 },
    };
    const n8_out = [_]catalog.Dtype{ .bfloat16, .bfloat16 };
    try testing.expect(catalog.resolve("sushi_hc_read_n8", &n8_in, &n8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "WR", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_n8", &n8_in, &n8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 768 } }, // not multiple of 512
        .{ .name = "WR", .value = .{ .int = 0 } },
    }, &res));

    // sushi_hc_read_d8: H in [512,4096] step 512, R%64==0, R*16>=H, GS%16==0, ROWS in 1..8, NROWS >= 1.
    const d8_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .bfloat16 },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = .bfloat16 },
        .{ .name = "dw_b", .dtype = .bfloat16 },
        .{ .name = "iw", .dtype = .bfloat16 },
    };
    const d8_out = [_]catalog.Dtype{ .bfloat16, .float32 };
    try testing.expect(catalog.resolve("sushi_hc_read_d8", &d8_in, &d8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NROWS", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8", &d8_in, &d8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 64 } }, // R*16 = 1024 < H
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NROWS", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8", &d8_in, &d8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 8 } }, // GS < 16
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "ROWS", .value = .{ .int = 4 } },
        .{ .name = "NROWS", .value = .{ .int = 4 } },
    }, &res));

    // sushi_hc_read_u8: ROWS in 1..8, NROWS >= 1, R%GS == 0.
    const u8_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .bfloat16 },
        .{ .name = "act_in", .dtype = .bfloat16 },
        .{ .name = "uw_q", .dtype = .uint32 },
        .{ .name = "uw_s", .dtype = .bfloat16 },
        .{ .name = "uw_b", .dtype = .bfloat16 },
        .{ .name = "ipart_in", .dtype = .float32 },
    };
    const u8_out = [_]catalog.Dtype{ .bfloat16, .bfloat16 };
    try testing.expect(catalog.resolve("sushi_hc_read_u8", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NROWS", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_u8", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 2 } }, // INJ in {0,1}
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NROWS", .value = .{ .int = 1 } },
    }, &res));

    // sushi_hc_read_u8_nax: bf16 only, H in [512, 4096] step 512, R >= 64 step 64, INJ in {0, 1}.
    try testing.expect(catalog.resolve("sushi_hc_read_u8_nax", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(catalog.resolve("sushi_hc_read_u8_nax", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 0 } },
    }, &res));
    const u8_f16_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .float16 },
        .{ .name = "act_in", .dtype = .float16 },
        .{ .name = "uw_q", .dtype = .uint32 },
        .{ .name = "uw_s", .dtype = .float16 },
        .{ .name = "uw_b", .dtype = .float16 },
        .{ .name = "ipart_in", .dtype = .float32 },
    };
    const u8_f16_out = [_]catalog.Dtype{ .float16, .float16 };
    try testing.expect(!catalog.resolve("sushi_hc_read_u8_nax", &u8_f16_in, &u8_f16_out, &.{
        .{ .name = "T", .value = .{ .dtype = .float16 } }, // bf16 only
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_u8_nax", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 768 } }, // H % 512 != 0
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_u8_nax", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 96 } }, // R % 64 != 0
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_u8_nax", &u8_in, &u8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 2 } }, // INJ in {0, 1}
    }, &res));

    // sushi_hc_read_d8_nax: bf16 only, H in [512, 4096] step 512, R >= 64 step 64, INJ in {0, 1}, counted 4-output signature.
    const d8_nax_out = [_]catalog.Dtype{ .bfloat16, .float32, .float32, .uint32 };
    try testing.expect(catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_nax_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_nax_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 0 } },
    }, &res));
    const d8_f16_in = [_]catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .float16 },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = .float16 },
        .{ .name = "dw_b", .dtype = .float16 },
        .{ .name = "iw", .dtype = .float16 },
    };
    const d8_nax_f16_out = [_]catalog.Dtype{ .float16, .float32, .float32, .uint32 };
    try testing.expect(!catalog.resolve("sushi_hc_read_d8_nax", &d8_f16_in, &d8_nax_f16_out, &.{
        .{ .name = "T", .value = .{ .dtype = .float16 } }, // bf16 only
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_nax_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 768 } }, // H % 512 != 0
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_nax_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 96 } }, // R % 64 != 0
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_nax_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "INJ", .value = .{ .int = 2 } }, // INJ in {0, 1}
    }, &res));
    try testing.expect(!catalog.resolve("sushi_hc_read_d8_nax", &d8_in, &d8_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H", .value = .{ .int = 2560 } },
        .{ .name = "R", .value = .{ .int = 320 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
    }, &res)); // rejects uncounted 2-output signature

    // sushi_attn_qsa256_packed: NSG in 1..8, BITS in {2,3,4,6,8}, GS in {32,64,128}, RATIO >= 1.
    const qp_in = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "k", .dtype = .uint32 },
        .{ .name = "v", .dtype = .uint32 },
        .{ .name = "scl", .dtype = .float32 },
        .{ .name = "blocks", .dtype = .int32 },
        .{ .name = "ksc", .dtype = .bfloat16 },
        .{ .name = "kbi", .dtype = .bfloat16 },
        .{ .name = "vsc", .dtype = .bfloat16 },
        .{ .name = "vbi", .dtype = .bfloat16 },
    };
    const qp_out = [_]catalog.Dtype{.bfloat16};
    try testing.expect(catalog.resolve("sushi_attn_qsa256_packed", &qp_in, &qp_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "BK", .value = .{ .int = 32 } },
        .{ .name = "RATIO", .value = .{ .int = 4 } },
        .{ .name = "BITS", .value = .{ .int = 3 } },
        .{ .name = "GS", .value = .{ .int = 128 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_attn_qsa256_packed", &qp_in, &qp_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 9 } },
        .{ .name = "BK", .value = .{ .int = 32 } },
        .{ .name = "RATIO", .value = .{ .int = 4 } },
        .{ .name = "BITS", .value = .{ .int = 4 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_attn_qsa256_packed", &qp_in, &qp_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 2 } },
        .{ .name = "BK", .value = .{ .int = 32 } },
        .{ .name = "RATIO", .value = .{ .int = 4 } },
        .{ .name = "BITS", .value = .{ .int = 5 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
    }, &res));

    // sushi_qsa_idx_q_norm_rope: HD in {128, 256}, RD in {32, 64, 128, 256}, RD <= HD.
    const iq_in = [_]catalog.RuntimeInput{
        .{ .name = "qk", .dtype = .bfloat16 },
        .{ .name = "qw", .dtype = .bfloat16 },
        .{ .name = "angles", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32, .scalar = true },
    };
    const iq_out = [_]catalog.Dtype{.bfloat16};
    try testing.expect(catalog.resolve("sushi_qsa_idx_q_norm_rope", &iq_in, &iq_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HD", .value = .{ .int = 128 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
    }, &res));
    try testing.expect(catalog.resolve("sushi_qsa_idx_q_norm_rope", &iq_in, &iq_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HD", .value = .{ .int = 256 } },
        .{ .name = "RD", .value = .{ .int = 256 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_qsa_idx_q_norm_rope", &iq_in, &iq_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HD", .value = .{ .int = 128 } },
        .{ .name = "RD", .value = .{ .int = 256 } },
    }, &res));

    // sushi_qsa_tile_union + sushi_attn_qsa256_tiled[_packed]: RATIO divides BK=32, NSG in 1..8.
    const tu_in = [_]catalog.RuntimeInput{
        .{ .name = "blocks", .dtype = .int32 },
        .{ .name = "kl_in", .dtype = .int32, .scalar = true },
        .{ .name = "umax_in", .dtype = .int32, .scalar = true },
    };
    const tu_out = [_]catalog.Dtype{ .int32, .uint8, .int32 };
    try testing.expect(catalog.resolve("sushi_qsa_tile_union", &tu_in, &tu_out, &.{
        .{ .name = "RATIO", .value = .{ .int = 4 } },
    }, &res));
    const qtp_in = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "k", .dtype = .uint32 },
        .{ .name = "v", .dtype = .uint32 },
        .{ .name = "scl", .dtype = .float32 },
        .{ .name = "unique_blocks", .dtype = .int32 },
        .{ .name = "row_mask", .dtype = .uint8 },
        .{ .name = "tile_counts", .dtype = .int32 },
        .{ .name = "ksc", .dtype = .bfloat16 },
        .{ .name = "kbi", .dtype = .bfloat16 },
        .{ .name = "vsc", .dtype = .bfloat16 },
        .{ .name = "vbi", .dtype = .bfloat16 },
    };
    try testing.expect(catalog.resolve("sushi_attn_qsa256_tiled_packed", &qtp_in, &qp_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 6 } },
        .{ .name = "BK", .value = .{ .int = 32 } },
        .{ .name = "RATIO", .value = .{ .int = 4 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_attn_qsa256_tiled_packed", &qtp_in, &qp_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "BK", .value = .{ .int = 32 } },
        .{ .name = "RATIO", .value = .{ .int = 3 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
    }, &res));

    // sushi_gdn_verify_fold: TL >= 1, GATE_F32 in {0,1}, NT in {1024, 2048}, CAP in {2,4,9}.
    const vf_in = [_]catalog.RuntimeInput{
        .{ .name = "qkv", .dtype = .bfloat16 },
        .{ .name = "a_in", .dtype = .bfloat16 },
        .{ .name = "b_in", .dtype = .bfloat16 },
        .{ .name = "conv_state", .dtype = .bfloat16 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "conv_w", .dtype = .bfloat16 },
        .{ .name = "A_log", .dtype = .float32 },
        .{ .name = "dt_bias", .dtype = .bfloat16 },
        .{ .name = "q_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "k_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "z", .dtype = .bfloat16 },
        .{ .name = "norm_w", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32, .scalar = true },
    };
    const vf_out = [_]catalog.Dtype{ .bfloat16, .bfloat16, .float32, .float32, .bfloat16 };
    try testing.expect(catalog.resolve("sushi_gdn_verify_fold", &vf_in, &vf_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "GATE_F32", .value = .{ .int = 1 } },
        .{ .name = "HK", .value = .{ .int = 1 } },
        .{ .name = "HV", .value = .{ .int = 2 } },
        .{ .name = "DK", .value = .{ .int = 128 } },
        .{ .name = "DV", .value = .{ .int = 128 } },
        .{ .name = "C", .value = .{ .int = 512 } },
        .{ .name = "NT", .value = .{ .int = 1024 } },
        .{ .name = "SPLIT", .value = .{ .int = 1 } },
        .{ .name = "CAP", .value = .{ .int = 9 } },
        .{ .name = "TL", .value = .{ .int = 19 } },
        .{ .name = "SWISH", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_gdn_verify_fold", &vf_in, &vf_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "GATE_F32", .value = .{ .int = 1 } },
        .{ .name = "HK", .value = .{ .int = 1 } },
        .{ .name = "HV", .value = .{ .int = 2 } },
        .{ .name = "DK", .value = .{ .int = 128 } },
        .{ .name = "DV", .value = .{ .int = 128 } },
        .{ .name = "C", .value = .{ .int = 512 } },
        .{ .name = "NT", .value = .{ .int = 1024 } },
        .{ .name = "SPLIT", .value = .{ .int = 1 } },
        .{ .name = "CAP", .value = .{ .int = 9 } },
        .{ .name = "TL", .value = .{ .int = 0 } },
        .{ .name = "SWISH", .value = .{ .int = 1 } },
    }, &res));
    try testing.expect(!catalog.resolve("sushi_gdn_verify_fold", &vf_in, &vf_out, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "GATE_F32", .value = .{ .int = 2 } },
        .{ .name = "HK", .value = .{ .int = 1 } },
        .{ .name = "HV", .value = .{ .int = 2 } },
        .{ .name = "DK", .value = .{ .int = 128 } },
        .{ .name = "DV", .value = .{ .int = 128 } },
        .{ .name = "C", .value = .{ .int = 512 } },
        .{ .name = "NT", .value = .{ .int = 1024 } },
        .{ .name = "SPLIT", .value = .{ .int = 1 } },
        .{ .name = "CAP", .value = .{ .int = 9 } },
        .{ .name = "TL", .value = .{ .int = 5 } },
        .{ .name = "SWISH", .value = .{ .int = 1 } },
    }, &res));

    // gated_delta_pipelined_tb12 accepts InT=float32 (f16 checkpoints promote activations to f32).
    const gp_in = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "k", .dtype = .float32 },
        .{ .name = "v", .dtype = .float32 },
        .{ .name = "g", .dtype = .bfloat16 },
        .{ .name = "beta", .dtype = .float32 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "T", .dtype = .int32, .scalar = true },
    };
    const gp_out = [_]catalog.Dtype{ .bfloat16, .float32 };
    try testing.expect(catalog.resolve("gated_delta_pipelined_tb12", &gp_in, &gp_out, &.{
        .{ .name = "InT", .value = .{ .dtype = .float32 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "Dk", .value = .{ .int = 128 } },
        .{ .name = "Dv", .value = .{ .int = 128 } },
        .{ .name = "Hk", .value = .{ .int = 2 } },
        .{ .name = "Hv", .value = .{ .int = 4 } },
    }, &res));
    try testing.expectEqualStrings("sushi_k_gated_delta_pipelined_tb12_f32_f32_bf16_128__f32_f32_f32_bf16_f32_f32_i32s__bf16_f32", res.fnName());
}

test "fused hyper-connection multi-row read is bit-identical to single-row read across ROWS=1..9, BITS=2/4/8, INJ, WR" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED1234);
    const rnd = prng.random();

    const HC: c_int = 4;
    const H: c_int = 1024;
    const K: c_int = HC * H;
    const R: c_int = 320;
    const gs: u32 = 64;
    const eps: f32 = 1e-6;
    const max_rows: c_int = 9;

    const randF16 = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, dt: mlx.mlx_dtype, shape: []const c_int, scale: f32, offset: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale + offset;
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dt, st));
            return out;
        }
    }.f;
    const Q = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };
    const quantRandom = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, dt: mlx.mlx_dtype, rows: c_int, cols: c_int, b: c_int) !Q {
            const buf = try a.alloc(f32, @intCast(rows * cols));
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
            const sh = [_]c_int{ rows, cols };
            const w32 = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wb);
            try mlx.check(mlx.mlx_astype(&wb, w32, dt, st));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, wb, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(b), "affine", .{}, st));
            var q: Q = undefined;
            q.w = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.w, triple, 0));
            q.sc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.sc, triple, 1));
            q.bi = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.bi, triple, 2));
            return q;
        }
    }.f;
    const readBytes = struct {
        fn f(a: std.mem.Allocator, arr: mlx.mlx_array) ![]u8 {
            try mlx.check(mlx.mlx_array_eval(arr));
            const nb = mlx.mlx_array_size(arr) * 2;
            const p = mlx.mlx_array_data_uint8(arr) orelse return error.ReadFailed;
            const out = try a.alloc(u8, nb);
            @memcpy(out, p[0..nb]);
            return out;
        }
    }.f;

    for ([_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() }) |s| {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const x_all = try randF16(allocator, rnd, s, .bfloat16, &.{ 1, max_rows, K }, 4.0, 0.0);
        defer _ = mlx.mlx_array_free(x_all);
        const wo_all = try randF16(allocator, rnd, s, .bfloat16, &.{ 1, max_rows, H }, 2.0, 0.0);
        defer _ = mlx.mlx_array_free(wo_all);
        const wi_all = try randF16(allocator, rnd, s, .bfloat16, &.{ 1, max_rows, HC, 1 }, 2.0, 1.0);
        defer _ = mlx.mlx_array_free(wi_all);
        const nw = try randF16(allocator, rnd, s, .bfloat16, &.{ HC, H }, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(nw);
        const iw = try randF16(allocator, rnd, s, .bfloat16, &.{ K, HC }, 0.1, 0.0);
        defer _ = mlx.mlx_array_free(iw);

        for ([_]u32{ 2, 4, 8 }) |bits| {
            const down = try quantRandom(allocator, rnd, s, .bfloat16, R, K, @intCast(bits));
            defer {
                _ = mlx.mlx_array_free(down.w);
                _ = mlx.mlx_array_free(down.sc);
                _ = mlx.mlx_array_free(down.bi);
            }
            const up = try quantRandom(allocator, rnd, s, .bfloat16, K, R, @intCast(bits));
            defer {
                _ = mlx.mlx_array_free(up.w);
                _ = mlx.mlx_array_free(up.sc);
                _ = mlx.mlx_array_free(up.bi);
            }
            const arms: []const [2]bool = if (bits == 8)
                &.{ .{ true, true }, .{ true, false }, .{ false, true }, .{ false, false } }
            else
                &.{ .{ true, true }, .{ false, false } };
            for (arms) |arm| {
                const use_inj = arm[0];
                const use_wr = arm[1];
                // Compute single-row reference outputs for each row 0..max_rows-1.
                var ref_mix = try allocator.alloc(u8, @intCast(max_rows * H * 2));
                defer allocator.free(ref_mix);
                var ref_inj = try allocator.alloc(u8, @intCast(max_rows * HC * 2));
                defer allocator.free(ref_inj);
                var ref_str = try allocator.alloc(u8, @intCast(max_rows * K * 2));
                defer allocator.free(ref_str);
                const HcReadOutT = HcFusedOut;
                var o1s: [@intCast(max_rows)]HcReadOutT = undefined;
                var o1_made: usize = 0;
                defer {
                    for (o1s[0..o1_made]) |o1| {
                        _ = mlx.mlx_array_free(o1.mixed);
                        if (o1.inj.ctx != null) _ = mlx.mlx_array_free(o1.inj);
                        if (o1.stream.ctx != null) _ = mlx.mlx_array_free(o1.stream);
                    }
                }
                var oms: [4]HcReadOutT = undefined;
                var om_made: usize = 0;
                defer {
                    for (oms[0..om_made]) |om| {
                        _ = mlx.mlx_array_free(om.mixed);
                        if (om.inj.ctx != null) _ = mlx.mlx_array_free(om.inj);
                        if (om.stream.ctx != null) _ = mlx.mlx_array_free(om.stream);
                    }
                }
                const eval_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                for (0..@intCast(max_rows)) |ri| {
                    const r_c: c_int = @intCast(ri);
                    var xr = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(xr);
                    try mlx.check(mlx.mlx_slice(&xr, x_all, &.{ 0, r_c, 0 }, 3, &.{ 1, r_c + 1, K }, 3, &.{ 1, 1, 1 }, 3, s));
                    var wor = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wor);
                    try mlx.check(mlx.mlx_slice(&wor, wo_all, &.{ 0, r_c, 0 }, 3, &.{ 1, r_c + 1, H }, 3, &.{ 1, 1, 1 }, 3, s));
                    var wir = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wir);
                    try mlx.check(mlx.mlx_slice(&wir, wi_all, &.{ 0, r_c, 0, 0 }, 4, &.{ 1, r_c + 1, HC, 1 }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                    const pend: ?HcPending = if (use_wr) .{ .out = wor, .inj = wir } else null;
                    const o1 = (try hcReadFused(s, xr, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, if (use_inj) iw else .{ .ctx = null }, eps, HC, H, bits, gs, pend)) orelse return error.HcFusedDeclined;
                    o1s[ri] = o1;
                    o1_made += 1;
                    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, o1.mixed));
                    if (use_inj) try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, o1.inj));
                    if (use_wr) try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, o1.stream));
                }
                for ([_]c_int{ 2, 4, 8, 9 }, 0..) |rows, oi| {
                    var xm = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(xm);
                    try mlx.check(mlx.mlx_slice(&xm, x_all, &.{ 0, 0, 0 }, 3, &.{ 1, rows, K }, 3, &.{ 1, 1, 1 }, 3, s));
                    var wom = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wom);
                    try mlx.check(mlx.mlx_slice(&wom, wo_all, &.{ 0, 0, 0 }, 3, &.{ 1, rows, H }, 3, &.{ 1, 1, 1 }, 3, s));
                    var wim = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wim);
                    try mlx.check(mlx.mlx_slice(&wim, wi_all, &.{ 0, 0, 0, 0 }, 4, &.{ 1, rows, HC, 1 }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                    const pend: ?HcPending = if (use_wr) .{ .out = wom, .inj = wim } else null;
                    const om = (try hcReadFused(s, xm, 1, rows, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, if (use_inj) iw else .{ .ctx = null }, eps, HC, H, bits, gs, pend)) orelse return error.HcFusedDeclined;
                    oms[oi] = om;
                    om_made += 1;
                    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, om.mixed));
                    if (use_inj) try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, om.inj));
                    if (use_wr) try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, om.stream));
                }
                try mlx.check(mlx.mlx_eval(eval_vec));
                for (0..@intCast(max_rows)) |ri| {
                    const o1 = o1s[ri];
                    const mix1 = try readBytes(allocator, o1.mixed);
                    defer allocator.free(mix1);
                    @memcpy(ref_mix[ri * @as(usize, @intCast(H * 2)) ..][0..@intCast(H * 2)], mix1);
                    if (use_inj) {
                        const inj1 = try readBytes(allocator, o1.inj);
                        defer allocator.free(inj1);
                        @memcpy(ref_inj[ri * @as(usize, @intCast(HC * 2)) ..][0..@intCast(HC * 2)], inj1);
                    }
                    if (use_wr) {
                        const str1 = try readBytes(allocator, o1.stream);
                        defer allocator.free(str1);
                        @memcpy(ref_str[ri * @as(usize, @intCast(K * 2)) ..][0..@intCast(K * 2)], str1);
                    }
                }
                for ([_]c_int{ 2, 4, 8, 9 }, 0..) |rows, oi| {
                    const om = oms[oi];
                    const mm = try readBytes(allocator, om.mixed);
                    defer allocator.free(mm);
                    try testing.expectEqualSlices(u8, ref_mix[0..@intCast(rows * H * 2)], mm);
                    if (use_inj) {
                        const im = try readBytes(allocator, om.inj);
                        defer allocator.free(im);
                        try testing.expectEqualSlices(u8, ref_inj[0..@intCast(rows * HC * 2)], im);
                    }
                    if (use_wr) {
                        const sm = try readBytes(allocator, om.stream);
                        defer allocator.free(sm);
                        try testing.expectEqualSlices(u8, ref_str[0..@intCast(rows * K * 2)], sm);
                    }
                }
            }
        }

        // Cover HC_FUSED_U RIT > 4 fallback branch (R=640, BITS=8 => R_by_p=160 => RIT=5)
        // and float16 dtype parity across multi-row reads.
        const extra_cases = [_]struct { dt: mlx.mlx_dtype, r_dim: c_int }{
            .{ .dt = .bfloat16, .r_dim = 640 },
            .{ .dt = .float16, .r_dim = 320 },
        };
        for (extra_cases) |ec| {
            const xe = try randF16(allocator, rnd, s, ec.dt, &.{ 1, 4, K }, 4.0, 0.0);
            defer _ = mlx.mlx_array_free(xe);
            const nwe = try randF16(allocator, rnd, s, ec.dt, &.{ HC, H }, 1.0, 1.0);
            defer _ = mlx.mlx_array_free(nwe);
            const iwe = try randF16(allocator, rnd, s, ec.dt, &.{ K, HC }, 0.1, 0.0);
            defer _ = mlx.mlx_array_free(iwe);
            const de = try quantRandom(allocator, rnd, s, ec.dt, ec.r_dim, K, 8);
            defer {
                _ = mlx.mlx_array_free(de.w);
                _ = mlx.mlx_array_free(de.sc);
                _ = mlx.mlx_array_free(de.bi);
            }
            const ue = try quantRandom(allocator, rnd, s, ec.dt, K, ec.r_dim, 8);
            defer {
                _ = mlx.mlx_array_free(ue.w);
                _ = mlx.mlx_array_free(ue.sc);
                _ = mlx.mlx_array_free(ue.bi);
            }
            var ref_m = try allocator.alloc(u8, @intCast(4 * H * 2));
            defer allocator.free(ref_m);
            for (0..4) |ri| {
                const r_c: c_int = @intCast(ri);
                var xr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xr);
                try mlx.check(mlx.mlx_slice(&xr, xe, &.{ 0, r_c, 0 }, 3, &.{ 1, r_c + 1, K }, 3, &.{ 1, 1, 1 }, 3, s));
                const o1 = (try hcReadFused(s, xr, 1, 1, nwe, de.w, de.sc, de.bi, ue.w, ue.sc, ue.bi, iwe, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
                defer {
                    _ = mlx.mlx_array_free(o1.mixed);
                    if (o1.inj.ctx != null) _ = mlx.mlx_array_free(o1.inj);
                }
                const m1 = try readBytes(allocator, o1.mixed);
                defer allocator.free(m1);
                @memcpy(ref_m[ri * @as(usize, @intCast(H * 2)) ..][0..@intCast(H * 2)], m1);
            }
            for ([_]c_int{ 3, 4 }) |rows| {
                var xm = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xm);
                try mlx.check(mlx.mlx_slice(&xm, xe, &.{ 0, 0, 0 }, 3, &.{ 1, rows, K }, 3, &.{ 1, 1, 1 }, 3, s));
                const om = (try hcReadFused(s, xm, 1, rows, nwe, de.w, de.sc, de.bi, ue.w, ue.sc, ue.bi, iwe, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
                defer {
                    _ = mlx.mlx_array_free(om.mixed);
                    if (om.inj.ctx != null) _ = mlx.mlx_array_free(om.inj);
                }
                const mm = try readBytes(allocator, om.mixed);
                defer allocator.free(mm);
                try testing.expectEqualSlices(u8, ref_m[0..@intCast(rows * H * 2)], mm);
            }
        }
    }
}

test "pleGatherBf16 inside an active Cooler narrow arena waits only for token_ids without draining open Layer 0 dispatches" {
    try mlx.requireGpu();
    const t = std.testing;
    const core = @import("../tensor/core.zig");
    const qwen4_exp = @import("qwen4_exp.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = t.allocator;
    xfm.s = mlx.engine.stream();
    xfm.config.vocab_size = 16;
    const scope = mlx.engine.enter(xfm.s);
    defer scope.end();

    const hash = try qwen4_exp.NgramHash.init(16, 2, 1, 4, 4, 12345, 0, 0);
    const dim: u32 = 4;
    const map_bytes = try t.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), @intCast(hash.total_rows * dim * 2));
    defer t.allocator.free(map_bytes);
    const words = std.mem.bytesAsSlice(u16, map_bytes);
    for (words, 0..) |*w, i| w.* = @intCast(0x3f80 + (i % 64));
    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .inline_bytes = map_bytes,
            .rows = hash.total_rows,
            .dim = dim,
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = dim,
            .scols = 0,
        },
    };
    xfm.arch_state.qwen4.model = &qstate;

    const vals = [_]f32{ 0.5, 3.0, -1.0, 2.0 };
    const host = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(host);
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_add(&logits, host, host, xfm.s));
    try mlx.check(mlx.mlx_array_eval(logits));

    // Sample token id (= 1) in pass 1 and hand it off to GPU before entering the narrow arena.
    var token = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(token);
    try mlx.check(mlx.mlx_argmax_axis(&token, logits, -1, false, xfm.s));
    try handOverIdsWriter(xfm.s, token);

    var cache = try KVCache.init(t.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;
    var ctx = ForwardCtx{
        .cache = &cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    var entry = SSMCacheEntry{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
    };

    const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.narrowArenaDestroy(na) catch {};
    try core.beginNarrowOn(na);
    var ended = false;
    defer if (!ended) core.abortNarrow();

    // Encode Layer 0 work into the active narrow arena pass before calling pleGatherBf16.
    var layer = mlx.mlx_array_new();
    defer if (layer.ctx != null) {
        _ = mlx.mlx_array_free(layer);
    };
    try mlx.check(mlx.mlx_multiply(&layer, logits, logits, xfm.s));
    try t.expect(mlx.engine.openDispatches() > 0);

    var pk: [dim]u16 = @splat(0);
    try pleGatherBf16(&xfm, &ctx, token, &entry, 0, 1, &pk, false);
    // Regression check: mlx_array_eval inside an active arena calls evalPoint() -> syncState(),
    // which would have drained Layer 0 (openDispatches() == 0). waitWritten keeps Layer 0 open.
    try t.expect(mlx.engine.openDispatches() > 0);

    var expected_row: [1]i64 = undefined;
    hash.rowIds(&.{hash.eos}, &.{1}, &expected_row);
    const row_off: usize = @intCast(expected_row[0] * dim);
    try t.expectEqualSlices(u16, words[row_off .. row_off + dim], &pk);

    try mlx.check(mlx.mlx_array_eval(layer));
    _ = mlx.mlx_array_free(layer);
    layer = .{ .ctx = null };
    try core.endNarrow();
    ended = true;
}

test "fused hyper-connection fast8 Qwen4-35B-A3B geometry: 3 dispatches at rows=1 and rows=4, zero late pipelines, bit-identical" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x35BA3B);
    const rnd = prng.random();
    const HC: c_int = 4;
    const H: c_int = 2048;
    const K: c_int = HC * H;
    const R: c_int = 256;
    const gs: u32 = 64;
    const eps: f32 = 1e-6;

    const x_all = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 4, K }, 4.0, s);
    defer _ = mlx.mlx_array_free(x_all);
    const wo_all = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 4, H }, 2.0, s);
    defer _ = mlx.mlx_array_free(wo_all);
    const wi_all = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 4, HC, 1 }, 2.0, s);
    defer _ = mlx.mlx_array_free(wi_all);
    const nw = try test_support.attn256RandBf16Scaled(rnd, &.{ HC, H }, 1.0, s);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try test_support.attn256RandBf16Scaled(rnd, &.{ K, HC }, 0.1, s);
    defer _ = mlx.mlx_array_free(iw);
    const down = try quantizedHc(s, rnd, R, K, 8);
    defer for (down) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const up = try quantizedHc(s, rnd, K, R, 8);
    defer for (up) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_array_eval(x_all));
    try mlx.check(mlx.mlx_array_eval(wo_all));
    try mlx.check(mlx.mlx_array_eval(wi_all));
    try mlx.check(mlx.mlx_array_eval(nw));
    try mlx.check(mlx.mlx_array_eval(iw));
    for (down) |a| try mlx.check(mlx.mlx_array_eval(a));
    for (up) |a| try mlx.check(mlx.mlx_array_eval(a));

    const late0 = mlx.engine.latePipelines();
    for ([_][2]bool{ .{ true, true }, .{ true, false }, .{ false, true }, .{ false, false } }) |arm| {
        const use_inj = arm[0];
        const use_wr = arm[1];
        const ref_mix = try allocator.alloc(u8, @intCast(4 * H * 2));
        defer allocator.free(ref_mix);
        const ref_inj = try allocator.alloc(u8, @intCast(4 * HC * 2));
        defer allocator.free(ref_inj);
        const ref_str = try allocator.alloc(u8, @intCast(4 * K * 2));
        defer allocator.free(ref_str);

        for (0..4) |ri| {
            const rc: c_int = @intCast(ri);
            var xr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_slice(&xr, x_all, &.{ 0, rc, 0 }, 3, &.{ 1, rc + 1, K }, 3, &.{ 1, 1, 1 }, 3, s));
            var wor = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wor);
            try mlx.check(mlx.mlx_slice(&wor, wo_all, &.{ 0, rc, 0 }, 3, &.{ 1, rc + 1, H }, 3, &.{ 1, 1, 1 }, 3, s));
            var wir = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wir);
            try mlx.check(mlx.mlx_slice(&wir, wi_all, &.{ 0, rc, 0, 0 }, 4, &.{ 1, rc + 1, HC, 1 }, 4, &.{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_array_eval(xr));
            try mlx.check(mlx.mlx_array_eval(wor));
            try mlx.check(mlx.mlx_array_eval(wir));
            const d0 = mlx.engine.stats().dispatches;
            const builds0 = hc_fused_cfg_builds;
            const pend: ?HcPending = if (use_wr) .{ .out = wor, .inj = wir } else null;
            const o1 = (try hcReadFused(s, xr, 1, 1, nw, down[0], down[1], down[2], up[0], up[1], up[2], if (use_inj) iw else .{ .ctx = null }, eps, HC, H, 8, gs, pend)) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(o1.mixed);
                if (o1.inj.ctx != null) _ = mlx.mlx_array_free(o1.inj);
                if (o1.stream.ctx != null) _ = mlx.mlx_array_free(o1.stream);
            }
            try testing.expectEqual(@as(u64, 3), mlx.engine.stats().dispatches - d0);
            if (ri > 0) try testing.expectEqual(builds0, hc_fused_cfg_builds);
            try mlx.check(mlx.mlx_array_eval(o1.mixed));
            @memcpy(ref_mix[ri * @as(usize, @intCast(H * 2)) ..][0..@intCast(H * 2)], mlx.mlx_array_data_uint8(o1.mixed).?[0..@intCast(H * 2)]);
            if (use_inj) {
                try mlx.check(mlx.mlx_array_eval(o1.inj));
                @memcpy(ref_inj[ri * @as(usize, @intCast(HC * 2)) ..][0..@intCast(HC * 2)], mlx.mlx_array_data_uint8(o1.inj).?[0..@intCast(HC * 2)]);
            }
            if (use_wr) {
                try mlx.check(mlx.mlx_array_eval(o1.stream));
                @memcpy(ref_str[ri * @as(usize, @intCast(K * 2)) ..][0..@intCast(K * 2)], mlx.mlx_array_data_uint8(o1.stream).?[0..@intCast(K * 2)]);
            }
        }

        const d4 = mlx.engine.stats().dispatches;
        const pend4: ?HcPending = if (use_wr) .{ .out = wo_all, .inj = wi_all } else null;
        const o4 = (try hcReadFused(s, x_all, 1, 4, nw, down[0], down[1], down[2], up[0], up[1], up[2], if (use_inj) iw else .{ .ctx = null }, eps, HC, H, 8, gs, pend4)) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(o4.mixed);
            if (o4.inj.ctx != null) _ = mlx.mlx_array_free(o4.inj);
            if (o4.stream.ctx != null) _ = mlx.mlx_array_free(o4.stream);
        }
        try testing.expectEqual(@as(u64, 3), mlx.engine.stats().dispatches - d4);
        try mlx.check(mlx.mlx_array_eval(o4.mixed));
        try testing.expectEqualSlices(u8, ref_mix, mlx.mlx_array_data_uint8(o4.mixed).?[0..@intCast(4 * H * 2)]);
        if (use_inj) {
            try mlx.check(mlx.mlx_array_eval(o4.inj));
            try testing.expectEqualSlices(u8, ref_inj, mlx.mlx_array_data_uint8(o4.inj).?[0..@intCast(4 * HC * 2)]);
        }
        if (use_wr) {
            try mlx.check(mlx.mlx_array_eval(o4.stream));
            try testing.expectEqualSlices(u8, ref_str, mlx.mlx_array_data_uint8(o4.stream).?[0..@intCast(4 * K * 2)]);
        }
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "fused hyper-connection fast8 matches the unfused op chain per element (bf16 and f16, plain and pending)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const gpu = mlx.gpuStream();
    const eng = mlx.engine.stream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xFA578C);
    const rnd = prng.random();

    const randF16 = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, dt: mlx.mlx_dtype, shape: []const c_int, scale: f32, offset: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale + offset;
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dt, st));
            return out;
        }
    }.f;
    const Q = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };
    const quantRandom = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, dt: mlx.mlx_dtype, rows: c_int, cols: c_int) !Q {
            const buf = try a.alloc(f32, @intCast(rows * cols));
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
            const sh = [_]c_int{ rows, cols };
            const w32 = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wb);
            try mlx.check(mlx.mlx_astype(&wb, w32, dt, st));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, wb, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
            var q: Q = undefined;
            q.w = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.w, triple, 0));
            q.sc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.sc, triple, 1));
            q.bi = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.bi, triple, 2));
            return q;
        }
    }.f;
    const checkClose = struct {
        fn f(a: std.mem.Allocator, ref_s: mlx.mlx_stream, ref: mlx.mlx_array, val_s: mlx.mlx_stream, val: mlx.mlx_array, n: usize) !void {
            const rh = try a.alloc(f32, n);
            defer a.free(rh);
            const gh = try a.alloc(f32, n);
            defer a.free(gh);
            try testReadF32(ref, rh, ref_s);
            try testReadF32(val, gh, val_s);
            var worst: f32 = 0;
            var wr: f32 = 0;
            var wg: f32 = 0;
            var dot: f64 = 0;
            var nr: f64 = 0;
            var ng: f64 = 0;
            for (rh, gh) |r, g| {
                dot += @as(f64, r) * g;
                nr += @as(f64, r) * r;
                ng += @as(f64, g) * g;
                const tol = 0.02 * @abs(r) + 0.008;
                const diff = @abs(r - g);
                if (diff > tol and diff / tol > worst) {
                    worst = diff / tol;
                    wr = r;
                    wg = g;
                }
            }
            if (worst > 0 or dot / @sqrt(nr * ng) < 0.9999) {
                std.debug.print("fast8 hc op-chain parity: n={d} cos={d:.6} worst diff/tol={d:.2} ref={d:.5} got={d:.5}\n", .{ n, dot / @sqrt(nr * ng), worst, wr, wg });
                return error.HcFusedParity;
            }
        }
    }.f;
    const runRef = struct {
        fn f(st: mlx.mlx_stream, dt: mlx.mlx_dtype, x_in: mlx.mlx_array, nw: mlx.mlx_array, down: Q, up: Q, iw: mlx.mlx_array, ones: mlx.mlx_array, eps: f32, hc: c_int, h: c_int) !struct { mixed: mlx.mlx_array, inj: mlx.mlx_array } {
            const k = hc * h;
            const shape4 = [_]c_int{ 1, 1, hc, h };
            const flat_shape = [_]c_int{ 1, 1, k };
            var x4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x4);
            try mlx.check(mlx.mlx_reshape(&x4, x_in, &shape4, 4, st));
            var n4raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n4raw);
            try mlx.check(mlx.mlx_fast_rms_norm(&n4raw, x4, ones, eps, st));
            var n4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n4);
            try mlx.check(mlx.mlx_multiply(&n4, n4raw, nw, st));
            var n_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n_flat);
            try mlx.check(mlx.mlx_reshape(&n_flat, n4, &flat_shape, 3, st));
            const d = try qmatmulBits(n_flat, down.w, down.sc, down.bi, 8, 64, .affine, st);
            defer _ = mlx.mlx_array_free(d);
            var dsig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dsig);
            try mlx.check(mlx.mlx_sigmoid(&dsig, d, st));
            var act = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(act);
            try mlx.check(mlx.mlx_multiply(&act, d, dsig, st));
            const u = try qmatmulBits(act, up.w, up.sc, up.bi, 8, 64, .affine, st);
            defer _ = mlx.mlx_array_free(u);
            var uu4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(uu4);
            try mlx.check(mlx.mlx_reshape(&uu4, u, &shape4, 4, st));
            var usig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(usig);
            try mlx.check(mlx.mlx_sigmoid(&usig, uu4, st));
            var prod = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(prod);
            try mlx.check(mlx.mlx_multiply(&prod, usig, n4, st));
            var ref_mixed = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ref_mixed);
            try mlx.check(mlx.mlx_mean_axis(&ref_mixed, prod, 2, false, st));
            var iraw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(iraw);
            try mlx.check(mlx.mlx_matmul(&iraw, n_flat, iw, st));
            var isig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(isig);
            try mlx.check(mlx.mlx_sigmoid(&isig, iraw, st));
            const two_f32 = mlx.mlx_array_new_float(2.0);
            defer _ = mlx.mlx_array_free(two_f32);
            var two = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(two);
            try mlx.check(mlx.mlx_astype(&two, two_f32, dt, st));
            var ref_inj = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ref_inj);
            try mlx.check(mlx.mlx_multiply(&ref_inj, isig, two, st));
            return .{ .mixed = ref_mixed, .inj = ref_inj };
        }
    }.f;

    const Case = struct { dt: mlx.mlx_dtype, h: c_int, r: c_int };
    const cases = [_]Case{
        .{ .dt = .bfloat16, .h = 512, .r = 64 },
        .{ .dt = .float16, .h = 512, .r = 64 },
        .{ .dt = .bfloat16, .h = 2048, .r = 256 },
    };
    const HC: c_int = 4;
    const gs: u32 = 64;
    const eps: f32 = 1e-6;
    const late0 = mlx.engine.latePipelines();

    for (cases) |c| {
        const K = HC * c.h;
        try testing.expect(hcFused8Eligible(HC, c.h, c.r, 8, @intCast(gs)));

        const x = try randF16(allocator, rnd, gpu, c.dt, &.{ 1, 1, K }, 4.0, 0.0);
        defer _ = mlx.mlx_array_free(x);
        const nw = try randF16(allocator, rnd, gpu, c.dt, &.{ HC, c.h }, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(nw);
        const iw = try randF16(allocator, rnd, gpu, c.dt, &.{ K, HC }, 0.1, 0.0);
        defer _ = mlx.mlx_array_free(iw);
        const wo = try randF16(allocator, rnd, gpu, c.dt, &.{ 1, 1, c.h }, 2.0, 0.0);
        defer _ = mlx.mlx_array_free(wo);
        const wi = try randF16(allocator, rnd, gpu, c.dt, &.{ 1, 1, HC, 1 }, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(wi);
        const ones = try randF16(allocator, rnd, gpu, c.dt, &.{c.h}, 0.0, 1.0);
        defer _ = mlx.mlx_array_free(ones);
        const down = try quantRandom(allocator, rnd, gpu, c.dt, c.r, K);
        defer {
            _ = mlx.mlx_array_free(down.w);
            _ = mlx.mlx_array_free(down.sc);
            _ = mlx.mlx_array_free(down.bi);
        }
        const up = try quantRandom(allocator, rnd, gpu, c.dt, K, c.r);
        defer {
            _ = mlx.mlx_array_free(up.w);
            _ = mlx.mlx_array_free(up.sc);
            _ = mlx.mlx_array_free(up.bi);
        }
        // Unfused plain (WR=0) reference.
        const ref_plain = try runRef(gpu, c.dt, x, nw, down, up, iw, ones, eps, HC, c.h);
        defer {
            _ = mlx.mlx_array_free(ref_plain.mixed);
            _ = mlx.mlx_array_free(ref_plain.inj);
        }
        // Unfused pending-write (WR=1) reference: stream' = x + wo*wi, then read(stream').
        const shape4 = [_]c_int{ 1, 1, HC, c.h };
        const flat_shape = [_]c_int{ 1, 1, K };
        var x4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x4);
        try mlx.check(mlx.mlx_reshape(&x4, x, &shape4, 4, gpu));
        var out4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out4);
        try mlx.check(mlx.mlx_reshape(&out4, wo, &[_]c_int{ 1, 1, 1, c.h }, 4, gpu));
        var prod4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod4);
        try mlx.check(mlx.mlx_multiply(&prod4, out4, wi, gpu));
        var sum4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum4);
        try mlx.check(mlx.mlx_add(&sum4, x4, prod4, gpu));
        var ref_stream = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_stream);
        try mlx.check(mlx.mlx_reshape(&ref_stream, sum4, &flat_shape, 3, gpu));
        const ref_pend = try runRef(gpu, c.dt, ref_stream, nw, down, up, iw, ones, eps, HC, c.h);
        defer {
            _ = mlx.mlx_array_free(ref_pend.mixed);
            _ = mlx.mlx_array_free(ref_pend.inj);
        }

        // Evaluate inputs before entering Cooler engine scope.
        try mlx.check(mlx.mlx_array_eval(x));
        try mlx.check(mlx.mlx_array_eval(nw));
        try mlx.check(mlx.mlx_array_eval(iw));
        try mlx.check(mlx.mlx_array_eval(wo));
        try mlx.check(mlx.mlx_array_eval(wi));
        try mlx.check(mlx.mlx_array_eval(down.w));
        try mlx.check(mlx.mlx_array_eval(down.sc));
        try mlx.check(mlx.mlx_array_eval(down.bi));
        try mlx.check(mlx.mlx_array_eval(up.w));
        try mlx.check(mlx.mlx_array_eval(up.sc));
        try mlx.check(mlx.mlx_array_eval(up.bi));

        const got_plain, const got_pend = blk_eng: {
            const scope = mlx.engine.enter(eng);
            defer scope.end();
            const gp = (try hcReadFused(eng, x, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, c.h, 8, gs, null)) orelse return error.HcFusedDeclined;
            errdefer {
                _ = mlx.mlx_array_free(gp.mixed);
                _ = mlx.mlx_array_free(gp.inj);
            }
            const gpd = (try hcReadFused(eng, x, 1, 1, nw, down.w, down.sc, down.bi, up.w, up.sc, up.bi, iw, eps, HC, c.h, 8, gs, .{ .out = wo, .inj = wi })) orelse return error.HcFusedDeclined;
            break :blk_eng .{ gp, gpd };
        };
        defer {
            _ = mlx.mlx_array_free(got_plain.mixed);
            _ = mlx.mlx_array_free(got_plain.inj);
            _ = mlx.mlx_array_free(got_pend.mixed);
            _ = mlx.mlx_array_free(got_pend.inj);
            if (got_pend.stream.ctx != null) _ = mlx.mlx_array_free(got_pend.stream);
        }
        try testing.expect(got_pend.stream.ctx != null);
        try checkClose(allocator, gpu, ref_plain.mixed, eng, got_plain.mixed, @intCast(c.h));
        try checkClose(allocator, gpu, ref_plain.inj, eng, got_plain.inj, @intCast(HC));
        try checkClose(allocator, gpu, ref_stream, eng, got_pend.stream, @intCast(K));
        try checkClose(allocator, gpu, ref_pend.mixed, eng, got_pend.mixed, @intCast(c.h));
        try checkClose(allocator, gpu, ref_pend.inj, eng, got_pend.inj, @intCast(HC));
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "pleForward preserves LoopLayerExtra on a looped PLE layer without ple_fixed" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const qwen4_exp = @import("qwen4_exp.zig");

    const hc: c_int = 2;
    const hidden: c_int = 8;
    const flat_dim: c_int = hc * hidden;
    const ple_dim: c_int = 4;
    const k_dim: c_int = 2;

    // Minimal valid inline BF16 NgramTable (rows >= hash.total_rows, dim = ple_dim).
    const hash = try qwen4_exp.NgramHash.init(32, 2, 1, 8, 8, 7, 0, 1);
    const rows_u: usize = @intCast(hash.total_rows);
    const raw_bytes = try a.alloc(u8, rows_u * @as(usize, @intCast(ple_dim)) * 2);
    defer a.free(raw_bytes);
    @memset(raw_bytes, 0);
    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .inline_bytes = raw_bytes,
            .rows = hash.total_rows,
            .dim = @intCast(ple_dim),
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        },
    };
    defer qstate.deinit();

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = s;
    xfm.config.hc_count = @intCast(hc);
    xfm.config.hidden_size = @intCast(hidden);
    xfm.config.vocab_size = 32;
    xfm.config.ngram_size = 2;
    xfm.config.ple_conv_kernel = @intCast(k_dim);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.arch_state.qwen4.model = &qstate;
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));
    xfm.arch_state.qwen4.ones_hidden = ones_h;

    var key_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_w);
    try mlx.check(mlx.mlx_zeros(&key_w, &[_]c_int{ ple_dim, flat_dim }, 2, .bfloat16, s));
    var val_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(val_w);
    try mlx.check(mlx.mlx_zeros(&val_w, &[_]c_int{ ple_dim, hidden }, 2, .bfloat16, s));
    var norm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm_w);
    try mlx.check(mlx.mlx_ones(&norm_w, &[_]c_int{ hc, hidden }, 2, .bfloat16, s));
    var conv_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_zeros(&conv_w, &[_]c_int{ flat_dim, k_dim, 1 }, 3, .bfloat16, s));

    const pw: PleWeights = .{
        .key_w = key_w,
        .key_s = .{ .ctx = null },
        .key_b = .{ .ctx = null },
        .value_w = val_w,
        .value_s = .{ .ctx = null },
        .value_b = .{ .ctx = null },
        .norm_key = norm_w,
        .norm_query = norm_w,
        .norm_conv = norm_w,
        .conv_w = conv_w,
        .key = .{ .dense = key_w },
        .value = .{ .dense = val_w },
    };

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&entry, a, 1, null);
    var extra_conv = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&extra_conv, &[_]c_int{ 1, 3, 4 }, 3, .bfloat16, s));
    le.extra_ssm[0].conv_state = extra_conv;
    le.extra_ssm[0].initialized = true;

    var kv = try KVCache.init(a, 1);
    defer kv.deinit();
    var off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &kv,
        .moe_seq_offset = &off,
        .ssm_entries = (&entry)[0..1],
        .vision_embeddings = null,
        .capture_hidden = null,
        .arch_ctx = .{},
    };

    var stream_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_in);
    try mlx.check(mlx.mlx_ones(&stream_in, &[_]c_int{ 1, 1, flat_dim }, 3, .bfloat16, s));
    const tok_id: i32 = 3;
    const tok_arr = try mlx.newData(&tok_id, &[_]c_int{ 1, 1 }, .int32);
    defer _ = mlx.mlx_array_free(tok_arr);

    const out = try pleForward(&xfm, &ctx, stream_in, tok_arr, &pw, &entry, 0, 1, 1);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));

    // LoopLayerExtra and its extra-pass GDN state must survive pleForward when ple_fixed[0] == null.
    const le_after = qwen4_qsa_state.loopExtraOf(&entry) orelse return error.TestUnexpectedNull;
    try testing.expectEqual(le, le_after);
    try testing.expect(le_after.extra_ssm[0].initialized);
    try testing.expect(le_after.extra_ssm[0].conv_state.ctx != null);
    try testing.expect(entry.aux_state.ctx != null);
}

test "sushi_hc_read_d8_nu: catalog registration, bit-exactness across rows and inj, and probe-and-pick contract" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const allocator = testing.allocator;

    // 1. Catalog resolution & Cooler PSO reflection for both d8 variants.
    const d8_in = [_]hc_d8_catalog.RuntimeInput{
        .{ .name = "xn_in", .dtype = .bfloat16 },
        .{ .name = "dw_q", .dtype = .uint32 },
        .{ .name = "dw_s", .dtype = .bfloat16 },
        .{ .name = "dw_b", .dtype = .bfloat16 },
        .{ .name = "iw", .dtype = .bfloat16 },
    };
    const d8_out = [_]hc_d8_catalog.Dtype{ .bfloat16, .float32 };
    const targs8 = [_]hc_d8_catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "H", .value = .{ .int = 2048 } },
        .{ .name = "R", .value = .{ .int = 256 } },
        .{ .name = "INJ", .value = .{ .int = 1 } },
        .{ .name = "ROWS", .value = .{ .int = 8 } },
        .{ .name = "NROWS", .value = .{ .int = 8 } },
    };
    var res_full: hc_d8_catalog.Resolved = .{};
    var res_nu: hc_d8_catalog.Resolved = .{};
    try testing.expect(hc_d8_catalog.resolve("sushi_hc_read_d8", &d8_in, &d8_out, &targs8, &res_full));
    try testing.expect(hc_d8_catalog.resolve("sushi_hc_read_d8_nu", &d8_in, &d8_out, &targs8, &res_nu));

    var ints_full: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
    for (res_full.intSlice(), 0..) |ci, i| ints_full[i] = .{ .index = ci.index, .value = ci.value };
    const p_full = try hc_d8_stock.kernelConstantsMade(res_full.fnName(), res_full.hashKey(), &.{}, ints_full[0..res_full.n_ints]);

    var ints_nu: [hc_d8_catalog.max_fc_ints]hc_d8_metal.IntConstant = undefined;
    for (res_nu.intSlice(), 0..) |ci, i| ints_nu[i] = .{ .index = ci.index, .value = ci.value };
    const p_nu = try hc_d8_stock.kernelConstantsMade(res_nu.fnName(), res_nu.hashKey(), &.{}, ints_nu[0..res_nu.n_ints]);
    try testing.expect(p_nu.max_threads >= p_full.max_threads);
    if (p_full.max_threads == 384) try testing.expect(p_nu.max_threads >= 640);

    // 2. No-guess JSON pick contract: malformed, foreign device, and mismatched PSO caps all return null.
    const dev = try hc_d8_metal.device();
    const reg_id = hcD8DeviceRegistryId(dev);
    const gen = hc_d8_device.current().generation;
    for ([_][]const u8{
        "[]",
        "{\"picks\":[]}",
        "{\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":123}}}",
        "{\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unknown-arm\",\"identity\":{\"registry_id\":\"1\"}}}}",
    }) |bad_json| {
        try testing.expectEqual(@as(?HcD8Variant, null), readHcD8PickFromJson(allocator, bad_json, "sushi_hc_read_d8.rows8", reg_id, gen, p_full.max_threads, p_nu.max_threads, true));
    }
    const foreign_json =
        \\{"version":1,"picks":{"foreign":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-disable","identity":{"registry_id":"999999999999"},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}]}}}
    ;
    try testing.expectEqual(@as(?HcD8Variant, null), readHcD8PickFromJson(allocator, foreign_json, "sushi_hc_read_d8.rows8", reg_id, gen, p_full.max_threads, p_nu.max_threads, true));

    const wrong_cap_json = try std.fmt.allocPrint(
        allocator,
        "{{\"version\":1,\"picks\":{{\"cap\":{{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{{\"registry_id\":\"{d}\"}},\"variants\":[{{\"label\":\"unroll-full\",\"max_threads_per_tg\":999}},{{\"label\":\"unroll-disable\",\"max_threads_per_tg\":{d}}}]}}}}}}",
        .{ reg_id, p_nu.max_threads },
    );
    defer allocator.free(wrong_cap_json);
    try testing.expectEqual(@as(?HcD8Variant, null), readHcD8PickFromJson(allocator, wrong_cap_json, "sushi_hc_read_d8.rows8", reg_id, gen, p_full.max_threads, p_nu.max_threads, true));

    const match_json = try std.fmt.allocPrint(
        allocator,
        "{{\"version\":1,\"picks\":{{\"hit\":{{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{{\"registry_id\":\"{d}\"}},\"variants\":[{{\"label\":\"unroll-full\",\"max_threads_per_tg\":{d}}},{{\"label\":\"unroll-disable\",\"max_threads_per_tg\":{d}}}]}}}}}}",
        .{ reg_id, p_full.max_threads, p_nu.max_threads },
    );
    defer allocator.free(match_json);
    try testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readHcD8PickFromJson(allocator, match_json, "sushi_hc_read_d8.rows8", reg_id, gen, p_full.max_threads, p_nu.max_threads, true));

    // 3. Bit-exactness between unroll-full and unroll-disable on Sushi Cooler across ROWS and INJ.
    const gpu = mlx.gpuStream();
    const eng = mlx.engine.stream();
    var prng = std.Random.DefaultPrng.init(0x51a8_d808);
    const rnd = prng.random();
    const H: c_int = 2048;
    const R: c_int = 256;
    const HC: c_int = 4;
    const K: c_int = HC * H;
    const gs: u32 = 64;

    const makeRandBf16 = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, shape: []const c_int, scale: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale;
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, .bfloat16, st));
            return out;
        }
    }.f;

    const nw = try makeRandBf16(allocator, rnd, gpu, &.{ HC, H }, 0.5);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try makeRandBf16(allocator, rnd, gpu, &.{ K, HC }, 0.25);
    defer _ = mlx.mlx_array_free(iw);
    const dw_elems: usize = @intCast(R * @divExact(K, 4));
    const dw_host = try allocator.alloc(u32, dw_elems);
    defer allocator.free(dw_host);
    for (dw_host) |*w| w.* = rnd.int(u32);
    const dw = mlx.mlx_array_new_data(dw_host.ptr, &[_]c_int{ R, @divExact(K, 4) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(dw);
    const ds = try makeRandBf16(allocator, rnd, gpu, &.{ R, @divExact(K, 64) }, 0.125);
    defer _ = mlx.mlx_array_free(ds);
    const db = try makeRandBf16(allocator, rnd, gpu, &.{ R, @divExact(K, 64) }, 0.125);
    defer _ = mlx.mlx_array_free(db);
    const uw_elems: usize = @intCast(K * @divExact(R, 4));
    const uw_host = try allocator.alloc(u32, uw_elems);
    defer allocator.free(uw_host);
    for (uw_host) |*w| w.* = rnd.int(u32);
    const uw = mlx.mlx_array_new_data(uw_host.ptr, &[_]c_int{ K, @divExact(R, 4) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(uw);
    const us = try makeRandBf16(allocator, rnd, gpu, &.{ K, @divExact(R, 64) }, 0.125);
    defer _ = mlx.mlx_array_free(us);
    const ub = try makeRandBf16(allocator, rnd, gpu, &.{ K, @divExact(R, 64) }, 0.125);
    defer _ = mlx.mlx_array_free(ub);
    for ([_]mlx.mlx_array{ nw, iw, dw, ds, db, uw, us, ub }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

    defer resetHcD8PickStateForTest();
    for ([_]c_int{ 2, 7, 8, 9, 13 }) |rows| {
        const x = try makeRandBf16(allocator, rnd, gpu, &.{ 1, rows, K }, 1.0);
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_array_eval(x));
        for ([_]bool{ true, false }) |with_inj| {
            const iw_arg: mlx.mlx_array = if (with_inj) iw else .{ .ctx = null };
            const scope = mlx.engine.enter(eng);
            defer scope.end();

            forceHcD8VariantForTest(.unroll_full);
            const out_full = (try hcReadFused(eng, x, 1, rows, nw, dw, ds, db, uw, us, ub, iw_arg, 1e-6, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(out_full.mixed);
                if (out_full.inj.ctx != null) _ = mlx.mlx_array_free(out_full.inj);
            }

            forceHcD8VariantForTest(.unroll_disable);
            const out_nu = (try hcReadFused(eng, x, 1, rows, nw, dw, ds, db, uw, us, ub, iw_arg, 1e-6, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(out_nu.mixed);
                if (out_nu.inj.ctx != null) _ = mlx.mlx_array_free(out_nu.inj);
            }

            try testing.expect(try hcD8ArrayBytesEqual(out_full.mixed, out_nu.mixed, .bfloat16, @intCast(rows * H)));
            if (with_inj) try testing.expect(try hcD8ArrayBytesEqual(out_full.inj, out_nu.inj, .bfloat16, @intCast(rows * HC)));
        }
    }

    // 4. Cold-cache probe-and-record writes a valid pick entry and hits cache on subsequent settle.
    resetHcD8PickStateForTest();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = tmp_buf[0..try tmp.dir.realPath(testing.io, &tmp_buf)];
    const cache_file = try std.fs.path.join(allocator, &.{ tmp_root, "pick.json" });
    defer allocator.free(cache_file);

    setHcD8TestCacheForTest(cache_file, false);
    defer resetHcD8PickStateForTest();
    const chosen1 = blk_probe: {
        const scope = mlx.engine.enter(eng);
        defer scope.end();
        break :blk_probe try chooseHcFused8DVariant(eng, H, R, 64, 1, .bfloat16, 7);
    };
    const probes_after_first = @atomicLoad(usize, &hc_d8_live_probes, .monotonic);
    const want_probes: usize = if (p_nu.max_threads > p_full.max_threads) 1 else 0;
    try testing.expectEqual(want_probes, probes_after_first);

    // Clear in-memory slots only: second lookup must hit the written pick.json without re-probing.
    clearHcD8MemorySlotsForTest();
    const chosen2 = blk_cached: {
        const scope = mlx.engine.enter(eng);
        defer scope.end();
        break :blk_cached try chooseHcFused8DVariant(eng, H, R, 64, 1, .bfloat16, 7);
    };
    try testing.expectEqual(chosen1, chosen2);
    try testing.expectEqual(probes_after_first, @atomicLoad(usize, &hc_d8_live_probes, .monotonic));
}

test "qwen4 hc: qwen4_moe (H=2048, R=256) joined verify reads match per-row hcReadFused and HcPrepared keys on lowrank" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;

    var xfm = testTrunk("qwen4_moe");
    xfm.s = s;
    xfm.allocator = a;
    xfm.cells = .{};
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 2048;
    xfm.config.hc_lowrank = 256;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.arch_state.qwen4.model = @ptrFromInt(0x1000);

    var owned = std.ArrayList(mlx.mlx_array).empty;
    defer {
        for (owned.items) |arr| _ = mlx.mlx_array_free(arr);
        owned.deinit(a);
    }
    var prng = std.Random.DefaultPrng.init(0x2048);
    const rnd = prng.random();
    const rand = test_support.attn256RandBf16;
    const MakeWeights = struct {
        fn build(alloc: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), r: std.Random, st: mlx.mlx_stream, h: c_int, rank: c_int) !HcWeights {
            const k = 4 * h;
            const nw = try rand(r, &.{ 4, h }, st);
            try list.append(alloc, nw);
            const iw = try rand(r, &.{ k, 4 }, st);
            try list.append(alloc, iw);
            const down_f = try rand(r, &.{ rank, k }, st);
            defer _ = mlx.mlx_array_free(down_f);
            var dq = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(dq);
            try mlx.check(mlx.mlx_quantize(&dq, down_f, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
            var down: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            for (&down, 0..) |*dst, i| {
                try mlx.check(mlx.mlx_vector_array_get(dst, dq, i));
                try list.append(alloc, dst.*);
            }
            const up_f = try rand(r, &.{ k, rank }, st);
            defer _ = mlx.mlx_array_free(up_f);
            var uq = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(uq);
            try mlx.check(mlx.mlx_quantize(&uq, up_f, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
            var up: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            for (&up, 0..) |*dst, i| {
                try mlx.check(mlx.mlx_vector_array_get(dst, uq, i));
                try list.append(alloc, dst.*);
            }
            return .{
                .norm_w = nw,
                .down_w = down[0],
                .down_s = down[1],
                .down_b = down[2],
                .up_w = up[0],
                .up_s = up[1],
                .up_b = up[2],
                .inject_flat = iw,
            };
        }
    };

    const w256 = try MakeWeights.build(a, &owned, rnd, s, 2048, 256);
    const h0 = try rand(rnd, &.{ 1, 2, 8192 }, s);
    try owned.append(a, h0);
    const h1 = try rand(rnd, &.{ 1, 2, 8192 }, s);
    try owned.append(a, h1);
    const Row = struct { h: mlx.mlx_array, seq: c_int, pending: ?HcPending };
    var rows = [_]Row{
        .{ .h = h0, .seq = 2, .pending = null },
        .{ .h = h1, .seq = 2, .pending = null },
    };
    const verify_moe_mod = @import("../verify_moe.zig");
    verify_moe_mod.group_rows = 2;
    defer verify_moe_mod.group_rows = 1;
    const got = (try hcReadVerifyRows(&xfm, &rows, &w256)) orelse return error.VerifyRowsDeclined;
    defer {
        for (got) |*r| r.deinit();
        a.free(got);
    }
    for (rows, got) |row, actual| {
        const want = (try hcReadFused(s, row.h, 1, row.seq, w256.norm_w, w256.down_w, w256.down_s, w256.down_b, w256.up_w, w256.up_s, w256.up_b, w256.inject_flat, 1e-6, 4, 2048, 8, 64, null)) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(want.mixed);
            _ = mlx.mlx_array_free(want.inj);
        }
        try test_support.qkvExpectBitsEqual(s, actual.mixed, want.mixed);
        try test_support.qkvExpectBitsEqual(s, actual.inj, want.inj);
    }

    // Same width=2 and hidden=2048 with distinct lowrank (256 vs 512) must not alias a cached prepared closure.
    if (verifySharedHardware() and !mlx.engine.isStream(s)) {
        const p256 = (try hcReadPreparedWidth(s, h0, w256, 2, 1e-6, null, 16)) orelse return error.Prepared256Declined;
        defer {
            _ = mlx.mlx_array_free(p256.mixed);
            _ = mlx.mlx_array_free(p256.inj);
        }
        const w512 = try MakeWeights.build(a, &owned, rnd, s, 2048, 512);
        const p512 = (try hcReadPreparedWidth(s, h0, w512, 2, 1e-6, null, 16)) orelse return error.Prepared512Declined;
        defer {
            _ = mlx.mlx_array_free(p512.mixed);
            _ = mlx.mlx_array_free(p512.inj);
        }
        const want512 = (try hcReadFused(s, h0, 1, 2, w512.norm_w, w512.down_w, w512.down_s, w512.down_b, w512.up_w, w512.up_s, w512.up_b, w512.inject_flat, 1e-6, 4, 2048, 8, 64, null)) orelse return error.HcFused512Declined;
        defer {
            _ = mlx.mlx_array_free(want512.mixed);
            _ = mlx.mlx_array_free(want512.inj);
        }
        try test_support.qkvExpectBitsEqual(s, p512.mixed, want512.mixed);
        try test_support.qkvExpectBitsEqual(s, p512.inj, want512.inj);

        // Unaligned hidden=128 or lowrank=32 must decline cleanly (null) rather than failing inside the closure callback.
        const nw_bad = try rand(rnd, &.{ 4, 128 }, s);
        try owned.append(a, nw_bad);
        const x_bad = try rand(rnd, &.{ 1, 2, 512 }, s);
        try owned.append(a, x_bad);
        var w_bad = w256;
        w_bad.norm_w = nw_bad;
        try testing.expect((try hcReadPreparedWidth(s, x_bad, w_bad, 2, 1e-6, null, 16)) == null);

        var dw_bad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dw_bad);
        try mlx.check(mlx.mlx_zeros(&dw_bad, &.{ 32, 2048 }, 2, .uint32, s));
        var w_bad_r = w256;
        w_bad_r.down_w = dw_bad;
        try testing.expect((try hcReadPreparedWidth(s, h0, w_bad_r, 2, 1e-6, null, 16)) == null);
    }
}

test "qwen4 hc: hcReadFusedFor declines cleanly at B=32 S=1 when scalars.rms_eps_arr is null" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;

    var xfm = testTrunk("qwen4_moe");
    xfm.s = s;
    xfm.allocator = a;
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 2048;
    xfm.config.hc_lowrank = 256;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.scalars.rms_eps_arr = .{ .ctx = null };

    var prng = std.Random.DefaultPrng.init(0x3201);
    const rnd = prng.random();
    const rand = test_support.attn256RandBf16;
    const stream = try rand(rnd, &.{ 32, 1, 8192 }, s);
    defer _ = mlx.mlx_array_free(stream);
    const nw = try rand(rnd, &.{ 4, 2048 }, s);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try rand(rnd, &.{ 8192, 4 }, s);
    defer _ = mlx.mlx_array_free(iw);
    const w: HcWeights = .{
        .norm_w = nw,
        .down_w = .{ .ctx = null },
        .down_s = .{ .ctx = null },
        .down_b = .{ .ctx = null },
        .up_w = .{ .ctx = null },
        .up_s = .{ .ctx = null },
        .up_b = .{ .ctx = null },
        .inject_flat = iw,
    };

    const got = try hcReadFusedFor(&xfm, stream, &w, 32, 1, null);
    defer if (got) |o| {
        if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
        _ = mlx.mlx_array_free(o.mixed);
        if (o.inj.ctx != null) _ = mlx.mlx_array_free(o.inj);
    };
    try testing.expect(got == null);
    try testing.expect((try hc_prefill.norm(s, stream, nw, iw, .{ .ctx = null }, 32, 1, null)) == null);
}

test "addVerifyPleBatch: 4-slot mixed-seq narrow and wide parity vs serial addVerifyPle" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const qwen4_exp = @import("qwen4_exp.zig");
    const engram_store = @import("../engram_store.zig");

    const hc: c_int = 2;
    const hidden: c_int = 8;
    const flat_dim: c_int = hc * hidden;
    const head_dim: c_int = 4;
    const k_dim: c_int = 2;

    // ngram_size=3, heads_per_ngram=4 => nh=8 heads/token, emb_dim=32.
    const hash = try qwen4_exp.NgramHash.init(64, 3, 4, 8, 8, 13, 0, 1);
    const emb_dim: c_int = @intCast(@as(usize, @intCast(head_dim)) * hash.n_heads);
    const rows_u: usize = @intCast(hash.total_rows);
    const raw_bytes = try a.alloc(u8, rows_u * @as(usize, @intCast(head_dim)) * 2);
    defer a.free(raw_bytes);
    var prng = std.Random.DefaultPrng.init(0x5EED_B47C);
    const rnd = prng.random();
    for (0..rows_u * @as(usize, @intCast(head_dim))) |idx| {
        // Non-zero finite bf16 values in ~[-0.5, 0.5].
        const f: f32 = (rnd.float(f32) - 0.5);
        const u: u32 = @bitCast(f);
        const bf: u16 = @intCast(u >> 16);
        std.mem.writeInt(u16, raw_bytes[idx * 2 ..][0..2], bf, .little);
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fname = "ple_table_bf16.bin";
    {
        const f = try tmp.dir.createFile(testing.io, fname, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io, raw_bytes);
    }
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = tmp_buf[0..try tmp.dir.realPath(testing.io, &tmp_buf)];
    const path = try std.fs.path.joinZ(a, &.{ tmp_root, fname });
    defer a.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    const pool = try engram_store.BatchPool.create(a);

    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .fd = fd,
            .pool = pool,
            .rows = hash.total_rows,
            .dim = @intCast(head_dim),
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        },
    };
    defer qstate.deinit();

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = s;
    xfm.config.hc_count = @intCast(hc);
    xfm.config.hidden_size = @intCast(hidden);
    xfm.config.vocab_size = 64;
    xfm.config.ngram_size = 3;
    xfm.config.ple_conv_kernel = @intCast(k_dim);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.spec_capture_ssm = true;
    xfm.arch_state.qwen4.model = &qstate;
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));
    xfm.arch_state.qwen4.ones_hidden = ones_h;

    const rand = test_support.attn256RandBf16;
    const key_w = try rand(rnd, &.{ emb_dim, flat_dim }, s);
    defer _ = mlx.mlx_array_free(key_w);
    const val_w = try rand(rnd, &.{ emb_dim, hidden }, s);
    defer _ = mlx.mlx_array_free(val_w);
    const norm_k = try rand(rnd, &.{ hc, hidden }, s);
    defer _ = mlx.mlx_array_free(norm_k);
    const norm_q = try rand(rnd, &.{ hc, hidden }, s);
    defer _ = mlx.mlx_array_free(norm_q);
    const norm_c = try rand(rnd, &.{ hc, hidden }, s);
    defer _ = mlx.mlx_array_free(norm_c);
    const conv_w = try rand(rnd, &.{ flat_dim, k_dim, 1 }, s);
    defer _ = mlx.mlx_array_free(conv_w);

    const pw: PleWeights = .{
        .key_w = key_w,
        .key_s = .{ .ctx = null },
        .key_b = .{ .ctx = null },
        .value_w = val_w,
        .value_s = .{ .ctx = null },
        .value_b = .{ .ctx = null },
        .norm_key = norm_k,
        .norm_query = norm_q,
        .norm_conv = norm_c,
        .conv_w = conv_w,
        .key = .{ .dense = key_w },
        .value = .{ .dense = val_w },
    };

    const Row = struct {
        ctx: *ForwardCtx,
        entries: []SSMCacheEntry,
        h: mlx.mlx_array,
        pending: ?HcPending,
        tokens: mlx.mlx_array,
        seq: c_int,
        generation: u64,
    };

    // Subcase A (narrow: 8 tokens * 8 heads = 64 rows == MAX_ROWS) &
    // Subcase B (wide: 12 tokens * 8 heads = 96 rows > MAX_ROWS => runWideBf16).
    const cases = [_][4]c_int{
        .{ 1, 2, 3, 2 },
        .{ 3, 4, 2, 3 },
    };
    for (cases, 0..) |seqs, case_idx| {
        var kv_s = try KVCache.init(a, 1);
        defer kv_s.deinit();
        var kv_b = try KVCache.init(a, 1);
        defer kv_b.deinit();
        var off_s: usize = 0;
        var off_b: usize = 0;

        var entries_s: [4][1]SSMCacheEntry = undefined;
        var entries_b: [4][1]SSMCacheEntry = undefined;
        var ctxs_s: [4]ForwardCtx = undefined;
        var ctxs_b: [4]ForwardCtx = undefined;
        var rows_s: [4]Row = undefined;
        var rows_b: [4]Row = undefined;
        var n_init: usize = 0;
        defer for (0..n_init) |i| {
            _ = mlx.mlx_array_free(rows_s[i].h);
            _ = mlx.mlx_array_free(rows_s[i].tokens);
            _ = mlx.mlx_array_free(rows_b[i].h);
            _ = mlx.mlx_array_free(rows_b[i].tokens);
            ssmFreeQsaState(&entries_s[i][0]);
            ssmFreeQsaState(&entries_b[i][0]);
            if (entries_s[i][0].aux_state.ctx != null) _ = mlx.mlx_array_free(entries_s[i][0].aux_state);
            if (entries_s[i][0].spec_ple_input.ctx != null) _ = mlx.mlx_array_free(entries_s[i][0].spec_ple_input);
            if (entries_b[i][0].aux_state.ctx != null) _ = mlx.mlx_array_free(entries_b[i][0].aux_state);
            if (entries_b[i][0].spec_ple_input.ctx != null) _ = mlx.mlx_array_free(entries_b[i][0].spec_ple_input);
        };

        for (0..4) |i| {
            const seq = seqs[i];
            const h_in = try rand(rnd, &.{ 1, seq, flat_dim }, s);
            var h_dup = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&h_dup, h_in));
            var tok_vals: [4]i32 = undefined;
            for (0..@intCast(seq)) |j| tok_vals[j] = @intCast((i * 11 + j * 5 + case_idx * 7 + 3) % 60);
            const tok_s = try mlx.newData(&tok_vals, &.{ 1, seq }, .int32);
            const tok_b = try mlx.newData(&tok_vals, &.{ 1, seq }, .int32);

            entries_s[i][0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            entries_b[i][0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            if (i % 2 == 1) {
                entries_s[i][0].ple_prev_valid = true;
                entries_s[i][0].ple_prev = .{ @intCast(10 + i), @intCast(20 + i), 0, 0, 0, 0, 0, 0 };
                entries_b[i][0].ple_prev_valid = true;
                entries_b[i][0].ple_prev = entries_s[i][0].ple_prev;
            }
            ctxs_s[i] = .{ .cache = &kv_s, .moe_seq_offset = &off_s, .ssm_entries = entries_s[i][0..1], .vision_embeddings = null, .capture_hidden = null, .arch_ctx = .{} };
            ctxs_b[i] = .{ .cache = &kv_b, .moe_seq_offset = &off_b, .ssm_entries = entries_b[i][0..1], .vision_embeddings = null, .capture_hidden = null, .arch_ctx = .{} };
            rows_s[i] = .{ .ctx = &ctxs_s[i], .entries = entries_s[i][0..1], .h = h_in, .pending = null, .tokens = tok_s, .seq = seq, .generation = 100 + i };
            rows_b[i] = .{ .ctx = &ctxs_b[i], .entries = entries_b[i][0..1], .h = h_dup, .pending = null, .tokens = tok_b, .seq = seq, .generation = 100 + i };
            n_init += 1;
        }

        const runs_before_serial = pool.runs.load(.monotonic);
        for (&rows_s, 0..) |*row, i| {
            xfm.fwd_gen = row.generation;
            try addVerifyPle(&xfm, row, &pw, 0, i);
        }
        const runs_after_serial = pool.runs.load(.monotonic);
        try testing.expectEqual(runs_before_serial + 4, runs_after_serial);

        const wide_before_batch = pool.wide_preads.load(.monotonic);
        xfm.fwd_gen = 0;
        try addVerifyPleBatch(&xfm, &rows_b, &pw, 0);
        const runs_after_batch = pool.runs.load(.monotonic);
        try testing.expectEqual(runs_after_serial + 1, runs_after_batch);
        if (case_idx == 1) {
            try testing.expect(pool.wide_preads.load(.monotonic) > wide_before_batch);
        }
        try testing.expectEqual(@as(u64, 103), xfm.fwd_gen);

        for (0..4) |i| {
            try test_support.qkvExpectBitsEqual(s, rows_b[i].h, rows_s[i].h);
            try testing.expectEqual(entries_s[i][0].ple_prev_valid, entries_b[i][0].ple_prev_valid);
            try testing.expectEqualSlices(u32, &entries_s[i][0].ple_prev, &entries_b[i][0].ple_prev);
            try testing.expectEqual(entries_s[i][0].spec_ple_len, entries_b[i][0].spec_ple_len);
            try testing.expectEqualSlices(u32, entries_s[i][0].spec_ple_tokens[0..entries_s[i][0].spec_ple_len], entries_b[i][0].spec_ple_tokens[0..entries_b[i][0].spec_ple_len]);
            try test_support.qkvExpectBitsEqual(s, entries_b[i][0].aux_state, entries_s[i][0].aux_state);
            try test_support.qkvExpectBitsEqual(s, entries_b[i][0].spec_ple_input, entries_s[i][0].spec_ple_input);
        }
    }
}

test "addVerifyPleBatch: gather failure and verify_fault_after_ple_row never half-mutate untouched slots" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const qwen4_exp = @import("qwen4_exp.zig");

    const hc: c_int = 2;
    const hidden: c_int = 8;
    const flat_dim: c_int = hc * hidden;
    const head_dim: c_int = 4;
    const k_dim: c_int = 2;

    const hash = try qwen4_exp.NgramHash.init(32, 2, 1, 8, 8, 7, 0, 1);
    const rows_u: usize = @intCast(hash.total_rows);
    const raw_bytes = try a.alloc(u8, rows_u * @as(usize, @intCast(head_dim)) * 2);
    defer a.free(raw_bytes);
    @memset(raw_bytes, 0);

    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .inline_bytes = raw_bytes,
            .rows = hash.total_rows,
            .dim = @intCast(head_dim),
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        },
    };
    defer qstate.deinit();

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = s;
    xfm.config.hc_count = @intCast(hc);
    xfm.config.hidden_size = @intCast(hidden);
    xfm.config.vocab_size = 32;
    xfm.config.ngram_size = 2;
    xfm.config.ple_conv_kernel = @intCast(k_dim);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.spec_capture_ssm = true;
    xfm.arch_state.qwen4.model = &qstate;
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));
    xfm.arch_state.qwen4.ones_hidden = ones_h;

    var key_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_w);
    try mlx.check(mlx.mlx_zeros(&key_w, &[_]c_int{ head_dim, flat_dim }, 2, .bfloat16, s));
    var val_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(val_w);
    try mlx.check(mlx.mlx_zeros(&val_w, &[_]c_int{ head_dim, hidden }, 2, .bfloat16, s));
    var norm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm_w);
    try mlx.check(mlx.mlx_ones(&norm_w, &[_]c_int{ hc, hidden }, 2, .bfloat16, s));
    var conv_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_zeros(&conv_w, &[_]c_int{ flat_dim, k_dim, 1 }, 3, .bfloat16, s));
    const pw: PleWeights = .{
        .key_w = key_w,
        .key_s = .{ .ctx = null },
        .key_b = .{ .ctx = null },
        .value_w = val_w,
        .value_s = .{ .ctx = null },
        .value_b = .{ .ctx = null },
        .norm_key = norm_w,
        .norm_query = norm_w,
        .norm_conv = norm_w,
        .conv_w = conv_w,
        .key = .{ .dense = key_w },
        .value = .{ .dense = val_w },
    };

    const Row = struct {
        ctx: *ForwardCtx,
        entries: []SSMCacheEntry,
        h: mlx.mlx_array,
        pending: ?HcPending,
        tokens: mlx.mlx_array,
        seq: c_int,
        generation: u64,
    };

    var kv = try KVCache.init(a, 1);
    defer kv.deinit();
    var off: usize = 0;
    var entries: [4][1]SSMCacheEntry = undefined;
    var ctxs: [4]ForwardCtx = undefined;
    var rows: [4]Row = undefined;
    var n_init: usize = 0;
    defer for (0..n_init) |i| {
        _ = mlx.mlx_array_free(rows[i].h);
        _ = mlx.mlx_array_free(rows[i].tokens);
        if (entries[i][0].aux_state.ctx != null) _ = mlx.mlx_array_free(entries[i][0].aux_state);
        if (entries[i][0].spec_ple_input.ctx != null) _ = mlx.mlx_array_free(entries[i][0].spec_ple_input);
    };
    for (0..4) |i| {
        var h_in = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&h_in, &[_]c_int{ 1, 2, flat_dim }, 3, .bfloat16, s));
        const tok_vals = [_]i32{ @intCast(i + 2), @intCast(i + 6) };
        const tok = try mlx.newData(&tok_vals, &.{ 1, 2 }, .int32);
        entries[i][0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        ctxs[i] = .{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = entries[i][0..1], .vision_embeddings = null, .capture_hidden = null, .arch_ctx = .{} };
        rows[i] = .{ .ctx = &ctxs[i], .entries = entries[i][0..1], .h = h_in, .pending = null, .tokens = tok, .seq = 2, .generation = 10 + i };
        n_init += 1;
    }

    // Subcase A: gather failure (truncated inline_bytes) must leave ALL 4 entries untouched.
    qstate.table.inline_bytes = raw_bytes[0..0];
    try expectError(error.NgramReadFailed, addVerifyPleBatch(&xfm, &rows, &pw, 0));
    for (0..4) |i| {
        try testing.expect(!entries[i][0].ple_prev_valid);
        try testing.expectEqual(@as(u8, 0), entries[i][0].spec_ple_len);
        try testing.expect(entries[i][0].aux_state.ctx == null);
    }

    // Subcase B: verify_fault_after_ple_row = 1 must leave rows 2..3 completely untouched.
    qstate.table.inline_bytes = raw_bytes;
    qwen4_common.verify_fault_after_ple_row = 1;
    defer {
        qwen4_common.verify_fault_after_ple_row = null;
        mlx.fault.disarm();
    }
    try testing.expect(if (addVerifyPleBatch(&xfm, &rows, &pw, 0)) false else |_| true);
    try testing.expect(entries[0][0].ple_prev_valid);
    try testing.expect(entries[0][0].spec_ple_len > 0);
    for (2..4) |i| {
        try testing.expect(!entries[i][0].ple_prev_valid);
        try testing.expectEqual(@as(u8, 0), entries[i][0].spec_ple_len);
        try testing.expect(entries[i][0].aux_state.ctx == null);
    }
}

test "qwen4 hc: sushi_hc_read_u8_nax Cooler multi-tile (rows=1,16,17) 0-ULP width-invariant, SIMD parity, and sealed zero-late" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    const was_sealed = hc_d8_core.sealed;
    mlx.engine.enabled = true;
    defer {
        hc_d8_core.sealed = was_sealed;
        test_support.restoreEngine(was);
    }
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x5538_4E41);
    const rnd = prng.random();
    const HC: c_int = 4;
    const H: c_int = 2560;
    const K: c_int = HC * H;
    const R: c_int = 256;
    const gs: u32 = 64;
    const eps: f32 = 1e-6;
    const N: c_int = 17;

    const x_all = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, N, K }, 2.0, s);
    defer _ = mlx.mlx_array_free(x_all);
    const nw = try test_support.attn256RandBf16Scaled(rnd, &.{ HC, H }, 1.0, s);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try test_support.attn256RandBf16Scaled(rnd, &.{ K, HC }, 0.1, s);
    defer _ = mlx.mlx_array_free(iw);
    const down = try quantizedHc(s, rnd, R, K, 8);
    defer for (down) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const up = try quantizedHc(s, rnd, K, R, 8);
    defer for (up) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_array_eval(x_all));
    try mlx.check(mlx.mlx_array_eval(nw));
    try mlx.check(mlx.mlx_array_eval(iw));
    for (down) |a| try mlx.check(mlx.mlx_array_eval(a));
    for (up) |a| try mlx.check(mlx.mlx_array_eval(a));

    // Pre-warm n8 (via nr=1 only; n8 is NROWS-independent) plus d8_nax & u8_nax PSOs before sealing Cooler.
    // Deliberately do NOT warm SIMD d8 for rows=16/17 so any silent fallback to SIMD d8 trips latePipelines() under seal.
    hc_d8_core.sealed = false;
    for ([_]c_int{ 0, 1 }) |inj| {
        try warmHcU8NaxCoolerPso(H, R, inj, .bfloat16);
        const simd_warm = sushi_exl3.device.forceMatrix(false);
        defer simd_warm.end();
        var x_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_sub);
        try mlx.check(mlx.mlx_slice(&x_sub, x_all, &.{ 0, 0, 0 }, 3, &.{ 1, 1, K }, 3, &.{ 1, 1, 1 }, 3, s));
        const ow = (try hcReadFused(s, x_sub, 1, 1, nw, down[0], down[1], down[2], up[0], up[1], up[2], if (inj == 1) iw else .{ .ctx = null }, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
        _ = mlx.mlx_array_free(ow.mixed);
        if (ow.inj.ctx != null) _ = mlx.mlx_array_free(ow.inj);
        if (ow.stream.ctx != null) _ = mlx.mlx_array_free(ow.stream);
    }

    for ([_]bool{ false, true }) |use_inj| {
        const inj_idx: usize = @intFromBool(use_inj);
        const iw_arg: mlx.mlx_array = if (use_inj) iw else .{ .ctx = null };

        // Seal Cooler strictly around NAX hcReadFused calls (rows=17, 16, 1) so helper casts stay outside the sealed window.
        hc_d8_core.sealed = true;
        const late0 = mlx.engine.latePipelines();

        const d17 = mlx.engine.stats().dispatches;
        const o17 = (try hcReadFused(s, x_all, 1, N, nw, down[0], down[1], down[2], up[0], up[1], up[2], iw_arg, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(o17.mixed);
            if (o17.inj.ctx != null) _ = mlx.mlx_array_free(o17.inj);
            if (o17.stream.ctx != null) _ = mlx.mlx_array_free(o17.stream);
        }
        try testing.expectEqual(@as(u64, 3), mlx.engine.stats().dispatches - d17);
        try testing.expect(hc_fused_slots[1][@intCast(N)][inj_idx][0].?.key.d8_nax);
        try mlx.check(mlx.mlx_array_eval(o17.mixed));
        if (use_inj) try mlx.check(mlx.mlx_array_eval(o17.inj));
        {
            const ctr = try hc_d8_core.counterPage();
            defer hc_d8_core.release(ctr);
            for (std.mem.bytesAsSlice(u32, try hc_d8_core.hostBytes(ctr))[0..mlx.engine.counter_words]) |w| {
                try testing.expectEqual(@as(u32, 0), w);
            }
        }

        // Exact full-tile check (rows=16): 3 dispatches and 0-ULP identical to rows 0..15 of o17.
        var x16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x16);
        try mlx.check(mlx.mlx_slice(&x16, x_all, &.{ 0, 0, 0 }, 3, &.{ 1, 16, K }, 3, &.{ 1, 1, 1 }, 3, s));
        const d16 = mlx.engine.stats().dispatches;
        const o16 = (try hcReadFused(s, x16, 1, 16, nw, down[0], down[1], down[2], up[0], up[1], up[2], iw_arg, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(o16.mixed);
            if (o16.inj.ctx != null) _ = mlx.mlx_array_free(o16.inj);
            if (o16.stream.ctx != null) _ = mlx.mlx_array_free(o16.stream);
        }
        try testing.expectEqual(@as(u64, 3), mlx.engine.stats().dispatches - d16);
        try testing.expect(hc_fused_slots[1][16][inj_idx][0].?.key.d8_nax);
        try mlx.check(mlx.mlx_array_eval(o16.mixed));
        if (use_inj) try mlx.check(mlx.mlx_array_eval(o16.inj));

        const mix17_bytes = mlx.mlx_array_data_uint8(o17.mixed).?[0..@intCast(N * H * 2)];
        const inj17_bytes = if (use_inj) mlx.mlx_array_data_uint8(o17.inj).?[0..@intCast(N * HC * 2)] else &[_]u8{};
        try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(o16.mixed).?[0..@intCast(16 * H * 2)], mix17_bytes[0..@intCast(16 * H * 2)]);
        if (use_inj) {
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(o16.inj).?[0..@intCast(16 * HC * 2)], inj17_bytes[0..@intCast(16 * HC * 2)]);
        }

        // Spot-check row 0 (tile 0), row 15 (tile 0 tail), and row 16 (tile 1 partial row) for 0-ULP width invariance vs rows=1.
        for ([_]c_int{ 0, 15, 16 }) |rc| {
            var xr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_slice(&xr, x_all, &.{ 0, rc, 0 }, 3, &.{ 1, rc + 1, K }, 3, &.{ 1, 1, 1 }, 3, s));
            const o1 = (try hcReadFused(s, xr, 1, 1, nw, down[0], down[1], down[2], up[0], up[1], up[2], iw_arg, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(o1.mixed);
                if (o1.inj.ctx != null) _ = mlx.mlx_array_free(o1.inj);
                if (o1.stream.ctx != null) _ = mlx.mlx_array_free(o1.stream);
            }
            try testing.expect(hc_fused_slots[1][1][inj_idx][0].?.key.d8_nax);
            try mlx.check(mlx.mlx_array_eval(o1.mixed));
            const row_off: usize = @intCast(rc * H * 2);
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(o1.mixed).?[0..@intCast(H * 2)], mix17_bytes[row_off..][0..@intCast(H * 2)]);
            if (use_inj) {
                try mlx.check(mlx.mlx_array_eval(o1.inj));
                const inj_off: usize = @intCast(rc * HC * 2);
                try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(o1.inj).?[0..@intCast(HC * 2)], inj17_bytes[inj_off..][0..@intCast(HC * 2)]);
            }
        }
        {
            const ctr = try hc_d8_core.counterPage();
            defer hc_d8_core.release(ctr);
            for (std.mem.bytesAsSlice(u32, try hc_d8_core.hostBytes(ctr))[0..mlx.engine.counter_words]) |w| {
                try testing.expectEqual(@as(u32, 0), w);
            }
        }
        try testing.expectEqual(late0, mlx.engine.latePipelines());

        // Unseal before GPU astype comparison helpers so cast_bf16_v cannot register as a late pipeline.
        hc_d8_core.sealed = false;
        {
            forceHcD8VariantForTest(.unroll_full);
            defer forceHcD8VariantForTest(null);
            const o17_forced = (try hcReadFused(s, x_all, 1, N, nw, down[0], down[1], down[2], up[0], up[1], up[2], iw_arg, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
            defer {
                _ = mlx.mlx_array_free(o17_forced.mixed);
                if (o17_forced.inj.ctx != null) _ = mlx.mlx_array_free(o17_forced.inj);
                if (o17_forced.stream.ctx != null) _ = mlx.mlx_array_free(o17_forced.stream);
            }
            try testing.expect(!hc_fused_slots[1][@intCast(N)][inj_idx][0].?.key.d8_nax);
            try testing.expect((try attn256MaxDiff(o17.mixed, o17_forced.mixed, s)) <= 0.02);
            if (use_inj) try testing.expect((try attn256MaxDiff(o17.inj, o17_forced.inj, s)) <= 0.01);
        }
        const simd = sushi_exl3.device.forceMatrix(false);
        defer simd.end();
        const o17_simd = (try hcReadFused(s, x_all, 1, N, nw, down[0], down[1], down[2], up[0], up[1], up[2], iw_arg, eps, HC, H, 8, gs, null)) orelse return error.HcFusedDeclined;
        defer {
            _ = mlx.mlx_array_free(o17_simd.mixed);
            if (o17_simd.inj.ctx != null) _ = mlx.mlx_array_free(o17_simd.inj);
            if (o17_simd.stream.ctx != null) _ = mlx.mlx_array_free(o17_simd.stream);
        }
        try testing.expect(!hc_fused_slots[1][@intCast(N)][inj_idx][0].?.key.d8_nax);
        try testing.expect((try attn256MaxDiff(o17.mixed, o17_simd.mixed, s)) <= 0.02);
        if (use_inj) try testing.expect((try attn256MaxDiff(o17.inj, o17_simd.inj, s)) <= 0.01);
    }
}

test "qwen4 hc: sealed Cooler NAX reads at 33, 48 and 64 rows match single rows exactly" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    const was_sealed = hc_d8_core.sealed;
    mlx.engine.enabled = true;
    defer {
        hc_d8_core.sealed = was_sealed;
        test_support.restoreEngine(was);
    }
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    try testing.expectEqual(@as(c_int, 64), hcFusedMaxRows(s));

    var prng = std.Random.DefaultPrng.init(0x4843_0064);
    const rnd = prng.random();
    const spots = [_]c_int{ 0, 15, 16, 32, 47, 63 };
    for ([_]c_int{ 2560, 2048 }) |h| {
        hc_d8_core.sealed = false;
        const k = 4 * h;
        const r = @divExact(h, 8);
        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 64, k }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);
        const nw = try test_support.attn256RandBf16Scaled(rnd, &.{ 4, h }, 1.0, s);
        defer _ = mlx.mlx_array_free(nw);
        const iw = try test_support.attn256RandBf16Scaled(rnd, &.{ k, 4 }, 0.1, s);
        defer _ = mlx.mlx_array_free(iw);
        const down = try quantizedHc(s, rnd, r, k, 8);
        defer for (down) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const up = try quantizedHc(s, rnd, k, r, 8);
        defer for (up) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for ([_]mlx.mlx_array{ x, nw, iw }) |a| try mlx.check(mlx.mlx_array_eval(a));
        for (down) |a| try mlx.check(mlx.mlx_array_eval(a));
        for (up) |a| try mlx.check(mlx.mlx_array_eval(a));

        for ([_]mlx.mlx_array{ .{ .ctx = null }, iw }, 0..) |inject, inj| {
            hc_d8_core.sealed = false;
            try warmHcU8NaxCoolerPso(h, r, @intCast(inj), .bfloat16);
            const late = mlx.engine.latePipelines();
            var mixed_ref: [spots.len][2560]u16 = undefined;
            var inj_ref: [spots.len][4]u16 = undefined;
            // The first single row warms N8. Reuse each single-row reference at all applicable widths.
            const singles: [spots.len]c_int = @splat(1);
            for (singles ++ [_]c_int{ 33, 48, 64 }, 0..) |rows, i| {
                const start = if (rows == 1) spots[i] else 0;
                var sub = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sub);
                try mlx.check(mlx.mlx_slice(&sub, x, &.{ 0, start, 0 }, 3, &.{ 1, start + rows, k }, 3, &.{ 1, 1, 1 }, 3, s));
                if (rows == 33 and inj == 0) {
                    const simd = sushi_exl3.device.forceMatrix(false);
                    defer simd.end();
                    try testing.expectEqual(@as(c_int, 32), hcFusedMaxRows(s));
                    try testing.expect((try hcReadFused(s, sub, 1, rows, nw, down[0], down[1], down[2], up[0], up[1], up[2], inject, 1e-6, 4, h, 8, 64, null)) == null);
                }
                hc_d8_core.sealed = i != 0;
                const before = mlx.engine.stats().dispatches;
                const out = (try hcReadFused(s, sub, 1, rows, nw, down[0], down[1], down[2], up[0], up[1], up[2], inject, 1e-6, 4, h, 8, 64, null)) orelse return error.HcFusedDeclined;
                defer {
                    _ = mlx.mlx_array_free(out.mixed);
                    if (out.inj.ctx != null) _ = mlx.mlx_array_free(out.inj);
                }
                try testing.expectEqual(@as(u64, 3), mlx.engine.stats().dispatches - before);
                const key = hc_fused_slots[1][@intCast(rows)][inj][0].?.key;
                try testing.expect(key.d8_nax and key.u8_nax);
                try testing.expectEqual(inj == 1, out.inj.ctx != null);
                inline for (.{ out.mixed, out.inj }, .{ &mixed_ref, &inj_ref }, .{ h, 4 }) |value, refs, width| {
                    if (value.ctx != null) {
                        try mlx.check(mlx.mlx_array_eval(value));
                        const data = mlx.mlx_array_data_bfloat16(value) orelse return error.MlxArrayDataNull;
                        const n: usize = @intCast(width);
                        if (rows == 1) {
                            @memcpy(refs[i][0..n], data[0..n]);
                        } else {
                            for (spots, 0..) |row, j| {
                                if (row >= rows) break;
                                const off = @as(usize, @intCast(row)) * n;
                                try testing.expectEqualSlices(u16, refs[j][0..n], data[off..][0..n]);
                            }
                        }
                    }
                }
            }
            try testing.expectEqual(late, mlx.engine.latePipelines());
            const ctr = try hc_d8_core.counterPage();
            defer hc_d8_core.release(ctr);
            for (std.mem.bytesAsSlice(u32, try hc_d8_core.hostBytes(ctr))[0..mlx.engine.counter_words]) |word| {
                try testing.expectEqual(@as(u32, 0), word);
            }
        }
    }
}

test "handOverIdsWriterBatch: submits only for unsettled engine rows and is a no-op on non-engine stream" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const vals = [_]f32{ 0.5, 3.0, -1.0, 2.0 };
    const host = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(host);
    var settled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(settled);
    try mlx.check(mlx.mlx_argmax_axis(&settled, host, -1, false, es));
    try mlx.check(mlx.mlx_array_eval(settled));

    // Settled rows do not trigger a handover.
    const h0 = mlx.engine.stats().handovers;
    try handOverIdsWriterBatch(es, &.{settled});
    try testing.expectEqual(h0, mlx.engine.stats().handovers);

    // An unsettled row in a mixed batch submits once and drains openDispatches.
    var unsettled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unsettled);
    try mlx.check(mlx.mlx_argmax_axis(&unsettled, host, -1, false, es));
    try testing.expect(mlx.engine.openDispatches() > 0);
    const h1 = mlx.engine.stats().handovers;
    try handOverIdsWriterBatch(es, &.{ settled, unsettled });
    try testing.expectEqual(h1 + 1, mlx.engine.stats().handovers);
    try testing.expectEqual(@as(usize, 0), mlx.engine.openDispatches());
    try mlx.engine.waitWritten(unsettled);

    // Non-engine stream is a no-op even with open engine dispatches.
    var extra = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(extra);
    try mlx.check(mlx.mlx_argmax_axis(&extra, host, -1, false, es));
    const open_before = mlx.engine.openDispatches();
    try testing.expect(open_before > 0);
    try handOverIdsWriterBatch(mlx.gpuStream(), &.{extra});
    try testing.expectEqual(open_before, mlx.engine.openDispatches());
    try mlx.check(mlx.mlx_array_eval(extra));
}

test "addVerifyPleBatch on engine stream: submits open Layer-0 only for unmapped PLE tables and preserves parity" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const qwen4_exp = @import("qwen4_exp.zig");
    const engram_store = @import("../engram_store.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const hc: c_int = 2;
    const hidden: c_int = 8;
    const flat_dim: c_int = hc * hidden;
    const head_dim: c_int = 4;
    const k_dim: c_int = 2;

    const hash = try qwen4_exp.NgramHash.init(64, 3, 2, 8, 8, 17, 0, 1);
    const emb_dim: c_int = @intCast(@as(usize, @intCast(head_dim)) * hash.n_heads);
    const rows_u: usize = @intCast(hash.total_rows);
    const raw_bytes = try a.alloc(u8, rows_u * @as(usize, @intCast(head_dim)) * 2);
    defer a.free(raw_bytes);
    var prng = std.Random.DefaultPrng.init(0x5EED_E461);
    const rnd = prng.random();
    for (0..rows_u * @as(usize, @intCast(head_dim))) |idx| {
        const f: f32 = rnd.float(f32) - 0.5;
        const u: u32 = @bitCast(f);
        std.mem.writeInt(u16, raw_bytes[idx * 2 ..][0..2], @intCast(u >> 16), .little);
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fname = "ple_engine_bf16.bin";
    {
        const f = try tmp.dir.createFile(testing.io, fname, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io, raw_bytes);
    }
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = tmp_buf[0..try tmp.dir.realPath(testing.io, &tmp_buf)];
    const path = try std.fs.path.joinZ(a, &.{ tmp_root, fname });
    defer a.free(path);
    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .rows = hash.total_rows,
            .dim = @intCast(head_dim),
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        },
    };
    defer qstate.deinit();
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    qstate.table.fd = fd;
    qstate.table.pool = try engram_store.BatchPool.create(a);

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = es;
    xfm.config.hc_count = @intCast(hc);
    xfm.config.hidden_size = @intCast(hidden);
    xfm.config.vocab_size = 64;
    xfm.config.ngram_size = 3;
    xfm.config.ple_conv_kernel = @intCast(k_dim);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.arch_state.qwen4.model = &qstate;
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, es));
    xfm.arch_state.qwen4.ones_hidden = ones_h;

    const rand = test_support.attn256RandBf16;
    const key_w = try rand(rnd, &.{ emb_dim, flat_dim }, es);
    defer _ = mlx.mlx_array_free(key_w);
    const val_w = try rand(rnd, &.{ emb_dim, hidden }, es);
    defer _ = mlx.mlx_array_free(val_w);
    const norm_k = try rand(rnd, &.{ hc, hidden }, es);
    defer _ = mlx.mlx_array_free(norm_k);
    const norm_q = try rand(rnd, &.{ hc, hidden }, es);
    defer _ = mlx.mlx_array_free(norm_q);
    const norm_c = try rand(rnd, &.{ hc, hidden }, es);
    defer _ = mlx.mlx_array_free(norm_c);
    const conv_w = try rand(rnd, &.{ flat_dim, k_dim, 1 }, es);
    defer _ = mlx.mlx_array_free(conv_w);
    const pw: PleWeights = .{
        .key_w = key_w,
        .key_s = .{ .ctx = null },
        .key_b = .{ .ctx = null },
        .value_w = val_w,
        .value_s = .{ .ctx = null },
        .value_b = .{ .ctx = null },
        .norm_key = norm_k,
        .norm_query = norm_q,
        .norm_conv = norm_c,
        .conv_w = conv_w,
        .key = .{ .dense = key_w },
        .value = .{ .dense = val_w },
    };

    const h_in = try rand(rnd, &.{ 1, 2, flat_dim }, es);
    defer _ = mlx.mlx_array_free(h_in);
    const tok_vals = [_]i32{ 5, 11 };
    const tok_host = mlx.mlx_array_new_data(&tok_vals, &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(tok_host);
    // Produce an engine-owned token array in pass P and hand it over before Layer 0.
    var tok_eng = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok_eng);
    try mlx.check(mlx.mlx_contiguous(&tok_eng, tok_host, false, es));
    try handOverIdsWriterBatch(es, &.{tok_eng});

    // Encode a dummy Layer-0 op into the active pass.
    var layer0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(layer0);
    try mlx.check(mlx.mlx_add(&layer0, h_in, h_in, es));
    try testing.expect(mlx.engine.openDispatches() > 0);

    const Row = struct {
        ctx: *ForwardCtx,
        entries: []SSMCacheEntry,
        h: mlx.mlx_array,
        pending: ?HcPending,
        tokens: mlx.mlx_array,
        seq: c_int,
        generation: u64,
    };

    var kv0 = try KVCache.init(a, 0);
    defer kv0.deinit();
    var kv1 = try KVCache.init(a, 0);
    defer kv1.deinit();
    var moe_off0: usize = 0;
    var moe_off1: usize = 0;
    var entries0 = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    defer if (entries0[0].aux_state.ctx != null) {
        _ = mlx.mlx_array_free(entries0[0].aux_state);
    };
    var entries1 = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    defer if (entries1[0].aux_state.ctx != null) {
        _ = mlx.mlx_array_free(entries1[0].aux_state);
    };
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &moe_off0, .ssm_entries = &entries0, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &moe_off1, .ssm_entries = &entries1, .capture_hidden = null, .vision_embeddings = null };

    var rows = [_]Row{
        .{ .ctx = &ctx0, .entries = &entries0, .h = mlx.mlx_array_new(), .pending = null, .tokens = tok_eng, .seq = 2, .generation = 1 },
        .{ .ctx = &ctx1, .entries = &entries1, .h = mlx.mlx_array_new(), .pending = null, .tokens = tok_eng, .seq = 2, .generation = 2 },
    };
    defer for (&rows) |*r| {
        if (r.h.ctx != null) _ = mlx.mlx_array_free(r.h);
    };
    try mlx.check(mlx.mlx_copy(&rows[0].h, h_in, es));
    try mlx.check(mlx.mlx_copy(&rows[1].h, h_in, es));

    // Unmapped SSD-backed table triggers handover before waitWritten.
    const h_before_unmapped = mlx.engine.stats().handovers;
    try addVerifyPleBatch(&xfm, &rows, &pw, 0);
    try testing.expect(mlx.engine.stats().handovers > h_before_unmapped);
    try mlx.check(mlx.mlx_array_eval(rows[0].h));
    try mlx.check(mlx.mlx_array_eval(rows[1].h));
    try mlx.check(mlx.mlx_array_eval(layer0));

    // Inline RAM-backed table skips the extra mid-forward handover even with open Layer-0 dispatches.
    qstate.table.inline_bytes = raw_bytes;
    defer qstate.table.inline_bytes = &.{};
    entries0[0].ple_prev_valid = false;
    entries1[0].ple_prev_valid = false;
    if (entries0[0].aux_state.ctx != null) {
        _ = mlx.mlx_array_free(entries0[0].aux_state);
        entries0[0].aux_state = .{ .ctx = null };
    }
    if (entries1[0].aux_state.ctx != null) {
        _ = mlx.mlx_array_free(entries1[0].aux_state);
        entries1[0].aux_state = .{ .ctx = null };
    }
    var layer0_ram = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(layer0_ram);
    try mlx.check(mlx.mlx_add(&layer0_ram, h_in, h_in, es));
    try testing.expect(mlx.engine.openDispatches() > 0);
    var rows_ram = [_]Row{
        .{ .ctx = &ctx0, .entries = &entries0, .h = mlx.mlx_array_new(), .pending = null, .tokens = tok_eng, .seq = 2, .generation = 3 },
        .{ .ctx = &ctx1, .entries = &entries1, .h = mlx.mlx_array_new(), .pending = null, .tokens = tok_eng, .seq = 2, .generation = 4 },
    };
    defer for (&rows_ram) |*r| {
        if (r.h.ctx != null) _ = mlx.mlx_array_free(r.h);
    };
    try mlx.check(mlx.mlx_copy(&rows_ram[0].h, h_in, es));
    try mlx.check(mlx.mlx_copy(&rows_ram[1].h, h_in, es));
    const h_before_ram = mlx.engine.stats().handovers;
    try addVerifyPleBatch(&xfm, &rows_ram, &pw, 0);
    try testing.expectEqual(h_before_ram, mlx.engine.stats().handovers);
    try testing.expect(mlx.engine.openDispatches() > 0);
    try mlx.check(mlx.mlx_array_eval(rows_ram[0].h));
    try mlx.check(mlx.mlx_array_eval(rows_ram[1].h));
    try mlx.check(mlx.mlx_array_eval(layer0_ram));
    try qkvExpectBitsEqual(es, rows[0].h, rows_ram[0].h);
    try qkvExpectBitsEqual(es, rows[1].h, rows_ram[1].h);
}

test "warmDraftPle and arch_handle.warmDraftTokens: guards, skip_ple, ple_prev_valid, and MAX_WARM_ROWS clamping" {
    const a = testing.allocator;
    const qwen4_exp = @import("qwen4_exp.zig");
    const engram_store = @import("../engram_store.zig");
    const arch_handle = @import("../arch/handle.zig");

    const head_dim: u32 = 4;
    const hash = try qwen4_exp.NgramHash.init(64, 3, 2, 8, 8, 19, 0, 1);
    const rows_u: usize = @intCast(hash.total_rows);
    const raw_bytes = try a.alloc(u8, rows_u * head_dim * 2);
    defer a.free(raw_bytes);
    @memset(raw_bytes, 0x3f);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fname = "ple_warm_draft.bin";
    {
        const f = try tmp.dir.createFile(testing.io, fname, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io, raw_bytes);
    }
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = tmp_buf[0..try tmp.dir.realPath(testing.io, &tmp_buf)];
    const path = try std.fs.path.joinZ(a, &.{ tmp_root, fname });
    defer a.free(path);
    var qstate = qwen4_exp.Qwen4State{
        .hash = hash,
        .table = .{
            .rows = hash.total_rows,
            .dim = head_dim,
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        },
    };
    defer qstate.deinit();
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    qstate.table.fd = fd;
    qstate.table.pool = try engram_store.BatchPool.create(a);
    const warm_slot = try qwen4_exp.NgramTable.WarmRowsSlot.create(a);
    qstate.table.warm_rows = warm_slot;

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.arch_state.qwen4.model = &qstate;
    const dummy_ple: PleWeights = .{
        .key_w = .{ .ctx = null },
        .key_s = .{ .ctx = null },
        .key_b = .{ .ctx = null },
        .value_w = .{ .ctx = null },
        .value_s = .{ .ctx = null },
        .value_b = .{ .ctx = null },
        .norm_key = .{ .ctx = null },
        .norm_query = .{ .ctx = null },
        .norm_conv = .{ .ctx = null },
        .conv_w = .{ .ctx = null },
        .key = .{ .dense = .{ .ctx = null } },
        .value = .{ .dense = .{ .ctx = null } },
    };
    const LayerT = @TypeOf(xfm.moe_layers.?[0]);
    var layers: [2]LayerT = undefined;
    layers[0].ple = null;
    layers[1].ple = dummy_ple;
    xfm.moe_layers = &layers;

    var kv = try KVCache.init(a, 0);
    defer kv.deinit();
    var moe_off: usize = 0;

    // 1. skip_ple (with valid ssm_entries), null ssm_entries, and short ssm_entries produce no warm job.
    var short_entries = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    var full_entries = [_]SSMCacheEntry{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .ple_prev_valid = true, .ple_prev = .{ 7, 8, 0, 0, 0, 0, 0, 0 } },
    };
    var ctx_skip = ForwardCtx{ .cache = &kv, .moe_seq_offset = &moe_off, .ssm_entries = &full_entries, .capture_hidden = null, .vision_embeddings = null };
    ctx_skip.arch_ctx.qwen4.skip_ple = true;
    var ctx_null = ForwardCtx{ .cache = &kv, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx_short = ForwardCtx{ .cache = &kv, .moe_seq_offset = &moe_off, .ssm_entries = &short_entries, .capture_hidden = null, .vision_embeddings = null };
    const t3 = [_]u32{ 3, 4, 5 };
    arch_handle.warmDraftTokens(&xfm, &.{ &ctx_skip, &ctx_null, &ctx_short }, &.{ &t3, &t3, &t3 });
    try testing.expectEqual(@as(u64, 0), warm_slot.starts.load(.monotonic));

    // 2. Degenerate hash bounds (including ngram_size > MAX_NGRAM_SIZE) are safely ignored without panic.
    const saved_hash = qstate.hash;
    var ctx_ok = ForwardCtx{ .cache = &kv, .moe_seq_offset = &moe_off, .ssm_entries = &full_entries, .capture_hidden = null, .vision_embeddings = null };
    qstate.hash.ngram_size = 1;
    warmDraftPle(&xfm, &.{&ctx_ok}, &.{&t3});
    qstate.hash.ngram_size = qwen4_exp.MAX_NGRAM_SIZE + 1;
    warmDraftPle(&xfm, &.{&ctx_ok}, &.{&t3});
    try testing.expectEqual(@as(u64, 0), warm_slot.starts.load(.monotonic));
    qstate.hash = saved_hash;

    // 3. Valid call via arch_handle.warmDraftTokens exercises both ple_prev_valid=false (ctx_cold first)
    //    and ple_prev_valid=true + MAX_WARM_ROWS clamping (ctx_ok with big_toks).
    var big_toks: [100]u32 = undefined;
    for (&big_toks, 0..) |*v, idx| v.* = @intCast(idx % 60);
    var entries_cold = [_]SSMCacheEntry{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .ple_prev_valid = false },
    };
    var ctx_cold = ForwardCtx{ .cache = &kv, .moe_seq_offset = &moe_off, .ssm_entries = &entries_cold, .capture_hidden = null, .vision_embeddings = null };
    arch_handle.warmDraftTokens(&xfm, &.{ &ctx_cold, &ctx_ok }, &.{ &t3, &big_toks });
    try testing.expectEqual(@as(u64, 1), warm_slot.starts.load(.monotonic));
    qstate.table.drainWarmRows();
}
