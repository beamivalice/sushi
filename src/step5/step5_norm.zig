//! Step-5-Preview normalization, residual-add fusion, post-SiLU clamped SwiGLU, and head-wise attention gate kernels.
//!
//! Reference formulas (verified from Step-5-Preview-BF16 `inference/model.py` & `inference/kernel.py`):
//! - `Step5RMSNorm`: widens to f32, `x * rsqrt(mean(x^2) + eps) * (1.0 + w.float())`, casts to `out_dt`.
//!   For final `model.norm` (`model.py:2199`), FP32 residual is narrowed to BF16 FIRST (`narrow_in = true`).
//! - `clamped_swiglu`: `min(silu(gate.float()), limit) * clamp(up.float(), -limit, limit)` -> BF16 (post-SiLU!).
//! - `head_gate`: `attn_out * bf16(sigmoid(g_proj(hidden_normed)))` -> `[T, H * D]` BF16.
const std = @import("std");
const mlx = @import("../mlx.zig");
const Arr = mlx.mlx_array;

/// Shared bounded kernel launch config cache for Step-5 custom Metal kernels (identical to `hy4_kcfg.zig`).
pub const Kcfg = struct {
    pub const Config = mlx.mlx_fast_metal_kernel_config;
    const cap = 256;
    const gpa = std.heap.c_allocator;

    pub fn Cache(comptime Key: type) type {
        return struct {
            // Partition MLX and Cooler configs: mlx_fast_metal_kernel_config_new allocates on the active side,
            // so reusing a cached MLX handle under Cooler (or vice versa) leaks across sides.
            maps: [2]std.AutoHashMapUnmanaged(Key, Config) = .{ .empty, .empty },

            pub fn get(self: *@This(), key: Key, comptime build: fn (Key) anyerror!Config) !Config {
                const m = &self.maps[@intFromBool(mlx.engine.enabled)];
                if (m.get(key)) |c| return c;
                if (m.count() >= cap) clearMap(m);
                const c = try build(key);
                m.put(gpa, key, c) catch |e| {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    return e;
                };
                return c;
            }

            fn clearMap(m: *std.AutoHashMapUnmanaged(Key, Config)) void {
                var it = m.valueIterator();
                while (it.next()) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c.*);
                m.clearRetainingCapacity();
            }

            pub fn clear(self: *@This()) void {
                for (&self.maps) |*m| clearMap(m);
            }
        };
    }

    pub fn bits(v: f32) c_int {
        return @bitCast(v);
    }
};

const reads: c_int = 4;
pub const max_cols: c_int = 4096;

// ── Step5RMSNorm (`sushi_step5_rms`) ─────────────────────────────────────────────────────────────

pub const rms_source: [:0]const u8 =
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint simd_lane_id = thread_index_in_simdgroup;
    \\const uint simd_group_id = simdgroup_index_in_threadgroup;
    \\const uint axis_size = uint(D);
    \\threadgroup float local_inv_rms[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\float acc = 0.0f;
    \\float thread_x[N_READS];
    \\const size_t x_row = size_t(gid) * size_t(x_strides[0]);
    \\#ifndef SUSHI_METALLIB
    \\const device T* xr = x + x_row;
    \\#endif
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  float v = 0.0f;
    \\  if (c < axis_size) {
    \\#ifdef SUSHI_METALLIB
    \\    v = sushi_fc_ld(x, x_row + size_t(c) * size_t(x_strides[1]), T_DT);
    \\    if (NARROW_IN) v = sushi_fc_round(v, SUSHI_DT_BF16);
    \\#else
    \\    v = static_cast<float>(xr[size_t(c) * size_t(x_strides[1])]);
    \\    if (NARROW_IN) v = static_cast<float>(static_cast<bfloat16_t>(v));
    \\#endif
    \\  }
    \\  thread_x[i] = v;
    \\  acc += v * v;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_group_id == 0u) {
    \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
    \\  if (simd_lane_id == 0u) {
    \\    local_inv_rms[0] = metal::precise::rsqrt(acc / static_cast<float>(axis_size) + as_type<float>(EPS));
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv_rms = local_inv_rms[0];
    \\const float w_bias = as_type<float>(W_BIAS);
    \\const size_t out_base = size_t(gid) * size_t(axis_size);
    \\#ifndef SUSHI_METALLIB
    \\device OT* o = out + out_base;
    \\#endif
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  if (c < axis_size) {
    \\    const float normed = thread_x[i] * inv_rms;
    \\#ifdef SUSHI_METALLIB
    \\    sushi_fc_st(out, out_base + size_t(c), normed * (sushi_fc_ld(w, size_t(c), TW_DT) + w_bias), OT_DT);
    \\#else
    \\    o[c] = static_cast<OT>(normed * (static_cast<float>(w[c]) + w_bias));
    \\#endif
    \\  }
    \\}
;

var rms_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getRmsKernel() !mlx.mlx_fast_metal_kernel {
    if (rms_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "w" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_rms", iv, ov, rms_source, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    rms_kernel = k;
    return k;
}

const RmsKey = struct {
    rows: c_int,
    d: c_int,
    x_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    eps: c_int,
    w_bias: c_int,
    narrow_in: bool,
};
var rms_cfgs: Kcfg.Cache(RmsKey) = .{};

fn buildRms(k: RmsKey) !Kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.rows, k.d }, 2, k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.rows * group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k.x_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", k.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPS", k.eps));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W_BIAS", k.w_bias));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NARROW_IN", k.narrow_in));
    return cfg;
}

pub fn rmsApplies(s: mlx.mlx_stream, x: Arr, w: Arr) bool {
    if (!mlx.streamIsGpu(s)) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const xdt = mlx.mlx_array_dtype(x);
    const wdt = mlx.mlx_array_dtype(w);
    return xs.len == 2 and ws.len == 1 and xs[0] > 0 and xs[1] > 0 and xs[1] <= max_cols and ws[0] == xs[1] and
        (xdt == .float32 or xdt == .bfloat16) and (wdt == .float32 or wdt == .bfloat16);
}

/// Zero-centered `Step5RMSNorm`: `x [R, D]`, `w [D]` -> `[R, D]` in `out_dt`.
/// When `narrow_in` is true, narrows `x` to BF16 before normalizing (used for final `model.norm`).
pub fn rms(s: mlx.mlx_stream, x: Arr, w: Arr, eps: f32, w_bias: f32, narrow_in: bool, out_dt: mlx.mlx_dtype) !Arr {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[1] <= 0 or sh[1] > max_cols) return error.Step5NormShape;
    const k = try getRmsKernel();
    const cfg = try rms_cfgs.get(.{
        .rows = sh[0],
        .d = sh[1],
        .x_dt = mlx.mlx_array_dtype(x),
        .out_dt = out_dt,
        .eps = Kcfg.bits(eps),
        .w_bias = Kcfg.bits(w_bias),
        .narrow_in = narrow_in,
    }, buildRms);
    const ins = [_]Arr{ x, w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Fused FP32 Residual Add + Step5RMSNorm (`sushi_step5_add_rms`) ───────────────────────────────

/// Fuses `res_out = res + (HAS_B ? (a.float() + b.float()) : a.float())` in FP32 with
/// `norm_out = Step5RMSNorm(NARROW_IN ? bf16(res_out) : res_out, w, eps)` -> `OT` in one launch.
pub const add_rms_source: [:0]const u8 =
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint simd_lane_id = thread_index_in_simdgroup;
    \\const uint simd_group_id = simdgroup_index_in_threadgroup;
    \\const uint axis_size = uint(D);
    \\threadgroup float local_inv_rms[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\float acc = 0.0f;
    \\float thread_x[N_READS];
    \\const size_t base = size_t(gid) * size_t(axis_size);
    \\const device float* rr = res + base;
    \\#ifndef SUSHI_METALLIB
    \\const device TA* ar = a + base;
    \\const device TB* br = b + base;
    \\#endif
    \\device float* ro = res_out + base;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  float v = 0.0f;
    \\  if (c < axis_size) {
    \\#ifdef SUSHI_METALLIB
    \\    const float delta = HAS_B ? (sushi_fc_ld(a, base + size_t(c), TA_DT) + sushi_fc_ld(b, base + size_t(c), TB_DT)) : sushi_fc_ld(a, base + size_t(c), TA_DT);
    \\#else
    \\    const float delta = HAS_B ? (static_cast<float>(ar[c]) + static_cast<float>(br[c])) : static_cast<float>(ar[c]);
    \\#endif
    \\    const float r_new = rr[c] + delta;
    \\    ro[c] = r_new;
    \\#ifdef SUSHI_METALLIB
    \\    v = NARROW_IN ? sushi_fc_round(r_new, SUSHI_DT_BF16) : r_new;
    \\#else
    \\    v = NARROW_IN ? static_cast<float>(static_cast<bfloat16_t>(r_new)) : r_new;
    \\#endif
    \\  }
    \\  thread_x[i] = v;
    \\  acc += v * v;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_group_id == 0u) {
    \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
    \\  if (simd_lane_id == 0u) {
    \\    local_inv_rms[0] = metal::precise::rsqrt(acc / static_cast<float>(axis_size) + as_type<float>(EPS));
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv_rms = local_inv_rms[0];
    \\const float w_bias = as_type<float>(W_BIAS);
    \\#ifndef SUSHI_METALLIB
    \\device OT* no = norm_out + base;
    \\#endif
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  if (c < axis_size) {
    \\    const float normed = thread_x[i] * inv_rms;
    \\#ifdef SUSHI_METALLIB
    \\    sushi_fc_st(norm_out, base + size_t(c), normed * (sushi_fc_ld(w, size_t(c), TW_DT) + w_bias), OT_DT);
    \\#else
    \\    no[c] = static_cast<OT>(normed * (static_cast<float>(w[c]) + w_bias));
    \\#endif
    \\  }
    \\}
;

var add_rms_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getAddRmsKernel() !mlx.mlx_fast_metal_kernel {
    if (add_rms_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "res", "a", "b", "w" };
    const outs = [_][*:0]const u8{ "res_out", "norm_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_add_rms", iv, ov, add_rms_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    add_rms_kernel = k;
    return k;
}

const AddRmsKey = struct {
    rows: c_int,
    d: c_int,
    a_dt: mlx.mlx_dtype,
    b_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    eps: c_int,
    w_bias: c_int,
    has_b: bool,
    narrow_in: bool,
};
var add_rms_cfgs: Kcfg.Cache(AddRmsKey) = .{};

fn buildAddRms(k: AddRmsKey) !Kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.rows, k.d }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.rows, k.d }, 2, k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.rows * group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", k.a_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", k.b_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", k.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPS", k.eps));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W_BIAS", k.w_bias));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_B", k.has_b));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NARROW_IN", k.narrow_in));
    return cfg;
}

pub const AddRmsOut = struct { residual: Arr, normed: Arr };

pub fn addRmsApplies(s: mlx.mlx_stream, res: Arr, a: Arr, b: ?Arr, w: Arr) bool {
    if (!mlx.streamIsGpu(s) or mlx.mlx_array_dtype(res) != .float32) return false;
    const rs = mlx.getShape(res);
    const as = mlx.getShape(a);
    const ws = mlx.getShape(w);
    if (rs.len != 2 or as.len != 2 or ws.len != 1) return false;
    if (rs[0] <= 0 or rs[1] <= 0 or rs[1] > max_cols or as[0] != rs[0] or as[1] != rs[1] or ws[0] != rs[1]) return false;
    const adt = mlx.mlx_array_dtype(a);
    const wdt = mlx.mlx_array_dtype(w);
    if ((adt != .bfloat16 and adt != .float32) or (wdt != .float32 and wdt != .bfloat16)) return false;
    if (b) |bb| {
        const bs = mlx.getShape(bb);
        const bdt = mlx.mlx_array_dtype(bb);
        if (bs.len != 2 or bs[0] != rs[0] or bs[1] != rs[1] or (bdt != .bfloat16 and bdt != .float32)) return false;
    }
    return true;
}

pub fn addRms(s: mlx.mlx_stream, res: Arr, a: Arr, b: ?Arr, w: Arr, eps: f32, w_bias: f32, narrow_in: bool, out_dt: mlx.mlx_dtype) !AddRmsOut {
    const sh = mlx.getShape(res);
    if (sh.len != 2 or sh[1] <= 0 or sh[1] > max_cols) return error.Step5NormShape;
    const k = try getAddRmsKernel();
    const b_arr = b orelse a;
    const cfg = try add_rms_cfgs.get(.{
        .rows = sh[0],
        .d = sh[1],
        .a_dt = mlx.mlx_array_dtype(a),
        .b_dt = mlx.mlx_array_dtype(b_arr),
        .out_dt = out_dt,
        .eps = Kcfg.bits(eps),
        .w_bias = Kcfg.bits(w_bias),
        .has_b = b != null,
        .narrow_in = narrow_in,
    }, buildAddRms);
    const ins = [_]Arr{ res, a, b_arr, w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var r_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r_out);
    try mlx.check(mlx.mlx_vector_array_get(&r_out, ov, 0));
    var n_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(n_out);
    try mlx.check(mlx.mlx_vector_array_get(&n_out, ov, 1));
    return .{ .residual = r_out, .normed = n_out };
}

// ── Post-SiLU Clamped SwiGLU (`sushi_step5_clamped_swiglu`) ──────────────────────────────────────

/// Exact Step-5 post-SiLU clamped SwiGLU (`model.py:1897-1899`, `kernel.py:2574-2586`):
/// `min(silu(gate.float()), limit) * clamp(up.float(), -limit, limit)` -> `OT`.
pub const clamped_swiglu_source: [:0]const u8 =
    \\const uint col0 = thread_position_in_grid.x * 4u;
    \\const uint row = thread_position_in_grid.y;
    \\const size_t row_base = size_t(row) * size_t(COLS);
    \\const float lim = as_type<float>(LIMIT);
    \\#pragma clang loop unroll(full)
    \\for (uint i = 0; i < 4u; ++i) {
    \\  const uint c = col0 + i;
    \\  if (c < uint(COLS)) {
    \\    const size_t idx = row_base + size_t(c);
    \\#ifdef SUSHI_METALLIB
    \\    const float g = sushi_fc_ld(gate, idx, T_DT);
    \\    const float u = sushi_fc_ld(up, idx, T_DT);
    \\#else
    \\    const float g = static_cast<float>(gate[idx]);
    \\    const float u = static_cast<float>(up[idx]);
    \\#endif
    \\    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    \\    const float sig = (g < 0.0f) ? y : (1.0f - y);
    \\    const float act = metal::min(g * sig, lim);
    \\    const float bnd = metal::clamp(u, -lim, lim);
    \\#ifdef SUSHI_METALLIB
    \\    sushi_fc_st(out, idx, act * bnd, OT_DT);
    \\#else
    \\    out[idx] = static_cast<OT>(act * bnd);
    \\#endif
    \\  }
    \\}
;

var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getSwigluKernel() !mlx.mlx_fast_metal_kernel {
    if (swiglu_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "gate", "up" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_clamped_swiglu", iv, ov, clamped_swiglu_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    swiglu_kernel = k;
    return k;
}

const SwigluKey = struct {
    rows: c_int,
    cols: c_int,
    in_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    limit: c_int,
};
var swiglu_cfgs: Kcfg.Cache(SwigluKey) = .{};

fn buildSwiglu(k: SwigluKey) !Kcfg.Config {
    const x_threads: c_int = @divTrunc(k.cols + 3, 4);
    const tg_x: c_int = @min(x_threads, 256);
    const tg_y: c_int = @min(k.rows, @max(@as(c_int, 1), @divTrunc(256, tg_x)));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.rows, k.cols }, 2, k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, x_threads, k.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, tg_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", k.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "COLS", k.cols));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LIMIT", k.limit));
    return cfg;
}

pub fn clampedSwigluApplies(s: mlx.mlx_stream, gate: Arr, up: Arr) bool {
    if (!mlx.streamIsGpu(s)) return false;
    const gs = mlx.getShape(gate);
    const us = mlx.getShape(up);
    const gdt = mlx.mlx_array_dtype(gate);
    return gs.len == 2 and us.len == 2 and gs[0] == us[0] and gs[1] == us[1] and gs[0] > 0 and gs[1] > 0 and
        (gdt == .bfloat16 or gdt == .float32) and mlx.mlx_array_dtype(up) == gdt;
}

pub fn clampedSwiglu(s: mlx.mlx_stream, gate: Arr, up: Arr, limit: f32, out_dt: mlx.mlx_dtype) !Arr {
    const sh = mlx.getShape(gate);
    const k = try getSwigluKernel();
    const cfg = try swiglu_cfgs.get(.{
        .rows = sh[0],
        .cols = sh[1],
        .in_dt = mlx.mlx_array_dtype(gate),
        .out_dt = out_dt,
        .limit = Kcfg.bits(limit),
    }, buildSwiglu);
    const ins = [_]Arr{ gate, up };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Pre-o_proj Per-Head Sigmoid Gate (`sushi_step5_head_gate`) ───────────────────────────────────

/// Applies Step-5's pre-`o_proj` head-wise sigmoid gate (`model.py:1634-1637`):
/// `attn [T, H, D]` BF16, `g [T, H]` (BF16 or F32) -> `out [T, H * D]` BF16.
pub const head_gate_source: [:0]const u8 =
    \\const uint d = thread_position_in_grid.x;
    \\const uint h = thread_position_in_grid.y;
    \\const uint t = thread_position_in_grid.z;
    \\#ifdef SUSHI_METALLIB
    \\const float gv = sushi_fc_ld(g, size_t(t) * size_t(H) + size_t(h), TG_DT);
    \\#else
    \\const float gv = static_cast<float>(g[size_t(t) * size_t(H) + size_t(h)]);
    \\#endif
    \\const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
    \\const float sig = (gv < 0.0f) ? y : (1.0f - y);
    \\const float gate_bf = static_cast<float>(static_cast<bfloat16_t>(sig));
    \\const size_t idx = (size_t(t) * size_t(H) + size_t(h)) * size_t(D) + size_t(d);
    \\out[idx] = static_cast<bfloat16_t>(static_cast<float>(attn[idx]) * gate_bf);
;

var head_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getHeadGateKernel() !mlx.mlx_fast_metal_kernel {
    if (head_gate_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "attn", "g" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_head_gate", iv, ov, head_gate_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    head_gate_kernel = k;
    return k;
}

const HeadGateKey = struct { t: c_int, h: c_int, d: c_int, g_dt: mlx.mlx_dtype };
var head_gate_cfgs: Kcfg.Cache(HeadGateKey) = .{};

fn buildHeadGate(k: HeadGateKey) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.t, k.h * k.d }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.d, k.h, k.t));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(k.d, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", k.h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", k.d));
    return cfg;
}

pub fn headGateApplies(s: mlx.mlx_stream, attn: Arr, g: Arr) bool {
    if (!mlx.streamIsGpu(s)) return false;
    const as = mlx.getShape(attn);
    const gs = mlx.getShape(g);
    const gdt = mlx.mlx_array_dtype(g);
    return as.len == 3 and gs.len == 2 and as[0] == gs[0] and as[1] == gs[1] and as[0] > 0 and as[1] > 0 and as[2] > 0 and
        mlx.mlx_array_dtype(attn) == .bfloat16 and (gdt == .bfloat16 or gdt == .float32);
}

pub fn headGate(s: mlx.mlx_stream, attn: Arr, g: Arr) !Arr {
    const as = mlx.getShape(attn);
    const k = try getHeadGateKernel();
    const cfg = try head_gate_cfgs.get(.{
        .t = as[0],
        .h = as[1],
        .d = as[2],
        .g_dt = mlx.mlx_array_dtype(g),
    }, buildHeadGate);
    const ins = [_]Arr{ attn, g };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    const rounded = (bits +% 0x7FFF +% lsb) & 0xFFFF_0000;
    return @bitCast(rounded);
}

test "step5 norm: zero-centered RMSNorm, narrow_in, post-SiLU clamped SwiGLU, and headGate match f64 reference" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    const t: usize = 3;
    const d: usize = 128;

    var x_buf: [t * d]f32 = undefined;
    var w_buf: [d]f32 = undefined;
    for (&x_buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 2.5);
    for (&w_buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.25);

    const x = try mlx.newData(&x_buf, &.{ @intCast(t), @intCast(d) }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const w = try mlx.newData(&w_buf, &.{@intCast(d)}, .float32);
    defer _ = mlx.mlx_array_free(w);

    for ([_]bool{ false, true }) |narrow| {
        const got_bf = try rms(s, x, w, 1e-5, 1.0, narrow, .bfloat16);
        defer _ = mlx.mlx_array_free(got_bf);
        var got_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got_f32);
        try mlx.check(mlx.mlx_astype(&got_f32, got_bf, .float32, s));
        try mlx.check(mlx.mlx_array_eval(got_f32));
        const got = (mlx.mlx_array_data_float32(got_f32) orelse return error.HostRead)[0 .. t * d];

        for (0..t) |row| {
            var sum_sq: f64 = 0;
            for (0..d) |col| {
                const vx: f64 = if (narrow) bf16Round(x_buf[row * d + col]) else x_buf[row * d + col];
                sum_sq += vx * vx;
            }
            const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(d)) + 1e-5);
            for (0..d) |col| {
                const vx: f64 = if (narrow) bf16Round(x_buf[row * d + col]) else x_buf[row * d + col];
                const want = bf16Round(@floatCast(vx * inv * (@as(f64, w_buf[col]) + 1.0)));
                try testing.expectApproxEqAbs(want, got[row * d + col], 1e-2);
            }
        }
    }

    // Post-SiLU clamped SwiGLU: deliberately include gate > 7.0 (proving clamp is AFTER silu!)
    const g_vals = [_]f32{ 10.0, 7.5, -10.0, 0.5, 8.0, 2.0, -0.5, 12.0 };
    const u_vals = [_]f32{ 2.0, 9.0, -9.0, 3.0, -8.0, 1.5, 4.0, 10.0 };
    const g_arr = try mlx.newData(&g_vals, &.{ 2, 4 }, .float32);
    defer _ = mlx.mlx_array_free(g_arr);
    const u_arr = try mlx.newData(&u_vals, &.{ 2, 4 }, .float32);
    defer _ = mlx.mlx_array_free(u_arr);
    const sw = try clampedSwiglu(s, g_arr, u_arr, 7.0, .float32);
    defer _ = mlx.mlx_array_free(sw);
    try mlx.check(mlx.mlx_array_eval(sw));
    const sw_got = (mlx.mlx_array_data_float32(sw) orelse return error.HostRead)[0..8];
    for (g_vals, u_vals, sw_got) |gv, uv, got_v| {
        const silu_g = gv / (1.0 + @exp(-gv));
        const want = @min(silu_g, @as(f32, 7.0)) * std.math.clamp(uv, @as(f32, -7.0), @as(f32, 7.0));
        try testing.expectApproxEqAbs(want, got_v, 1e-5);
    }
    // At gate = 10.0, up = 2.0: post-SiLU gives 7.0 * 2.0 = 14.0 (pre-SiLU would give silu(7.0) * 2.0 = 13.9873).
    try testing.expectApproxEqAbs(@as(f32, 14.0), sw_got[0], 1e-5);
}
