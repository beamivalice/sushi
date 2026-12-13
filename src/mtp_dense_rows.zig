const std = @import("std");
const mlx = @import("mlx.zig");

/// Test hook: false takes MLX's own matmul.
pub var override: ?bool = null;

pub fn enabled() bool {
    return override orelse true;
}

// MLX v0.32.2 GEMV (BM4 BN1 SM1 SN32 TM4 TN4) with up to 4 independent activation rows sharing each weight load.
// Valid for K >= 128 (K % 128 == 0), 16 <= N < 4096 (N % 16 == 0), K < 16 * N — exact match for MLX's bm4_bn1 tile
// (covers both qwen4_exp K=2560,N=512 and qwen4_moe K=2048,N=256). Bit-exact per row to 1-row MLX gemv.
// Uses explicit scalar/float4 register accumulators (no runtime-indexed local arrays) to prevent thread-local stack spills.
pub const ROUTER_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint rows = uint(x_shape[0]);
    \\const int K = x_shape[1];
    \\const int N = w_shape[1];
    \\const uint row0 = threadgroup_position_in_grid.y * 4u;
    \\const uint nr = min(4u, rows - row0);
    \\const uint out_row = threadgroup_position_in_grid.x * 16u + sg * 4u;
    \\const int nblocks = K / 128;
    \\const size_t x_s0 = size_t(x_strides[0]);
    \\const size_t x_s1 = size_t(x_strides[1]);
    \\const bool x_unit = (x_s1 == 1u) && ((x_s0 & 3u) == 0u) && ((ulong(x) & 7u) == 0u);
    \\int bn = int(lane) * 4;
    \\if (nr == 1u) {
    \\  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\  const device bfloat* xr0 = x + size_t(row0) * x_s0;
    \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
    \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
    \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
    \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
    \\  for (int block = 0; block < nblocks; ++block) {
    \\    float4 v;
    \\    if (x_unit) {
    \\      const vec<bfloat, 4> x4 = *((const device vec<bfloat, 4>*)(xr0 + bn));
    \\      v = float4(float(x4.x), float(x4.y), float(x4.z), float(x4.w));
    \\    } else {
    \\      v = float4(float(xr0[size_t(bn + 0) * x_s1]), float(xr0[size_t(bn + 1) * x_s1]),
    \\                 float(xr0[size_t(bn + 2) * x_s1]), float(xr0[size_t(bn + 3) * x_s1]));
    \\    }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
    \\      a0 += float(w4.x) * v.x; a0 += float(w4.y) * v.y; a0 += float(w4.z) * v.z; a0 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
    \\      a1 += float(w4.x) * v.x; a1 += float(w4.y) * v.y; a1 += float(w4.z) * v.z; a1 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
    \\      a2 += float(w4.x) * v.x; a2 += float(w4.y) * v.y; a2 += float(w4.z) * v.z; a2 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
    \\      a3 += float(w4.x) * v.x; a3 += float(w4.y) * v.y; a3 += float(w4.z) * v.z; a3 += float(w4.w) * v.w; }
    \\    bn += 128;
    \\  }
    \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
    \\    a0 += simd_shuffle_down(a0, offset);
    \\    a1 += simd_shuffle_down(a1, offset);
    \\    a2 += simd_shuffle_down(a2, offset);
    \\    a3 += simd_shuffle_down(a3, offset);
    \\  }
    \\  if (lane == 0) {
    \\    device bfloat* y0 = y + size_t(row0) * size_t(N) + size_t(out_row);
    \\    y0[0] = bfloat(a0); y0[1] = bfloat(a1); y0[2] = bfloat(a2); y0[3] = bfloat(a3);
    \\  }
    \\} else {
    \\  const uint rr0 = row0;
    \\  const uint rr1 = min(row0 + 1u, rows - 1u);
    \\  const uint rr2 = min(row0 + 2u, rows - 1u);
    \\  const uint rr3 = min(row0 + 3u, rows - 1u);
    \\  const device bfloat* xr0 = x + size_t(rr0) * x_s0;
    \\  const device bfloat* xr1 = x + size_t(rr1) * x_s0;
    \\  const device bfloat* xr2 = x + size_t(rr2) * x_s0;
    \\  const device bfloat* xr3 = x + size_t(rr3) * x_s0;
    \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
    \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
    \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
    \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  for (int block = 0; block < nblocks; ++block) {
    \\    float4 v0, v1, v2, v3;
    \\    if (x_unit) {
    \\      const vec<bfloat, 4> x0 = *((const device vec<bfloat, 4>*)(xr0 + bn));
    \\      const vec<bfloat, 4> x1 = *((const device vec<bfloat, 4>*)(xr1 + bn));
    \\      const vec<bfloat, 4> x2 = *((const device vec<bfloat, 4>*)(xr2 + bn));
    \\      const vec<bfloat, 4> x3 = *((const device vec<bfloat, 4>*)(xr3 + bn));
    \\      v0 = float4(float(x0.x), float(x0.y), float(x0.z), float(x0.w));
    \\      v1 = float4(float(x1.x), float(x1.y), float(x1.z), float(x1.w));
    \\      v2 = float4(float(x2.x), float(x2.y), float(x2.z), float(x2.w));
    \\      v3 = float4(float(x3.x), float(x3.y), float(x3.z), float(x3.w));
    \\    } else {
    \\      v0 = float4(float(xr0[size_t(bn+0)*x_s1]), float(xr0[size_t(bn+1)*x_s1]), float(xr0[size_t(bn+2)*x_s1]), float(xr0[size_t(bn+3)*x_s1]));
    \\      v1 = float4(float(xr1[size_t(bn+0)*x_s1]), float(xr1[size_t(bn+1)*x_s1]), float(xr1[size_t(bn+2)*x_s1]), float(xr1[size_t(bn+3)*x_s1]));
    \\      v2 = float4(float(xr2[size_t(bn+0)*x_s1]), float(xr2[size_t(bn+1)*x_s1]), float(xr2[size_t(bn+2)*x_s1]), float(xr2[size_t(bn+3)*x_s1]));
    \\      v3 = float4(float(xr3[size_t(bn+0)*x_s1]), float(xr3[size_t(bn+1)*x_s1]), float(xr3[size_t(bn+2)*x_s1]), float(xr3[size_t(bn+3)*x_s1]));
    \\    }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.x += wx * v0.x; acc0.x += wy * v0.y; acc0.x += wz * v0.z; acc0.x += ww * v0.w;
    \\      acc1.x += wx * v1.x; acc1.x += wy * v1.y; acc1.x += wz * v1.z; acc1.x += ww * v1.w;
    \\      acc2.x += wx * v2.x; acc2.x += wy * v2.y; acc2.x += wz * v2.z; acc2.x += ww * v2.w;
    \\      acc3.x += wx * v3.x; acc3.x += wy * v3.y; acc3.x += wz * v3.z; acc3.x += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.y += wx * v0.x; acc0.y += wy * v0.y; acc0.y += wz * v0.z; acc0.y += ww * v0.w;
    \\      acc1.y += wx * v1.x; acc1.y += wy * v1.y; acc1.y += wz * v1.z; acc1.y += ww * v1.w;
    \\      acc2.y += wx * v2.x; acc2.y += wy * v2.y; acc2.y += wz * v2.z; acc2.y += ww * v2.w;
    \\      acc3.y += wx * v3.x; acc3.y += wy * v3.y; acc3.y += wz * v3.z; acc3.y += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.z += wx * v0.x; acc0.z += wy * v0.y; acc0.z += wz * v0.z; acc0.z += ww * v0.w;
    \\      acc1.z += wx * v1.x; acc1.z += wy * v1.y; acc1.z += wz * v1.z; acc1.z += ww * v1.w;
    \\      acc2.z += wx * v2.x; acc2.z += wy * v2.y; acc2.z += wz * v2.z; acc2.z += ww * v2.w;
    \\      acc3.z += wx * v3.x; acc3.z += wy * v3.y; acc3.z += wz * v3.z; acc3.z += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.w += wx * v0.x; acc0.w += wy * v0.y; acc0.w += wz * v0.z; acc0.w += ww * v0.w;
    \\      acc1.w += wx * v1.x; acc1.w += wy * v1.y; acc1.w += wz * v1.z; acc1.w += ww * v1.w;
    \\      acc2.w += wx * v2.x; acc2.w += wy * v2.y; acc2.w += wz * v2.z; acc2.w += ww * v2.w;
    \\      acc3.w += wx * v3.x; acc3.w += wy * v3.y; acc3.w += wz * v3.z; acc3.w += ww * v3.w; }
    \\    bn += 128;
    \\  }
    \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
    \\    acc0 += simd_shuffle_down(acc0, offset);
    \\    acc1 += simd_shuffle_down(acc1, offset);
    \\    acc2 += simd_shuffle_down(acc2, offset);
    \\    acc3 += simd_shuffle_down(acc3, offset);
    \\  }
    \\  if (lane == 0) {
    \\    device bfloat* y0 = y + size_t(row0 + 0u) * size_t(N) + size_t(out_row);
    \\    y0[0] = bfloat(acc0.x); y0[1] = bfloat(acc0.y); y0[2] = bfloat(acc0.z); y0[3] = bfloat(acc0.w);
    \\    if (nr > 1u) {
    \\      device bfloat* y1 = y + size_t(row0 + 1u) * size_t(N) + size_t(out_row);
    \\      y1[0] = bfloat(acc1.x); y1[1] = bfloat(acc1.y); y1[2] = bfloat(acc1.z); y1[3] = bfloat(acc1.w);
    \\    }
    \\    if (nr > 2u) {
    \\      device bfloat* y2 = y + size_t(row0 + 2u) * size_t(N) + size_t(out_row);
    \\      y2[0] = bfloat(acc2.x); y2[1] = bfloat(acc2.y); y2[2] = bfloat(acc2.z); y2[3] = bfloat(acc2.w);
    \\    }
    \\    if (nr > 3u) {
    \\      device bfloat* y3 = y + size_t(row0 + 3u) * size_t(N) + size_t(out_row);
    \\      y3[0] = bfloat(acc3.x); y3[1] = bfloat(acc3.y); y3[2] = bfloat(acc3.z); y3[3] = bfloat(acc3.w);
    \\    }
    \\  }
    \\}
;

// MLX v0.32.2 dot_product BF16 (it32 tg512 sg16); the one-block sum is unchanged for any K <= 16384 (K % 8 == 0).
pub const GATE_SOURCE =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const int K = x_shape[1];
    \\const int start = int(sg * 32) * 32 + int(lane) * 8;
    \\float4 c = 0.0f;
    \\for (int i = 0; i < 32; i += 8) {
    \\  const int idx = start + i * 32;
    \\  if (idx + 8 <= K) {
    \\    for (int j = 0; j < 8; j += 4) {
    \\      float4 a, b;
    \\      for (int t = 0; t < 4; ++t) {
    \\        a[t] = float(x[row * x_strides[0] + (idx + j + t) * x_strides[1]]);
    \\        b[t] = float(w[idx + j + t]);
    \\      }
    \\      c += a * b;
    \\    }
    \\  }
    \\}
    \\threadgroup float smem[16];
    \\float value = c[0] + c[1] + c[2] + c[3];
    \\value = simd_sum(value);
    \\if (lane == 0) smem[sg] = value;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (tid < 16) {
    \\  value = simd_sum(smem[tid]);
    \\  if (tid == 0) y[row] = bfloat(value);
    \\}
;

const CfgEntry = struct {
    which: u8,
    n: c_int,
    rows: c_int,
    cfg: mlx.mlx_fast_metal_kernel_config,
};

var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var cfg_cache: [256]CfgEntry = undefined;
var cfg_count: usize = 0;
pub var calls: [2]usize = .{ 0, 0 };
var logged: [2]bool = .{ false, false };

const CfgHandle = struct {
    cfg: mlx.mlx_fast_metal_kernel_config,
    owned: bool,
};

fn getOrCreateCfg(which: usize, n: c_int, rows: usize) !CfgHandle {
    const r_i32: c_int = @intCast(rows);
    for (cfg_cache[0..cfg_count]) |e| {
        if (e.which == which and e.n == n and e.rows == r_i32) return .{ .cfg = e.cfg, .owned = false };
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ r_i32, n }, 2, .bfloat16));
    const threads: c_int = if (which == 0) 128 else 512;
    const grid_x: c_int = if (which == 0) @divExact(n, 16) * threads else threads;
    const grid_y: c_int = if (which == 0) @divTrunc(r_i32 + 3, 4) else r_i32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    if (cfg_count < cfg_cache.len) {
        cfg_cache[cfg_count] = .{ .which = @intCast(which), .n = n, .rows = r_i32, .cfg = cfg };
        cfg_count += 1;
        return .{ .cfg = cfg, .owned = false };
    }
    return .{ .cfg = cfg, .owned = true };
}

pub fn matmul(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or x.ctx == null or w.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len < 2 or xs.len > 8 or ws.len != 2 or ws[0] <= 0 or ws[1] <= 0) return null;
    const k = ws[0];
    const n = ws[1];
    if (xs[xs.len - 1] != k) return null;
    const is_router = n >= 16 and n < 4096 and @rem(n, 16) == 0 and k >= 128 and @rem(k, 128) == 0 and k < 16 * n;
    const is_gate = n == 1 and k >= 8 and k <= 16384 and @rem(k, 8) == 0;
    if (!is_router and !is_gate) return null;
    const strides = mlx.mlx_array_strides(w);
    if (strides[0] != 1 or strides[1] != @as(usize, @intCast(k))) return null;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows < 1 or rows > 64) return null;
    const which: usize = if (is_router) 0 else 1;
    if (kernels[which] == null) {
        const names = [_][*:0]const u8{ "x", "w" };
        const outs = [_][*:0]const u8{"y"};
        const iv = mlx.mlx_vector_string_new_data(&names, names.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        // Preserve the weight transpose view; making every input contiguous copies the router.
        const kernel = mlx.mlx_fast_metal_kernel_new(
            if (which == 0) "mtp_dense_router_rows" else "mtp_dense_gate_rows",
            iv,
            ov,
            if (which == 0) ROUTER_SOURCE else GATE_SOURCE,
            "",
            false,
            false,
        );
        if (kernel.ctx == null) return error.MetalKernelCompileFailed;
        kernels[which] = kernel;
    }
    const entry = try getOrCreateCfg(which, n, rows);
    defer if (entry.owned) {
        _ = mlx.mlx_fast_metal_kernel_config_free(entry.cfg);
    };
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ @intCast(rows), k }, 2, s));
    const iv = mlx.mlx_vector_array_new_data(&.{ flat, w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernels[which].?, iv, entry.cfg, s));
    calls[which] += 1;
    if (!@import("builtin").is_test and !logged[which]) {
        logged[which] = true;
        @import("log.zig").info("[mtp-dense-rows] {s} engaged K={d} N={d} rows={d}\n", .{ if (which == 0) "router" else "gate", k, n, rows });
    }
    var result = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, ov, 0));
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..xs.len], xs);
    shape[xs.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, result, &shape, xs.len, s));
    return out;
}

test "dense rows, serial decode included, preserve MLX's bits on the transposed router and singleton gate" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xd3e5e);
    const rng = prng.random();
    const cases = [_]struct { k: c_int, n: c_int }{
        .{ .k = 2560, .n = 512 },
        .{ .k = 2560, .n = 1 },
        .{ .k = 2048, .n = 256 },
        .{ .k = 2048, .n = 1 },
    };
    for (cases) |tc| {
        const k = tc.k;
        const n = tc.n;
        const wh = try a.alloc(u16, @intCast(n * k));
        defer a.free(wh);
        for (wh) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 0.2)) >> 16);
        const raw = mlx.mlx_array_new_data(wh.ptr, &.{ n, k }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(raw);
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_transpose_axes(&w, raw, &.{ 1, 0 }, 2, s));
        try mlx.check(mlx.mlx_array_eval(w));
        try std.testing.expectEqual(@as(usize, 1), mlx.mlx_array_strides(w)[0]);
        try std.testing.expectEqual(@as(usize, @intCast(k)), mlx.mlx_array_strides(w)[1]);
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 33, 48, 64 }) |rows| {
            if (rows > 32 and k != 2560) continue;
            const xh = try a.alloc(u16, @intCast(rows * k));
            defer a.free(xh);
            for (xh, 0..) |*v, i| {
                const scale: f32 = if (i % 3 == 0) 32.0 else 0.04;
                v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * scale)) >> 16);
            }
            const x = mlx.mlx_array_new_data(xh.ptr, &.{ 1, rows, k }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(x);
            const candidate = (try matmul(s, x, w)) orelse return error.DenseRowsDeclined;
            defer _ = mlx.mlx_array_free(candidate);
            try mlx.check(mlx.mlx_array_eval(candidate));
            const cp = mlx.mlx_array_data_bfloat16(candidate) orelse return error.Unreadable;
            for (0..@intCast(rows)) |row| {
                var xr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xr);
                var ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_slice(&xr, x, &.{ 0, @intCast(row), 0 }, 3, &.{ 1, @intCast(row + 1), k }, 3, &.{ 1, 1, 1 }, 3, s));
                try mlx.check(mlx.mlx_matmul(&ref, xr, w, s));
                try mlx.check(mlx.mlx_array_eval(ref));
                const rp = mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable;
                for (0..@intCast(n)) |col| {
                    const actual = cp[row * @as(usize, @intCast(n)) + col];
                    if (rp[col] != actual) {
                        std.debug.print("dense rows N={d} S={d} row={d} col={d}: serial={x} candidate={x}\n", .{ n, rows, row, col, rp[col], actual });
                        return error.DenseRowsNotIdentical;
                    }
                }
            }
        }
    }
}

test "dense rows match MLX on Cooler and on misaligned/strided views, and decline outside bm4_bn1/dot bounds" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9a11e);
    const rng = prng.random();
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const k: c_int = 2048;
    const n: c_int = 256;
    const wh = try a.alloc(u16, @intCast(n * k));
    defer a.free(wh);
    for (wh) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 0.2)) >> 16);
    const raw = try mlx.newData(wh.ptr, &.{ n, k }, .bfloat16);
    defer _ = mlx.mlx_array_free(raw);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_transpose_axes(&w, raw, &.{ 1, 0 }, 2, s));

    // Odd-offset / non-multiple-of-4 row-stride slice exercises the scalar fallback without vec4 UB.
    const pad_k: c_int = k + 2;
    const rows: c_int = 5;
    const xh = try a.alloc(u16, @intCast(rows * pad_k));
    defer a.free(xh);
    for (xh) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 4.0)) >> 16);
    const x_big = try mlx.newData(xh.ptr, &.{ 1, rows, pad_k }, .bfloat16);
    defer _ = mlx.mlx_array_free(x_big);
    var x_slice = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_slice);
    try mlx.check(mlx.mlx_slice(&x_slice, x_big, &.{ 0, 0, 1 }, 3, &.{ 1, rows, 1 + k }, 3, &.{ 1, 1, 1 }, 3, s));

    const cand = (try matmul(s, x_slice, w)) orelse return error.DenseRowsDeclined;
    defer _ = mlx.mlx_array_free(cand);
    try mlx.check(mlx.mlx_array_eval(cand));
    const cp = mlx.mlx_array_data_bfloat16(cand) orelse return error.Unreadable;
    for (0..@intCast(rows)) |row| {
        var xr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xr);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_slice(&xr, x_slice, &.{ 0, @intCast(row), 0 }, 3, &.{ 1, @intCast(row + 1), k }, 3, &.{ 1, 1, 1 }, 3, s));
        try mlx.check(mlx.mlx_matmul(&ref, xr, w, s));
        try mlx.check(mlx.mlx_array_eval(ref));
        const rp = mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable;
        for (0..@intCast(n)) |col| {
            try std.testing.expectEqual(rp[col], cp[row * @as(usize, @intCast(n)) + col]);
        }
    }

    // Eligibility boundaries: k >= 16 * n (2048 >= 16 * 128) must decline so MLX's bm1_bn8 tile handles it.
    const w_bad_raw = try mlx.newData(wh.ptr, &.{ 128, k }, .bfloat16);
    defer _ = mlx.mlx_array_free(w_bad_raw);
    var w_bad = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bad);
    try mlx.check(mlx.mlx_transpose_axes(&w_bad, w_bad_raw, &.{ 1, 0 }, 2, s));
    try std.testing.expect((try matmul(s, x_slice, w_bad)) == null);
}
