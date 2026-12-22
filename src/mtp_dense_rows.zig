const std = @import("std");
const msl = @import("kernels/msl/mtp_dense.zig");
const mlx = @import("tensor.zig");

/// Test hook: false takes MLX's own matmul.
pub var override: if (@import("build_options").test_seams) ?bool else void = if (@import("build_options").test_seams) null else {};

pub fn enabled() bool {
    return if (comptime @import("build_options").test_seams) override orelse true else true;
}

// MLX v0.32.2 GEMV (BM4 BN1 SM1 SN32 TM4 TN4) with up to 4 independent activation rows sharing each weight load.
// Valid for K >= 128 (K % 128 == 0), 16 <= N < 4096 (N % 16 == 0), K < 16 * N — exact match for MLX's bm4_bn1 tile
// (covers both qwen4_exp K=2560,N=512 and qwen4_moe K=2048,N=256). Bit-exact per row to 1-row MLX gemv.
// Uses explicit scalar/float4 register accumulators (no runtime-indexed local arrays) to prevent thread-local stack spills.
pub const ROUTER_SOURCE = msl.ROUTER_SOURCE;

// MLX v0.32.2 dot_product BF16 (it32 tg512 sg16); the one-block sum is unchanged for any K <= 16384 (K % 8 == 0).
pub const GATE_SOURCE = msl.GATE_SOURCE;

const CfgEntry = struct {
    which: u8,
    n: c_int,
    rows: c_int,
    cfg: mlx.mlx_fast_metal_kernel_config,
};

var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var cfg_cache: [256]CfgEntry = undefined;
var cfg_count: usize = 0;
pub var calls: if (@import("build_options").test_seams) [2]usize else void = if (@import("build_options").test_seams) .{ 0, 0 } else {};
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
    if (comptime @import("build_options").test_seams) calls[which] += 1;
    if (!@import("build_options").test_seams and !logged[which]) {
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
    defer @import("tensor_helpers_test.zig").restoreEngine(was);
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
