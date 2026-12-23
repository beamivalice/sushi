//! Unified Metal 4 NAX prefill router:
//! `logits[L, E] (float32) = X[L, D] (bfloat16/float16) * W[E, D]^T (bfloat16/float16)`.
//!
//! Single shared implementation (`sushi_router_pf_nax`) serving both row-major `[E, D]` router
//! weights (`matmulRowMajor` / `matmulRowMajorDirect`) and transposed `[D, E]` (`strides=[1, D]`)
//! router weights (`matmul`, via zero-copy transpose metadata view).
const std = @import("std");
const build_options = @import("build_options");
const api = @import("tensor/api.zig");
const mlx = @import("tensor.zig");
const log = @import("log.zig");
const nax_gate = @import("nax_gate.zig");
const kernel_cells = @import("kernel_cells.zig");
const catalog = @import("metallib_resolve_abi.zig");
const testing = std.testing;

/// Default row floor for transposed `[D, E]` prefill router dispatch (above `mtp_dense_rows`'s 64-row cap).
pub const MIN_ROWS: usize = 65;

pub const HEADER: [:0]const u8 = @embedFile("kernels/router_pf_nax_header.metal");
pub const SOURCE: [:0]const u8 = @embedFile("kernels/router_pf_nax.metal");

pub fn shared() *kernel_cells.RouterPfNaxState {
    return kernel_cells.router_pf_nax_state_cell.get();
}

pub fn setOverride(v: ?bool) ?bool {
    const st = shared();
    const prev = st.override;
    st.override = v;
    return prev;
}

pub fn callCount() usize {
    return shared().calls;
}

pub fn resetCalls() void {
    shared().calls = 0;
}

pub fn parseEnv(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return true;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return true;
    return !std.mem.eql(u8, trimmed, "0") and
        !std.ascii.eqlIgnoreCase(trimmed, "false") and
        !std.ascii.eqlIgnoreCase(trimmed, "off");
}

pub fn enabled() bool {
    if (comptime build_options.test_seams) {
        if (shared().override) |v| return v;
    }
    const cached = shared().env_cached.load(.acquire);
    if (cached >= 0) return cached != 0;
    const raw: ?[]const u8 = if (std.c.getenv("SUSHI_ROUTER_PF_NAX")) |p| std.mem.sliceTo(p, 0) else null;
    const on = parseEnv(raw);
    shared().env_cached.store(@intFromBool(on), .release);
    return on;
}

pub fn naxHardwareAvailable() bool {
    return nax_gate.verifyQmmNaxAvailable();
}

pub fn metallibReady(dt: api.Dtype) bool {
    const idx: usize = switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        else => return false,
    };
    const cdt: catalog.Dtype = switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        else => unreachable,
    };
    const slot = &shared().ready_cache[idx];
    const cached = @atomicLoad(u8, slot, .acquire);
    if (cached != 0) return cached == 2;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "sushi_router_pf_nax",
        &.{ .{ .name = "x", .dtype = cdt }, .{ .name = "w", .dtype = cdt } },
        &.{.float32},
        &.{.{ .name = "T", .value = .{ .dtype = cdt } }},
        &r,
    );
    @atomicStore(u8, slot, if (ok) 2 else 1, .release);
    return ok;
}

fn getKernel() !api.Kernel {
    if (shared().kernel) |k| return @ptrCast(@alignCast(k));
    const k = try api.createKernel(
        "sushi_router_pf_nax",
        &.{ "x", "w" },
        &.{"logits"},
        SOURCE,
        HEADER,
        true,
        false,
    );
    shared().kernel = k;
    return k;
}

/// Validates tile bounds and signed-int safety (`l0`, `e0`, `grid_x`, `grid_y`, `D % 8 == 0`).
pub fn layoutOk(rows: usize, k: c_int, e: c_int, min_rows: usize) bool {
    const limit = std.math.maxInt(c_int);
    // The device tensor views use signed int offsets within each 32-row tile.
    const max_stride = @divTrunc(limit - 63, 31);
    return rows >= min_rows and rows > 0 and rows <= limit - 63 and
        k >= 8 and k <= max_stride and @rem(k, 8) == 0 and
        e > 0 and e <= max_stride;
}

pub fn gridConfig(e: c_int, rows: c_int) api.KernelConfig {
    const gx: c_int = @intCast((@divTrunc(@as(i64, e) - 1, 64) + 1) * 128);
    const gy: c_int = @intCast(@divTrunc(@as(i64, rows) - 1, 64) + 1);
    return .{ .grid = .{ gx, gy, 1 }, .group = .{ 128, 1, 1 } };
}

fn launchRowMajor(x: api.Arr, w_rm: api.Arr, xs: []const c_int, rows: c_int, k: c_int, e: c_int, dt: api.Dtype) !api.Arr {
    var x2_owned: ?api.Arr = null;
    defer if (x2_owned) |a| api.free(a);
    const x2 = if (xs.len == 2) x else blk: {
        const xc = try api.contiguous(x);
        defer api.free(xc);
        const r = try api.reshape(xc, &.{ rows, k });
        x2_owned = r;
        break :blk r;
    };

    var cfg = gridConfig(e, rows);
    try cfg.addOutput(&.{ rows, e }, .float32);
    try cfg.addTemplate("T", .{ .dtype = dt });
    const res2 = try api.launch1(try getKernel(), &.{ x2, w_rm }, &cfg);

    const st = shared();
    if (comptime build_options.test_seams) st.calls += 1;
    if (!build_options.test_seams and !st.announced) {
        st.announced = true;
        log.info("[router-pf-nax] engaged: rows={d} K={d} E={d} dtype={s} out=float32\n", .{ rows, k, e, @tagName(dt) });
    }

    if (xs.len == 2) return res2;
    defer api.free(res2);
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0..xs.len], xs);
    out_shape[xs.len - 1] = e;
    return api.reshape(res2, out_shape[0..xs.len]);
}

/// Whether `x` `[..., D]` and row-major `w` `[E, D]` (`bf16`/`f16`) fit `sushi_router_pf_nax`.
pub fn fitsRowMajor(x: api.Arr, w: api.Arr, min_rows: usize) bool {
    if (!naxHardwareAvailable()) return false;
    if (x.ctx == null or w.ctx == null) return false;
    const dt = api.dtype(x);
    if ((dt != .bfloat16 and dt != .float16) or api.dtype(w) != dt) return false;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len < 2 or xs.len > 8 or ws.len != 2 or ws[0] <= 0 or ws[1] <= 0) return false;
    const k = xs[xs.len - 1];
    if (k != ws[1]) return false;
    const rows = api.size(x) / @as(usize, @intCast(k));
    return layoutOk(rows, k, ws[0], min_rows);
}

/// Optional row-major NAX router dispatch (`x: [..., D]`, `w: [E, D]` -> `[..., E]` `.float32`).
/// Returns `null` when disabled, non-GPU, non-NAX, or outside shape/dtype guards.
pub fn matmulRowMajor(s: api.Stream, x: api.Arr, w: api.Arr, min_rows: usize) !?api.Arr {
    if (!enabled() or !api.streamIsGpu(s) or !fitsRowMajor(x, w, min_rows)) return null;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    const k = ws[1];
    const e = ws[0];
    const rows: c_int = @intCast(api.size(x) / @as(usize, @intCast(k)));
    return try launchRowMajor(x, w, xs, rows, k, e, api.dtype(x));
}

/// Direct row-major NAX router launch (`x: [..., D]`, `w: [E, D]` -> `[..., E]` `.float32`).
/// Returns `error.TensorUnsupported` without NAX hardware and `error.TensorShape` on invalid layout.
pub fn matmulRowMajorDirect(s: api.Stream, x: api.Arr, w: api.Arr) !api.Arr {
    if (!api.streamIsGpu(s) or !naxHardwareAvailable()) return error.TensorUnsupported;
    if (!fitsRowMajor(x, w, 1)) return error.TensorShape;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    const k = ws[1];
    const e = ws[0];
    const rows: c_int = @intCast(api.size(x) / @as(usize, @intCast(k)));
    return launchRowMajor(x, w, xs, rows, k, e, api.dtype(x));
}

/// Whether `x` `[..., D]` and transposed `[D, E]` (`strides = [1, D]`) `w` fit `matmul`.
pub fn eligible(s: api.Stream, x: api.Arr, w: api.Arr) bool {
    if (!enabled() or !api.streamIsGpu(s) or !naxHardwareAvailable()) return false;
    if (x.ctx == null or w.ctx == null) return false;
    const dt = api.dtype(x);
    if ((dt != .bfloat16 and dt != .float16) or api.dtype(w) != dt) return false;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len < 2 or xs.len > 8 or ws.len != 2 or ws[0] <= 0 or ws[1] <= 0) return false;
    const k = xs[xs.len - 1];
    if (k != ws[0]) return false;
    const w_strides = mlx.mlx_array_strides(w);
    if (w_strides[0] != 1 or w_strides[1] != @as(usize, @intCast(k))) return false;
    const rows = api.size(x) / @as(usize, @intCast(k));
    return layoutOk(rows, k, ws[1], MIN_ROWS);
}

/// Transposed `[D, E]` (`strides = [1, D]`) NAX prefill router (`x: [..., D]` -> `[..., E]` `.float32`).
/// Creates a zero-copy `[E, D]` view of `w` so the exact same `sushi_router_pf_nax` kernel serves all callers.
pub fn matmul(s: api.Stream, x: api.Arr, w: api.Arr) !?api.Arr {
    if (!eligible(s, x, w)) return null;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    const k = ws[0];
    const e = ws[1];
    const rows: c_int = @intCast(api.size(x) / @as(usize, @intCast(k)));

    var w_rm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_rm);
    try mlx.check(mlx.mlx_transpose_axes(&w_rm, w, &.{ 1, 0 }, 2, s));
    return try launchRowMajor(x, w_rm, xs, rows, k, e, api.dtype(x));
}

test "router_pf_nax: env toggle parser and layout bounds" {
    try testing.expect(parseEnv(null));
    try testing.expect(parseEnv(""));
    try testing.expect(parseEnv("1"));
    try testing.expect(parseEnv("true"));
    try testing.expect(!parseEnv("0"));
    try testing.expect(!parseEnv("false"));
    try testing.expect(!parseEnv("OFF"));

    try testing.expect(layoutOk(1, 8, 1, 1));
    try testing.expect(layoutOk(77, 136, 70, MIN_ROWS));
    try testing.expect(!layoutOk(64, 2048, 256, MIN_ROWS));
    try testing.expect(!layoutOk(65, 124, 256, MIN_ROWS));
    try testing.expect(!layoutOk(0, 2048, 256, 1));
    try testing.expect(!layoutOk(std.math.maxInt(c_int), 2048, 256, 1));
    try testing.expect(!layoutOk(65, std.math.maxInt(c_int) - 7, 256, MIN_ROWS));
    try testing.expect(!layoutOk(65, 2048, std.math.maxInt(c_int), MIN_ROWS));

    try testing.expectEqual(@as(c_int, 128), gridConfig(128, 1).group[0]);
    try testing.expectEqual(@as(c_int, 2 * 128), gridConfig(128, 1).grid[0]);
    try testing.expectEqual(@as(c_int, 1), gridConfig(128, 64).grid[1]);
    try testing.expectEqual(@as(c_int, 2), gridConfig(128, 65).grid[1]);
    try testing.expectEqual(@as(c_int, 8 * 128), gridConfig(512, 2048).grid[0]);
    try testing.expectEqual(@as(c_int, 32), gridConfig(512, 2048).grid[1]);
    try testing.expectEqual(@as(c_int, 2 * 128), gridConfig(65, 63).grid[0]);
    try testing.expectEqual(@as(c_int, 1), gridConfig(65, 63).grid[1]);
    try testing.expectEqual(@as(c_int, 1 << 25), gridConfig(1, std.math.maxInt(c_int)).grid[1]);
}

test "router_pf_nax: FP32 parity across transposed [D,E] and row-major [E,D] shapes, tails, unaligned views, >FP16, and toggles" {
    try mlx.requireGpu();
    if (!naxHardwareAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const prev = setOverride(true);
    defer _ = setOverride(prev);
    var prng = std.Random.DefaultPrng.init(0x70E7E8);
    const rnd = prng.random();
    const cases = [_]struct { k: c_int, e: c_int, t: c_int, dt: mlx.mlx_dtype }{
        .{ .k = 2048, .e = 256, .t = 65, .dt = .bfloat16 },
        .{ .k = 2048, .e = 256, .t = 256, .dt = .bfloat16 },
        .{ .k = 2048, .e = 256, .t = 2048, .dt = .bfloat16 },
        .{ .k = 2048, .e = 256, .t = 4096, .dt = .bfloat16 },
        .{ .k = 2560, .e = 512, .t = 65, .dt = .bfloat16 },
        .{ .k = 2560, .e = 512, .t = 256, .dt = .bfloat16 },
        .{ .k = 2560, .e = 512, .t = 2048, .dt = .bfloat16 },
        .{ .k = 2560, .e = 512, .t = 4096, .dt = .bfloat16 },
        .{ .k = 2048, .e = 256, .t = 129, .dt = .float16 },
        .{ .k = 64, .e = 65, .t = 65, .dt = .bfloat16 },
        .{ .k = 136, .e = 70, .t = 77, .dt = .bfloat16 },
        .{ .k = 8, .e = 1, .t = 1, .dt = .bfloat16 },
    };
    for (cases) |tc| {
        const w_f = try testing.allocator.alloc(f32, @intCast(tc.e * tc.k));
        defer testing.allocator.free(w_f);
        for (w_f) |*v| v.* = (rnd.float(f32) - 0.5) * 0.25;
        const w_raw_f = try mlx.newData(w_f.ptr, &.{ tc.e, tc.k }, .float32);
        defer _ = mlx.mlx_array_free(w_raw_f);
        var w_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_raw);
        try mlx.check(mlx.mlx_astype(&w_raw, w_raw_f, tc.dt, s));
        var w_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_transpose_axes(&w_t, w_raw, &.{ 1, 0 }, 2, s));
        try mlx.check(mlx.mlx_array_eval(w_t));

        const x_f = try testing.allocator.alloc(f32, @intCast(tc.t * tc.k));
        defer testing.allocator.free(x_f);
        for (x_f) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
        const x_raw_f = try mlx.newData(x_f.ptr, &.{ 1, tc.t, tc.k }, .float32);
        defer _ = mlx.mlx_array_free(x_raw_f);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, x_raw_f, tc.dt, s));

        // T=64 must decline transposed matmul so mtp_dense_rows stays authoritative for rows <= 64.
        if (tc.t == 65) {
            var x64 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x64);
            try mlx.check(mlx.mlx_slice(&x64, x, &.{ 0, 0, 0 }, 3, &.{ 1, 64, tc.k }, 3, &.{ 1, 1, 1 }, 3, s));
            try testing.expect((try matmul(s, x64, w_t)) == null);
            const was_ov = setOverride(false);
            defer _ = setOverride(was_ov);
            try testing.expect((try matmul(s, x, w_t)) == null);
            try testing.expect((try matmulRowMajor(s, x, w_raw, 1)) == null);
            _ = setOverride(was_ov);
            const no_nax = @import("sushi_device").forceMatrix(false);
            defer no_nax.end();
            try testing.expect((try matmul(s, x, w_t)) == null);
            try testing.expect((try matmulRowMajor(s, x, w_raw, 1)) == null);
        }

        const got_rm = (try matmulRowMajor(s, x, w_raw, 1)) orelse return error.RouterPfNaxDeclined;
        defer _ = mlx.mlx_array_free(got_rm);
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(got_rm));
        try testing.expectEqualSlices(c_int, &.{ 1, tc.t, tc.e }, mlx.getShape(got_rm));

        if (tc.t >= MIN_ROWS) {
            const got_t = (try matmul(s, x, w_t)) orelse return error.RouterPfNaxDeclined;
            defer _ = mlx.mlx_array_free(got_t);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, got_rm)), std.mem.sliceAsBytes(try api.data(f32, got_t)));
        }

        var xf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xf);
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
        try mlx.check(mlx.mlx_astype(&wf, w_t, .float32, s));
        try mlx.check(mlx.mlx_matmul(&ref, xf, wf, s));
        const maxDiff = @import("test_support.zig").attn256MaxDiff;
        const diff = try maxDiff(got_rm, ref, s);
        try testing.expect(diff <= 5e-3);
    }

    // Values above FP16 max (65504) must NOT clamp or overflow under BF16xBF16->FP32 NAX.
    {
        const k = 64;
        const e = 64;
        const t = 65;
        var x_hi: [t * k]u16 = @splat(0);
        var w_hi: [e * k]u16 = @splat(0);
        const big_bits: u16 = @truncate(@as(u32, @bitCast(@as(f32, 131072.0))) >> 16);
        for (0..t) |row| x_hi[row * k] = big_bits;
        for (0..e) |exp| w_hi[exp * k] = 0x3f80;
        const x = try api.newData(&x_hi, &.{ t, k }, .bfloat16);
        defer api.free(x);
        const w = try api.newData(&w_hi, &.{ e, k }, .bfloat16);
        defer api.free(w);
        const y = try matmulRowMajorDirect(s, x, w);
        defer api.free(y);
        for (try api.data(f32, y)) |v| try testing.expectEqual(@as(f32, 131072.0), v);
    }
}
