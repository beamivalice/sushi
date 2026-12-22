//! Benches that cross model families. `shared.kernel_launch` times the host side of one custom-kernel launch;
//! `shared.shared_expert_fold` times one MoE layer with the shared expert as its own
//! kernels, folded into the routed launches, and absent, for Flash-Next, GLM and DeepSeek-V4.1. Run by `sushi-ubench`,
//! never by a test; the bytes of every arm are asserted by the tests beside the folds. `shared.exl3_trunk_prefill` times
//! one Flash-Next trunk projection at prefill width on the sorted GEMM and the decoded path against affine 8.
//! `shared.read_bandwidth` and `shared.gemm_peak` measure the box's own ceilings: the GPU's sustained streaming read and
//! MLX's dense matmul at representative prefill shapes.
const std = @import("std");
const mlx = @import("tensor.zig");
const io_util = @import("io_util.zig");
const report = @import("ubench_report.zig");
const api = @import("sushi_trellis");
const fp8_block = @import("fp8_block.zig");
const fp8_int8_nax = @import("fp8_int8_nax.zig");
const affine_int8_nax = @import("affine_int8_nax.zig");

const Arr = mlx.mlx_array;
const kernels = api.kernels;
const trellis_ubench = @import("sushi_trellis_ubench");
const bench = trellis_ubench.bench_util;

pub const benches = [_]report.Bench{ shared_expert_fold, kernel_launch, trunk_prefill, read_bandwidth, gemm_peak, fp8_int8_prefill, int8_producer_fusion };

pub const alloc = std.heap.page_allocator;
pub const max_layers = 32;
pub const default_layers = 8;

pub const FoldArm = enum { separate, fused, routed_only };

pub const shared_expert_fold: report.Bench = .{
    .name = "shared.shared_expert_fold",
    .scope = .shared,
    .what = "one MoE layer with the shared expert separate, folded into the routed launches, and absent: qwen4 (one bank, rate groups; the shared expert affine8 or a 6-bit trellis trunk), dsv41 (rate groups, layer 2); dsv41 also counts launches",
    .unit = .us,
    .steps = default_layers,
    .axes = &.{
        .{ .name = "model", .values = &.{ "qwen4", "dsv41" }, .numeric = false },
        .{ .name = "layout", .values = &.{ "bank", "grouped" }, .numeric = false },
        .{ .name = "shared", .values = &.{ "affine", "trellis" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "1", "2", "3", "4", "6", "8" } },
    },
    .arms = &.{ "separate", "fused", "routed_only" },
    .ref = "separate",
    .run = runFold,
};

pub fn listed(values: []const []const u8, v: []const u8) bool {
    for (values) |x| if (std.mem.eql(u8, x, v)) return true;
    return false;
}

pub fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

pub fn eval(a: Arr) !void {
    try mlx.check(mlx.mlx_array_eval(a));
}

pub const SharedFoldEntry = struct {
    name: []const u8,
    run: *const fn (*report.Run, mlx.mlx_stream, []const []const u8) anyerror!void,
};

pub var shared_fold_entries: []const SharedFoldEntry = &.{};

fn runFold(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    const models = run.axis("model");
    const layouts = run.axis("layout");
    // The bench's own model order, so the rungs run in one order whatever the registry's.
    for (shared_expert_fold.axes[0].values) |model| if (listed(models, model)) for (shared_fold_entries) |e| {
        if (std.mem.eql(u8, model, e.name)) try e.run(run, s, layouts);
    };
    if (listed(run.axis("shared"), "affine") and listed(models, "dsv41") and listed(layouts, "grouped")) try trellis_ubench.ubench.sharedFoldDsv41(run);
}

// ── custom-kernel launch: the host's side of `mlx_fast_metal_kernel_apply` and of its eval ──

const launch_max_steps = 256;
const launch_width = 4096;

pub const kernel_launch: report.Bench = .{
    .name = "shared.kernel_launch",
    .scope = .shared,
    .what = "host us of one custom-kernel launch on tiny inputs (f16 x, w, 4-value scale; 4096 outputs) with a 1k or a 32k header: the apply alone, and apply plus its share of one eval of the batch",
    .unit = .us,
    .steps = 64,
    .axes = &.{.{ .name = "header", .values = &.{ "1k", "32k" }, .numeric = false }},
    .arms = &.{ "apply", "apply_eval" },
    .ref = "apply",
    .run = runLaunch,
};

const launch_source =
    \\uint i = thread_position_in_grid.x;
    \\out[i] = x[i] * w[i] + sc[i & 3u] + T(helper_0(1.0f));
;

const LaunchRung = struct {
    s: mlx.mlx_stream,
    kernel: mlx.mlx_fast_metal_kernel,
    x: Arr,
    w: Arr,
    sc: Arr,
    steps: usize,
};

/// Nanoseconds per launch; the arm decides whether the eval of the batch is inside the clock.
fn launchSample(r: *const LaunchRung, arm: usize) anyerror!f64 {
    const inputs = mlx.mlx_vector_array_new_data(&[_]Arr{ r.x, r.w, r.sc }, 3);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{launch_width}, 1, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, launch_width, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .float16));
    const batch = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(batch);
    const sw = io_util.Stopwatch.init(io());
    for (0..r.steps) |_| {
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, r.kernel, inputs, cfg, r.s));
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
        try mlx.check(mlx.mlx_vector_array_append_value(batch, y));
    }
    const apply_ns = sw.read();
    try mlx.check(mlx.mlx_eval(batch));
    const ns = if (arm == 0) apply_ns else sw.read();
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(r.steps));
}

/// Helper functions to pad a kernel header to `bytes`, the size of a real sushi kernel's source.
fn launchHeader(bytes: usize) ![:0]u8 {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(alloc);
    var n: usize = 0;
    while (text.items.len < bytes) : (n += 1) try text.print(alloc, "static inline float helper_{d}(float v) {{ return v * 1.0001f + {d}.0f; }}\n", .{ n, n });
    const out = try alloc.allocSentinel(u8, text.items.len, 0);
    @memcpy(out, text.items);
    return out;
}

fn runLaunch(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    const steps = @min(run.steps(64), launch_max_steps);
    var vals: [launch_width]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = 0.001 * @as(f32, @floatFromInt(i % 97));
    const x32 = mlx.mlx_array_new_data(&vals, &[_]c_int{launch_width}, 1, .float32);
    defer _ = mlx.mlx_array_free(x32);
    const sc32 = mlx.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_astype(&x, x32, .float16, s));
    try mlx.check(mlx.mlx_astype(&sc, sc32, .float16, s));
    try eval(x);
    try eval(sc);
    const names = [_][*:0]const u8{ "x", "w", "sc" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    for (run.axis("header")) |size| {
        const header = try launchHeader(if (std.mem.eql(u8, size, "1k")) 1024 else 32 * 1024);
        defer alloc.free(header);
        const name = try std.fmt.allocPrintSentinel(alloc, "sushi_ubench_launch_{s}", .{size}, 0);
        defer alloc.free(name);
        const kernel = mlx.kernelNewSource(name, iv, ov, launch_source, header, true, false);
        if (kernel.ctx == null) return error.MetalKernelCompileFailed;
        defer _ = mlx.mlx_fast_metal_kernel_free(kernel);
        const rung: LaunchRung = .{ .s = s, .kernel = kernel, .x = x, .w = x, .sc = sc, .steps = steps };
        const label = try std.fmt.allocPrint(run.a, "header {s}", .{size});
        try run.interleave(label, &rung, launchSample);
    }
}

// ---- shared.exl3_trunk_prefill: one Flash-Next trunk projection at prefill width ----

/// One prefill projection: `out x in`, and the group its affine-8 twin is stored with.
const TrunkShape = struct { name: []const u8, out: usize, in: usize, group: c_int };

const TRUNK_SHAPES = [_]TrunkShape{
    .{ .name = "wq_b", .out = 32768, .in = 1280, .group = 64 },
    .{ .name = "wo_b", .out = 5120, .in = 8192, .group = 64 },
    .{ .name = "gdn_qkv", .out = 10240, .in = 2560, .group = 128 },
    .{ .name = "gdn_z", .out = 6144, .in = 2560, .group = 128 },
    .{ .name = "gdn_out", .out = 2560, .in = 6144, .group = 128 },
    .{ .name = "attn_q", .out = 12288, .in = 2560, .group = 64 },
    .{ .name = "attn_kv", .out = 512, .in = 2560, .group = 64 },
    .{ .name = "attn_o", .out = 2560, .in = 6144, .group = 64 },
    .{ .name = "idx_q", .out = 640, .in = 2560, .group = 64 },
    .{ .name = "shared_gate", .out = 640, .in = 2560, .group = 128 },
    .{ .name = "shared_down", .out = 2560, .in = 640, .group = 128 },
};

const trunk_shape_names = blk: {
    var names: [TRUNK_SHAPES.len][]const u8 = undefined;
    for (TRUNK_SHAPES, 0..) |sh, i| names[i] = sh.name;
    break :blk names;
};

pub const trunk_prefill: report.Bench = .{
    .name = "shared.exl3_trunk_prefill",
    .scope = .shared,
    .what = "one trunk projection at prefill width: the sorted trellis GEMM and the billed path (decode once to f16 for MLX's GEMM where admitted), at K4, K5 and K6 against affine-8 quantized_matmul and a dense bf16 matmul ceiling",
    .unit = .us,
    .steps = 4,
    .axes = &.{
        .{ .name = "shape", .values = &trunk_shape_names, .numeric = false },
        .{ .name = "k", .values = &.{ "4", "5", "6" } },
        .{ .name = "rows", .values = &.{ "512", "2048", "4096" } },
    },
    .arms = &.{ "affine8", "sorted", "decoded", "dense" },
    .ref = "affine8",
    .run = runTrunkPrefill,
};

/// Copies of each weight a chain cycles through, so a step never reads the previous step's weight from cache.
const TRUNK_COPIES = 2;

const TrunkCtx = struct {
    s: mlx.mlx_stream,
    sh: TrunkShape,
    x0: mlx.mlx_array,
    trellis: [TRUNK_COPIES]api.Proj,
    a8: [TRUNK_COPIES][3]mlx.mlx_array,
    dense: [TRUNK_COPIES]mlx.mlx_array,
    link_ns: f64,
};

fn trunkStep(c: *const TrunkCtx, s: mlx.mlx_stream, i: usize, x: mlx.mlx_array, arm: usize) !mlx.mlx_array {
    const ci = i % TRUNK_COPIES;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    switch (arm) {
        0 => try mlx.check(mlx.mlx_quantized_matmul(&y, x, c.a8[ci][0], c.a8[ci][1], c.a8[ci][2], true, mlx.mlx_optional_int.some(c.sh.group), mlx.mlx_optional_int.some(8), "affine", s)),
        1, 2 => {
            _ = mlx.mlx_array_free(y);
            y = try api.linear.linearWith(s, x, c.trellis[ci], kernels.SPEC1_W15, .{ .rows = .{ .exact = true }, .decoded_billed = arm == 2 });
        },
        3 => {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, c.dense[ci], s));
            try mlx.check(mlx.mlx_matmul(&y, x, wt, s));
        },
        else => unreachable,
    }
    return y;
}

const TrunkArmCtx = struct { c: *const TrunkCtx, arm: usize };

fn trunkArmStep(ac: TrunkArmCtx, s: mlx.mlx_stream, i: usize, x: mlx.mlx_array) anyerror!mlx.mlx_array {
    return trunkStep(ac.c, s, i, x, ac.arm);
}

const TrunkSample = struct { c: *const TrunkCtx, steps: usize };

fn trunkSample(smp: TrunkSample, arm: usize) anyerror!f64 {
    kernels.setDecodeParams(kernels.SPEC1_W15);
    const ns = try bench.chainNs(smp.c.s, smp.c.x0, smp.steps, TrunkArmCtx{ .c = smp.c, .arm = arm }, trunkArmStep);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

fn runTrunkPrefill(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    var prng = std.Random.DefaultPrng.init(0x7f);
    const rnd = prng.random();
    try kernels.SPEC1_W15.requireTable();
    for (TRUNK_SHAPES) |sh| {
        if (!listed(run.axis("shape"), sh.name)) continue;
        for (run.axis("k")) |k_text| {
            const k = try std.fmt.parseInt(u32, k_text, 10);
            if (k < 4 or k > 6) return error.BadK;
            const n = k * 16;
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var owned: std.ArrayList(mlx.mlx_array) = .empty;
            defer for (owned.items) |x| {
                _ = mlx.mlx_array_free(x);
            };
            var c: TrunkCtx = .{ .s = s, .sh = sh, .x0 = undefined, .trellis = undefined, .a8 = undefined, .dense = undefined, .link_ns = 0 };
            const suh_v = try a.alloc(u16, sh.in);
            @memset(suh_v, api.format.f32ToF16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(sh.in)))));
            const svh_v = try a.alloc(u16, sh.out);
            @memset(svh_v, api.format.f32ToF16Bits(1.0));
            const suh = mlx.mlx_array_new_data(suh_v.ptr, &[_]c_int{ 1, @intCast(sh.in) }, 2, .float16);
            const svh = mlx.mlx_array_new_data(svh_v.ptr, &[_]c_int{ 1, @intCast(sh.out) }, 2, .float16);
            try owned.appendSlice(a, &.{ suh, svh });
            for (0..TRUNK_COPIES) |ci| {
                const words = try a.alloc(u16, (sh.in / 16) * (sh.out / 16) * n);
                bench.randomWords(rnd, words);
                const tr = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 1, @intCast(sh.in / 16), @intCast(sh.out / 16), @intCast(n) }, 4, .uint16);
                try owned.append(a, tr);
                c.trellis[ci] = .{ .trellis = tr, .suh = suh, .svh = svh };
                const codes = try a.alloc(u32, sh.out * sh.in / 4);
                for (codes) |*v| v.* = rnd.int(u32);
                const wb = mlx.mlx_array_new_data(codes.ptr, &[_]c_int{ @intCast(sh.out), @intCast(sh.in / 4) }, 2, .uint32);
                const gshape = [_]c_int{ @intCast(sh.out), @intCast(sh.in / @as(usize, @intCast(sh.group))) };
                var sb = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_full(&sb, &gshape, 2, mlx.mlx_array_new_float(0.001), .bfloat16, s));
                var bb = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_full(&bb, &gshape, 2, mlx.mlx_array_new_float(-0.1), .bfloat16, s));
                try owned.appendSlice(a, &.{ wb, sb, bb });
                c.a8[ci] = .{ wb, sb, bb };
                var dw = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_random_normal(&dw, &[_]c_int{ @intCast(sh.out), @intCast(sh.in) }, 2, .bfloat16, 0, 0.02, .{ .ctx = null }, s));
                try owned.append(a, dw);
                c.dense[ci] = dw;
            }
            const ev = mlx.mlx_vector_array_new_data(owned.items.ptr, owned.items.len);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            for (run.axis("rows")) |rows_text| {
                const rows = try std.fmt.parseInt(usize, rows_text, 10);
                const xs = try a.alloc(u16, rows * sh.in);
                for (xs) |*v| v.* = @truncate(@as(u32, @bitCast(rnd.float(f32) - 0.5)) >> 16);
                c.x0 = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(rows), @intCast(sh.in) }, 2, .bfloat16);
                defer _ = mlx.mlx_array_free(c.x0);
                const steps = run.steps(4);
                var t: [5]u64 = undefined;
                for (&t) |*v| v.* = try bench.chainNs(s, c.x0, steps, {}, bench.linkOnly);
                c.link_ns = bench.median(&t);
                const label = try std.fmt.allocPrint(run.a, "{s} [{d}x{d}] K{s} rows {d}", .{ sh.name, sh.out, sh.in, k_text, rows });
                try run.interleave(label, TrunkSample{ .c = &c, .steps = steps }, trunkSample);
                const flop: f64 = 2.0 * @as(f64, @floatFromInt(rows * sh.in * sh.out));
                for ([_][]const u8{ "affine8", "sorted", "decoded", "dense" }) |arm| {
                    if (run.hasArm(arm)) try run.metric(arm, "TFLOP/s", "TFLOP/s", flop / run.lastMedianNs(arm) / 1e3);
                }
            }
        }
    }
}

// ---- shared.read_bandwidth: the GPU's sustained streaming read over a buffer far past the system cache ----

pub const read_bandwidth: report.Bench = .{
    .name = "shared.read_bandwidth",
    .scope = .shared,
    .what = "the GPU's sustained streaming read: one kernel reading a 1, 8 or 16 GB buffer once by coalesced 16-byte loads, 16 per thread, as GB/s",
    .unit = .us,
    .steps = 4,
    .axes = &.{.{ .name = "gb", .values = &.{ "1", "8", "16" } }},
    .arms = &.{"read"},
    .ref = "read",
    .run = runReadBandwidth,
};

const read_loads = 16;
var read_kernel: ?mlx.mlx_fast_metal_kernel = null;
const READ_SOURCE: [:0]const u8 =
    \\const ulong tid = ulong(thread_position_in_grid.x);
    \\const ulong total = ulong(threads_per_grid.x);
    \\const device uint4 *p = (const device uint4 *)w;
    \\uint v = 0u;
    \\for (uint j = 0u; j < LOADS; ++j) { const uint4 a = p[tid + ulong(j) * total]; v += a.x ^ a.y ^ a.z ^ a.w; }
    \\if (tid == 0u && float(xin[0]) == 1.5e30f) v = 0u;
    \\v = simd_sum(v);
    \\if ((tid & 31u) == 0u) y[tid >> 5u] = v;
;

const ReadCtx = struct { w: Arr, bytes: usize, link_ns: f64 };

fn readStep(c: *const ReadCtx, s: mlx.mlx_stream, _: usize, x: Arr) anyerror!Arr {
    const nthreads: c_int = @intCast(c.bytes / 16 / read_loads);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{@divExact(nthreads, 32)}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nthreads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LOADS", read_loads));
    const k = try kernels.getNamedKernel(&read_kernel, "sushi_ubench_read", &.{ "w", "xin" }, &.{"y"}, READ_SOURCE, "");
    const ov = try kernels.applyOuts(s, k, &.{ c.w, x }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

const ReadSample = struct { c: *const ReadCtx, x0: Arr, steps: usize };

fn readSample(smp: ReadSample, _: usize) anyerror!f64 {
    const ns = try bench.chainNs(mlx.gpuStream(), smp.x0, smp.steps, smp.c, readStep);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

fn runReadBandwidth(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    var one = [_]f32{0.5};
    const x0 = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(x0);
    const steps = run.steps(4);
    for (run.axis("gb")) |gb_text| {
        const gb = try std.fmt.parseInt(usize, gb_text, 10);
        const bytes = gb << 30;
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        // Written by the GPU, so every page is backed (an untouched buffer reads the shared zero page).
        try mlx.check(mlx.mlx_full(&w, &[_]c_int{ @intCast(gb * 1024), 1 << 18 }, 2, mlx.mlx_array_new_float(7.0), .uint32, s));
        try eval(w);
        var t: [5]u64 = undefined;
        for (&t) |*v| v.* = try bench.chainNs(s, x0, steps, {}, bench.linkOnly);
        const c: ReadCtx = .{ .w = w, .bytes = bytes, .link_ns = bench.median(&t) };
        const label = try std.fmt.allocPrint(run.a, "read {d} GiB", .{gb});
        try run.interleave(label, ReadSample{ .c = &c, .x0 = x0, .steps = steps }, readSample);
        try run.metric("read", "GB/s", "GB/s", @as(f64, @floatFromInt(bytes)) / run.lastMedianNs("read"));
    }
}

// ---- shared.gemm_peak: MLX's dense matmul at representative prefill shapes ----

const GemmShape = struct { name: []const u8, out: usize, in: usize };

const GEMM_SHAPES = [_]GemmShape{
    .{ .name = "square8192", .out = 8192, .in = 8192 },
    .{ .name = "mla_q_a", .out = 1024, .in = 3072 },
    .{ .name = "mla_q_b", .out = 16384, .in = 1024 },
    .{ .name = "mla_gate", .out = 16384, .in = 3072 },
    .{ .name = "mla_o", .out = 3072, .in = 16384 },
    .{ .name = "mla_kv_b", .out = 28672, .in = 512 },
    .{ .name = "mla_shared_gate", .out = 1536, .in = 3072 },
    .{ .name = "mla_shared_down", .out = 3072, .in = 1536 },
    .{ .name = "mla_expert", .out = 1536, .in = 1536 },
};

const gemm_shape_names = blk: {
    var names: [GEMM_SHAPES.len][]const u8 = undefined;
    for (GEMM_SHAPES, 0..) |sh, i| names[i] = sh.name;
    break :blk names;
};

pub const gemm_peak: report.Bench = .{
    .name = "shared.gemm_peak",
    .scope = .shared,
    .what = "MLX's dense matmul (x Wᵀ, the NAX tiles where the GPU has them) at representative prefill shapes and a square 8192, bf16 and f16, as TFLOP/s",
    .unit = .us,
    .steps = 8,
    .axes = &.{
        .{ .name = "shape", .values = &gemm_shape_names, .numeric = false },
        .{ .name = "rows", .values = &.{ "512", "2048", "4096", "8192" } },
    },
    .arms = &.{ "bf16", "f16" },
    .ref = "bf16",
    .run = runGemmPeak,
};

const GemmCtx = struct { w: [2][2]Arr, x0: [2]Arr, link_ns: f64 };

fn gemmStep(c: GemmArm, s: mlx.mlx_stream, i: usize, x: Arr) anyerror!Arr {
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, c.c.w[c.arm][i % 2], s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_matmul(&y, x, wt, s));
    return y;
}

const GemmArm = struct { c: *const GemmCtx, arm: usize };
const GemmSample = struct { c: *const GemmCtx, steps: usize };

fn gemmSample(smp: GemmSample, arm: usize) anyerror!f64 {
    const ns = try bench.chainNs(mlx.gpuStream(), smp.c.x0[arm], smp.steps, GemmArm{ .c = smp.c, .arm = arm }, gemmStep);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

fn runGemmPeak(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    for (GEMM_SHAPES) |sh| {
        if (!listed(run.axis("shape"), sh.name)) continue;
        var c: GemmCtx = .{ .w = .{ .{ mlx.mlx_array_new(), mlx.mlx_array_new() }, .{ mlx.mlx_array_new(), mlx.mlx_array_new() } }, .x0 = undefined, .link_ns = 0 };
        defer for (c.w) |pair| for (pair) |w| {
            _ = mlx.mlx_array_free(w);
        };
        for (0..2) |arm| for (0..2) |ci| {
            try mlx.check(mlx.mlx_random_normal(&c.w[arm][ci], &[_]c_int{ @intCast(sh.out), @intCast(sh.in) }, 2, if (arm == 0) .bfloat16 else .float16, 0, 0.02, .{ .ctx = null }, s));
            try eval(c.w[arm][ci]);
        };
        for (run.axis("rows")) |rows_text| {
            const rows = try std.fmt.parseInt(usize, rows_text, 10);
            c.x0 = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
            defer for (c.x0) |x| {
                _ = mlx.mlx_array_free(x);
            };
            for (0..2) |arm| {
                try mlx.check(mlx.mlx_random_normal(&c.x0[arm], &[_]c_int{ @intCast(rows), @intCast(sh.in) }, 2, if (arm == 0) .bfloat16 else .float16, 0, 1, .{ .ctx = null }, s));
                try eval(c.x0[arm]);
            }
            const steps = run.steps(8);
            var t: [5]u64 = undefined;
            for (&t) |*v| v.* = try bench.chainNs(s, c.x0[0], steps, {}, bench.linkOnly);
            c.link_ns = bench.median(&t);
            const label = try std.fmt.allocPrint(run.a, "{s} [{d}x{d}] rows {d}", .{ sh.name, sh.out, sh.in, rows });
            try run.interleave(label, GemmSample{ .c = &c, .steps = steps }, gemmSample);
            const flop: f64 = 2.0 * @as(f64, @floatFromInt(rows * sh.in * sh.out));
            for ([_][]const u8{ "bf16", "f16" }) |arm| if (run.hasArm(arm)) try run.metric(arm, "TFLOP/s", "TFLOP/s", flop / run.lastMedianNs(arm) / 1e3);
        }
    }
}

// ── Track I3: fp8_block / mxfp8 zero-copy int8 NAX prefill crossover + dense BF16 experimental gate ──

pub const fp8_int8_prefill: report.Bench = .{
    .name = "shared.fp8_int8_prefill",
    .scope = .shared,
    .what = "A/B/B/A prefill crossover (us) for zero-copy int8xint8 NAX vs baseline across fp8_block (dense, qkv, gather) and mxfp8 (dense, batched wo_a, grouped sorted MoE)",
    .unit = .us,
    .steps = 8,
    .axes = &.{
        .{ .name = "case", .values = &.{ "fp8_dense_4k", "fp8_qkv", "fp8_gather_e64", "mxfp8_dense_4k", "mxfp8_gate_12k", "mxfp8_wo_b8", "mxfp8_gather_e64" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "64", "128", "256", "512", "1024", "2048", "4096" } },
    },
    .arms = &.{ "baseline", "int8_nax" },
    .ref = "baseline",
    .run = runFp8Int8Prefill,
};

const Fp8CaseKind = enum { fp8_dense, fp8_qkv, fp8_gather, mxfp8_dense, mxfp8_wo, mxfp8_gather };

const Fp8PrefillCtx = struct {
    kind: Fp8CaseKind,
    split: fp8_block.RowSplit = fp8_block.RowSplit.dense(4096),
    w: Arr,
    sc: Arr,
    inds: Arr = .{},
    x0: Arr,
    link_ns: f64,
};

const Fp8PrefillArm = struct { c: *const Fp8PrefillCtx, int8: bool };
const Fp8PrefillSample = struct { c: *const Fp8PrefillCtx, steps: usize };

fn fp8PrefillStep(ca: Fp8PrefillArm, s: mlx.mlx_stream, _: usize, x: Arr) anyerror!Arr {
    switch (ca.c.kind) {
        .fp8_dense, .fp8_qkv => {
            var outs: [3]Arr = .{ .{}, .{}, .{} };
            errdefer for (&outs) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
            };
            if (ca.int8) {
                if (!(try fp8_int8_nax.projectBlock(s, x, ca.c.w, ca.c.sc, ca.c.split, &outs))) return error.IneligibleInt8;
            } else {
                try fp8_block.projectServing(s, x, ca.c.w, ca.c.sc, ca.c.split, &outs);
            }
            if (ca.c.split.outputs() == 1) return outs[0];
            // Keep all 3 QKV outputs live in the lazy graph so baseline cannot prune K/V matmuls.
            var acc = mlx.mlx_array_new();
            errdefer if (acc.ctx != null) {
                _ = mlx.mlx_array_free(acc);
            };
            const starts = [_]c_int{ 0, 0 };
            const stops = [_]c_int{ 1, 1 };
            const strides = [_]c_int{ 1, 1 };
            for (0..ca.c.split.outputs()) |p| {
                var elem = mlx.mlx_array_new();
                defer if (elem.ctx != null) {
                    _ = mlx.mlx_array_free(elem);
                };
                try mlx.check(mlx.mlx_slice(&elem, outs[p], &starts, 2, &stops, 2, &strides, 2, s));
                _ = mlx.mlx_array_free(outs[p]);
                outs[p] = .{};
                if (p == 0) {
                    acc = elem;
                    elem = .{};
                } else {
                    var next = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(next);
                    try mlx.check(mlx.mlx_add(&next, acc, elem, s));
                    _ = mlx.mlx_array_free(acc);
                    acc = next;
                }
            }
            return acc;
        },
        .fp8_gather => {
            if (ca.int8) {
                return (try fp8_int8_nax.gatherBlockMatmul(s, x, ca.c.w, ca.c.sc, ca.c.inds, true)) orelse return error.IneligibleInt8;
            }
            const ws = mlx.getShape(ca.c.w);
            const ss = mlx.getShape(ca.c.sc);
            const e = ws[0];
            const n = ws[1];
            const k = ws[2];
            var w2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w2);
            var s2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(s2);
            try mlx.check(mlx.mlx_reshape(&w2, ca.c.w, &[_]c_int{ e * n, k }, 2, s));
            try mlx.check(mlx.mlx_reshape(&s2, ca.c.sc, &[_]c_int{ e * ss[1], ss[2] }, 2, s));
            var dq: [1]Arr = .{.{}};
            try fp8_block.dequantize(s, w2, s2, fp8_block.RowSplit.dense(@intCast(e * n)), &dq);
            defer _ = mlx.mlx_array_free(dq[0]);
            var dq3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dq3);
            try mlx.check(mlx.mlx_reshape(&dq3, dq[0], &[_]c_int{ e, n, k }, 3, s));
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose_axes(&wt, dq3, &[_]c_int{ 0, 2, 1 }, 3, s));
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_gather_mm(&y, x, wt, .{}, ca.c.inds, true, s));
            return y;
        },
        .mxfp8_dense, .mxfp8_wo => {
            if (ca.int8) {
                return (try fp8_int8_nax.matmulMxfp8(s, x, ca.c.w, ca.c.sc)) orelse return error.IneligibleInt8;
            }
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_quantized_matmul(&y, x, ca.c.w, ca.c.sc, .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", s));
            return y;
        },
        .mxfp8_gather => {
            if (ca.int8) {
                return (try fp8_int8_nax.gatherMxfp8Matmul(s, x, ca.c.w, ca.c.sc, .{}, ca.c.inds, true)) orelse return error.IneligibleInt8;
            }
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_gather_qmm(&y, x, ca.c.w, ca.c.sc, .{}, .{}, ca.c.inds, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", true, s));
            return y;
        },
    }
}

fn fp8PrefillSample(smp: Fp8PrefillSample, arm: usize) anyerror!f64 {
    const prev_bov = fp8_int8_nax.shared().block_override;
    const prev_mov = fp8_int8_nax.shared().mxfp8_override;
    defer {
        fp8_int8_nax.shared().block_override = prev_bov;
        fp8_int8_nax.shared().mxfp8_override = prev_mov;
    }
    fp8_int8_nax.shared().block_override = (arm == 1);
    fp8_int8_nax.shared().mxfp8_override = (arm == 1);
    const ns = try bench.chainNs(mlx.gpuStream(), smp.c.x0, smp.steps, Fp8PrefillArm{ .c = smp.c, .int8 = arm == 1 }, fp8PrefillStep);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

const WeightPair = struct { w: Arr, sc: Arr };

fn makeBenchFp8Weights(s: mlx.mlx_stream, split: fp8_block.RowSplit, k: c_int) !WeightPair {
    const n: c_int = @intCast(split.tp * split.rowsPerRank());
    const srows: c_int = @intCast(split.tp * split.blocksPerRank());
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    try mlx.check(mlx.mlx_random_key(&k0, 0x13));
    var bits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bits);
    const lo = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = try mlx.newInt(254);
    defer _ = mlx.mlx_array_free(hi);
    try mlx.check(mlx.mlx_random_randint(&bits, lo, hi, &[_]c_int{ n, k }, 2, .int32, k0, s));
    const nan_lo = try mlx.newInt(0x7f);
    defer _ = mlx.mlx_array_free(nan_lo);
    var is_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_nan);
    try mlx.check(mlx.mlx_equal(&is_nan, bits, nan_lo, s));
    const zero = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(zero);
    var finite_bits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(finite_bits);
    try mlx.check(mlx.mlx_where(&finite_bits, is_nan, zero, bits, s));
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_astype(&w, finite_bits, .uint8, s));
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_random_normal(&sc, &[_]c_int{ srows, @divExact(k, 128) }, 2, .float32, 0, 1e-3, .{}, s));
    try eval(w);
    try eval(sc);
    return .{ .w = w, .sc = sc };
}

fn makeBenchFp8GatherWeights(s: mlx.mlx_stream, experts: c_int, n: c_int, k: c_int) !WeightPair {
    const flat = try makeBenchFp8Weights(s, fp8_block.RowSplit.dense(@intCast(experts * n)), k);
    defer _ = mlx.mlx_array_free(flat.w);
    defer _ = mlx.mlx_array_free(flat.sc);
    var w3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, flat.w, &[_]c_int{ experts, n, k }, 3, s));
    const srows_e: c_int = @divTrunc(n + 127, 128);
    var sc3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc3);
    try mlx.check(mlx.mlx_random_normal(&sc3, &[_]c_int{ experts, srows_e, @divExact(k, 128) }, 3, .float32, 0, 1e-3, .{}, s));
    try eval(w3);
    try eval(sc3);
    return .{ .w = w3, .sc = sc3 };
}

fn makeBenchMxfp8Weights(s: mlx.mlx_stream, shape: []const c_int) !WeightPair {
    var w_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf);
    try mlx.check(mlx.mlx_random_normal(&w_bf, shape.ptr, shape.len, .bfloat16, 0, 0.02, .{}, s));
    var pair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pair);
    try mlx.check(mlx.mlx_quantize(&pair, w_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_vector_array_get(&w, pair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, pair, 1));
    try eval(w);
    try eval(sc);
    return .{ .w = w, .sc = sc };
}

fn runFp8Int8Prefill(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    const prev_bmin = fp8_int8_nax.shared().block_min_m;
    const prev_bmax = fp8_int8_nax.shared().block_max_m;
    const prev_bgmin = fp8_int8_nax.shared().block_gather_min_avg_rows;
    const prev_mmin = fp8_int8_nax.shared().mxfp8_min_m;
    const prev_mmax = fp8_int8_nax.shared().mxfp8_max_m;
    const prev_mk = fp8_int8_nax.shared().mxfp8_min_k;
    const prev_mbmin = fp8_int8_nax.shared().mxfp8_batched_min_m;
    const prev_wnmax = fp8_int8_nax.shared().mxfp8_wide_n_max_m;
    const prev_gmin = fp8_int8_nax.shared().mxfp8_gather_min_avg_rows;
    const prev_gmax = fp8_int8_nax.shared().mxfp8_gather_max_avg_rows;
    const prev_bov = fp8_int8_nax.shared().block_override;
    const prev_mov = fp8_int8_nax.shared().mxfp8_override;
    const prev_tile = fp8_block.shared().tile_nax;
    defer {
        fp8_int8_nax.shared().block_min_m = prev_bmin;
        fp8_int8_nax.shared().block_max_m = prev_bmax;
        fp8_int8_nax.shared().block_gather_min_avg_rows = prev_bgmin;
        fp8_int8_nax.shared().mxfp8_min_m = prev_mmin;
        fp8_int8_nax.shared().mxfp8_max_m = prev_mmax;
        fp8_int8_nax.shared().mxfp8_min_k = prev_mk;
        fp8_int8_nax.shared().mxfp8_batched_min_m = prev_mbmin;
        fp8_int8_nax.shared().mxfp8_wide_n_max_m = prev_wnmax;
        fp8_int8_nax.shared().mxfp8_gather_min_avg_rows = prev_gmin;
        fp8_int8_nax.shared().mxfp8_gather_max_avg_rows = prev_gmax;
        fp8_int8_nax.shared().block_override = prev_bov;
        fp8_int8_nax.shared().mxfp8_override = prev_mov;
        fp8_block.shared().tile_nax = prev_tile;
    }
    fp8_int8_nax.shared().block_min_m = 1;
    fp8_int8_nax.shared().block_max_m = std.math.maxInt(usize);
    fp8_int8_nax.shared().block_gather_min_avg_rows = 1;
    fp8_int8_nax.shared().mxfp8_min_m = 1;
    fp8_int8_nax.shared().mxfp8_max_m = std.math.maxInt(usize);
    fp8_int8_nax.shared().mxfp8_min_k = 64;
    fp8_int8_nax.shared().mxfp8_batched_min_m = 1;
    fp8_int8_nax.shared().mxfp8_wide_n_max_m = std.math.maxInt(usize);
    fp8_int8_nax.shared().mxfp8_gather_min_avg_rows = 1;
    fp8_int8_nax.shared().mxfp8_gather_max_avg_rows = std.math.maxInt(usize);
    fp8_block.shared().tile_nax = true;

    const CaseSpec = struct { name: []const u8, kind: Fp8CaseKind, b: c_int, n: c_int, k: c_int, split: fp8_block.RowSplit };
    const specs = [_]CaseSpec{
        .{ .name = "fp8_dense_4k", .kind = .fp8_dense, .b = 1, .n = 4096, .k = 4096, .split = fp8_block.RowSplit.dense(4096) },
        .{ .name = "fp8_qkv", .kind = .fp8_qkv, .b = 1, .n = 3840, .k = 4096, .split = .{ .tp = 4, .parts = .{ 768, 128, 64 }, .v_scale = 0.707 } },
        .{ .name = "fp8_gather_e64", .kind = .fp8_gather, .b = 64, .n = 1536, .k = 2048, .split = fp8_block.RowSplit.dense(1536) },
        .{ .name = "mxfp8_dense_4k", .kind = .mxfp8_dense, .b = 1, .n = 4096, .k = 4096, .split = fp8_block.RowSplit.dense(4096) },
        .{ .name = "mxfp8_gate_12k", .kind = .mxfp8_dense, .b = 1, .n = 12288, .k = 4096, .split = fp8_block.RowSplit.dense(12288) },
        .{ .name = "mxfp8_wo_b8", .kind = .mxfp8_wo, .b = 8, .n = 4096, .k = 512, .split = fp8_block.RowSplit.dense(4096) },
        .{ .name = "mxfp8_gather_e64", .kind = .mxfp8_gather, .b = 64, .n = 1536, .k = 2048, .split = fp8_block.RowSplit.dense(1536) },
    };

    for (specs) |sp| {
        if (!listed(run.axis("case"), sp.name)) continue;
        const wpair = switch (sp.kind) {
            .fp8_dense, .fp8_qkv => try makeBenchFp8Weights(s, sp.split, sp.k),
            .fp8_gather => try makeBenchFp8GatherWeights(s, sp.b, sp.n, sp.k),
            .mxfp8_dense => try makeBenchMxfp8Weights(s, &.{ sp.n, sp.k }),
            .mxfp8_wo, .mxfp8_gather => try makeBenchMxfp8Weights(s, &.{ sp.b, sp.n, sp.k }),
        };
        defer _ = mlx.mlx_array_free(wpair.w);
        defer _ = mlx.mlx_array_free(wpair.sc);

        for (run.axis("rows")) |rows_text| {
            const rows_u = try std.fmt.parseInt(usize, rows_text, 10);
            const rows: c_int = @intCast(rows_u);
            var c: Fp8PrefillCtx = .{ .kind = sp.kind, .split = sp.split, .w = wpair.w, .sc = wpair.sc, .x0 = .{}, .link_ns = 0 };
            defer {
                if (c.x0.ctx != null) _ = mlx.mlx_array_free(c.x0);
                if (c.inds.ctx != null) _ = mlx.mlx_array_free(c.inds);
            }
            const eff_rows: u64 = switch (sp.kind) {
                .fp8_gather, .mxfp8_gather => blk: {
                    const tok_rows: usize = rows_u * 8; // top-8 routing -> e.g. M=256 => 2048 routed = 32 rows/expert
                    const ih = try alloc.alloc(u32, tok_rows);
                    defer alloc.free(ih);
                    for (ih, 0..) |*v, i| v.* = @intCast((i * @as(usize, @intCast(sp.b))) / tok_rows);
                    c.inds = mlx.mlx_array_new_data(ih.ptr, &.{@intCast(tok_rows)}, 1, .uint32);
                    try eval(c.inds);
                    try mlx.check(mlx.mlx_random_normal(&c.x0, &[_]c_int{ @intCast(tok_rows), 1, sp.k }, 3, .bfloat16, 0, 1.0, .{}, s));
                    break :blk @intCast(tok_rows);
                },
                .mxfp8_wo => blk: {
                    try mlx.check(mlx.mlx_random_normal(&c.x0, &[_]c_int{ sp.b, rows, sp.k }, 3, .bfloat16, 0, 1.0, .{}, s));
                    break :blk @as(u64, @intCast(sp.b)) * rows_u;
                },
                else => blk: {
                    try mlx.check(mlx.mlx_random_normal(&c.x0, &[_]c_int{ rows, sp.k }, 2, .bfloat16, 0, 1.0, .{}, s));
                    break :blk rows_u;
                },
            };
            try eval(c.x0);
            const steps = run.steps(8);
            var t: [5]u64 = undefined;
            for (&t) |*v| v.* = try bench.chainNs(s, c.x0, steps, {}, bench.linkOnly);
            c.link_ns = bench.median(&t);
            const label = try std.fmt.allocPrint(run.a, "{s} [{d}x{d}] M={d}", .{ sp.name, sp.n, sp.k, rows_u });
            try run.interleave(label, Fp8PrefillSample{ .c = &c, .steps = steps }, fp8PrefillSample);
            const flop: f64 = 2.0 * @as(f64, @floatFromInt(eff_rows)) * @as(f64, @floatFromInt(sp.k)) * @as(f64, @floatFromInt(sp.n));
            for ([_][]const u8{ "baseline", "int8_nax" }) |arm| if (run.hasArm(arm)) try run.metric(arm, "TFLOP/s", "TFLOP/s", flop / run.lastMedianNs(arm) / 1e3);
        }
    }
}

// ── Wave-3 INT8 NAX Producer -> int8 Activation Fusion microbenchmark ──

pub const int8_producer_fusion: report.Bench = .{
    .name = "shared.int8_producer_fusion",
    .scope = .shared,
    .what = "BEFORE (unfused SwiGLU/RMSNorm BF16 + quantizeRows + INT8 NAX GEMM) vs AFTER (fused producer -> int8 + PreQuant GEMM) across dense & MoE shapes (M=512..4096), reporting latency and peak intermediate activation MiB",
    .unit = .ms,
    .steps = 8,
    .axes = &.{
        .{ .name = "case", .values = &.{
            "swiglu_dense_aff64",
            "swiglu_dense_aff128",
            "swiglu_dense_fp8",
            "swiglu_moe_aff64",
            "swiglu_moe_fp8",
            "rmsnorm_qkv_fp8",
            "rmsnorm_shared_aff128",
        }, .numeric = false },
        .{ .name = "rows", .values = &.{ "512", "1024", "2048", "4096" } },
    },
    .arms = &.{ "unfused", "fused" },
    .ref = "unfused",
    .run = runInt8ProducerFusion,
};

const FusionCaseKind = enum {
    swiglu_dense_aff64,
    swiglu_dense_aff128,
    swiglu_dense_fp8,
    swiglu_moe_aff64,
    swiglu_moe_fp8,
    rmsnorm_qkv_fp8,
    rmsnorm_shared_aff128,
};

const FusionCtx = struct {
    kind: FusionCaseKind,
    rows: c_int,
    k: c_int,
    n: c_int,
    split: fp8_block.RowSplit = fp8_block.RowSplit.dense(4096),
    a0: Arr = .{},
    a1: Arr = .{},
    nw: Arr = .{},
    w: Arr = .{},
    sc: Arr = .{},
    bi: Arr = .{},
    w2: Arr = .{},
    sc2: Arr = .{},
    bi2: Arr = .{},
    offsets: Arr = .{},
    link_ns: f64 = 0,
};

const FusionArm = struct { c: *const FusionCtx, fused: bool };
const FusionSample = struct { c: *const FusionCtx, steps: usize };

fn makeBenchAffineWeights(s: mlx.mlx_stream, shape: []const c_int, bits: u32, gs: u32) ![3]Arr {
    var w_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf);
    try mlx.check(mlx.mlx_random_normal(&w_bf, shape.ptr, shape.len, .bfloat16, 0, 0.02, .{}, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
    var out = [3]Arr{ .{}, .{}, .{} };
    for (&out, 0..) |*a, i| {
        try mlx.check(mlx.mlx_vector_array_get(a, triple, i));
        try eval(a.*);
    }
    return out;
}

fn benchSwigluUnfused(s: mlx.mlx_stream, gate: Arr, up: Arr, clamp_lim: ?f32) !Arr {
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    if (clamp_lim) |lim| {
        const hi_f = mlx.mlx_array_new_float(lim);
        defer _ = mlx.mlx_array_free(hi_f);
        var hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hi);
        try mlx.check(mlx.mlx_astype(&hi, hi_f, .bfloat16, s));
        const lo_f = mlx.mlx_array_new_float(-lim);
        defer _ = mlx.mlx_array_free(lo_f);
        var lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lo);
        try mlx.check(mlx.mlx_astype(&lo, lo_f, .bfloat16, s));
        try mlx.check(mlx.mlx_minimum(&g, gate, hi, s));
        var uh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uh);
        try mlx.check(mlx.mlx_minimum(&uh, up, hi, s));
        try mlx.check(mlx.mlx_maximum(&u, uh, lo, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&g, gate));
        try mlx.check(mlx.mlx_array_set(&u, up));
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g, sig, s));
    var act = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, u, s));
    return act;
}

fn linkOutputs2D(s: mlx.mlx_stream, outs: []Arr) !Arr {
    var acc = mlx.mlx_array_new();
    errdefer if (acc.ctx != null) {
        _ = mlx.mlx_array_free(acc);
    };
    const starts = [_]c_int{ 0, 0 };
    const stops = [_]c_int{ 1, 1 };
    const strides = [_]c_int{ 1, 1 };
    for (outs, 0..) |*a, p| {
        var elem = mlx.mlx_array_new();
        defer if (elem.ctx != null) {
            _ = mlx.mlx_array_free(elem);
        };
        try mlx.check(mlx.mlx_slice(&elem, a.*, &starts, 2, &stops, 2, &strides, 2, s));
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
        if (p == 0) {
            acc = elem;
            elem = .{};
        } else {
            var next = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(next);
            try mlx.check(mlx.mlx_add(&next, acc, elem, s));
            _ = mlx.mlx_array_free(acc);
            acc = next;
        }
    }
    return acc;
}

fn fusionStep(fa: FusionArm, s: mlx.mlx_stream, _: usize, x: Arr) anyerror!Arr {
    const c = fa.c;
    switch (c.kind) {
        .swiglu_dense_aff64, .swiglu_dense_aff128 => {
            const gs: u32 = if (c.kind == .swiglu_dense_aff128) 128 else 64;
            const bits: u32 = if (c.kind == .swiglu_dense_aff128) 6 else 4;
            const lim: ?f32 = if (c.kind == .swiglu_dense_aff128) 10.0 else null;
            const xsh = [_]c_int{ c.rows, c.k };
            if (fa.fused) {
                const qa = (try affine_int8_nax.quantizeSwigluRows(s, x, c.a1, gs, false, lim)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                return (try affine_int8_nax.qmatmulPreQuant(s, qa, &xsh, c.w, c.sc, c.bi, bits, gs)) orelse return error.IneligibleInt8;
            }
            const act = try benchSwigluUnfused(s, x, c.a1, lim);
            defer _ = mlx.mlx_array_free(act);
            const qa = (try affine_int8_nax.quantizeRows(s, act, gs, false)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            return (try affine_int8_nax.matmulQuantized(s, qa, &xsh, c.w, c.sc, c.bi, bits, gs)) orelse return error.IneligibleInt8;
        },
        .swiglu_dense_fp8 => {
            const xsh = [_]c_int{ c.rows, c.k };
            var out: [1]Arr = .{.{}};
            if (fa.fused) {
                const qa = (try fp8_int8_nax.quantizeSwigluRowsGs(s, x, c.a1, false, 128, null)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                if (!(try fp8_int8_nax.blockQmmPreQuant(s, qa, &xsh, c.w, c.sc, c.split, &out))) return error.IneligibleInt8;
                return out[0];
            }
            const act = try benchSwigluUnfused(s, x, c.a1, null);
            defer _ = mlx.mlx_array_free(act);
            const qa = (try fp8_int8_nax.quantizeRowsGs(s, act, false, 128)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            if (!(try fp8_int8_nax.projectBlockQuantized(s, qa, &xsh, c.w, c.sc, c.split, &out))) return error.IneligibleInt8;
            return out[0];
        },
        .swiglu_moe_aff64 => {
            if (fa.fused) {
                const qa = (try affine_int8_nax.quantizeSwigluRows(s, x, c.a1, 64, true, null)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                return (try affine_int8_nax.gatherQmmPreQuant(s, qa, c.offsets, c.w, c.sc, c.bi, 4, 64)) orelse return error.IneligibleInt8;
            }
            const act = try benchSwigluUnfused(s, x, c.a1, null);
            defer _ = mlx.mlx_array_free(act);
            const qa = (try affine_int8_nax.quantizeRows(s, act, 64, true)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            return (try affine_int8_nax.gatherMatmulQuantized(s, qa, c.offsets, c.w, c.sc, c.bi, 4, 64)) orelse return error.IneligibleInt8;
        },
        .swiglu_moe_fp8 => {
            if (fa.fused) {
                const qa = (try fp8_int8_nax.quantizeSwigluRowsGs(s, x, c.a1, true, 128, 10.0)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                return (try fp8_int8_nax.blockGatherPreQuant(s, qa, c.offsets, c.w, c.sc)) orelse return error.IneligibleInt8;
            }
            const act = try benchSwigluUnfused(s, x, c.a1, 10.0);
            defer _ = mlx.mlx_array_free(act);
            const qa = (try fp8_int8_nax.quantizeRowsGs(s, act, true, 128)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            return (try fp8_int8_nax.gatherBlockMatmulQuantized(s, qa, c.offsets, c.w, c.sc)) orelse return error.IneligibleInt8;
        },
        .rmsnorm_qkv_fp8 => {
            const xsh = [_]c_int{ c.rows, c.k };
            var outs: [3]Arr = .{ .{}, .{}, .{} };
            errdefer for (&outs) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
            };
            if (fa.fused) {
                const qa = (try fp8_int8_nax.quantizeRmsNormRowsGs(s, x, c.nw, 1e-6, false, 128)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                if (!(try fp8_int8_nax.blockQmmPreQuant(s, qa, &xsh, c.w, c.sc, c.split, &outs))) return error.IneligibleInt8;
                return linkOutputs2D(s, &outs);
            }
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, x, c.nw, 1e-6, s));
            const qa = (try fp8_int8_nax.quantizeRowsGs(s, normed, false, 128)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            if (!(try fp8_int8_nax.projectBlockQuantized(s, qa, &xsh, c.w, c.sc, c.split, &outs))) return error.IneligibleInt8;
            return linkOutputs2D(s, &outs);
        },
        .rmsnorm_shared_aff128 => {
            const xsh = [_]c_int{ c.rows, c.k };
            var outs: [2]Arr = .{ .{}, .{} };
            errdefer for (&outs) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
            };
            if (fa.fused) {
                const qa = (try affine_int8_nax.quantizeRmsNormRows(s, x, c.nw, 1e-6, 128, false)) orelse return error.IneligibleInt8;
                defer qa.deinit();
                outs[0] = (try affine_int8_nax.qmatmulPreQuant(s, qa, &xsh, c.w, c.sc, c.bi, 6, 128)) orelse return error.IneligibleInt8;
                outs[1] = (try affine_int8_nax.qmatmulPreQuant(s, qa, &xsh, c.w2, c.sc2, c.bi2, 6, 128)) orelse return error.IneligibleInt8;
                return linkOutputs2D(s, &outs);
            }
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, x, c.nw, 1e-6, s));
            const qa = (try affine_int8_nax.quantizeRows(s, normed, 128, false)) orelse return error.IneligibleInt8;
            defer qa.deinit();
            outs[0] = (try affine_int8_nax.matmulQuantized(s, qa, &xsh, c.w, c.sc, c.bi, 6, 128)) orelse return error.IneligibleInt8;
            outs[1] = (try affine_int8_nax.matmulQuantized(s, qa, &xsh, c.w2, c.sc2, c.bi2, 6, 128)) orelse return error.IneligibleInt8;
            return linkOutputs2D(s, &outs);
        },
    }
}

fn fusionSample(smp: FusionSample, arm: usize) anyerror!f64 {
    const ns = try bench.chainNs(mlx.gpuStream(), smp.c.a0, smp.steps, FusionArm{ .c = smp.c, .fused = arm == 1 }, fusionStep);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

fn runInt8ProducerFusion(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    const Spec = struct { name: []const u8, kind: FusionCaseKind, k: c_int, n: c_int, e: c_int = 1, split: fp8_block.RowSplit = fp8_block.RowSplit.dense(4096) };
    const specs = [_]Spec{
        .{ .name = "swiglu_dense_aff64", .kind = .swiglu_dense_aff64, .k = 12288, .n = 4096 },
        .{ .name = "swiglu_dense_aff128", .kind = .swiglu_dense_aff128, .k = 12288, .n = 4096 },
        .{ .name = "swiglu_dense_fp8", .kind = .swiglu_dense_fp8, .k = 12288, .n = 4096, .split = fp8_block.RowSplit.dense(4096) },
        .{ .name = "swiglu_moe_aff64", .kind = .swiglu_moe_aff64, .k = 2048, .n = 4096, .e = 64 },
        .{ .name = "swiglu_moe_fp8", .kind = .swiglu_moe_fp8, .k = 2048, .n = 4096, .e = 64 },
        .{ .name = "rmsnorm_qkv_fp8", .kind = .rmsnorm_qkv_fp8, .k = 4096, .n = 3840, .split = .{ .tp = 4, .parts = .{ 768, 128, 64 }, .v_scale = 0.707 } },
        .{ .name = "rmsnorm_shared_aff128", .kind = .rmsnorm_shared_aff128, .k = 4096, .n = 4096 },
    };

    for (specs) |sp| {
        if (!listed(run.axis("case"), sp.name)) continue;
        var c = FusionCtx{ .kind = sp.kind, .rows = 0, .k = sp.k, .n = sp.n, .split = sp.split };
        defer {
            inline for (.{ "w", "sc", "bi", "w2", "sc2", "bi2", "nw" }) |f| {
                const arr = @field(c, f);
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            }
        }
        switch (sp.kind) {
            .swiglu_dense_aff64 => {
                const t = try makeBenchAffineWeights(s, &.{ sp.n, sp.k }, 4, 64);
                c.w = t[0];
                c.sc = t[1];
                c.bi = t[2];
            },
            .swiglu_dense_aff128 => {
                const t = try makeBenchAffineWeights(s, &.{ sp.n, sp.k }, 6, 128);
                c.w = t[0];
                c.sc = t[1];
                c.bi = t[2];
            },
            .rmsnorm_shared_aff128 => {
                const t0 = try makeBenchAffineWeights(s, &.{ sp.n, sp.k }, 6, 128);
                const t1 = try makeBenchAffineWeights(s, &.{ sp.n, sp.k }, 6, 128);
                c.w = t0[0];
                c.sc = t0[1];
                c.bi = t0[2];
                c.w2 = t1[0];
                c.sc2 = t1[1];
                c.bi2 = t1[2];
            },
            .swiglu_dense_fp8, .rmsnorm_qkv_fp8 => {
                const wp = try makeBenchFp8Weights(s, sp.split, sp.k);
                c.w = wp.w;
                c.sc = wp.sc;
            },
            .swiglu_moe_aff64 => {
                const t = try makeBenchAffineWeights(s, &.{ sp.e, sp.n, sp.k }, 4, 64);
                c.w = t[0];
                c.sc = t[1];
                c.bi = t[2];
            },
            .swiglu_moe_fp8 => {
                const wp = try makeBenchFp8GatherWeights(s, sp.e, sp.n, sp.k);
                c.w = wp.w;
                c.sc = wp.sc;
            },
        }
        if (sp.kind == .rmsnorm_qkv_fp8 or sp.kind == .rmsnorm_shared_aff128) {
            try mlx.check(mlx.mlx_ones(&c.nw, &[_]c_int{sp.k}, 1, .bfloat16, s));
            try eval(c.nw);
        }

        for (run.axis("rows")) |rows_text| {
            const rows_u = try std.fmt.parseInt(usize, rows_text, 10);
            const rows: c_int = @intCast(rows_u);
            c.rows = rows;
            defer {
                if (c.a0.ctx != null) {
                    _ = mlx.mlx_array_free(c.a0);
                    c.a0 = .{};
                }
                if (c.a1.ctx != null) {
                    _ = mlx.mlx_array_free(c.a1);
                    c.a1 = .{};
                }
                if (c.offsets.ctx != null) {
                    _ = mlx.mlx_array_free(c.offsets);
                    c.offsets = .{};
                }
            }
            const eff_rows: u64 = switch (sp.kind) {
                .swiglu_moe_aff64, .swiglu_moe_fp8 => blk: {
                    const tok_rows: usize = rows_u * 8;
                    const ih = try alloc.alloc(u32, tok_rows);
                    defer alloc.free(ih);
                    for (ih, 0..) |*v, i| v.* = @intCast((i * @as(usize, @intCast(sp.e))) / tok_rows);
                    const inds = mlx.mlx_array_new_data(ih.ptr, &.{@intCast(tok_rows)}, 1, .uint32);
                    defer _ = mlx.mlx_array_free(inds);
                    c.offsets = if (sp.kind == .swiglu_moe_aff64)
                        try affine_int8_nax.gatherOffsets(s, inds, @intCast(tok_rows), sp.e)
                    else
                        try fp8_int8_nax.gatherOffsets(s, inds, @intCast(tok_rows), sp.e);
                    try eval(c.offsets);
                    try mlx.check(mlx.mlx_random_normal(&c.a0, &[_]c_int{ @intCast(tok_rows), 1, sp.k }, 3, .bfloat16, 0, 1.0, .{}, s));
                    try mlx.check(mlx.mlx_random_normal(&c.a1, &[_]c_int{ @intCast(tok_rows), 1, sp.k }, 3, .bfloat16, 0, 1.0, .{}, s));
                    try eval(c.a1);
                    break :blk @intCast(tok_rows);
                },
                else => blk: {
                    try mlx.check(mlx.mlx_random_normal(&c.a0, &[_]c_int{ rows, sp.k }, 2, .bfloat16, 0, 1.0, .{}, s));
                    if (sp.kind == .swiglu_dense_aff64 or sp.kind == .swiglu_dense_aff128 or sp.kind == .swiglu_dense_fp8) {
                        try mlx.check(mlx.mlx_random_normal(&c.a1, &[_]c_int{ rows, sp.k }, 2, .bfloat16, 0, 1.0, .{}, s));
                        try eval(c.a1);
                    }
                    break :blk rows_u;
                },
            };
            try eval(c.a0);

            const steps = run.steps(8);
            var t: [5]u64 = undefined;
            for (&t) |*v| v.* = try bench.chainNs(s, c.a0, steps, {}, bench.linkOnly);
            c.link_ns = bench.median(&t);
            const label = try std.fmt.allocPrint(run.a, "{s} [K={d},N={d}] M={d}", .{ sp.name, sp.k, sp.n, rows_u });
            try run.interleave(label, FusionSample{ .c = &c, .steps = steps }, fusionSample);

            const bf16_bytes: u64 = eff_rows * @as(u64, @intCast(sp.k)) * 2;
            const int8_bytes: u64 = switch (sp.kind) {
                .swiglu_dense_aff64 => affine_int8_nax.scratchBytesForGroup(eff_rows, @intCast(sp.k), 64),
                .swiglu_dense_aff128, .rmsnorm_shared_aff128 => affine_int8_nax.scratchBytesForGroup(eff_rows, @intCast(sp.k), 128),
                .swiglu_moe_aff64 => affine_int8_nax.groupedScratchBytesForGroup(eff_rows, @intCast(sp.k), @intCast(sp.e), 64),
                .swiglu_dense_fp8, .rmsnorm_qkv_fp8 => fp8_int8_nax.scratchBytesBlock(eff_rows, @intCast(sp.k)),
                .swiglu_moe_fp8 => fp8_int8_nax.scratchBytesBlock(eff_rows + 16, @intCast(sp.k)),
            };
            const mib = 1024.0 * 1024.0;
            if (run.hasArm("unfused")) try run.metric("unfused", "act_MiB", "MiB", @as(f64, @floatFromInt(bf16_bytes + int8_bytes)) / mib);
            if (run.hasArm("fused")) try run.metric("fused", "act_MiB", "MiB", @as(f64, @floatFromInt(int8_bytes)) / mib);
        }
    }
}
