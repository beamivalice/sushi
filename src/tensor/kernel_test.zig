//! Tests relocated from `src/tensor/kernel.zig` so prod Cooler never pulls `mlx.zig`,
//! `moe_router.zig`, or `sparse_select.zig` into its `@import` closure.
const std = @import("std");
const metal = @import("../metal.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const catalog = @import("../metallib_catalog.zig");
const kernel = @import("kernel.zig");
const expectError = @import("../test_expect.zig").expectError;

const Tensor = core.Tensor;
const Def = kernel.Def;
const Config = kernel.Config;
const Precompiled = kernel.Precompiled;
const launch = kernel.launch;
const launchInto = kernel.launchInto;
const launchInPlace = kernel.launchInPlace;
const launchDisjoint = kernel.launchDisjoint;
const launchCounted = kernel.launchCounted;
const launchPrecompiled = kernel.launchPrecompiled;
const launchPrecompiledInto = kernel.launchPrecompiledInto;
const launchPrecompiledInPlace = kernel.launchPrecompiledInPlace;
const launchPrecompiledCounted = kernel.launchPrecompiledCounted;
const precompiledPipeline = kernel.precompiledPipeline;
const canonicalizeFcs = kernel.canonicalizeFcs;
const formatPrecompiledHashKey = kernel.formatPrecompiledHashKey;
const recent_slots = kernel.recent_slots;
const recent_targs = kernel.recent_targs;

// ── Tests ──

const testing = std.testing;
const mlx = @import("../tensor.zig");

fn floats(vals: []const f32) !*Tensor {
    return core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{@intCast(vals.len)});
}

fn ints(vals: []const i32) !*Tensor {
    return core.fromHost(std.mem.sliceAsBytes(vals), .int32, &.{@intCast(vals.len)});
}

fn oneOutput(cfg: *Config, n: c_int) !void {
    try cfg.addOutput(&.{n}, .float32);
    cfg.grid = .{ n, 1, 1 };
    cfg.group = .{ n, 1, 1 };
}

/// Launches `def` on `x` and returns the output's four floats.
fn run(def: *Def, x: *Tensor, cfg: *Config) ![4]f32 {
    var out: [1]*Tensor = undefined;
    try launch(def, &.{x}, cfg, &out);
    defer core.release(out[0]);
    return std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]))[0..4].*;
}

test "kernel: a repeated launch builds no instance key, whether its config is kept or made anew" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 101 });
    const before = kernel.key_builds;
    const made = core.pipelines;
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual(before + 1, kernel.key_builds);
    try testing.expectEqual(made + 1, core.pipelines);

    // A config made anew for each launch, as the DeepSeek kernels do, answers the same way.
    const fresh_before = kernel.key_builds;
    for (0..3) |_| {
        var again: Config = .{};
        try oneOutput(&again, 4);
        try again.addTemplate("K", .{ .int = 101 });
        try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &again));
    }
    try testing.expectEqual(fresh_before, kernel.key_builds);
    try testing.expectEqual(made + 1, core.pipelines);
}

test "kernel: a changed input dtype launches the pipeline of that dtype" {
    try mlx.requireGpu();
    const router = @import("../moe_router.zig");
    const def = try Def.create("sushi_moe_router_softmax", &.{"logits"}, &.{ "inds", "scores" }, router.ROUTER_SOURCES[0], "", true, false);
    const vals = [_]f32{ 0.1, 3.0, -1.0, 2.0, 0.5, -0.5, 4.0, 0.2 };
    const xf = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 8 });
    defer core.release(xf);
    const xb = try ops.astype(xf, .bfloat16);
    defer core.release(xb);
    var cfg: Config = .{};
    try cfg.addOutput(&.{ 1, 2 }, .uint32);
    try cfg.addOutput(&.{ 1, 2 }, .bfloat16);
    try cfg.addTemplate("TOUT", .{ .dtype = .bfloat16 });
    try cfg.addTemplate("NE", .{ .int = 8 });
    try cfg.addTemplate("NK", .{ .int = 2 });
    try cfg.addTemplate("TG", .{ .int = 32 });
    try cfg.addTemplate("NORM", .{ .int = 1 });
    cfg.grid = .{ 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    const runInds = struct {
        fn call(d: *Def, x: *Tensor, c: *Config) ![2]u32 {
            var outs: [2]*Tensor = undefined;
            try launch(d, &.{x}, c, &outs);
            defer for (outs) |o| core.release(o);
            return std.mem.bytesAsSlice(u32, try core.hostBytes(outs[0]))[0..2].*;
        }
    }.call;
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xf, &cfg));
    const made = core.pipelines;
    const keys = kernel.key_builds;
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xb, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);
    try testing.expectEqual(keys + 1, kernel.key_builds);
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xf, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);
    try testing.expectEqual(keys + 1, kernel.key_builds);
}

test "kernel: a dry pass that makes its pipelines leaves a real launch of the same instantiation its real pipeline, through a kept config and a new one" {
    try mlx.requireGpu();
    const router = @import("../moe_router.zig");
    const def = try Def.create("sushi_moe_router_softmax", &.{"logits"}, &.{ "inds", "scores" }, router.ROUTER_SOURCES[0], "", true, false);
    const vals = [_]f32{ 0.1, 3.0, -1.0, 2.0, 0.5, -0.5, 4.0, 0.2, 1.5 };
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 9 });
    defer core.release(x);
    const configured = struct {
        fn f() !Config {
            var cfg: Config = .{};
            try cfg.addOutput(&.{ 1, 2 }, .uint32);
            try cfg.addOutput(&.{ 1, 2 }, .float32);
            try cfg.addTemplate("TOUT", .{ .dtype = .float32 });
            // An expert count no load launches: the instantiation is this test's.
            try cfg.addTemplate("NE", .{ .int = 9 });
            try cfg.addTemplate("NK", .{ .int = 2 });
            try cfg.addTemplate("TG", .{ .int = 32 });
            try cfg.addTemplate("NORM", .{ .int = 1 });
            cfg.grid = .{ 32, 1, 1 };
            cfg.group = .{ 32, 1, 1 };
            return cfg;
        }
    }.f;
    var kept = try configured();
    const before = core.pipelines;
    {
        const plan_api = @import("plan/plan_api.zig");
        var recorder = plan_api.Recorder.begin(testing.allocator);
        defer recorder.deinit();
        var driver: plan_api.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        core.dry_makes = true;
        defer core.dry_makes = false;
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
        var outs: [2]*Tensor = undefined;
        launch(def, &.{x}, &kept, &outs) catch |e| {
            core.endRecording() catch {};
            return e;
        };
        for (outs) |o| core.release(o);
        try core.endRecording();
        var tr = try recorder.end();
        tr.deinit();
    }
    const made = core.pipelines;
    try testing.expectEqual(before + 1, made);
    var fresh = try configured();
    for ([_]*Config{ &kept, &fresh }) |cfg| {
        var outs: [2]*Tensor = undefined;
        try launch(def, &.{x}, cfg, &outs);
        defer for (outs) |o| core.release(o);
        try testing.expectEqual([2]u32{ 6, 1 }, std.mem.bytesAsSlice(u32, try core.hostBytes(outs[0]))[0..2].*);
    }
    try testing.expectEqual(made, core.pipelines);
}

test "kernel: two kernels launched in turn through one config each take their own pipeline" {
    try mlx.requireGpu();
    const sparse = @import("../sparse_select.zig");
    const full = try Def.create("sushi_topk", &.{ "x", "kk" }, &.{"out"}, sparse.TOPK_SOURCE, sparse.TOPK_HEADER, true, false);
    const chunk = try Def.create("sushi_topk_chunk", &.{ "x", "kk" }, &.{"out"}, sparse.TOPK_CHUNK_SOURCE, sparse.TOPK_HEADER, true, false);
    const vals = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 8 });
    defer core.release(x);
    const kk = try ints(&.{ 2, 2 });
    defer core.release(kk);
    var cfg: Config = .{};
    try cfg.addOutput(&.{ 1, 2 }, .int32);
    try cfg.addTemplate("TG", .{ .int = 32 });
    cfg.grid = .{ 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    const runPick = struct {
        fn call(d: *Def, ins: []const *Tensor, c: *Config) ![2]i32 {
            var out: [1]*Tensor = undefined;
            try launch(d, ins, c, &out);
            defer core.release(out[0]);
            return std.mem.bytesAsSlice(i32, try core.hostBytes(out[0]))[0..2].*;
        }
    }.call;
    try testing.expectEqual([2]i32{ 6, 7 }, try runPick(full, &.{ x, kk }, &cfg));
    try testing.expectEqual([2]i32{ 2, 3 }, try runPick(chunk, &.{ x, kk }, &cfg));
    try testing.expectEqual([2]i32{ 6, 7 }, try runPick(full, &.{ x, kk }, &cfg));
}

test "kernel: a template value added to a launched config changes the pipeline the next launch takes" {
    try mlx.requireGpu();
    const source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);";
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, source, "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 105 });
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    const made = core.pipelines;
    try cfg.addTemplate("L", .{ .int = 1 });
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);

    // Two configs of one kernel at different values keep their own pipelines.
    var other: Config = .{};
    try oneOutput(&other, 4);
    try other.addTemplate("K", .{ .int = 109 });
    try testing.expectEqual([4]f32{ 110, 111, 112, 113 }, try run(def, x, &other));
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 110, 111, 112, 113 }, try run(def, x, &other));
}

test "kernel: more instantiations than a kernel remembers each launch their own pipeline" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    for (0..2) |_| for (0..recent_slots + 4) |k| {
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        try cfg.addTemplate("K", .{ .int = @intCast(k) });
        const add: f32 = @floatFromInt(k);
        try testing.expectEqual([4]f32{ 1 + add, 2 + add, 3 + add, 4 + add }, try run(def, x, &cfg));
    };
}

test "kernel: a launch with more template arguments than a kernel remembers builds its key each time and launches right" {
    try mlx.requireGpu();
    const wide = recent_targs + 1;
    const sum = comptime blk: {
        var text: []const u8 = "float(0";
        for (0..wide) |i| text = text ++ std.fmt.comptimePrint(" + A{d}", .{i});
        break :blk text ++ ")";
    };
    const def = try Def.create("sushi_test_wide_targs", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + " ++ sum ++ ";", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const want: f32 = wide;
    const before = kernel.key_builds;
    for (0..2) |_| {
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        inline for (0..wide) |i| try cfg.addTemplate(std.fmt.comptimePrint("A{d}", .{i}), .{ .int = 1 });
        try testing.expectEqual([4]f32{ 1 + want, 2 + want, 3 + want, 4 + want }, try run(def, x, &cfg));
    }
    try testing.expectEqual(before + 2, kernel.key_builds);
}

test "kernel: launches into one tensor over disjoint ranges run with no barrier between, and a reader after sees them all" {
    try mlx.requireGpu();
    const n: c_int = 1024;
    const part = try Def.create("sushi_test_range_copy", &.{ "x", "r" }, &.{"out"}, "uint i = thread_position_in_grid.x; if (i >= uint(r[0]) && i < uint(r[1])) out[i] = x[i];", "", true, false);
    const bump = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    var vals: [1024]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = try floats(&vals);
    defer core.release(x);
    var cfg: Config = .{};
    try cfg.addOutput(&.{n}, .float32);
    cfg.grid = .{ n, 1, 1 };
    cfg.group = .{ 256, 1, 1 };
    var add_cfg = cfg;
    try add_cfg.addTemplate("K", .{ .int = 2 });
    var ranges: [4]*Tensor = undefined;
    for (&ranges, 0..) |*r, k| r.* = try ints(&.{ @intCast(k * 256), @intCast(k * 256 + 256) });
    defer for (ranges) |r| core.release(r);
    var plane: [1]*Tensor = undefined;
    const barriers = core.stats().barriers;
    try launchDisjoint(part, &.{ x, ranges[0] }, &cfg, &plane);
    for (ranges[1..]) |r| {
        var next: [1]*Tensor = undefined;
        try launchInto(part, &.{ x, r }, &cfg, &next, plane[0]);
        core.release(plane[0]);
        plane[0] = next[0];
    }
    defer core.release(plane[0]);
    try testing.expectEqual(barriers, core.stats().barriers);
    var out: [1]*Tensor = undefined;
    try launch(bump, &.{plane[0]}, &add_cfg, &out);
    defer core.release(out[0]);
    const got = std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]));
    for (got[0..1024], 0..) |v, i| try testing.expectEqual(@as(f32, @floatFromInt(i + 2)), v);
}

test "kernel: a launch's output is the tensor `core.into` names, recorded state-owned; a launch that reads it, an elementwise op and a recording begun with one armed are refused by name" {
    try mlx.requireGpu();
    const plan = @import("plan/plan_api.zig");
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const dst = try core.fresh(.float32, &.{4});
    defer core.release(dst);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 2 });
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    {
        try core.beginRecording(.real, &rec);
        defer core.endRecording() catch {};
        const g = try core.into(dst);
        defer g.end();
        var out: [1]*Tensor = undefined;
        try launch(def, &.{x}, &cfg, &out);
        defer core.release(out[0]);
        try g.taken(out[0]);
        try testing.expect(out[0].store == dst.store);
    }
    try testing.expect(rec.asks.items[0].external);
    try testing.expectEqualSlices(f32, &.{ 3, 4, 5, 6 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(dst))));
    {
        const g = try core.into(dst);
        defer g.end();
        var out: [1]*Tensor = undefined;
        try expectError(error.TensorUnsupported, launch(def, &.{dst}, &cfg, &out));
    }
    {
        // An elementwise op's output, an input's copy or a cast as often as a result, takes no `into`.
        const g = try core.into(dst);
        defer g.end();
        const sum = try ops.binary(.add, x, x);
        defer core.release(sum);
        try testing.expect(sum.store != dst.store);
        try expectError(error.TensorUnsupported, g.taken(sum));
        try expectError(error.TensorUnsupported, core.beginRecording(.real, &rec));
    }
}

test "kernel: a counted launch's last threadgroup reads what every threadgroup wrote and leaves the counters zero, and counted launches on the same inputs run in order" {
    try mlx.requireGpu();
    const groups = 256;
    const src =
        \\const uint g = threadgroup_position_in_grid.x;
        \\device atomic_uint *c = (device atomic_uint *)ctr;
        \\threadgroup bool last[1];
        \\if (thread_index_in_threadgroup == 0) {
        \\  atomic_store_explicit(c + CTR + g, x[g], memory_order_relaxed);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\  last[0] = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == uint(G - 1);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (!last[0] || thread_index_in_threadgroup != 0) return;
        \\uint sum = 0;
        \\for (uint i = 0; i < uint(G); i++) sum += atomic_load_explicit(c + CTR + i, memory_order_relaxed);
        \\out[0] = sum;
        \\atomic_store_explicit(c, 0u, memory_order_relaxed);
    ;
    const def = try Def.create("sushi_test_counted_sum", &.{"x"}, &.{ "out", "ctr" }, src, "", true, false);
    var vals: [groups]u32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @intCast(3 * i + 1);
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .uint32, &.{groups});
    defer core.release(x);
    var cfg: Config = .{};
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{core.counter_page_words}, .uint32);
    try cfg.addTemplate("G", .{ .int = groups });
    try cfg.addTemplate("CTR", .{ .int = core.counter_words });
    cfg.grid = .{ groups * 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    var outs: [2][2]*Tensor = undefined;
    const barriers = core.stats().barriers;
    for (&outs) |*o| try launchCounted(def, &.{x}, &cfg, o);
    defer for (outs) |o| for (o) |t| core.release(t);
    var want: u32 = 0;
    for (vals) |v| want += v;
    for (outs) |o| try testing.expectEqual(want, std.mem.bytesAsSlice(u32, try core.hostBytes(o[0]))[0]);
    // The second launch read nothing the first wrote but the page, and still waited for it.
    try testing.expect(core.stats().barriers > barriers);
    for (std.mem.bytesAsSlice(u32, try core.hostBytes(outs[1][1]))[0..core.counter_words]) |w| try testing.expectEqual(@as(u32, 0), w);
}

test "kernel: an unregistered custom kernel is refused with MetalCompile and compiles no source" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_unregistered_kernel_probe", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x];", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    var out: [1]*Tensor = undefined;
    const before = core.pipelines;
    try expectError(error.MetalCompile, launch(def, &.{x}, &cfg, &out));
    try testing.expectEqual(before, core.pipelines);
}

test "kernel: Def.create ignores commented shape tokens and Def.destroy frees cleanly" {
    const def = try Def.create(
        "sushi_comment_shape_probe",
        &.{"x"},
        &.{"out"},
        "// x_shape x_strides\n/* x_ndim */\nout[thread_position_in_grid.x] = x[thread_position_in_grid.x];",
        "",
        true,
        false,
    );
    defer def.destroy();
    try testing.expectEqual([3]bool{ false, false, false }, def.shape_infos[0]);
}

test "kernel: launch and launchInPlace refuse binding counts past Metal buffer slot capacity" {
    try mlx.requireGpu();
    // 8 1-D inputs each referencing _shape, _strides, _ndim (4 slots each = 32) + 1 output = 33 slots > 31.
    const names = [_][]const u8{ "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7" };
    const src =
        \\out[0] = a0[0] + a1[0] + a2[0] + a3[0] + a4[0] + a5[0] + a6[0] + a7[0]
        \\  + a0_shape[0] + a0_strides[0] + a0_ndim
        \\  + a1_shape[0] + a1_strides[0] + a1_ndim
        \\  + a2_shape[0] + a2_strides[0] + a2_ndim
        \\  + a3_shape[0] + a3_strides[0] + a3_ndim
        \\  + a4_shape[0] + a4_strides[0] + a4_ndim
        \\  + a5_shape[0] + a5_strides[0] + a5_ndim
        \\  + a6_shape[0] + a6_strides[0] + a6_ndim
        \\  + a7_shape[0] + a7_strides[0] + a7_ndim;
    ;
    const def = try Def.create("sushi_over_slots_probe", &names, &.{"out"}, src, "", true, false);
    defer def.destroy();

    const x = try floats(&.{1.0});
    defer core.release(x);
    const ins = [_]*Tensor{ x, x, x, x, x, x, x, x };
    var cfg: Config = .{};
    try oneOutput(&cfg, 1);
    var out: [1]*Tensor = undefined;
    try expectError(error.TensorUnsupported, launch(def, &ins, &cfg, &out));

    const dst = try floats(&.{0.0});
    defer core.release(dst);
    var dsts = [_]*Tensor{dst};
    try expectError(error.TensorUnsupported, launchInPlace(def, &ins, &cfg, &dsts));
}

test "kernel: Def.createPrecompiled and launchPrecompiled dispatch with zero source duplication and zero key builds" {
    try mlx.requireGpu();
    // 1. Def.createPrecompiled skips source/header duplication and preserves explicit shape_infos.
    const pre_def = try Def.createPrecompiled("sushi_test_add", &.{"x"}, &.{"out"}, &.{.{ true, false, false }}, true);
    defer pre_def.destroy();
    try testing.expectEqual(@as(usize, 0), pre_def.source.len);
    try testing.expectEqual(@as(usize, 0), pre_def.header.len);
    try testing.expectEqual([3]bool{ true, false, false }, pre_def.shape_infos[0]);

    // 2. Direct launchPrecompiled via catalog.Resolved (fresh + in-place) builds zero instance keys.
    // Use a distinct constant (173) so `tensor.pipeline_cache`'s cold-compile check for `K = 77` stays isolated.
    var resolved: catalog.Resolved = .{};
    const rt_in = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = .float32 }};
    const rt_targs = [_]catalog.RuntimeTarg{.{ .name = "K", .value = .{ .int = 173 } }};
    try testing.expect(catalog.resolve("sushi_test_add", &rt_in, &.{.float32}, &rt_targs, &resolved));

    var flags_buf: [catalog.max_fc_bools]metal.Flag = undefined;
    var ints_buf: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const spec = Precompiled.fromResolved(&resolved, &flags_buf, &ints_buf, true);

    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const keys_before = kernel.key_builds;
    var out: [1]*Tensor = undefined;
    try launchPrecompiled(spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &out);
    defer core.release(out[0]);
    try testing.expectEqual(keys_before, kernel.key_builds);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]))[0..4].*);

    // 3. Direct launchPrecompiled without pre-built hash_key (stack-formatted FC hash key) + in-place launch.
    const direct_spec: Precompiled = .{
        .fn_name = resolved.fnName(),
        .flags = flags_buf[0..resolved.n_flags],
        .ints = ints_buf[0..resolved.n_ints],
    };
    const dst = try floats(&.{ 0, 0, 0, 0 });
    defer core.release(dst);
    var dsts = [_]*Tensor{dst};
    try launchPrecompiledInPlace(direct_spec, &.{x}, .{ 4, 1, 1 }, .{ 4, 1, 1 }, &dsts);
    try testing.expectEqual(keys_before, kernel.key_builds);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(dst))[0..4].*);

    // 4. Slot-cap, non-positive dims, empty-outs into/counted, and duplicate/canonical FC guards on launchPrecompiled.
    const many_shapes: [8][3]bool = @splat(.{ true, true, true });
    const over_spec: Precompiled = .{
        .fn_name = resolved.fnName(),
        .shape_infos = &many_shapes,
    };
    const ins8 = [_]*Tensor{ x, x, x, x, x, x, x, x };
    var over_out: [1]*Tensor = undefined;
    try expectError(error.TensorUnsupported, launchPrecompiled(over_spec, &ins8, .{
        .grid = .{ 1, 1, 1 },
        .group = .{ 1, 1, 1 },
        .outs = &.{.{ .shape = &.{1}, .dtype = .float32 }},
    }, &over_out));
    try expectError(error.TensorShape, launchPrecompiled(direct_spec, &.{x}, .{
        .grid = .{ 0, 1, 1 },
        .group = .{ 1, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &over_out));
    try expectError(error.TensorShape, launchPrecompiledInPlace(direct_spec, &.{x}, .{ 4, 1, 1 }, .{ -1, 1, 1 }, &dsts));
    var empty_outs: [0]*Tensor = .{};
    try expectError(error.TensorShape, launchPrecompiledInto(direct_spec, &.{x}, .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, &empty_outs, dst));
    try expectError(error.TensorShape, launchPrecompiledCounted(direct_spec, &.{x}, .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, &empty_outs));

    // Duplicate FC slot indices are rejected; unsorted FC slices canonicalize to the exact same hash key (zero new PSOs).
    const dup_ints = [_]metal.IntConstant{ .{ .index = 0, .value = 1 }, .{ .index = 0, .value = 2 } };
    try expectError(error.TensorShape, precompiledPipeline(.{ .fn_name = resolved.fnName(), .ints = &dup_ints }));
    const rev_flags = [_]metal.Flag{ .{ .index = 9, .value = true }, .{ .index = 2, .value = false } };
    const fwd_flags = [_]metal.Flag{ .{ .index = 2, .value = false }, .{ .index = 9, .value = true } };
    const rev_ints = [_]metal.IntConstant{ .{ .index = 7, .value = 11 }, .{ .index = 1, .value = 3 } };
    const fwd_ints = [_]metal.IntConstant{ .{ .index = 1, .value = 3 }, .{ .index = 7, .value = 11 } };
    var cf1: [catalog.max_fc_bools]metal.Flag = undefined;
    var ci1: [catalog.max_fc_ints]metal.IntConstant = undefined;
    var cf2: [catalog.max_fc_bools]metal.Flag = undefined;
    var ci2: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const c_rev = try canonicalizeFcs(&rev_flags, &rev_ints, &cf1, &ci1);
    const c_fwd = try canonicalizeFcs(&fwd_flags, &fwd_ints, &cf2, &ci2);
    var kbuf1: [256]u8 = undefined;
    var kbuf2: [256]u8 = undefined;
    try testing.expectEqualStrings(
        try formatPrecompiledHashKey(&kbuf1, "fn", c_fwd.flags, c_fwd.ints),
        try formatPrecompiledHashKey(&kbuf2, "fn", c_rev.flags, c_rev.ints),
    );
    const p_before_canon = mlx.engine.pipelinesMade().count;
    const p_from_resolved = try precompiledPipeline(spec);
    const p_from_direct = try precompiledPipeline(direct_spec);
    try testing.expectEqual(p_from_resolved.raw, p_from_direct.raw);
    try testing.expectEqual(p_before_canon, mlx.engine.pipelinesMade().count);

    // 5. Cross-type FC slot collision (bool + int at the same index) must be rejected.
    const x_flags = [_]metal.Flag{.{ .index = 3, .value = true }};
    const x_ints = [_]metal.IntConstant{.{ .index = 3, .value = 7 }};
    try expectError(error.TensorShape, canonicalizeFcs(&x_flags, &x_ints, &cf1, &ci1));
    try expectError(error.TensorShape, precompiledPipeline(.{ .fn_name = resolved.fnName(), .flags = &x_flags, .ints = &x_ints }));

    // 6. launchPrecompiledInto with `into == null` binds output 0 disjointly (`lev_whole == 0`, unlike `.fresh`),
    //    so a follow-up `into` write shares the buffer cleanly.
    var fresh_out: [1]*Tensor = undefined;
    try launchPrecompiled(direct_spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &fresh_out);
    defer core.release(fresh_out[0]);
    try testing.expect(fresh_out[0].store.lev_write > 0);
    try testing.expectEqual(fresh_out[0].store.lev_write, fresh_out[0].store.lev_whole);

    var dj_out: [1]*Tensor = undefined;
    try launchPrecompiledInto(direct_spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &dj_out, null);
    defer core.release(dj_out[0]);
    try testing.expect(dj_out[0].store.lev_write > 0);
    try testing.expectEqual(@as(u32, 0), dj_out[0].store.lev_whole);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(dj_out[0]))[0..4].*);
    const x2 = try floats(&.{ 10, 20, 30, 40 });
    defer core.release(x2);
    var into_out: [1]*Tensor = undefined;
    try launchPrecompiledInto(direct_spec, &.{x2}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &into_out, dj_out[0]);
    defer core.release(into_out[0]);
    try testing.expect(into_out[0].store.lev_write > 0);
    try testing.expectEqual(@as(u32, 0), into_out[0].store.lev_whole);
    try testing.expectEqual([4]f32{ 183, 193, 203, 213 }, std.mem.bytesAsSlice(f32, try core.hostBytes(into_out[0]))[0..4].*);

    // 7. launch/launchInPlace reject non-positive grid dims and launchInto/launchCounted reject 0-output defs.
    var bad_cfg: Config = .{ .grid = .{ 0, 1, 1 }, .group = .{ 1, 1, 1 } };
    try bad_cfg.addOutput(&.{4}, .float32);
    try bad_cfg.addTemplate("K", .{ .int = 173 });
    try expectError(error.TensorShape, launch(pre_def, &.{x}, &bad_cfg, &over_out));
    try expectError(error.TensorShape, launchInPlace(pre_def, &.{x}, &bad_cfg, &dsts));
    bad_cfg.grid = .{ -4, 1, 1 };
    try expectError(error.TensorShape, launch(pre_def, &.{x}, &bad_cfg, &over_out));
    try expectError(error.TensorShape, launchInPlace(pre_def, &.{x}, &bad_cfg, &dsts));
    const zero_out_def = try Def.createPrecompiled("sushi_test_zero_out_guard", &.{"x"}, &.{}, &.{}, true);
    var zero_out_cfg: Config = .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
    try expectError(error.TensorShape, launchInto(zero_out_def, &.{x}, &zero_out_cfg, &empty_outs, dst));
    try expectError(error.TensorShape, launchCounted(zero_out_def, &.{x}, &zero_out_cfg, &empty_outs));
}

test "kernel: launchInPlace and launchPrecompiledInPlace refuse non-sole persistent store inside active arena without escaping" {
    try mlx.requireGpu();
    const def = try Def.createPrecompiled("sushi_test_add", &.{"x"}, &.{"out"}, &.{.{ true, false, false }}, true);
    defer def.destroy();
    var resolved: catalog.Resolved = .{};
    const rt_in = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = .float32 }};
    const rt_targs = [_]catalog.RuntimeTarg{.{ .name = "K", .value = .{ .int = 173 } }};
    try testing.expect(catalog.resolve("sushi_test_add", &rt_in, &.{.float32}, &rt_targs, &resolved));
    var flags_buf: [catalog.max_fc_bools]metal.Flag = undefined;
    var ints_buf: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const pre_spec = Precompiled.fromResolved(&resolved, &flags_buf, &ints_buf, true);

    const owner_vals = [_]f32{ 1, 2, 3, 4 };
    const owner = try core.fromHost(std.mem.sliceAsBytes(&owner_vals), .float32, &.{4});
    defer core.release(owner);
    const alias = try core.share(owner);
    defer core.release(alias);
    try testing.expect(owner.store.origin == .pool);
    const orig_store = owner.store;

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    try core.beginWide();
    errdefer core.abortWide();
    {
        const x_vals = [_]f32{ 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&x_vals), .float32, &.{4});
        defer core.release(x);
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        try cfg.addTemplate("K", .{ .int = 173 });
        var dsts = [_]*Tensor{owner};
        try expectError(error.PlanEscape, launchInPlace(def, &.{x}, &cfg, &dsts));
        _ = core.takeRefusal();
        try expectError(error.PlanEscape, launchPrecompiledInPlace(pre_spec, &.{x}, .{ 4, 1, 1 }, .{ 4, 1, 1 }, &dsts));
        _ = core.takeRefusal();
    }
    try core.endWide();

    try testing.expectEqual(orig_store, owner.store);
    try testing.expect(owner.store.origin == .pool);
    try testing.expect(!owner.store.escaped);
    const sum = try ops.binary(.add, owner, owner);
    defer core.release(sum);
    try core.sync();
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sum)));
    try testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, got);
}

test "kernel: sushi_trellis_bench_link keeps dep read live across bf16/f16/u32 and guards LEN==1" {
    try mlx.requireGpu();
    const def = try Def.createPrecompiled("sushi_trellis_bench_link", &.{ "a", "d" }, &.{"out"}, &.{}, true);
    defer def.destroy();

    // 1. LEN == 1 with u32 dep: sentinel 64768 negates a[0] without OOB a[1]; non-sentinel copies a[0].
    {
        const a_vals = [_]f32{3.5};
        const d_hit_vals = [_]u32{64768};
        const d_miss_vals = [_]u32{7};
        const a = try core.fromHost(std.mem.sliceAsBytes(&a_vals), .float32, &.{1});
        defer core.release(a);
        const d_hit = try core.fromHost(std.mem.sliceAsBytes(&d_hit_vals), .uint32, &.{1});
        defer core.release(d_hit);
        const d_miss = try core.fromHost(std.mem.sliceAsBytes(&d_miss_vals), .uint32, &.{1});
        defer core.release(d_miss);

        var cfg: Config = .{ .grid = .{ 1, 1, 1 }, .group = .{ 256, 1, 1 } };
        try cfg.addOutput(&.{1}, .float32);
        try cfg.addTemplate("LEN", .{ .int = 1 });

        var out_hit: [1]*Tensor = undefined;
        try launch(def, &.{ a, d_hit }, &cfg, &out_hit);
        defer core.release(out_hit[0]);
        var out_miss: [1]*Tensor = undefined;
        try launch(def, &.{ a, d_miss }, &cfg, &out_miss);
        defer core.release(out_miss[0]);

        try core.sync();
        try testing.expectEqual(@as(f32, -3.5), std.mem.bytesAsSlice(f32, try core.hostBytes(out_hit[0]))[0]);
        try testing.expectEqual(@as(f32, 3.5), std.mem.bytesAsSlice(f32, try core.hostBytes(out_miss[0]))[0]);
    }

    // 2. Non-256-aligned LEN == 300 with bf16/f16 dep buffers proves LLVM keeps d[0] live on narrow floats.
    {
        const len: usize = 300;
        var a_host: [len]u16 = undefined;
        for (&a_host, 0..) |*v, idx| {
            const f: f32 = @floatFromInt(idx + 1);
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const a = try core.fromHost(std.mem.sliceAsBytes(&a_host), .bfloat16, &.{@intCast(len)});
        defer core.release(a);

        // 64768.0f: exact bf16 0x477D and exact f16 0x7BE8.
        const d_bf_hit_val = [_]u16{0x477D};
        const d_f16_hit_val = [_]u16{0x7BE8};
        const d_bf_miss_val = [_]u16{0x3F80};
        const d_bf_hit = try core.fromHost(std.mem.sliceAsBytes(&d_bf_hit_val), .bfloat16, &.{1});
        defer core.release(d_bf_hit);
        const d_f16_hit = try core.fromHost(std.mem.sliceAsBytes(&d_f16_hit_val), .float16, &.{1});
        defer core.release(d_f16_hit);
        const d_bf_miss = try core.fromHost(std.mem.sliceAsBytes(&d_bf_miss_val), .bfloat16, &.{1});
        defer core.release(d_bf_miss);

        var cfg: Config = .{ .grid = .{ @intCast(len), 1, 1 }, .group = .{ 256, 1, 1 } };
        try cfg.addOutput(&.{@intCast(len)}, .bfloat16);
        try cfg.addTemplate("LEN", .{ .int = @intCast(len) });

        var out_bf_hit: [1]*Tensor = undefined;
        try launch(def, &.{ a, d_bf_hit }, &cfg, &out_bf_hit);
        defer core.release(out_bf_hit[0]);
        var out_f16_hit: [1]*Tensor = undefined;
        try launch(def, &.{ a, d_f16_hit }, &cfg, &out_f16_hit);
        defer core.release(out_f16_hit[0]);
        var out_miss: [1]*Tensor = undefined;
        try launch(def, &.{ a, d_bf_miss }, &cfg, &out_miss);
        defer core.release(out_miss[0]);

        try core.sync();
        const got_bf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(out_bf_hit[0])));
        const got_f16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(out_f16_hit[0])));
        const got_miss: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(out_miss[0])));
        try testing.expectEqual(a_host[1], got_bf[0]);
        try testing.expectEqual(a_host[1], got_f16[0]);
        try testing.expectEqualSlices(u16, a_host[1..], got_bf[1..]);
        try testing.expectEqualSlices(u16, a_host[1..], got_f16[1..]);
        try testing.expectEqualSlices(u16, &a_host, got_miss);
    }
}
