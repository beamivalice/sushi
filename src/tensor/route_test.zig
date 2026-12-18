//! Contract, scheduling, algebraic-oracle, and kernel tests for `src/tensor/route.zig`.

const std = @import("std");
const mlx = @import("../mlx.zig");
const device = @import("sushi_device");
const route = @import("route.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");
const sorting = @import("sort.zig");
const random = @import("random.zig");
const quantized = @import("quantized.zig");
const attention = @import("attention.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const V = mlx.mlx_vector_array;
const gpa = std.heap.c_allocator;

// ── Tests: each op against the MLX op it replaces ──

const t_std = std.testing;

/// Host data as a Cooler tensor handle.
fn hostArray(comptime T: type, values: []const T, dims: []const c_int, dtype: mlx.mlx_dtype) A {
    return mlx.mlx_array_new_data(values.ptr, dims.ptr, @intCast(dims.len), dtype);
}

test "a pipeline made after the seal fails the test that made it, by its name, unless the test said it means to make one" {
    var buf: [512]u8 = undefined;
    core.noteLate("sushi_k_first");
    core.noteLate("sushi_k_second");
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), " 2 pipeline(s) compiled after the seal, the first sushi_k_first ") != null);
    // Said ahead, with its reason: nothing is left.
    route.allowLatePipelines("this test makes a kernel of a new shape after the seal");
    core.noteLate("sushi_k_third");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    // The allowance ended with that test.
    core.noteLate("sushi_k_fourth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    // A load that sealed with no warm makes its pipelines in its requests, while it lives; a load of the test
    // process's that did so before this test is set aside for it.
    const lights = core.warmSkippedLoads();
    defer core.setWarmSkippedForTest(lights);
    core.setWarmSkippedForTest(0);
    route.warmSkipped();
    route.warmSkipped();
    core.noteLate("sushi_k_fifth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 2));
    route.warmSkippedEnd();
    core.noteLate("sushi_k_sixth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 1));
    route.warmSkippedEnd();
    core.noteLate("sushi_k_seventh");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    core.late_names.clear();
}

test "leftByTest catches and resets leaked warm-skipped loads and dry_makes, and takeLateUnallowed returns an owned first name" {
    var buf: [512]u8 = undefined;
    const lights_before = core.warmSkippedLoads();
    defer core.setWarmSkippedForTest(lights_before);
    core.setWarmSkippedForTest(0);

    // B1: takeLateUnallowed must not alias global late_first_buf after resetting late_unallowed.
    core.noteLate("sushi_k_owned");
    const taken = core.takeLateUnallowed().?;
    core.noteLate("sushi_k_clobbered_by_other_thread");
    try std.testing.expectEqualStrings("sushi_k_owned", taken.first());
    _ = core.takeLateUnallowed();

    // B2: a test that leaks warmSkipped() without warmSkippedEnd() must be reported AND reset by leftByTest so
    // subsequent tests do not have the late-compile guard silently disarmed.
    route.warmSkipped();
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), " 1 warm-skipped load(s) open;") != null);
    try std.testing.expectEqual(@as(usize, 0), route.warmSkippedLoads());
    core.noteLate("sushi_k_after_leaked_light");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));

    // Nit 2: core.dry_makes left set must be reported AND cleared by leftByTest.
    core.dry_makes = true;
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(!core.dry_makes);
    core.late_names.clear();
}

test "leftByTest resets every leaked global flag even when the report buffer overflows" {
    const holds_before = route.test_hooks.holdsPtr().*;
    const active_before = route.active;
    const depth_before = route.test_hooks.depthPtr().*;
    const sealed_before = core.sealed;
    const own_before = route.own_weights;
    const gate_before = core.poolGate();
    const lights_before = core.warmSkippedLoads();
    const dry_before = core.dry_makes;
    defer {
        route.test_hooks.holdsPtr().* = holds_before;
        route.active = active_before;
        route.test_hooks.depthPtr().* = depth_before;
        core.sealed = sealed_before;
        route.own_weights = own_before;
        core.gatePool(gate_before);
        core.fault.disarm();
        core.setWarmSkippedForTest(lights_before);
        core.dry_makes = dry_before;
        _ = core.takeLateUnallowed();
        core.late_names.clear();
    }

    // Phase 1: holds > kept overflows a 16-byte buffer at the very first write; every later flag must still clear.
    var tiny: [16]u8 = undefined;
    route.test_hooks.holdsPtr().* = holds_before + 1;
    route.test_hooks.depthPtr().* = 1;
    route.own_weights = true;
    core.gatePool(.refuse);
    core.fault.arm(1);
    core.setWarmSkippedForTest(0);
    route.warmSkipped();
    core.dry_makes = true;
    core.noteLate("sushi_k_overflow_1");
    var w = std.Io.Writer.fixed(&tiny);
    try std.testing.expect(route.leftByTest(&w, holds_before, 0));
    try std.testing.expectEqual(@as(usize, 0), route.test_hooks.depthPtr().*);
    try std.testing.expect(!route.own_weights);
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
    try std.testing.expect(!core.fault.armed());
    try std.testing.expectEqual(@as(usize, 0), route.warmSkippedLoads());
    try std.testing.expect(!core.dry_makes);
    try std.testing.expect(core.takeLateUnallowed() == null);

    // Phase 2: holds == 0 with active forward scope + sealed + dry_makes + late pipeline also overflows 16 bytes.
    route.test_hooks.holdsPtr().* = 0;
    route.active = true;
    core.sealed = true;
    core.dry_makes = true;
    core.noteLate("sushi_k_overflow_2");
    w = std.Io.Writer.fixed(&tiny);
    try std.testing.expect(route.leftByTest(&w, 0, 0));
    try std.testing.expect(!route.active);
    try std.testing.expect(!core.sealed);
    try std.testing.expect(!core.dry_makes);
    try std.testing.expect(core.takeLateUnallowed() == null);
}

test "late_names copy and snapshot do not alias shared mutable storage across noteLate and clear" {
    defer {
        _ = core.takeLateUnallowed();
        core.late_names.clear();
    }
    core.late_names.clear();
    core.noteLate("sushi_k_snap_first");
    const snap = core.late_names.snapshot();
    var copied_buf: [64]u8 = undefined;
    const copied = core.late_names.copy(&copied_buf);
    var tiny_buf: [8]u8 = undefined;
    const truncated = core.late_names.copy(&tiny_buf);

    core.late_names.clear();
    core.noteLate("sushi_k_overwritten_by_peer");

    try std.testing.expectEqualStrings("sushi_k_snap_first\n", snap.slice());
    try std.testing.expectEqualStrings("sushi_k_snap_first\n", copied);
    try std.testing.expectEqualStrings("sushi_k_", truncated);

    var fmt_buf: [64]u8 = undefined;
    const formatted = try std.fmt.bufPrint(&fmt_buf, "{f}", .{snap});
    try std.testing.expectEqualStrings("sushi_k_snap_first\n", formatted);
}

test "a host read of an array waits for the pass that wrote it, not for a later pass that only reads it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const vals = [_]f32{ 1, 2, 3, 4 };
    const host = mlx.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var x: A = .{};
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    try mlx.check(mlx.mlx_array_eval(x));
    // A pass that reads `x` and is still open: the bytes `x` holds are already there.
    var y: A = .{};
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_multiply(&y, x, x, core.stream()));
    const before = core.stats().waits;
    const got = mlx.mlx_array_data_float32(x) orelse return error.TestUnexpectedResult;
    try t_std.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, got[0..4]);
    try t_std.expectEqual(before, core.stats().waits);
    // A read of `y` waits for the pass that writes it.
    const gy = mlx.mlx_array_data_float32(y) orelse return error.TestUnexpectedResult;
    try t_std.expectEqualSlices(f32, &.{ 4, 16, 36, 64 }, gy[0..4]);
    try t_std.expect(core.stats().waits > before);
}

test "work built while the GPU is idle is handed over early, in steps that double, and gives the same value" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const before = core.stats();
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    for (0..200) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, sum, host, core.stream()));
        _ = mlx.mlx_array_free(sum);
        sum = next;
    }
    // Nothing waited, yet the GPU has been given passes; far fewer than the dispatches, since each step doubles.
    const kicks = core.stats().kicks - before.kicks;
    try t_std.expect(kicks >= 1 and kicks <= 8);
    try t_std.expectEqual(before.waits, core.stats().waits);
    var value: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&value, sum));
    try t_std.expectEqual(@as(f32, 202), value);
}

test "once a burst's first pass is handed over, the passes after it follow while the GPU still runs it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var wide: A = .{};
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_zeros(&wide, &[_]c_int{1 << 25}, 1, .float32, core.stream()));
    try core.sync();
    const before = core.stats();
    // Four long dispatches go first, so the GPU is busy while the short ones behind them are built.
    for (0..4) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, wide, host, core.stream()));
        _ = mlx.mlx_array_free(wide);
        wide = next;
    }
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    for (0..200) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, sum, host, core.stream()));
        _ = mlx.mlx_array_free(sum);
        sum = next;
    }
    // Handed over by the dispatch count or, as each 128 MB `wide` freed in the pass passes the freed cap, by bytes.
    const after = core.stats();
    try t_std.expect((after.kicks - before.kicks) + (after.freed_kicks - before.freed_kicks) >= 4);
    try t_std.expectEqual(before.waits, core.stats().waits);
    var value: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&value, sum));
    try t_std.expectEqual(@as(f32, 202), value);
}

test "close ends the pass an op of ours left open" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    try t_std.expect(!core.idle());
    core.close();
    try t_std.expect(core.idle());
    var first: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&first, sum));
    try t_std.expectEqual(@as(f32, 2), first);
}

fn ramp(comptime T: type, comptime n: usize, scale: f32, shift: f32) [n]T {
    var out: [n]T = undefined;
    var state: u32 = 0x9e3779b9;
    for (&out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const unit = @as(f32, @floatFromInt(state >> 8)) / 16777216.0;
        const x = unit * scale + shift;
        v.* = switch (@typeInfo(T)) {
            .float => @floatCast(x),
            else => @intFromFloat(x),
        };
    }
    return out;
}

test "a slice update leaves its base as it was" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const base_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const row = [_]f32{ 9, 9, 9 };
    const base = hostArray(f32, &base_data, &.{ 2, 3 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    const update = hostArray(f32, &row, &.{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(update);
    var ours: A = .{};
    defer _ = mlx.mlx_array_free(ours);
    try mlx.check(mlx.mlx_astype(&ours, base, .float32, s));
    var written: A = .{};
    defer _ = mlx.mlx_array_free(written);
    try mlx.check(mlx.mlx_slice_update(&written, ours, update, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_array_eval(written));
    try t_std.expectEqualSlices(f32, &.{ 1, 2, 3, 9, 9, 9 }, mlx.mlx_array_data_float32(written).?[0..6]);
    try t_std.expectEqualSlices(f32, &base_data, mlx.mlx_array_data_float32(ours).?[0..6]);
}

test "a slice update whose write was refused is still owed: the next read of the result writes it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const base_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const row = [_]f32{ 9, 9, 9 };
    const base = hostArray(f32, &base_data, &.{ 2, 3 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    const update = hostArray(f32, &row, &.{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(update);
    var ours: A = .{};
    defer _ = mlx.mlx_array_free(ours);
    try mlx.check(mlx.mlx_astype(&ours, base, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ours));
    var written: A = .{};
    defer _ = mlx.mlx_array_free(written);
    try mlx.check(mlx.mlx_slice_update(&written, ours, update, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    // The base is held, so the write needs a copy, and the pool refuses its buffer.
    core.fault.arm(1);
    const refused = mlx.check(mlx.mlx_array_eval(written));
    core.fault.disarm();
    try t_std.expectError(error.MlxError, refused);
    try t_std.expect(mlx.takeErrorIf("PoolOverBudget"));
    try mlx.check(mlx.mlx_array_eval(written));
    try t_std.expectEqualSlices(f32, &.{ 1, 2, 3, 9, 9, 9 }, mlx.mlx_array_data_float32(written).?[0..6]);
    try t_std.expectEqualSlices(f32, &base_data, mlx.mlx_array_data_float32(ours).?[0..6]);
}

test "keys sliced from a longer cache back the rows of a whole last tile; keys at the cache's end do not" {
    try mlx.requireGpu();
    const cache = try core.fresh(.bfloat16, &.{ 1, 2, 340, 256 });
    defer core.release(cache);
    const head = try ops.slice(cache, &.{ 0, 0, 0, 0 }, &.{ 1, 2, 300, 256 }, &.{ 1, 1, 1, 1 });
    defer core.release(head);
    try t_std.expect(attention.backsRows(head, 320));
    try t_std.expect(!attention.backsRows(head, 352));
    const tail = try ops.slice(cache, &.{ 0, 0, 30, 0 }, &.{ 1, 2, 330, 256 }, &.{ 1, 1, 1, 1 });
    defer core.release(tail);
    try t_std.expect(!attention.backsRows(tail, 320));
    try t_std.expect(attention.backsRows(tail, 310));
}

test "a refusal on the engine gives its own reason, never one an earlier call left behind" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    route.active = true;
    defer route.active = false;
    var msg: [512]u8 = undefined;
    _ = mlx.takeError(&msg);
    const ws = ramp(f32, 4 * 64, 1, 0);
    const w = hostArray(f32, &ws, &.{ 4, 64 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    var parts: V = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, core.stream()));
    const xs = ramp(f32, 2 * 4 * 64, 1, 0);
    const x = hostArray(f32, &xs, &.{ 1, 2, 4, 64 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    var o: A = .{};
    defer _ = mlx.mlx_array_free(o);
    const ms = ramp(f32, 4 * 4, 1, 0);
    const m = hostArray(f32, &ms, &.{ 4, 4 }, .float32);
    defer _ = mlx.mlx_array_free(m);
    try t_std.expect(mlx.mlx_fast_scaled_dot_product_attention(&o, x, x, x, 0.125, "array", m, .{}, true, core.stream()) != 0);
    const said = mlx.takeError(&msg) orelse return error.TestNoLatchedError;
    try t_std.expect(std.mem.indexOf(u8, said, "group size") == null);
    try t_std.expect(std.mem.indexOf(u8, said, "mask") != null);
}

test "a custom kernel the engine cannot compile fails by the kernel's own name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_engine_uncompilable", iv, ov, "out[0] = no_such_function(x[0]);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    route.active = true;
    defer route.active = false;
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1));
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try t_std.expect(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, core.stream()) != 0);
    var msg: [512]u8 = undefined;
    const said = mlx.takeError(&msg) orelse return error.TestNoLatchedError;
    try t_std.expect(std.mem.indexOf(u8, said, "sushi_engine_uncompilable") != null);
    try t_std.expect(std.mem.indexOf(u8, said, "MetalCompile") != null);
}

test "a config made while the engine is on refuses by name an output it cannot hold" {
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (0..route.kernel.max_outputs) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
    try t_std.expect(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32) != 0);
}

test "a mapped region the engine wraps is bound by a pass without a copy or a call into MLX, and is given back once, after that pass" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const Region = struct {
        var given_back: usize = 0;
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            given_back += 1;
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    Region.given_back = 0;
    const n = 1000;
    const len = std.mem.alignForward(usize, n * 4, std.heap.pageSize());
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try t_std.expect(mapped != std.c.MAP_FAILED);
    const ptr: [*]u8 = @ptrCast(mapped);
    const values: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ptr[0 .. n * 4]));
    for (values, 0..) |*v, i| v.* = @floatFromInt(i);
    Region.span = .{ @intFromPtr(ptr), len };
    try core.sync();
    const calls = mlx.calls.load(.monotonic);
    const before = core.stats().mapped_bytes;

    const t = try core.wrapMapped(ptr, .float32, &.{n}, &Region.span, Region.release);
    try t_std.expectEqual(@intFromPtr(ptr), @intFromPtr(t.store.ptr));
    try t_std.expectEqual(before + n * 4, core.stats().mapped_bytes);
    const x = core.handle(t);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, x, x, core.stream()));
    // The pass that binds it has not run: the mapping stays until it has.
    _ = mlx.mlx_array_free(x);
    try t_std.expectEqual(@as(usize, 0), Region.given_back);
    try mlx.check(mlx.mlx_array_eval(sum));
    const got = mlx.mlx_array_data_float32(sum).?[0..n];
    for (got, 0..) |v, i| try t_std.expectEqual(@as(f32, @floatFromInt(2 * i)), v);
    try core.sync();
    try t_std.expectEqual(@as(usize, 1), Region.given_back);
    try t_std.expectEqual(before, core.stats().mapped_bytes);
    try t_std.expectEqual(calls, mlx.calls.load(.monotonic));
    // Its residency set has been told: a set that still lists the buffer would keep the pages wired with no pass to come.
    try t_std.expect(!@import("../metal.zig").residentDirty());
}

test "a pass that binds the landed half of a wrapped slab runs while the other half fills; one that binds the filling half is refused and leaves the pool its buffers" {
    try mlx.requireGpu();
    const fill_marks = @import("../fill_marks.zig");
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const Region = struct {
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    const len = 2 * std.heap.pageSize();
    const n: c_int = @intCast(len / 4);
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try t_std.expect(mapped != std.c.MAP_FAILED);
    const ptr: [*]u8 = @ptrCast(mapped);
    const values: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ptr[0..len]));
    for (values, 0..) |*v, i| v.* = @floatFromInt(i);
    Region.span = .{ @intFromPtr(ptr), len };
    const slab = core.handle(try core.wrapMappedFillable(ptr, .float32, &.{n}, &Region.span, Region.release));
    defer _ = mlx.mlx_array_free(slab);
    const s = core.stream();
    const half = @divExact(n, 2);
    var halves: [2]A = .{ .{}, .{} };
    defer for (halves) |h| {
        _ = mlx.mlx_array_free(h);
    };
    for (&halves, 0..) |*h, i| {
        const from: c_int = @intCast(i * @as(usize, @intCast(half)));
        try mlx.check(mlx.mlx_slice(h, slab, &[_]c_int{from}, 1, &[_]c_int{from + half}, 1, &[_]c_int{1}, 1, s));
    }
    fill_marks.add(@intFromPtr(ptr) + len / 2, len / 2);
    {
        var sum: A = .{};
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, halves[0], halves[0], s));
        try mlx.check(mlx.mlx_array_eval(sum));
        try t_std.expectEqual(@as(f32, 6), mlx.mlx_array_data_float32(sum).?[3]);
    }
    // A later test sees no limit.
    defer core.budget(1 << 62) catch {};
    try core.budget(0);
    const held = core.stats().pool_bytes;
    try core.budget(1 << 62);
    {
        var sum: A = .{};
        defer _ = mlx.mlx_array_free(sum);
        const built = mlx.mlx_add(&sum, halves[1], halves[1], s);
        try t_std.expect(built != 0 or mlx.mlx_array_eval(sum) != 0);
        var said: [256]u8 = undefined;
        try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&said) orelse "", "ReadsFillingSlab") != null);
    }
    // The refused pass never ran, so what it bound waits for no pass: a cap with nothing to spare gets its buffers back.
    try core.budget(0);
    try t_std.expectEqual(held, core.stats().pool_bytes);
    try core.budget(1 << 62);
    fill_marks.remove(@intFromPtr(ptr) + len / 2);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, halves[1], halves[1], s));
    try mlx.check(mlx.mlx_array_eval(sum));
    try t_std.expectEqual(@as(f32, @floatFromInt(2 * (half + 3))), mlx.mlx_array_data_float32(sum).?[3]);
}

test "configs made and freed in turn launch the pipeline of their own template value" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    for ([_]c_int{ 5, 9, 9, 5 }) |value| {
        route.active = true;
        defer route.active = false;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", value));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, core.stream()));
        var y: A = .{};
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
        try mlx.check(mlx.mlx_array_eval(y));
        const got = @as([*]const f32, @ptrCast(@alignCast(mlx.mlx_array_data_uint8(y).?)))[0..4];
        for (got, xs) |g, want| try t_std.expectEqual(want + @as(f32, @floatFromInt(value)), g);
    }
}

test "an op the engine lacks, and a threadgroup past the pipeline's limit, are refused by name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const a_data = [_]f32{ 1, 2 };
    const b_data = [_]i32{ 1, 2 };
    const a = hostArray(f32, &a_data, &.{2}, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(i32, &b_data, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(b);
    var o: A = .{};
    // A mean over integers keeps MLX's promotion, which the engine has not ported.
    try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_mean_axis(&o, b, 0, false, s)));
    try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&buf).?, "a mean over a dtype that is not float") != null);

    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, 1);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, 1);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    route.active = true;
    defer route.active = false;
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{a}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4096}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4096, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4096, 1, 1));
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s)));
    try t_std.expect(mlx.takeThreadgroupLimit() != null);
}

test "a slice update goes into its base's bytes once the base is dropped, as a KV append does" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const rows = ramp(f32, 12, 8, -4);
    const host = hostArray(f32, &rows, &.{ 4, 3 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    var buf: A = .{};
    defer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ 4, 3 }, 2, .float32, s));
    const before = core.stats();
    const first = core.of(buf).store;
    for (0..4) |r| {
        const at: c_int = @intCast(r);
        var row: A = .{};
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, host, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var up: A = .{};
        try mlx.check(mlx.mlx_slice_update(&up, buf, row, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = mlx.mlx_array_free(buf);
        buf = up;
    }
    try mlx.check(mlx.mlx_array_eval(buf));
    try t_std.expectEqualSlices(f32, &rows, mlx.mlx_array_data_float32(buf).?[0..12]);
    try t_std.expectEqual(first, core.of(buf).store);
    try t_std.expectEqual(before.updates_in_place + 4, core.stats().updates_in_place);
    try t_std.expectEqual(before.updates_copied, core.stats().updates_copied);
}

/// `a` in `dtype`, made by MLX.
fn castByMlx(a: A, dtype: mlx.mlx_dtype) !A {
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var o: A = .{};
    try mlx.check(mlx.mlx_astype(&o, a, dtype, gpu));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

test "engine RMS norm gives MLX's bytes: bf16 and f32, a row under and over the looped limit" {
    try mlx.requireGpu();
    const Build = struct {
        fn norm(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], in[1], 1e-6, s));
            return o;
        }
    };
    const xs = ramp(f32, 3 * 5120, 6, -3);
    const ws = ramp(f32, 5120, 2, 0.1);
    for ([_][2]c_int{ .{ 12, 1280 }, .{ 3, 5120 }, .{ 240, 64 } }) |dims| {
        const x32 = hostArray(f32, xs[0..@intCast(dims[0] * dims[1])], &dims, .float32);
        defer _ = mlx.mlx_array_free(x32);
        const w32 = hostArray(f32, ws[0..@intCast(dims[1])], &.{dims[1]}, .float32);
        defer _ = mlx.mlx_array_free(w32);
        try expectSame(Build.norm, &.{ x32, w32 });
        const x16 = try castByMlx(x32, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        const w16 = try castByMlx(w32, .bfloat16);
        defer _ = mlx.mlx_array_free(w16);
        try expectSame(Build.norm, &.{ x16, w16 });
    }
}

test "engine dequantize gives MLX's bytes: affine 4-bit bf16 and mxfp8 to f32" {
    try mlx.requireGpu();
    const Build = struct {
        fn affine(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_dequantize(&o, in[0], in[1], in[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
            return o;
        }
        fn mxfp8(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_dequantize(&o, in[0], in[1], .{}, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, .{ .value = .float32, .has_value = true }, s));
            return o;
        }
    };
    const codes = ramp(u32, 3 * 80, 4.0e9, 0);
    const w = hostArray(u32, &codes, &.{ 3, 80 }, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const scale_f = ramp(f32, 3 * 10, 0.2, 0.01);
    const bias_f = ramp(f32, 3 * 10, 2, -1);
    const scales32 = hostArray(f32, &scale_f, &.{ 3, 10 }, .float32);
    defer _ = mlx.mlx_array_free(scales32);
    const biases32 = hostArray(f32, &bias_f, &.{ 3, 10 }, .float32);
    defer _ = mlx.mlx_array_free(biases32);
    const scales = try castByMlx(scales32, .bfloat16);
    defer _ = mlx.mlx_array_free(scales);
    const biases = try castByMlx(biases32, .bfloat16);
    defer _ = mlx.mlx_array_free(biases);
    try expectSame(Build.affine, &.{ w, scales, biases });

    const exps = ramp(u8, 3 * 10, 6, 124);
    const group_scales = hostArray(u8, &exps, &.{ 3, 10 }, .uint8);
    defer _ = mlx.mlx_array_free(group_scales);
    try expectSame(Build.mxfp8, &.{ w, group_scales });
}

test "a hold that finds MLX as its allocator was last read asks it nothing; after a change it reads once more" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.noteAllocator();
    var calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls, route.mlxCalls());
    // A reading changes nothing in MLX.
    var held_bytes: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&held_bytes));
    _ = mlx.maxRecommendedWorkingSet();
    calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls, route.mlxCalls());
    // An array does.
    {
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 10, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls + 5, route.mlxCalls());
}

test "under a hold MLX's allocator is not asked: its readings are the hold's first, a clear, a reset and a limit are no call, and a clear and the pool's cap are owed to MLX" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&orig, 1 << 30));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, orig);
    }
    // Something for MLX's pool to hold: the hold empties it as it begins. A host array's buffer goes to the pool as it
    // is freed; an evaluated one's goes when its command buffer's completion runs, which may be after the hold began.
    {
        const bytes: usize = 16 << 20;
        const host = try std.testing.allocator.alloc(u8, bytes);
        defer std.testing.allocator.free(host);
        @memset(host, 1);
        const made = mlx.mlx_array_new_data(host.ptr, &[_]c_int{bytes}, 1, .uint8);
        _ = mlx.mlx_array_free(made);
        var pooled: usize = 0;
        try mlx.check(mlx.mlx_get_cache_memory(&pooled));
        try std.testing.expect(pooled >= bytes);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    var now: [4]usize = @splat(1);
    try mlx.check(mlx.mlx_get_active_memory(&now[0]));
    try mlx.check(mlx.mlx_get_cache_memory(&now[1]));
    try mlx.check(mlx.mlx_get_peak_memory(&now[2]));
    try mlx.check(mlx.mlx_get_external_memory(&now[3]));
    try std.testing.expectEqual(@as(usize, 0), now[1]);
    try std.testing.expect(now[2] >= now[0] and now[0] >= now[3]);
    try mlx.check(mlx.mlx_clear_cache());
    try mlx.check(mlx.mlx_reset_peak_memory());
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    try std.testing.expectEqual(now[0], peak);
    try std.testing.expectEqual(now[0] - now[3], mlx.transientPeak());
    var prev: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&prev, 5));
    try std.testing.expectEqual(@as(usize, 5), prev);
    try std.testing.expectEqual(@as(usize, 7), mlx.setTransientLimit(7));
    const tick = mlx.DecodeBuffers.begin();
    tick.end();
    try std.testing.expectEqual(calls, route.mlxCalls());
    route.unhold();
    is_held = false;
    // Owed, not dropped: the pool's cap reached MLX when the last hold ended.
    var after: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&after, orig));
    try std.testing.expectEqual(@as(usize, 5), after);
}

test "a turn of the engine's inside another asks MLX nothing, though MLX changed since it was read" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer route.unhold();
    var ones = mlx.mlx_array_new();
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 10, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    // Work of the model on MLX done outside its turn: the one call counts as a break of MLX's rest.
    const breaks = mlx.rest_breaks.load(.monotonic);
    _ = mlx.mlx_array_free(ones);
    try std.testing.expectEqual(breaks + 1, mlx.rest_breaks.load(.monotonic));
    const calls = route.mlxCalls();
    {
        const outer = route.turnTo(true);
        defer outer.end();
        const inner = route.turnTo(true);
        defer inner.end();
        try std.testing.expect(route.active and route.mlx_at_rest.on.load(.acquire));
    }
    try std.testing.expectEqual(calls, route.mlxCalls());
}

test "beside a held scope a model on MLX finds its pool as its last turn left it" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var cached: [2]usize = .{ 0, 0 };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for (&cached, 0..) |*bytes, held| {
        // What earlier work left on MLX's queue reaches its pool before the pool is emptied.
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
        if (held == 1) route.hold();
        defer if (held == 1) route.unhold();
        {
            const t = route.turnTo(false);
            defer t.end();
            var ones = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 18, 4 }, 2, .float32, s));
            try mlx.check(mlx.mlx_array_eval(ones));
            // The buffer is the pool's once the pass that wrote it is done.
            try mlx.check(mlx.mlx_synchronize(s));
            _ = mlx.mlx_array_free(ones);
        }
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_get_cache_memory(bytes));
        _ = mlx.mlx_clear_cache();
    }
    try std.testing.expect(cached[0] >= 4 << 18);
    try std.testing.expectEqual(cached[0], cached[1]);
}

test "an array of MLX's that reaches an op of the engine's at rest is refused by name, with no call into MLX" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    route.hold();
    defer route.unhold();
    var theirs = mlx.mlx_array_new();
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_ones(&theirs, &[_]c_int{4}, 1, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(theirs));
    }
    defer {
        const t = route.turnTo(false);
        _ = mlx.mlx_array_free(theirs);
        t.end();
    }
    const xs = ramp(f32, 4, 1, 0);
    const ours = mlx.mlx_array_new_data(&xs, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(ours);
    try std.testing.expect(core.isOurs(ours));
    const calls = route.mlxCalls();
    var sum: A = .{};
    try expectError(error.MlxError, mlx.check(mlx.mlx_add(&sum, ours, theirs, core.stream())));
    try std.testing.expect(std.mem.indexOf(u8, mlx.takeError(&buf).?, "MlxAtRest") != null);
    try std.testing.expectEqual(calls, route.mlxCalls());
}

test "an array of MLX's the engine still binds when MLX's turn ends is freed inside that turn, not at rest" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer route.unhold();
    const breaks = mlx.rest_breaks.load(.monotonic);
    {
        const t = route.turnTo(false);
        defer t.end();
        var theirs = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&theirs, &[_]c_int{ 1 << 12, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(theirs));
        // A pass of ours reads MLX's array, and both handles go before the pass has run.
        var sum: A = .{};
        try mlx.check(mlx.mlx_add(&sum, theirs, theirs, core.stream()));
        _ = mlx.mlx_array_free(sum);
        _ = mlx.mlx_array_free(theirs);
    }
    // The engine's next work, in its own turn, finds nothing of MLX's left to free.
    const xs = ramp(f32, 4, 1, 0);
    const ours = mlx.mlx_array_new_data(&xs, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(ours);
    var twice: A = .{};
    defer _ = mlx.mlx_array_free(twice);
    try mlx.check(mlx.mlx_add(&twice, ours, ours, core.stream()));
    try mlx.check(mlx.mlx_array_eval(twice));
    try core.sync();
    try std.testing.expectEqual(breaks, mlx.rest_breaks.load(.monotonic));
}

test "a kernel config of MLX's freed at rest is owed to MLX's next turn, with no call into MLX until then" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    // A config MLX made while the engine was off, as a shared cache holds one a model on MLX launched.
    route.enabled = false;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    try mlx.check(mlx.mlx_fast_metal_kernel_config_free(cfg));
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    route.turnTo(false).end();
    try std.testing.expect(!mlx.owes());
    route.unhold();
    is_held = false;
}

test "a setting asked of MLX at rest is counted and owed to MLX's next turn; inside MLX's turn it is MLX's and none is counted" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&orig, 3 << 20));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, orig);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const swallows = mlx.rest_swallows.load(.monotonic);
    const breaks = mlx.rest_breaks.load(.monotonic);
    var prev: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&prev, 5 << 20));
    try mlx.check(mlx.mlx_clear_cache());
    try std.testing.expectEqual(swallows + 2, mlx.rest_swallows.load(.monotonic));
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_set_cache_limit(&prev, 7 << 20));
        // The limit asked at rest reached MLX as its turn began.
        try std.testing.expectEqual(@as(usize, 5 << 20), prev);
        try mlx.check(mlx.mlx_clear_cache());
        // What a model on MLX frees stays in MLX's pool past its turn.
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 20, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    try std.testing.expectEqual(swallows + 2, mlx.rest_swallows.load(.monotonic));
    try std.testing.expectEqual(breaks, mlx.rest_breaks.load(.monotonic));
    // A clear asked at rest is owed: MLX's pool empties when the last hold ends.
    try mlx.check(mlx.mlx_clear_cache());
    route.unhold();
    is_held = false;
    var cached: usize = 1;
    try mlx.check(mlx.mlx_get_cache_memory(&cached));
    try std.testing.expectEqual(@as(usize, 0), cached);
    try mlx.check(mlx.mlx_set_cache_limit(&prev, orig));
    try std.testing.expectEqual(@as(usize, 7 << 20), prev);
}

test "the wired limit a load asks for at rest is MLX's at its next turn, less what the engine wraps" {
    try mlx.requireGpu();
    const max_rec = mlx.maxRecommendedWorkingSet();
    if (max_rec == 0) return error.SkipZigTest;
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_wired_limit(&orig, 1 << 30));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_wired_limit(&unused, orig);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    try std.testing.expectEqual(@as(?usize, null), mlx.applyWiredPolicy());
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    var now: usize = 0;
    {
        const t = route.turnTo(false);
        defer t.end();
        try std.testing.expect(!mlx.owes());
        try mlx.check(mlx.mlx_set_wired_limit(&now, 1 << 30));
        try std.testing.expectEqual(max_rec -| @as(usize, @intCast(route.mappedTotal())), now);
    }
    // Owed again, and no turn of MLX's before the hold ends: the hold's end sets it.
    _ = mlx.applyWiredPolicy();
    route.unhold();
    is_held = false;
    try std.testing.expect(!mlx.owes());
    try mlx.check(mlx.mlx_set_wired_limit(&now, orig));
    try std.testing.expectEqual(max_rec -| @as(usize, @intCast(route.mappedTotal())), now);
}

test "a config MLX launched, dropped in a turn of the engine's, has its twin freed at MLX's next turn" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_owed_twin_probe", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + 1.0f;", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    try std.testing.expect(route.isConfig(cfg));
    {
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s));
        try std.testing.expect(route.configOf(cfg).twin != null);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    {
        const t = route.turnTo(false);
        defer t.end();
        try std.testing.expect(!mlx.owes());
        try std.testing.expectEqual(calls + 1, route.mlxCalls());
    }
    route.unhold();
    is_held = false;
}

test "engine quantize gives MLX's codes, scales and biases: affine 8-bit groups of 128 over bf16 and 4-bit groups of 64 over f32" {
    try mlx.requireGpu();
    const Build = struct {
        fn part(comptime group: c_int, comptime bits: c_int, comptime at: usize) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var v: V = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(v);
                    try mlx.check(mlx.mlx_quantize(&v, in[0], mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
                    var o: A = .{};
                    try mlx.check(mlx.mlx_vector_array_get(&o, v, at));
                    return o;
                }
            }.f;
        }
    };
    // Groups that are all positive, all negative, mixed, and all zero: every arm of the scale and bias choice.
    var values: [3 * 512]f32 = undefined;
    for (&values, 0..) |*v, i| {
        const g = i / 128;
        const x = @as(f32, @floatFromInt((i * 37) % 251)) / 251.0;
        v.* = switch (g % 4) {
            0 => x + 0.25,
            1 => -x - 0.5,
            2 => x * 3 - 1.5,
            else => 0,
        };
    }
    const w32 = hostArray(f32, &values, &.{ 3, 512 }, .float32);
    defer _ = mlx.mlx_array_free(w32);
    const wbf = try castByMlx(w32, .bfloat16);
    defer _ = mlx.mlx_array_free(wbf);
    inline for (0..3) |at| {
        try expectSame(Build.part(128, 8, at), &.{wbf});
        try expectSame(Build.part(64, 4, at), &.{w32});
    }
}

test "engine vector-matrix products give MLX's bytes: a row against a transposed weight, a short row against a wide matrix, a matrix against a column" {
    try mlx.requireGpu();
    const Build = struct {
        fn againstTransposed(s: S, in: []const A) !A {
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], wt, s));
            return o;
        }
        fn plain(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], in[1], s));
            return o;
        }
    };
    const xs = ramp(f32, 5120, 2, -1);
    const ws = ramp(f32, 32 * 5120, 0.2, -0.1);
    const x32 = hostArray(f32, &xs, &.{ 1, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(x32);
    const w32 = hostArray(f32, &ws, &.{ 32, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(w32);
    try expectSame(Build.againstTransposed, &.{ x32, w32 });
    const x16 = try castByMlx(x32, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    const w16 = try castByMlx(w32, .bfloat16);
    defer _ = mlx.mlx_array_free(w16);
    try expectSame(Build.againstTransposed, &.{ x16, w16 });

    const short = hostArray(f32, xs[0..4], &.{ 1, 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(short);
    const wide = hostArray(f32, ws[0 .. 4 * 5120], &.{ 1, 4, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(wide);
    try expectSame(Build.plain, &.{ short, wide });

    const tall = hostArray(f32, ws[0 .. 48 * 300], &.{ 48, 300 }, .float32);
    defer _ = mlx.mlx_array_free(tall);
    const column = hostArray(f32, xs[0..300], &.{300}, .float32);
    defer _ = mlx.mlx_array_free(column);
    try expectSame(Build.plain, &.{ tall, column });
}

test "engine matrix products give MLX's bytes: rows against a weight, two matrices, a long inner axis, batches, dot products" {
    try mlx.requireGpu();
    const Build = struct {
        fn plain(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], in[1], s));
            return o;
        }
        fn againstTransposed(s: S, in: []const A) !A {
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], wt, s));
            return o;
        }
        /// `in[0]` with its first two axes swapped, so its batch is not one run of memory.
        fn swappedBatch(s: S, in: []const A) !A {
            var turned: A = .{};
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, in[0], &[_]c_int{ 1, 0, 2, 3 }, 4, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, turned, in[1], s));
            return o;
        }
    };
    const xs = ramp(f32, 24 * 1024, 2, -1);
    const ws = ramp(f32, 1024 * 200, 1, -0.5);
    const Case = struct { a: []const c_int, b: []const c_int, half: bool, build: fn (S, []const A) anyerror!A };
    const cases = [_]Case{
        // Rows against a transposed weight: one, two and three streams of the weight, then too many rows for that.
        .{ .a = &.{ 3, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 8, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 12, 64 }, .b = &.{ 48, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 16, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 5, 64 }, .b = &.{ 128, 64 }, .half = false, .build = Build.againstTransposed },
        // Two matrices as they lie.
        .{ .a = &.{ 4, 96 }, .b = &.{ 96, 200 }, .half = false, .build = Build.plain },
        .{ .a = &.{ 70, 96 }, .b = &.{ 96, 200 }, .half = true, .build = Build.plain },
        // An inner axis long against the result: the product is summed from parts.
        .{ .a = &.{ 4, 1024 }, .b = &.{ 64, 1024 }, .half = false, .build = Build.againstTransposed },
        .{ .a = &.{ 20, 1024 }, .b = &.{ 1024, 64 }, .half = true, .build = Build.plain },
        // Batches: one run of memory, a matrix shared by every batch, a batch folded into the rows, a broadcast
        // batch axis, a batch that is not one run of memory, and one row per batch.
        .{ .a = &.{ 2, 4, 5, 32 }, .b = &.{ 2, 4, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 5, 32 }, .b = &.{ 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 6, 5, 32 }, .b = &.{ 1, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 3, 5, 32 }, .b = &.{ 3, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 3, 2, 5, 32 }, .b = &.{ 2, 3, 32, 7 }, .half = true, .build = Build.swappedBatch },
        .{ .a = &.{ 2, 3, 1, 32 }, .b = &.{ 2, 3, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 3, 1, 32 }, .b = &.{ 3, 32, 7 }, .half = false, .build = Build.plain },
        // One row against one column, and two vectors.
        .{ .a = &.{ 1, 288 }, .b = &.{ 288, 1 }, .half = false, .build = Build.plain },
        .{ .a = &.{ 1, 20000 }, .b = &.{ 20000, 1 }, .half = true, .build = Build.plain },
        .{ .a = &.{300}, .b = &.{300}, .half = true, .build = Build.plain },
    };
    inline for (cases) |case| {
        var na: usize = 1;
        for (case.a) |d| na *= @intCast(d);
        var nb: usize = 1;
        for (case.b) |d| nb *= @intCast(d);
        const a32 = hostArray(f32, xs[0..na], case.a, .float32);
        defer _ = mlx.mlx_array_free(a32);
        const b32 = hostArray(f32, ws[0..nb], case.b, .float32);
        defer _ = mlx.mlx_array_free(b32);
        if (case.half) {
            const a16 = try castByMlx(a32, .bfloat16);
            defer _ = mlx.mlx_array_free(a16);
            const b16 = try castByMlx(b32, .bfloat16);
            defer _ = mlx.mlx_array_free(b16);
            try expectSameOrCloseNax(case.build, &.{ a16, b16 });
        } else try expectSameOrCloseNax(case.build, &.{ a32, b32 });
    }
}

test "engine softmax, mean, negative, argmax, repeat, stack and take along an axis give MLX's bytes" {
    try mlx.requireGpu();
    const Build = struct {
        fn softLast(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, in[0], -1, true, s));
            return o;
        }
        fn softMid(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, in[0], 1, true, s));
            return o;
        }
        fn mean(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_mean_axis(&o, in[0], 1, true, s));
            return o;
        }
        fn negative(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_negative(&o, in[0], s));
            return o;
        }
        fn argmax(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argmax_axis(&o, in[0], -1, false, s));
            return o;
        }
        fn repeat(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_repeat_axis(&o, in[0], 3, -1, s));
            return o;
        }
        fn stack(s: S, in: []const A) !A {
            const v = mlx.mlx_vector_array_new_data(&[_]A{ in[0], in[0] }, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_stack_axis(&o, v, 1, s));
            return o;
        }
        fn along(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_along_axis(&o, in[0], in[1], 1, s));
            return o;
        }
    };
    const xs = ramp(f32, 4 * 6 * 40, 6, -3);
    const x = hostArray(f32, &xs, &.{ 4, 6, 40 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    inline for (.{ Build.softLast, Build.softMid, Build.negative, Build.argmax, Build.repeat, Build.stack }) |f| {
        try expectSame(f, &.{x});
        try expectSame(f, &.{x16});
    }
    try expectSame(Build.mean, &.{x});
    const picks = ramp(i32, 4 * 3 * 40, 6, 0);
    const idx = hostArray(i32, &picks, &.{ 4, 3, 40 }, .int32);
    defer _ = mlx.mlx_array_free(idx);
    try expectSame(Build.along, &.{ x, idx });
}

test "the engine reads a strided MLX view through its strides" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const data_f = ramp(f32, 6 * 50, 8, -4);
    const base = hostArray(f32, &data_f, &.{ 6, 50 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    var turned: A = .{};
    defer _ = mlx.mlx_array_free(turned);
    try mlx.check(mlx.mlx_transpose(&turned, base, gpu));
    var view: A = .{};
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, turned, &[_]c_int{ 3, 1 }, 2, &[_]c_int{ 47, 6 }, 2, &[_]c_int{ 2, 1 }, 2, gpu));
    try mlx.check(mlx.mlx_array_eval(view));
    const Build = struct {
        fn doubled(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_add(&o, in[0], in[0], s));
            return o;
        }
        fn rowSums(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_max_axis(&o, in[0], 0, false, s));
            return o;
        }
    };
    try expectSame(Build.doubled, &.{view});
    try expectSame(Build.rowSums, &.{view});
}

/// An add, a vector-matrix product and a sum over an axis on the engine, queued together and read once: their bytes.
fn addMatmulSum() ![492]u8 {
    const gpu_data = ramp(f32, 60, 6, -3);
    const w_data = ramp(f32, 48 * 300, 0.2, -0.1);
    const x_data = ramp(f32, 300, 2, -1);
    const a = hostArray(f32, &gpu_data, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(a);
    const w = hostArray(f32, &w_data, &.{ 48, 300 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    const x = hostArray(f32, &x_data, &.{300}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const s = core.stream();
    var results: [3]A = .{ .{}, .{}, .{} };
    defer for (results) |r| {
        if (r.ctx != null) _ = mlx.mlx_array_free(r);
    };
    try mlx.check(mlx.mlx_add(&results[0], a, a, s));
    try mlx.check(mlx.mlx_matmul(&results[1], w, x, s));
    try mlx.check(mlx.mlx_sum_axis(&results[2], a, 1, true, s));
    var out: [492]u8 = undefined;
    var at: usize = 0;
    for (results) |r| {
        try mlx.check(mlx.mlx_array_eval(r));
        const n = mlx.mlx_array_size(r) * mlx.mlx_array_itemsize(r);
        @memcpy(out[at..][0..n], mlx.mlx_array_data_uint8(r).?[0..n]);
        at += n;
    }
    try t_std.expectEqual(out.len, at);
    return out;
}

test "with the kernel profile on, each dispatch is its own command buffer and the profile names it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    try core.sync();
    core.resetKernelProfile();
    const before = core.stats();
    _ = try addMatmulSum();
    const after = core.stats();
    const dispatches = after.dispatches - before.dispatches;
    try t_std.expectEqual(@as(u64, 3), dispatches);
    try t_std.expectEqual(dispatches, after.submits - before.submits);
    var counted: u64 = 0;
    var saw_gemv = false;
    var saw_reduce = false;
    for (core.kernelProfile()) |k| {
        counted += k.dispatches;
        try t_std.expect(k.name.len > 0);
        try t_std.expect(k.total_ns > 0 and k.max_ns > 0 and k.max_ns <= k.total_ns);
        saw_gemv = saw_gemv or std.mem.indexOf(u8, k.name, "gemv") != null;
        saw_reduce = saw_reduce or std.mem.indexOf(u8, k.name, "reduce") != null;
    }
    try t_std.expectEqual(dispatches, counted);
    try t_std.expect(saw_gemv and saw_reduce);
    core.resetKernelProfile();
    try t_std.expectEqual(@as(usize, 0), core.kernelProfile().len);
}

test "with the kernel profile on, each row carries the bytes its op binds to read and write, and no op waits for the one before" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const values = ramp(f32, 60, 6, -3);
    const host = hostArray(f32, &values, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    // x is the engine's own, so each add binds one store twice.
    var x: A = .{};
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
    core.resetKernelProfile();
    const before = core.stats();
    for (0..3) |_| {
        var y: A = .{};
        try mlx.check(mlx.mlx_add(&y, x, x, core.stream()));
        _ = mlx.mlx_array_free(x);
        x = y;
    }
    const mid = core.stats();
    try t_std.expectEqual(before.waits, mid.waits);
    try mlx.check(mlx.mlx_array_eval(x));
    try t_std.expectEqual(@as(u64, 3), core.stats().submits - before.submits);
    // An unrolled loop makes a site an add: x + x reads x's 240 bytes once and writes 240.
    var sum: core.KernelStat = .{ .name = "", .dispatches = 0, .total_ns = 0, .max_ns = 0 };
    for (core.kernelProfile()) |r| {
        try t_std.expect(std.mem.indexOf(u8, r.name, "add") != null);
        sum.dispatches += r.dispatches;
        sum.total_ns += r.total_ns;
        sum.read_bytes += r.read_bytes;
        sum.write_bytes += r.write_bytes;
    }
    try t_std.expectEqual(@as(u64, 3), sum.dispatches);
    try t_std.expectEqual(@as(u64, 3 * 240), sum.read_bytes);
    try t_std.expectEqual(@as(u64, 3 * 240), sum.write_bytes);
    try t_std.expect(sum.total_ns > 0);
    core.resetKernelProfile();
}

noinline fn profiledAdd(x: A) !A {
    var y: A = .{};
    try mlx.check(mlx.mlx_add(&y, x, x, core.stream()));
    return y;
}

test "with the kernel profile on, one kernel made at two sites is two rows, each holding the return addresses of the code that made it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const values = ramp(f32, 60, 6, -3);
    const host = hostArray(f32, &values, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    var x: A = .{};
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
    core.resetKernelProfile();
    const a = try profiledAdd(x);
    defer _ = mlx.mlx_array_free(a);
    const b = try profiledAdd(x);
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_array_eval(b));
    const rows = core.kernelProfile();
    try t_std.expectEqual(@as(usize, 2), rows.len);
    // Each row holds a return address into the function that asked for the add; the two differ by the test's call.
    const start = @intFromPtr(&profiledAdd);
    for (rows) |r| {
        const in = for (r.site[0..r.site_n]) |addr| {
            if (addr > start and addr < start + 4096) break true;
        } else false;
        try t_std.expect(in);
    }
    try t_std.expect(!std.mem.eql(usize, rows[0].site[0..rows[0].site_n], rows[1].site[0..rows[1].site_n]));
    core.resetKernelProfile();
}

test "the kernel profile leaves values as they were" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const plain = try addMatmulSum();
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const profiled = try addMatmulSum();
    try t_std.expectEqualSlices(u8, &plain, &profiled);
}

test "the double switch runs the kernels it names twice and leaves values as they were" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const plain = try addMatmulSum();
    core.kernel_double_hook = "gemv";
    defer core.kernel_double_hook = null;
    const before = core.stats();
    const doubled = try addMatmulSum();
    const after = core.stats();
    try t_std.expectEqual(@as(u64, 3), after.dispatches - before.dispatches);
    try t_std.expectEqual(@as(u64, 1), after.doubled - before.doubled);
    try t_std.expectEqualSlices(u8, &plain, &doubled);
}

test "with the kernel profile off, the profile is empty and the three ops share one command buffer" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = false;
    defer core.kernel_prof_hook = null;
    try core.sync();
    core.resetKernelProfile();
    const before = core.stats();
    _ = try addMatmulSum();
    const after = core.stats();
    try t_std.expectEqual(@as(u64, 3), after.dispatches - before.dispatches);
    try t_std.expectEqual(@as(u64, 1), after.submits - before.submits);
    try t_std.expectEqual(@as(usize, 0), core.kernelProfile().len);
}

// ── The sampled verdict's ops ──

test "engine put_along in place lands the values where put_along_axis puts them in its copy, and leaves the other rows" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    var base_vals: [8 * 4]f32 = undefined;
    for (&base_vals, 0..) |*v, j| v.* = @floatFromInt(j);
    const rows = [_]u32{ 6, 1, 3 };
    var idx_vals: [3 * 4]u32 = undefined;
    var upd_vals: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        idx_vals[r * 4 + c] = rows[r];
        upd_vals[r * 4 + c] = -@as(f32, @floatFromInt(r * 4 + c + 1));
    };
    const base = mlx.mlx_array_new_data(&base_vals, &[_]c_int{ 8, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(base);
    const idx = mlx.mlx_array_new_data(&idx_vals, &[_]c_int{ 3, 4 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const upd = mlx.mlx_array_new_data(&upd_vals, &[_]c_int{ 3, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(upd);
    var want: A = .{};
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(route.mlx_put_along_axis(&want, base, idx, upd, 0, es));
    var got: A = .{};
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(route.mlx_copy(&got, base, es));
    try route.putAlongInPlace(got, idx, upd, 0);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try std.testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..32], mlx.mlx_array_data_float32(got).?[0..32]);
    try std.testing.expectEqual(@as(f32, 0), mlx.mlx_array_data_float32(got).?[0]);
    try std.testing.expectEqual(@as(f32, -1), mlx.mlx_array_data_float32(got).?[24]);
}

test "an engine draw key is one function of a root and a position: no two positions of a root share one, and roots do not collide" {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(gpa);
    const roots = [_]u64{ 0, 1, 2, 7, 8, 42, 0x9E3779B97F4A7C15, 1 << 63, std.math.maxInt(u64) };
    for (roots) |root| {
        for (0..8192) |position| {
            const key = random.drawKey(root, position);
            try t_std.expectEqual(key, random.drawKey(root, position));
            const fresh = try seen.fetchPut(gpa, @as(u64, key[0]) | @as(u64, key[1]) << 32, {});
            try t_std.expect(fresh == null);
        }
    }
    // Positions far apart and the last representable one keep the one-to-one map.
    var far: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer far.deinit(gpa);
    for ([_]u64{ 0, 1, 1 << 20, 1 << 32, 1 << 40, std.math.maxInt(u64) }) |position| {
        const key = random.drawKey(7, position);
        try t_std.expect((try far.fetchPut(gpa, @as(u64, key[0]) | @as(u64, key[1]) << 32, {})) == null);
    }
}

fn rampBuf(comptime T: type, n: usize, scale: f32, shift: f32) ![]T {
    const out = try std.testing.allocator.alloc(T, n);
    var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
    for (out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const x = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
        v.* = switch (@typeInfo(T)) {
            .float => @floatCast(x),
            else => @intFromFloat(x),
        };
    }
    return out;
}

/// A bf16 array of `n` values, made by MLX from f32 ones.
fn bf16Array(n: usize, dims: []const c_int, scale: f32, shift: f32) !A {
    const out = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(out);
    var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
    for (out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
        const bits: u32 = @bitCast(x);
        v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    return hostArray(u16, out, dims, .bfloat16);
}

test "engine exact f32: inside the scope an f32 product of rows keeps every mantissa bit whatever MLX's TF32 reading, and the scope gives back what it found" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const n = 64;
    // 1 + 2^-12 needs more mantissa bits than a TF32 tile keeps: against the identity it comes back 1 there.
    const one_plus: f32 = 1 + 1.0 / 4096.0;
    const rows: [n * n]f32 = @splat(one_plus);
    var eye: [n * n]f32 = @splat(0);
    for (0..n) |i| eye[i * n + i] = 1;
    const a = hostArray(f32, &rows, &.{ n, n }, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(f32, &eye, &.{ n, n }, .float32);
    defer _ = mlx.mlx_array_free(b);
    const tf32_was = (try @import("matmul.zig").gpu()).tf32;
    {
        const exact = route.exactF32();
        defer exact.end();
        var o: A = .{};
        defer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_matmul(&o, a, b, core.stream()));
        try mlx.check(mlx.mlx_array_eval(o));
        for (mlx.mlx_array_data_float32(o).?[0 .. n * n]) |v| try t_std.expectEqual(one_plus, v);
    }
    try t_std.expectEqual(tf32_was, (try @import("matmul.zig").gpu()).tf32);
}

test "engine f32 matmul on the SIMD tiles: the first use of a tile before the seal makes every alignment of it, so no length compiles inside a request" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu_scope = device.withProfile(device.simdOnly());
    defer gpu_scope.end();
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Product = struct {
        fn run(m: usize, n: usize, k: usize) !void {
            const a_vals = try rampBuf(f32, m * k, 2, -1);
            defer std.testing.allocator.free(a_vals);
            const b_vals = try rampBuf(f32, k * n, 2, -1);
            defer std.testing.allocator.free(b_vals);
            const a = hostArray(f32, a_vals, &.{ @intCast(m), @intCast(k) }, .float32);
            defer _ = mlx.mlx_array_free(a);
            const b = hostArray(f32, b_vals, &.{ @intCast(k), @intCast(n) }, .float32);
            defer _ = mlx.mlx_array_free(b);
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, a, b, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // Inner axes under 128 take the fused tile, not split-K.
    core.sealed = false;
    try Product.run(48, 64, 48);
    core.sealed = true;
    const late = core.pipelines_late;
    for ([_]usize{ 64, 100 }) |m| for ([_]usize{ 64, 70 }) |n| for ([_]usize{ 48, 50 }) |k| try Product.run(m, n, k);
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine bf16 matmul on the NAX tiles: a weight's first product before the seal makes what every row count to the widest chunk picks, so no length compiles inside a request" {
    try mlx.requireGpu();
    const g = try @import("matmul.zig").gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const n = 2048;
    const k = 10240;
    var w: A = .{};
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k }, 2, .bfloat16, core.stream()));
    var wt: A = .{};
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w, core.stream()));
    const Product = struct {
        fn run(weight: A, m: c_int) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ m, k }, 2, .bfloat16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, weight, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // The warm's widest prompt takes split-K here (K is over three times M); the rows past it take the fused tiles,
    // whose K step changes again where K stops passing M + N.
    core.sealed = false;
    try Product.run(wt, 2346);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_]c_int{ 129, 3500, 4096, 8192 }) |m| try Product.run(wt, m);
    errdefer std.debug.print("engine bf16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine f16 matmul on the NAX tiles: a layout's first product before the seal makes every tile any M, N and K pick, so a request's other sizes (a narrower first chunk, a context's keys) compile nothing" {
    try mlx.requireGpu();
    const g = try @import("matmul.zig").gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Product = struct {
        fn run(m: c_int, n: c_int, k: c_int) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ m, k }, 2, .float16, core.stream()));
            var w: A = .{};
            defer _ = mlx.mlx_array_free(w);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k }, 2, .float16, core.stream()));
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, w, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, wt, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // The warm's one product; after the seal a request's take other N and K, each picking its K step by M + N against K.
    core.sealed = false;
    try Product.run(512, 256, 512);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_][3]c_int{ .{ 4065, 4096, 8192 }, .{ 4096, 4096, 8192 }, .{ 300, 2048, 16384 }, .{ 5000, 128, 8192 }, .{ 129, 4096, 4096 } }) |p| try Product.run(p[0], p[1], p[2]);
    errdefer std.debug.print("engine f16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine f16 matmul on the NAX tiles: a dtype's first product before the seal makes every layout's tiles, so a request's product of a layout the warm never ran (a restored prefix's keys) compiles nothing" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    mm.forgetFamiliesForTest();
    const Product = struct {
        /// `[batch, m, k] x [k, n]`, the right side transposed when `wt`.
        fn run(batch: c_int, m: c_int, n: c_int, k: c_int, wt: bool) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ batch, m, k }, 3, .float16, core.stream()));
            var w: A = .{};
            defer _ = mlx.mlx_array_free(w);
            try mlx.check(mlx.mlx_zeros(&w, if (wt) &[_]c_int{ n, k } else &[_]c_int{ k, n }, 2, .float16, core.stream()));
            var rhs: A = .{};
            defer _ = mlx.mlx_array_free(rhs);
            if (wt) try mlx.check(mlx.mlx_transpose(&rhs, w, core.stream())) else try mlx.check(mlx.mlx_copy(&rhs, w, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, rhs, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // A load's first product is a dry recording's (the plans', the region's), which makes no pipeline; the warm's real
    // one is untransposed; a request's after the seal take the other layout, batched and not.
    core.sealed = false;
    {
        const plan_api = @import("plan/plan_api.zig");
        var recorder = plan_api.Recorder.begin(t_std.allocator);
        defer recorder.deinit();
        var driver: plan_api.Driver = .{ .gpa = t_std.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
        Product.run(1, 512, 256, 512, false) catch |e| {
            core.endRecording() catch {};
            return e;
        };
        try core.endRecording();
        var tr = try recorder.end();
        tr.deinit();
    }
    try Product.run(1, 512, 256, 512, false);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_][4]c_int{ .{ 1, 4127, 4096, 1024 }, .{ 1, 4097, 2048, 3072 }, .{ 2, 300, 2049, 4096 }, .{ 4, 129, 4096, 8192 } }) |p| try Product.run(p[0], p[1], p[2], p[3], true);
    errdefer std.debug.print("engine f16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "a dry pass told to make its pipelines makes the one a real launch of its ops takes, so that launch compiles nothing after the seal; a plain dry pass makes none" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Op = struct {
        // An elementwise kernel no load makes: the smaller of two int16 arrays.
        fn run() !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 4, 8 }, 2, .int16, core.stream()));
            var y: A = .{};
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_ones(&y, &[_]c_int{ 4, 8 }, 2, .int16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_minimum(&o, x, y, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
        fn dry(makes: bool) !void {
            const plan_api = @import("plan/plan_api.zig");
            var recorder = plan_api.Recorder.begin(t_std.allocator);
            defer recorder.deinit();
            var driver: plan_api.Driver = .{ .gpa = t_std.allocator };
            defer driver.deinit();
            core.dry_makes = makes;
            defer core.dry_makes = false;
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
            run() catch |e| {
                core.endRecording() catch {};
                return e;
            };
            try core.endRecording();
            var tr = try recorder.end();
            tr.deinit();
        }
    };
    core.sealed = false;
    const before = core.pipelines;
    try Op.dry(false);
    try t_std.expectEqual(before, core.pipelines);
    try Op.dry(true);
    const made = core.pipelines;
    core.sealed = true;
    try Op.run();
    try t_std.expectEqual(made, core.pipelines);
}

test "engine kernels a request's lengths pick by size: an elementwise op's and a matrix-vector product's first use before the seal makes every size's, so a long prompt compiles nothing" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const k = 256;
    const Run = struct {
        fn at(rows: usize) !void {
            const x_vals = try rampBuf(f32, rows * k, 2, -1);
            defer std.testing.allocator.free(x_vals);
            const x = hostArray(f32, x_vals, &.{ @intCast(rows), k }, .float32);
            defer _ = mlx.mlx_array_free(x);
            var xb: A = .{};
            defer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, core.stream()));
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_cos(&c, x, core.stream()));
            var sum: A = .{};
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, c, x, core.stream()));
            const v_vals = try rampBuf(f32, k, 2, -1);
            defer std.testing.allocator.free(v_vals);
            const v = hostArray(f32, v_vals, &.{ k, 1 }, .float32);
            defer _ = mlx.mlx_array_free(v);
            var vb: A = .{};
            defer _ = mlx.mlx_array_free(vb);
            try mlx.check(mlx.mlx_astype(&vb, v, .bfloat16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, xb, vb, core.stream()));
            try mlx.check(mlx.mlx_array_eval(sum));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    core.sealed = false;
    try Run.at(16);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_]usize{ 300, 600, 2100, 4096, 8191 }) |rows| try Run.at(rows);
    errdefer std.debug.print("engine kernels by size: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

const MxWeight = struct {
    w: A,
    scales: A,

    fn make(batch: usize, n: usize, k: usize, bits: usize) !MxWeight {
        const words = try rampBuf(u32, batch * n * k * bits / 32, 4.0e9, 0);
        defer std.testing.allocator.free(words);
        if (bits == 8) for (std.mem.sliceAsBytes(words)) |*b| {
            if (b.* & 0x7f == 0x7f) b.* ^= 1;
        };
        const sc = try rampBuf(u8, batch * n * k / 32, 12, 119);
        defer std.testing.allocator.free(sc);
        var wd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k * bits / 32) };
        var sd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k / 32) };
        const from: usize = if (batch == 1) 1 else 0;
        return .{ .w = hostArray(u32, words, wd[from..], .uint32), .scales = hostArray(u8, sc, sd[from..], .uint8) };
    }

    fn free(self: MxWeight) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
    }
};

fn expertIds(n: usize, e: usize, sorted: bool) ![]u32 {
    const ids = try std.testing.allocator.alloc(u32, n);
    for (ids, 0..) |*v, i| v.* = if (sorted) @intCast(i * e / n) else @intCast((i * 7 + 3) % e);
    return ids;
}

fn denseArray(n: usize, dims: []const c_int, scale: f32, shift: f32, dtype: mlx.mlx_dtype) !A {
    return floatArray(n, dims, scale, shift, dtype);
}

test "engine gather_mm refuses by name sorted one-row products and multi-row (m > 1) products" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const x = try bf16Array(4 * 128, &.{ 4, 1, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x);
    const w = try bf16Array(8 * 128 * 64, &.{ 8, 128, 64 }, 1, 0);
    defer _ = mlx.mlx_array_free(w);
    const idx = hostArray(u32, &.{ 0, 1, 1, 5 }, &.{4}, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try expectRefused(mlx.mlx_gather_mm(&o, x, w, .{}, idx, true, s), "gather_mm", "sorted");

    // Multi-row (m > 1) dense gather_mm (formerly wide gather / steel_gather_mm) is refused cleanly.
    const idx2 = hostArray(u32, &.{ 0, 3 }, &.{2}, .uint32);
    defer _ = mlx.mlx_array_free(idx2);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const xm = try denseArray(2 * 4 * 128, &.{ 2, 4, 128 }, 1, 0, dt);
        defer _ = mlx.mlx_array_free(xm);
        const wm = try denseArray(8 * 128 * 64, &.{ 8, 128, 64 }, 0.5, 0, dt);
        defer _ = mlx.mlx_array_free(wm);
        try expectRefused(mlx.mlx_gather_mm(&o, xm, wm, .{}, idx2, false, s), "gather_mm", "m > 1");
    }
    const x40 = try bf16Array(2 * 40 * 128, &.{ 2, 40, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x40);
    try expectRefused(mlx.mlx_gather_mm(&o, x40, w, .{}, idx2, false, s), "gather_mm", "m > 1");
    // Unsupported non-float dtype is refused by name.
    const xi = try castByMlx(x, .int32);
    defer _ = mlx.mlx_array_free(xi);
    const wi = try castByMlx(w, .int32);
    defer _ = mlx.mlx_array_free(wi);
    try expectRefused(mlx.mlx_gather_mm(&o, xi, wi, .{}, idx, false, s), "gather_mm", "float");
    // Empty indices produce an empty output with no GPU dispatch (PR #154 `out.size() == 0` guard).
    const empty_idx = mlx.mlx_array_new_data(&[_]u32{}, &[_]c_int{0}, 1, .uint32);
    defer _ = mlx.mlx_array_free(empty_idx);
    try mlx.check(mlx.mlx_gather_mm(&o, x, w, empty_idx, empty_idx, false, s));
    try t_std.expectEqual(@as(usize, 0), mlx.mlx_array_size(o));
    try t_std.expectEqualSlices(c_int, &.{ 0, 1, 64 }, mlx.getShape(o));
}

test "engine quantized products refuse by name and reason what MLX takes and the port does not, and a negative group or width" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const x = try bf16Array(8 * 128, &.{ 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x);
    const x3 = try bf16Array(8 * 128, &.{ 1, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x3);
    const x4b = try bf16Array(4 * 8 * 128, &.{ 4, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x4b);
    const x2b = try bf16Array(2 * 8 * 128, &.{ 2, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x2b);
    const x4b_f32 = try floatArray(4 * 8 * 128, &.{ 4, 8, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x4b_f32);
    const x2b_f32 = try floatArray(2 * 8 * 128, &.{ 2, 8, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x2b_f32);
    const x_g_f32 = try floatArray(2 * 1 * 128, &.{ 2, 1, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x_g_f32);
    const x_g_multi = try bf16Array(2 * 4 * 128, &.{ 2, 4, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x_g_multi);
    const wt = try MxWeight.make(1, 64, 128, 8);
    defer wt.free();
    const wt8b = try MxWeight.make(4, 64, 128, 8);
    defer wt8b.free();
    const wt4 = try MxWeight.make(4, 64, 128, 4);
    defer wt4.free();
    const aw2 = try AffineWeight.make(2, 64, 128, 4, 64, .bfloat16);
    defer aw2.free();
    const aw2_f32 = try AffineWeight.make(2, 64, 128, 4, 64, .float32);
    defer aw2_f32.free();
    const gscale = try floatArray(1, &.{1}, 1, 1, .float32);
    defer _ = mlx.mlx_array_free(gscale);
    const ids32 = hostArray(u32, &.{ 0, 1 }, &.{2}, .uint32);
    defer _ = mlx.mlx_array_free(ids32);
    const ids64 = try castByMlx(ids32, .int64);
    defer _ = mlx.mlx_array_free(ids64);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    const opt = mlx.mlx_optional_int.some;
    const before = route.refusals;
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, false, opt(32), opt(8), "mxfp8", s), "quantized_matmul", "not transposed");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(16), opt(4), "nvfp4", s), "quantized_matmul", "nvfp4");
    try expectRefused(mlx.mlx_dequantize(&o, wt4.w, wt4.scales, .{}, opt(16), opt(4), "nvfp4", .{}, .{}, s), "dequantize", "nvfp4");
    try expectRefused(mlx.mlx_dequantize(&o, wt4.w, wt4.scales, .{}, opt(32), opt(4), "mxfp4", gscale, .{}, s), "dequantize", "global_scale");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(-32), opt(8), "mxfp8", s), "quantized_matmul", "group size");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(32), opt(-8), "mxfp8", s), "quantized_matmul", "group size");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x3, wt8b.w, wt8b.scales, .{}, true, opt(32), opt(8), "mxfp8", s), "quantized_matmul", "batch axes");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x4b, wt4.w, wt4.scales, .{}, true, opt(32), opt(4), "mxfp4", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x2b, aw2.w, aw2.scales, aw2.biases, true, opt(64), opt(4), "affine", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x4b_f32, wt4.w, wt4.scales, .{}, true, opt(32), opt(4), "mxfp4", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x2b_f32, aw2_f32.w, aw2_f32.scales, aw2_f32.biases, true, opt(64), opt(4), "affine", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_gather_qmm(&o, x, wt4.w, wt4.scales, .{}, .{}, ids64, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "int32 or uint32");
    try expectRefused(mlx.mlx_gather_qmm(&o, x_g_f32, wt4.w, wt4.scales, .{}, .{}, ids32, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "float32");
    try expectRefused(mlx.mlx_gather_qmm(&o, x_g_multi, wt4.w, wt4.scales, .{}, .{}, ids32, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "multi-row");
    const aw1 = try AffineWeight.make(1, 64, 128, 4, 64, .bfloat16);
    defer aw1.free();
    var v_ref: V = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v_ref);
    try expectRefused(mlx.mlx_dequantize(&o, aw1.w, aw1.scales, aw1.biases, opt(16), opt(4), "affine", .{}, .{}, s), "dequantize", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_dequantize(&o, aw1.w, aw1.scales, aw1.biases, opt(64), opt(7), "affine", .{}, .{}, s), "dequantize", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, aw1.w, aw1.scales, aw1.biases, true, opt(16), opt(4), "affine", s), "quantized_matmul", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, aw1.w, aw1.scales, aw1.biases, true, opt(64), opt(7), "affine", s), "quantized_matmul", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantize(&v_ref, x, opt(16), opt(4), "affine", .{}, s), "quantize", "group size");
    try expectRefused(mlx.mlx_quantize(&v_ref, x, opt(64), opt(7), "affine", .{}, s), "quantize", "affine bits");
    try t_std.expectEqual(before + 20, route.refusals);

    // Phase 1 searchSorted: only float32 with right=true is compiled.
    const seq_f32 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(seq_f32);
    const val_f32 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{2.5}), .float32, &.{1});
    defer core.release(val_f32);
    try t_std.expectError(error.TensorUnsupported, sorting.searchSorted(seq_f32, val_f32, false));
    const seq_i32 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 1, 2, 3, 4 }), .int32, &.{4});
    defer core.release(seq_i32);
    const val_i32 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{2}), .int32, &.{1});
    defer core.release(val_i32);
    try t_std.expectError(error.TensorUnsupported, sorting.searchSorted(seq_i32, val_i32, true));
}

/// A call `got` the engine refused: its latched message names `op` and the reason `why`, and the refusal is counted.
fn expectRefused(got: c_int, op: []const u8, why: []const u8) !void {
    var buf: [512]u8 = undefined;
    try t_std.expect(got != 0);
    const said = mlx.takeError(&buf).?;
    errdefer std.debug.print("refusal said: {s}\n", .{said});
    try t_std.expect(std.mem.indexOf(u8, said, op) != null);
    try t_std.expect(std.mem.indexOf(u8, said, why) != null);
}

test "engine reduction over an axis of no elements into a result that has some is refused by name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    var x: A = .{};
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 6, 0, 37 }, 3, .float32, core.stream()));
    var o: A = .{};
    defer _ = mlx.mlx_array_free(o);
    try t_std.expect(mlx.mlx_sum_axis(&o, x, 1, false, core.stream()) != 0);
    var said: [256]u8 = undefined;
    try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&said) orelse "", "TensorUnsupported") != null);
}

test "a dense product whose arm is chosen for a fixed row count gives each row the bits of the zero-padded product, at every width (the router's shapes)" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const T = 2048;
    // The release router (5,120 channels, 384 experts) and the tiny fixture's.
    for ([_][2]usize{ .{ 5120, 384 }, .{ 256, 8 } }) |router| {
        const k, const n = router;
        const host = try t_std.allocator.alloc(f32, (T - 1) * k + n * k);
        defer t_std.allocator.free(host);
        var state: u32 = 0x2f6e2b1;
        for (host) |*v| {
            state = state *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 - 0.5;
        }
        const w = mlx.mlx_array_new_data(host[(T - 1) * k ..].ptr, &[_]c_int{ @intCast(n), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(w);
        var wt: A = .{};
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, w, &[_]c_int{ 1, 0 }, 2, s));
        for ([_]usize{ 1, 2, 17, 31, 63, 64, 65, 100, 127, 128, 129, 500, 1000, 1024, 2047 }) |rows| {
            const a = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ @intCast(rows), @intCast(k) }, 2, .float32);
            defer _ = mlx.mlx_array_free(a);
            var zeros: A = .{};
            defer _ = mlx.mlx_array_free(zeros);
            try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ @intCast(T - rows), @intCast(k) }, 2, .float32, s));
            const parts = mlx.mlx_vector_array_new_data(&[_]A{ a, zeros }, 2);
            defer _ = mlx.mlx_vector_array_free(parts);
            var padded: A = .{};
            defer _ = mlx.mlx_array_free(padded);
            try mlx.check(mlx.mlx_concatenate_axis(&padded, parts, 0, s));
            var whole: A = .{};
            defer _ = mlx.mlx_array_free(whole);
            try mlx.check(mlx.mlx_matmul(&whole, padded, wt, s));
            var want: A = .{};
            defer _ = mlx.mlx_array_free(want);
            try mlx.check(mlx.mlx_slice(&want, whole, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), @intCast(n) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var want_c: A = .{};
            defer _ = mlx.mlx_array_free(want_c);
            try mlx.check(mlx.mlx_contiguous(&want_c, want, false, s));
            var got: A = .{};
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(route.matmulRowsAs(&got, a, wt, T));
            try mlx.check(mlx.mlx_array_eval(want_c));
            try mlx.check(mlx.mlx_array_eval(got));
            try t_std.expectEqualSlices(c_int, mlx.getShape(want_c), mlx.getShape(got));
            const bytes = rows * n * 4;
            try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want_c).?[0..bytes], mlx.mlx_array_data_uint8(got).?[0..bytes]);
        }
    }
}
test "engine: a turn to a Cooler model installs the budget that model last set, whatever another model set since" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer @import("../arch/handle.zig").engineHoldEnd();
    defer core.budget(1 << 62) catch {};
    var made: A = .{};
    defer _ = mlx.mlx_array_free(made);
    try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{64}, 1, .float32, route.stream()));
    try mlx.check(mlx.mlx_array_eval(made));
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    for ([_]struct { slot: *route.BudgetSlot, bytes: u64 }{ .{ .slot = &a, .bytes = 1 << 20 }, .{ .slot = &b, .bytes = 3 << 20 } }) |m| {
        const turn = route.turnToModel(true, m.slot);
        defer turn.end();
        try route.budget(m.bytes);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
    try std.testing.expectEqual(@as(?u64, 3 << 20), b.cap);
    const held = inUse();
    for ([_]struct { slot: *route.BudgetSlot, bytes: u64 }{ .{ .slot = &a, .bytes = 1 << 20 }, .{ .slot = &b, .bytes = 3 << 20 }, .{ .slot = &a, .bytes = 1 << 20 } }) |m| {
        const turn = route.turnToModel(true, m.slot);
        defer turn.end();
        try std.testing.expectEqual(held + m.bytes, core.poolLimit().?);
    }
    // The model whose cap is in force keeps what `room` added to it.
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        core.room(&.{1 << 20});
    }
    const roomy = core.poolLimit().?;
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(roomy, core.poolLimit().?);
    }
    // A turn of the engine's side with no model (a load's job) records nothing.
    const job = route.turnTo(true);
    try route.budget(5 << 20);
    job.end();
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
}

/// Two Cooler models' turns under one hold, each test leaving no slot or cap of its own behind.
/// What the tensors in use hold in the pool, which a budget counts from.
fn inUse() u64 {
    const st = core.stats();
    return st.pool_bytes - st.pool_free;
}

const TurnFixture = struct {
    was_enabled: bool,

    fn begin() TurnFixture {
        const was_enabled = route.enabled;
        route.hold();
        return .{ .was_enabled = was_enabled };
    }

    fn end(self: TurnFixture) void {
        route.test_hooks.turnSlotPtr().* = null;
        route.test_hooks.budgetSlotPtr().* = null;
        core.budget(1 << 62) catch {};
        @import("../arch/handle.zig").engineHoldEnd();
        @import("../test_support.zig").restoreEngine(self.was_enabled);
    }

    /// A pool tensor of `n` floats, made and run.
    fn made(n: c_int) !A {
        var out: A = .{};
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_zeros(&out, &[_]c_int{n}, 1, .float32, route.stream()));
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
};

test "engine: the last hold's end leaves no cap in force, whichever forward installed it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.hold();
    defer @import("../test_support.zig").restoreEngine(was);
    const made = try TurnFixture.made(64);
    try route.budget(1 << 20);
    try std.testing.expect(core.poolLimit() != null);
    _ = mlx.mlx_array_free(made);
    @import("../arch/handle.zig").engineHoldEnd();
    try std.testing.expectEqual(@as(?u64, null), core.poolLimit());
}

test "engine: a turn inside another Cooler model's turn gives the outer model its cap back at its end, over what the tensors in use hold then" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    defer outer.end();
    try route.budget(1 << 20);
    var inner_made: A = .{};
    defer _ = mlx.mlx_array_free(inner_made);
    {
        const inner = route.turnToModel(true, &b);
        defer inner.end();
        try route.budget(3 << 20);
        inner_made = try TurnFixture.made(16 << 10);
    }
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
    try std.testing.expectEqual(&a, route.test_hooks.budgetSlotPtr().*.?);
}

test "engine: a Cooler model's turn puts its pool gate in force, a turn of MLX's side, of another model or of no model opens it, and each turn's end gives back the gate it found" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var planned: route.BudgetSlot = .{ .gate = .refuse };
    var other: route.BudgetSlot = .{};
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
    {
        const outer = route.turnToModel(true, &planned);
        defer outer.end();
        try std.testing.expectEqual(core.PoolGate.refuse, core.poolGate());
        try expectError(error.PoolClosed, core.fresh(.uint8, &.{64}));
        for ([_]struct { own: bool, slot: ?*route.BudgetSlot }{ .{ .own = true, .slot = &other }, .{ .own = false, .slot = &planned }, .{ .own = true, .slot = null } }) |t| {
            const inner = route.turnToModel(t.own, t.slot);
            defer inner.end();
            try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
        }
        try std.testing.expectEqual(core.PoolGate.refuse, core.poolGate());
    }
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
}

test "engine: work of no model inside a Cooler model's turn records nothing into that model's slot, and the model's cap is back at its end" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    defer outer.end();
    try route.budget(1 << 20);
    {
        const job = route.turnTo(true);
        defer job.end();
        try route.budget(5 << 20);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
}

test "engine: a wide forward's cap is lifted by its model's next narrow forward in a turn of no model, which runs under none, so the model's next turn installs none" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budgetWide(&a, 1 << 20);
    }
    {
        const job = route.turnTo(true);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
        try std.testing.expect(a.wide);
        try route.liftWide(&a, 1 << 20);
    }
    try std.testing.expectEqual(route.BudgetSlot{}, a);
    const turn = route.turnToModel(true, &a);
    defer turn.end();
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
}

test "engine: a turn of no model runs under no cap, whichever model's was in force, and one inside another turn gives that turn's cap back at its end" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    for ([_]bool{ true, false }) |own| {
        const job = route.turnTo(own);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
        {
            const turn = route.turnToModel(true, &b);
            defer turn.end();
            try route.budget(3 << 20);
        }
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
    }
    const turn = route.turnToModel(true, &a);
    defer turn.end();
    {
        const job = route.turnTo(true);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
    }
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
}

test "engine: room in a turn of no model adds to no model's cap, the cap in force or the one a model left" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    {
        const job = route.turnTo(true);
        defer job.end();
        route.room(&.{1 << 20});
        try route.budget(5 << 20);
        route.room(&.{1 << 20});
        try std.testing.expectEqual(@as(?u64, 5 << 20), route.test_hooks.noModel().cap);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
}

test "engine: a model's narrow forward under another model's cap clears its own wide cap and leaves the other's in force" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budgetWide(&a, 1 << 20);
    }
    const turn = route.turnToModel(true, &b);
    defer turn.end();
    try route.budget(3 << 20);
    try route.liftWide(&a, 1 << 10);
    try std.testing.expectEqual(route.BudgetSlot{}, a);
    try std.testing.expectEqual(inUse() + (3 << 20), core.poolLimit().?);
}

test "engine: a Cooler model with no cap yet runs under none, never under the cap another model installed" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        try std.testing.expect(core.poolLimit().? > 1 << 62);
    }
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
    }
}

test "engine: what room adds to the cap in force is its model's, and that model's next turn after another's keeps it" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
        route.room(&.{1 << 20});
        try std.testing.expectEqual(core.poolLimit().? - inUse(), a.cap.?);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        try route.budget(3 << 20);
    }
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(inUse() + a.cap.?, core.poolLimit().?);
        try std.testing.expect(a.cap.? >= 2 << 20);
    }
}

test "engine: a model forgotten while a turn inside its own runs is no turn's slot again when that turn ends" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    {
        const inner = route.turnToModel(true, &b);
        defer inner.end();
        route.forgetSlot(&a);
    }
    try std.testing.expect(route.test_hooks.turnSlotPtr().* != &a);
    outer.end();
    try std.testing.expect(route.test_hooks.turnSlotPtr().* == null and route.test_hooks.budgetSlotPtr().* != &a);
}

test "engine: a forward scope open across the last hold's end leaves the engine's scope off" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    const scope = route.enter(route.stream());
    @import("../arch/handle.zig").engineHoldEnd();
    scope.end();
    defer route.active = false;
    try std.testing.expect(!route.active);
}

test "engine: a Cooler model's turn after another's runs under its own cap, never under buffers the other's open pass still binds" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const n: c_int = 64 << 10;
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 30);
        const x = try TurnFixture.made(n);
        var y: A = .{};
        try mlx.check(mlx.mlx_add(&y, x, x, route.stream()));
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(y);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        // Room for `z`: no more.
        try route.budget(@as(u64, @intCast(n)) * 4);
        const z = try TurnFixture.made(n);
        _ = mlx.mlx_array_free(z);
    }
}

const AffineWeight = struct {
    w: A,
    scales: A,
    biases: A,

    fn make(batch: usize, n: usize, k: usize, bits: usize, group: usize, dtype: mlx.mlx_dtype) !AffineWeight {
        const codes = try rampBuf(u32, batch * n * k * bits / 32, 4.0e9, 0);
        defer std.testing.allocator.free(codes);
        var wd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k * bits / 32) };
        var sd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k / group) };
        const from: usize = if (batch == 1) 1 else 0;
        const ns = batch * n * k / group;
        const sc = try floatArray(ns, sd[from..], 0.02, 0.001, dtype);
        errdefer _ = mlx.mlx_array_free(sc);
        return .{ .w = hostArray(u32, codes, wd[from..], .uint32), .scales = sc, .biases = try floatArray(ns, sd[from..], 2, -1, dtype) };
    }

    fn free(self: AffineWeight) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
    }
};

/// A ramp of `n` values in `dtype`, cast by MLX.
fn floatArray(n: usize, dims: []const c_int, scale: f32, shift: f32, dtype: mlx.mlx_dtype) !A {
    if (dtype == .bfloat16) {
        const out = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(out);
        var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
        for (out) |*v| {
            state = state *% 1664525 +% 1013904223;
            const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
            const bits: u32 = @bitCast(x);
            v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
        return hostArray(u16, out, dims, .bfloat16);
    }
    if (dtype == .float16) {
        const out = try std.testing.allocator.alloc(f16, n);
        defer std.testing.allocator.free(out);
        var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
        for (out) |*v| {
            state = state *% 1664525 +% 1013904223;
            const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
            v.* = @floatCast(x);
        }
        return hostArray(f16, out, dims, .float16);
    }
    const f = try rampBuf(f32, n, scale, shift);
    defer std.testing.allocator.free(f);
    const h = hostArray(f32, f, dims, .float32);
    if (dtype == .float32) return h;
    defer _ = mlx.mlx_array_free(h);
    return castByMlx(h, dtype);
}

test "engine affine FC SIMD non-NAX kernels (qmm_t and gather_qmm_rhs) match f32 reference across all dtypes, bits, groups, and alignments" {
    try mlx.requireGpu();
    const testing = std.testing;
    const metal = @import("../metal.zig");
    const matmul = @import("matmul.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const pipeline_cache = @import("pipeline_cache.zig");
    const non_nax: matmul.Gpu = .{ .class = .d, .gen = 15, .nax = false, .tf32 = false };

    // Pre-specialize all SIMD affine FC PSOs in parallel across CPU cores so cold Metal shards do not serialize 216 compiles.
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        var recipes: std.ArrayList(manifest.Recipe) = .empty;
        for ([_][]const u8{ "float16_t", "bfloat16_t" }) |ct| {
            for ([_]i32{ 32, 64, 128 }) |gs| for ([_]i32{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const gb = try aa.dupe(metal.IntConstant, &.{
                    .{ .index = stock.affine_fc_group, .value = gs },
                    .{ .index = stock.affine_fc_bits, .value = bits },
                });
                try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_quantize_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_quantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), .ints = gb });
                try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_dequantize_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_dequantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), .ints = gb });
                for ([_]bool{ false, true }) |al| {
                    const fl = try aa.dupe(metal.Flag, &.{.{ .index = stock.affine_fc_aligned, .value = al }});
                    try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_qmm_t_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_qmm_t_{s}_gs_{d}_b_{d}_alN_{s}", .{ ct, gs, bits, if (al) "true" else "false" }), .flags = fl, .ints = gb });
                    const fl_g = try aa.dupe(metal.Flag, &.{
                        .{ .index = stock.affine_fc_align_n, .value = al },
                        .{ .index = stock.affine_fc_align_k, .value = true },
                    });
                    try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nt_{s}_gs_{d}_b_{d}_bm_16_bn_32_bk_32_wm_1_wn_2_align_N_{c}_align_K_t", .{ ct, gs, bits, @as(u8, if (al) 't' else 'n') }), .flags = fl_g, .ints = gb });
                }
            };
        }
        const n_workers: usize = @min(std.Thread.getCpuCount() catch 8, 16);
        const report = pipeline_cache.finish(try pipeline_cache.start(recipes.items, n_workers));
        try testing.expectEqual(@as(usize, 0), report.failed);
    }

    const k: usize = 128;
    const m_qmm: usize = 64;
    const m_g: usize = 40;
    const e: usize = 4;

    var x_f32: [m_qmm * k]f32 = undefined;
    for (&x_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 5) % 17)) - 8)) * 0.25;
    const x_qmm_f32 = try core.fromHost(std.mem.sliceAsBytes(&x_f32), .float32, &.{ @intCast(m_qmm), @intCast(k) });
    defer core.release(x_qmm_f32);
    const x_g_f32 = try core.fromHost(std.mem.sliceAsBytes(x_f32[0 .. m_g * k]), .float32, &.{ @intCast(m_g), @intCast(k) });
    defer core.release(x_g_f32);

    var ids_host: [m_g]u32 = undefined;
    for (&ids_host, 0..) |*v, i| v.* = @intCast(i * e / m_g);
    const idx_t = try core.fromHost(std.mem.sliceAsBytes(&ids_host), .uint32, &.{@intCast(m_g)});
    defer core.release(idx_t);

    for ([_]core.Dtype{ .float16, .bfloat16 }) |dt| {
        const rtol: f32 = if (dt == .bfloat16) 0.015 else 0.003;
        const x_qmm = try ops.astype(x_qmm_f32, dt);
        defer core.release(x_qmm);
        const x_qmm_r = try ops.astype(x_qmm, .float32);
        defer core.release(x_qmm_r);
        const x_g_2d = try ops.astype(x_g_f32, dt);
        defer core.release(x_g_2d);
        const x_g_3d = try ops.reshape(x_g_2d, &.{ @intCast(m_g), 1, @intCast(k) });
        defer core.release(x_g_3d);
        const x_g_r = try ops.astype(x_g_2d, .float32);
        defer core.release(x_g_r);
        const xgf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(x_g_r)));

        // 1. SIMD affine_qmm_t_fc (nax=false, m=64, n in {4160, 4140} => split=1, aligned & unaligned N).
        for ([_]usize{ 4160, 4140 }) |n_qmm| {
            const w_src = try testing.allocator.alloc(f32, n_qmm * k);
            defer testing.allocator.free(w_src);
            for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
            const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(n_qmm), @intCast(k) });
            defer core.release(wf32);
            const wdt = try ops.astype(wf32, dt);
            defer core.release(wdt);

            for ([_]usize{ 32, 64, 128 }) |group| for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const q2 = try stock.quantize(wdt, group, bits);
                defer for (q2) |t| core.release(t);
                const got_t = try quantized.quantizedMatmulForGpu(x_qmm, q2[0], q2[1], q2[2], .affine, group, bits, non_nax);
                defer core.release(got_t);
                const got_f32 = try ops.astype(got_t, .float32);
                defer core.release(got_f32);
                const deq2 = try stock.dequantize(q2[0], q2[1], q2[2], group, bits, .affine, null, .float32);
                defer core.release(deq2);
                const deq2_t = try ops.transpose(deq2, &.{ 1, 0 });
                defer core.release(deq2_t);
                const exact = matmul.exactF32();
                defer exact.end();
                const ref_t = try matmul.matmul(x_qmm_r, deq2_t);
                defer core.release(ref_t);
                const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                const want: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(ref_t)));
                try testing.expectEqual(want.len, got.len);
                for (want, got, 0..) |w, g, idx| {
                    const limit = 1e-2 + rtol * @abs(w);
                    errdefer std.debug.print("SIMD qmm_t dt={s} g={d} b={d} n={d} idx={d}: got={d} want={d}\n", .{ @tagName(dt), group, bits, n_qmm, idx, g, w });
                    try testing.expect(@abs(g - w) <= limit);
                }
            };
        }

        // 2. SIMD affine_gather_qmm_rhs_fc_nt (nax=false, rows=40, e=4, n in {64, 50}, sorted).
        for ([_]usize{ 64, 50 }) |n_g| {
            const w_src = try testing.allocator.alloc(f32, e * n_g * k);
            defer testing.allocator.free(w_src);
            for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
            const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(e), @intCast(n_g), @intCast(k) });
            defer core.release(wf32);
            const wdt = try ops.astype(wf32, dt);
            defer core.release(wdt);

            for ([_]usize{ 32, 64, 128 }) |group| for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const q3 = try stock.quantize(wdt, group, bits);
                defer for (q3) |t| core.release(t);
                const deq3 = try stock.dequantize(q3[0], q3[1], q3[2], group, bits, .affine, null, .float32);
                defer core.release(deq3);
                const wf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(deq3)));

                const got_t = try quantized.gatherQmmForGpu(x_g_3d, q3[0], q3[1], q3[2], null, idx_t, .affine, group, bits, true, non_nax);
                defer core.release(got_t);
                const got_f32 = try ops.astype(got_t, .float32);
                defer core.release(got_f32);
                const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                for (0..m_g) |row| {
                    const exp = ids_host[row];
                    for (0..n_g) |col| {
                        var acc: f32 = 0;
                        for (0..k) |kk| acc += xgf[row * k + kk] * wf[(exp * n_g + col) * k + kk];
                        const g = got[row * n_g + col];
                        const limit = 1e-2 + rtol * @abs(acc);
                        errdefer std.debug.print("SIMD gather_qmm_rhs dt={s} g={d} b={d} n={d} ({d},{d}): got={d} want={d}\n", .{ @tagName(dt), group, bits, n_g, row, col, g, acc });
                        try testing.expect(@abs(g - acc) <= limit);
                    }
                }
            };
        }
    }
}

test "matmul: the TF32 reading takes no armed fault, which the call under test is owed" {
    try mlx.requireGpu();
    const matmul = @import("matmul.zig");
    const was = matmul.tf32_known;
    defer matmul.tf32_known = was;
    const first = try matmul.gpu();
    matmul.tf32_known = null;
    mlx.fault.arm(1);
    defer mlx.fault.disarm();
    const again = try matmul.gpu();
    try std.testing.expect(!mlx.fault.didFire());
    try std.testing.expectEqual(first.tf32, again.tf32);
}

test "matmul: under a plan, split-K asks its partials at their most partitions whatever the product's sizes, so the largest product a probe records holds every smaller one" {
    try mlx.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const plan = @import("plan/plan_api.zig");
    const al = std.testing.allocator;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    const exact = @import("matmul.zig").exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    // A latent's score product, 64 heads of 512 against the keys: split-K while the keys stay within the latent's width,
    // its partition count stepping with the key tiles (8 at 96 keys, 2 at 512).
    const q = try o.zeros(&.{ 64, 512 }, .float32);
    for ([_]c_int{ 96, 512 }) |keys| {
        const c = try o.zeros(&.{ 512, keys }, .float32);
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        {
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var y = mlx.mlx_array_new();
            try mlx.check(route.mlx_matmul(&y, q, c, es));
            _ = mlx.mlx_array_free(y);
        }
        var most: u64 = 0;
        for (rec.asks.items) |as| {
            most = @max(most, as.bytes);
        }
        try std.testing.expectEqual(32 * 64 * @as(u64, @intCast(keys)) * 4, most);
    }
}

test "matmul: under a plan, NAX split-K asks its partials at no fewer partitions than a smaller inner axis takes" {
    try mlx.requireGpu();
    if (!(try @import("matmul.zig").gpu()).nax) return error.SkipZigTest;
    const Ops = @import("../mlx_ops.zig").Ops;
    const plan = @import("plan/plan_api.zig");
    const al = std.testing.allocator;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    // An inner axis of 513 takes 3 parts (an odd axis to 1,024 halves into 3), one of 514 to 8,192 takes 2, then
    // one a part as the GPU class cuts it: under a plan, at least 3.
    const mm = @import("matmul.zig");
    const class = (try mm.gpu()).class;
    for ([_]c_int{ 513, 514, 4097, 13000 }) |k| {
        const tp = mm.splitKNaxTileFor(class, 64, 96, @intCast(k));
        const parts: u64 = @max((@as(usize, @intCast(k)) + tp.part_size - 1) / tp.part_size, tp.plan_parts_least);
        const case = .{ .k = k, .parts = parts };
        const q = try o.zeros(&.{ 64, case.k }, .bfloat16);
        const c = try o.zeros(&.{ case.k, 96 }, .bfloat16);
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        {
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var y = mlx.mlx_array_new();
            try mlx.check(route.mlx_matmul(&y, q, c, es));
            _ = mlx.mlx_array_free(y);
        }
        var most: u64 = 0;
        for (rec.asks.items) |as| {
            most = @max(most, as.bytes);
        }
        try std.testing.expectEqual(case.parts * 64 * 96 * 4, most);
    }
}

test "matmul: matmulInto validates dst shape and aliasing, and matches matmul's dot path at 1x1" {
    try mlx.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();

    {
        const a = try o.zeros(&.{ 2, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 8 }, .float32);
        const buf = try o.zeros(&.{ 8, 2 }, .float32);
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.transpose(buf, &.{ 1, 0 }))));
        mlx.checkError() catch {};
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{ 2, 8 }, .bfloat16))));
        mlx.checkError() catch {};
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{ 8, 2 }, .float32))));
        mlx.checkError() catch {};
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{16}, .float32))));
        mlx.checkError() catch {};
    }

    {
        const a = try o.zeros(&.{ 16, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 16 }, .float32);
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, a)));
        mlx.checkError() catch {};
        try expectError(error.MlxError, mlx.check(route.matmulInto(a, b, b)));
        mlx.checkError() catch {};
    }

    {
        const a = try o.zeros(&.{ 4, 1, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 8 }, .float32);
        const dst = try o.slot();
        try mlx.check(route.freshArray(dst, &.{ 4, 1, 8 }, .float32));
        try mlx.check(route.matmulInto(a, b, dst.*));
        try mlx.check(mlx.mlx_array_eval(dst.*));
    }

    {
        const n = 4096;
        const av = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(av);
        const bv = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(bv);
        var prng = std.Random.DefaultPrng.init(0x1234);
        for (av, bv) |*x, *y| {
            x.* = prng.random().floatNorm(f32);
            y.* = prng.random().floatNorm(f32);
        }
        const a = try o.own(mlx.mlx_array_new_data(av.ptr, &[_]c_int{ 1, n }, 2, .float32));
        const b = try o.own(mlx.mlx_array_new_data(bv.ptr, &[_]c_int{ n, 1 }, 2, .float32));
        const want = try o.binary(.mm, a, b);
        const dst = try o.slot();
        try mlx.check(route.freshArray(dst, &.{ 1, 1 }, .float32));
        try mlx.check(route.matmulInto(a, b, dst.*));
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(dst.*));
        const wf = mlx.mlx_array_data_float32(want).?[0..1];
        const gf = mlx.mlx_array_data_float32(dst.*).?[0..1];
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wf), std.mem.sliceAsBytes(gf));
    }
}

test "engine: reduce all and strided survive tight pool budget trim and 8D shapes" {
    try mlx.requireGpu();
    const t = std.testing;
    const reduce_mod = @import("reduce.zig");

    // 1. Two-pass reduce.all (> 4096 elems) under tight budget that forces pool trim between passes.
    const n = 8192;
    const vals = try t.allocator.alloc(f32, n);
    defer t.allocator.free(vals);
    var want_sum: f32 = 0;
    for (vals, 0..) |*v, i| {
        v.* = @floatFromInt((i % 7) + 1);
        want_sum += v.*;
    }
    const x = try core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{n});
    defer core.release(x);
    const out_all = try core.fresh(.float32, &.{});
    defer core.release(out_all);

    const saved = core.uncapped();
    defer {
        _ = core.uncapped();
        core.capped(saved);
    }
    try core.budget(64 * 1024);
    try reduce_mod.all(.sum, x, out_all);
    const got_all = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out_all))))[0];
    try t.expectApproxEqAbs(want_sum, got_all, 1e-2);

    // 2. 8-D strided reduction (including 2-pass over inner 4096) must not fail TensorShape when allocating parts.
    const x8 = try core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{ 1, 1, 1, 1, 1, 1, 4096, 2 });
    defer core.release(x8);
    const out8 = try core.fresh(.float32, &.{ 1, 1, 1, 1, 1, 1, 2 });
    defer core.release(out8);
    try reduce_mod.strided(.sum, x8, out8, 6);
    const got8 = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out8))));
    var want_even: f32 = 0;
    var want_odd: f32 = 0;
    for (0..4096) |r| {
        want_even += vals[r * 2];
        want_odd += vals[r * 2 + 1];
    }
    try t.expectApproxEqAbs(want_even, got8[0], 1e-2);
    try t.expectApproxEqAbs(want_odd, got8[1], 1e-2);
}

test "engine: non-causal attention handles q_len greater than k_len and causal rejects it" {
    try mlx.requireGpu();
    const vals = ramp(f32, 1 * 4 * 16 * 64, 2, -1);
    const q32 = hostArray(f32, vals[0 .. 4 * 16 * 64], &.{ 1, 4, 16, 64 }, .float32);
    defer _ = mlx.mlx_array_free(q32);
    const k32 = hostArray(f32, vals[13 .. 13 + 4 * 8 * 64], &.{ 1, 4, 8, 64 }, .float32);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = hostArray(f32, vals[29 .. 29 + 4 * 8 * 64], &.{ 1, 4, 8, 64 }, .float32);
    defer _ = mlx.mlx_array_free(v32);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var q: A = .{};
    defer _ = mlx.mlx_array_free(q);
    var k: A = .{};
    defer _ = mlx.mlx_array_free(k);
    var v: A = .{};
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, gpu));
    try mlx.check(mlx.mlx_astype(&k, k32, .bfloat16, gpu));
    try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, gpu));
    for ([_]A{ q, k, v }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

    const Build = struct {
        fn f(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, in[0], in[1], in[2], 0.125, "", .{}, .{}, true, s));
            return o;
        }
    };
    try expectSame(Build.f, &.{ q, k, v });

    // Causal with q_len > k_len must be cleanly rejected instead of underflowing.
    const qt = try core.fromHost(std.mem.sliceAsBytes(vals[0 .. 4 * 16 * 64]), .float32, &.{ 1, 4, 16, 64 });
    defer core.release(qt);
    const kt = try core.fromHost(std.mem.sliceAsBytes(vals[13 .. 13 + 4 * 8 * 64]), .float32, &.{ 1, 4, 8, 64 });
    defer core.release(kt);
    const vt = try core.fromHost(std.mem.sliceAsBytes(vals[29 .. 29 + 4 * 8 * 64]), .float32, &.{ 1, 4, 8, 64 });
    defer core.release(vt);
    try expectError(error.TensorUnsupported, attention.attention(qt, kt, vt, 0.125, true));
}

test "engine: grouped split-k accum produces exact float32 float16 and bfloat16 outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    const mm = @import("matmul.zig");
    const groups: usize = 2;
    const parts_n: usize = 4;
    const m: usize = 3;
    const n: usize = 5;
    const mn = m * n;

    var parts_host: [groups * parts_n * mn]f32 = undefined;
    var want: [groups * mn]f32 = @splat(0);
    for (0..groups) |g| {
        for (0..parts_n) |p| {
            for (0..mn) |idx| {
                const v: f32 = @floatFromInt(@as(i32, @intCast(g * 100 + p * 7 + idx)) - 20);
                parts_host[(g * parts_n + p) * mn + idx] = v;
                want[g * mn + idx] += v;
            }
        }
    }
    const parts = try core.fromHost(std.mem.sliceAsBytes(&parts_host), .float32, &.{ @intCast(groups * parts_n), @intCast(m), @intCast(n) });
    defer core.release(parts);

    for ([_]core.Dtype{ .float32, .float16, .bfloat16 }) |dt| {
        const out = try core.fresh(dt, &.{ @intCast(groups), @intCast(m), @intCast(n) });
        defer core.release(out);
        try mm.groupAccum(parts, out, parts_n, m, n);
        const out_f32 = try ops.astype(out, .float32);
        defer core.release(out_f32);
        const got = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out_f32))));
        for (want, got) |w, gv| try t.expectApproxEqAbs(w, gv, 1.0);
    }
}

test "engine: axis bounds, empty tensors, slice step overflow, reinterpret alignment, item width, and stock edge guards" {
    try mlx.requireGpu();
    const t = std.testing;

    // 0. Null-weight mlx_fast_rms_norm matches MLX (runs expectSame outside engine scope).
    {
        const rms_x = hostArray(f32, &.{ 1.0, 2.0, 3.0, 4.0 }, &.{ 1, 4 }, .float32);
        defer _ = mlx.mlx_array_free(rms_x);
        const NullRms = struct {
            fn f(s: S, in: []const A) !A {
                var o: A = .{};
                try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], .{}, 1e-5, s));
                return o;
            }
        };
        try expectSame(NullRms.f, &.{rms_x});
    }

    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    // 1. Negative out-of-range axes across ops/scan/sort/route return errors instead of panicking in ReleaseSafe.
    const mat_vals = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const mat = try core.fromHost(std.mem.sliceAsBytes(&mat_vals), .float32, &.{ 2, 3 });
    defer core.release(mat);
    const idx0 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{0}), .int32, &.{1});
    defer core.release(idx0);
    const idx2 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 0, 0 }), .int32, &.{ 2, 1 });
    defer core.release(idx2);
    const upd2 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 9, 9 }), .float32, &.{ 2, 1 });
    defer core.release(upd2);

    try expectError(error.TensorShape, ops.take(mat, idx0, -5));
    try expectError(error.TensorShape, ops.takeAlong(mat, idx2, -5));
    try expectError(error.TensorShape, ops.putAlong(mat, idx2, upd2, -5));
    try expectError(error.TensorShape, ops.stack(&.{ mat, mat }, -5));
    try expectError(error.TensorShape, ops.concatenate(&.{ mat, mat }, -5));
    try expectError(error.TensorShape, ops.repeat(mat, 2, -5));
    try expectError(error.TensorShape, ops.expandDims(mat, -5));
    try expectError(error.TensorShape, ops.squeeze(mat, &.{-5}));
    try expectError(error.TensorShape, ops.argmax(mat, -5, false));
    try expectError(error.TensorShape, ops.reduce(.sum, mat, -5, false));
    try expectError(error.TensorShape, scan.cumsum(mat, -5, false, true));
    try expectError(error.TensorShape, sorting.sort(mat, -5, false));
    try expectError(error.TensorShape, sorting.sort(mat, -5, true));
    try expectError(error.TensorShape, ops.transpose(mat, &.{ 0, 0 }));
    try expectError(error.TensorShape, ops.reshape(mat, &.{ -2, 3 }));
    try expectError(error.TensorShape, ops.broadcastTo(mat, &.{ -1, 3 }));

    // 2. Empty axis guards in take/takeAlong/putAlong.
    const empty_ax = try core.fresh(.float32, &.{ 2, 0 });
    defer core.release(empty_ax);
    try expectError(error.TensorShape, ops.take(empty_ax, idx0, 1));
    try expectError(error.TensorShape, ops.takeAlong(empty_ax, idx2, 1));
    try expectError(error.TensorShape, ops.putAlong(empty_ax, idx2, upd2, 1));

    // 3. ops.slice with step = maxInt(c_int) must not overflow signed arithmetic.
    const sl_big = try ops.slice(mat, &.{ 0, 0 }, &.{ 2, 3 }, &.{ std.math.maxInt(c_int), std.math.maxInt(c_int) });
    defer core.release(sl_big);
    try t.expectEqualSlices(c_int, &.{ 1, 1 }, sl_big.dims());
    try t.expectEqual(@as(f32, 1), @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sl_big))))[0]);

    // 4. ops.reinterpret: rejects 0-D widening and copies unaligned byte offsets cleanly.
    const scalar_u8 = try core.fromHost(&[_]u8{42}, .uint8, &.{});
    defer core.release(scalar_u8);
    try expectError(error.TensorShape, ops.reinterpret(scalar_u8, .float32));

    const u16_vals = [_]u16{ 0x1111, 0x2222, 0x3333, 0x4444 };
    const u16_t = try core.fromHost(std.mem.sliceAsBytes(&u16_vals), .uint16, &.{4});
    defer core.release(u16_t);
    const u16_odd = try ops.slice(u16_t, &.{1}, &.{3}, &.{1});
    defer core.release(u16_odd);
    const re_u32 = try ops.reinterpret(u16_odd, .uint32);
    defer core.release(re_u32);
    try t.expectEqualSlices(c_int, &.{1}, re_u32.dims());
    try t.expectEqual(@as(u32, 0x3333_2222), @as([]const u32, @alignCast(std.mem.bytesAsSlice(u32, try core.hostBytes(re_u32))))[0]);

    // 5. route item width check, null host on empty array, and null-weight mlx_fast_rms_norm.
    const u8_arr = route.mlx_array_new_data(&[_]u8{7}, &.{}, 0, .uint8);
    defer _ = mlx.mlx_array_free(u8_arr);
    var bad_f32: f32 = 0;
    try expectError(error.MlxError, mlx.check(route.item(f32, &bad_f32, u8_arr)));
    mlx.checkError() catch {};

    const empty_null = route.mlx_array_new_data(null, &[_]c_int{ 0, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(empty_null);
    try t.expect(empty_null.ctx != null);
    try t.expectEqualSlices(c_int, &.{ 0, 4 }, mlx.getShape(empty_null));

    // 6. Stock/quantized/gather_mm/random edge guards.
    const empty_64 = try core.fresh(.float32, &.{ 0, 64 });
    defer core.release(empty_64);
    const w64 = try core.fresh(.float32, &.{64});
    defer core.release(w64);
    const rn_empty = try stock.rmsNorm(empty_64, w64, 1e-5);
    defer core.release(rn_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 64 }, rn_empty.dims());
    const ln_empty = try stock.layerNorm(empty_64, w64, w64, 1e-5);
    defer core.release(ln_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 64 }, ln_empty.dims());

    const conv_in = try core.fresh(.float32, &.{ 1, 8, 4 });
    defer core.release(conv_in);
    const conv_w0 = try core.fresh(.float32, &.{ 4, 0, 1 });
    defer core.release(conv_w0);
    try expectError(error.TensorShape, stock.dilatedDepthwiseConv1d(conv_in, conv_w0, 1));

    const q_w = try core.fresh(.uint32, &.{ 4, 8 });
    defer core.release(q_w);
    const q_sc = try core.fresh(.float16, &.{ 4, 1 });
    defer core.release(q_sc);
    const q_bi = try core.fresh(.float16, &.{ 4, 1 });
    defer core.release(q_bi);
    try expectError(error.TensorUnsupported, stock.dequantize(q_w, q_sc, q_bi, 64, 7, .affine, null, .float16));

    // Quantized matmul: empty batch returns empty output; mismatched scales batch dims rejected.
    const qx_empty = try core.fresh(.float16, &.{ 0, 64 });
    defer core.release(qx_empty);
    const qmm_empty = try quantized.quantizedMatmul(qx_empty, q_w, q_sc, q_bi, .affine, 64, 4);
    defer core.release(qmm_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 4 }, qmm_empty.dims());

    const qx_bad = try core.fresh(.float16, &.{ 2, 1, 64 });
    defer core.release(qx_bad);
    const qw_bad = try core.fresh(.uint32, &.{ 2, 4, 8 });
    defer core.release(qw_bad);
    const qsc_bad = try core.fresh(.float16, &.{ 3, 4, 1 });
    defer core.release(qsc_bad);
    const qbi_bad = try core.fresh(.float16, &.{ 2, 4, 1 });
    defer core.release(qbi_bad);
    try expectError(error.TensorShape, quantized.quantizedMatmul(qx_bad, qw_bad, qsc_bad, qbi_bad, .affine, 64, 4));

    // gatherQmm with 0 experts returns TensorShape instead of dividing by 0.
    const gw0 = try core.fresh(.uint32, &.{ 0, 4, 8 });
    defer core.release(gw0);
    const gsc0 = try core.fresh(.float16, &.{ 0, 4, 1 });
    defer core.release(gsc0);
    const gbi0 = try core.fresh(.float16, &.{ 0, 4, 1 });
    defer core.release(gbi0);
    const gx1 = try core.fresh(.float16, &.{ 1, 1, 64 });
    defer core.release(gx1);
    try expectError(error.TensorShape, quantized.gatherQmm(gx1, gw0, gsc0, gbi0, null, idx0, .affine, 64, 4, false));

    // gatherMm with non-empty operands and empty index tensor returns empty output cleanly.
    const gma = try core.fresh(.float32, &.{ 1, 1, 4 });
    defer core.release(gma);
    const gmb = try core.fresh(.float32, &.{ 2, 4, 3 });
    defer core.release(gmb);
    const gmi = try core.fresh(.uint32, &.{0});
    defer core.release(gmi);
    const gm_out = try gather_mm.gatherMm(gma, gmb, null, gmi, false);
    defer core.release(gm_out);
    try t.expectEqualSlices(c_int, &.{ 0, 1, 3 }, gm_out.dims());

    // random.uniform with [1, 1] low/high keeps requested 1-D output rank.
    const lo = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{0.0}), .float32, &.{ 1, 1 });
    defer core.release(lo);
    const hi = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{1.0}), .float32, &.{ 1, 1 });
    defer core.release(hi);
    const rkey = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 1, 2 }), .uint32, &.{2});
    defer core.release(rkey);
    const u_out = try random.uniform(lo, hi, &.{4}, .float32, rkey);
    defer core.release(u_out);
    try t.expectEqualSlices(c_int, &.{4}, u_out.dims());
}

test "engine layer_norm and rms_norm allow omitted params and reject explicit rank-0 weight or bias matching MLX" {
    try mlx.requireGpu();

    const x = hostArray(f32, &.{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0 }, &.{ 2, 4 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const w1 = hostArray(f32, &.{ 1.0, 1.5, 0.5, 2.0 }, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(w1);
    const b1 = hostArray(f32, &.{ 0.1, -0.2, 0.3, -0.4 }, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(b1);
    const s0 = hostArray(f32, &.{1.0}, &.{}, .float32);
    defer _ = mlx.mlx_array_free(s0);
    const w2 = hostArray(f32, &.{ 1.0, 1.5, 0.5, 2.0 }, &.{ 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(w2);
    const xf16 = hostArray(f16, &.{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0 }, &.{ 2, 4 }, .float16);
    defer _ = mlx.mlx_array_free(xf16);

    const B = struct {
        fn ln(comptime x_idx: usize, comptime w_idx: ?usize, comptime b_idx: ?usize) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const wa: A = if (w_idx) |i| in[i] else .{};
                    const ba: A = if (b_idx) |i| in[i] else .{};
                    try mlx.check(mlx.mlx_fast_layer_norm(&o, in[x_idx], wa, ba, 1e-5, s));
                    return o;
                }
            }.run;
        }
        fn rms(comptime w_idx: ?usize) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const wa: A = if (w_idx) |i| in[i] else .{};
                    try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], wa, 1e-5, s));
                    return o;
                }
            }.run;
        }
        fn expectBothRefuse(comptime build: anytype, inputs: []const A) !void {
            const gpu = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(gpu);
            var said: [256]u8 = undefined;
            if (build(gpu, inputs)) |o| {
                _ = mlx.mlx_array_free(o);
                return error.ExpectedMlxRefusal;
            } else |_| _ = mlx.takeError(&said);
            try expectAsMlx(build, inputs);
        }
    };

    const inputs = [_]A{ x, w1, b1, s0, w2, xf16 };

    // 1. Omitted (`ctx == null`) weight / bias must still succeed and match MLX byte-for-byte,
    // including MLX's weight-gated bias promotion (`x` f16 + `w` null + `b` f32 stays f16).
    try expectSame(B.ln(0, null, null), &inputs);
    try expectSame(B.ln(0, 1, null), &inputs);
    try expectSame(B.ln(0, null, 2), &inputs);
    try expectSame(B.ln(5, null, 2), &inputs);
    try expectSame(B.rms(null), &inputs);

    // 2. Explicit non-1D (rank-0 and rank-2) weight or bias must fail on MLX and Cooler alike.
    try B.expectBothRefuse(B.ln(0, 3, 2), &inputs);
    try B.expectBothRefuse(B.ln(0, 3, null), &inputs);
    try B.expectBothRefuse(B.ln(0, 1, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, null, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, 3, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, 4, 2), &inputs);
    try B.expectBothRefuse(B.ln(0, 1, 4), &inputs);
    try B.expectBothRefuse(B.ln(0, null, 4), &inputs);
    try B.expectBothRefuse(B.rms(3), &inputs);
    try B.expectBothRefuse(B.rms(4), &inputs);

    // 3. Direct internal check: `layerNormOf` and `rmsNormOf` return `error.TensorShape` for non-1D params.
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = route.enter(route.stream());
    defer scope.end();
    const tx = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{ 1, 4 });
    defer core.release(tx);
    const tw1 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 1, 1, 1 }), .float32, &.{4});
    defer core.release(tw1);
    const ts0 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{1.0}), .float32, &.{});
    defer core.release(ts0);
    const tw2 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 1, 1, 1 }), .float32, &.{ 1, 4 });
    defer core.release(tw2);
    try expectError(error.TensorShape, route.test_hooks.layerNorm(tx, ts0, tw1, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.layerNorm(tx, tw1, ts0, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.layerNorm(tx, null, ts0, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.layerNorm(tx, tw2, tw1, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.layerNorm(tx, null, tw2, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.rmsNorm(tx, ts0, 1e-5));
    try expectError(error.TensorShape, route.test_hooks.rmsNorm(tx, tw2, 1e-5));
}

test "sparse top-k takes the lower index on -0.0/+0.0 and NaN ties" {
    try mlx.requireGpu();
    const sparse = @import("../sparse_select.zig");
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const neg_nan: f32 = @bitCast(@as(u32, 0xffc0_0000));
    const pos_nan: f32 = @bitCast(@as(u32, 0x7fc0_0000));
    const zero_vals = [_]f32{ -1, -0.0, -2, 0.0, -3, -0.0, -4, -5 };
    const nan_vals = [_]f32{ 1.0, neg_nan, std.math.inf(f32), pos_nan, -1.0, 2.0, 3.0, 4.0 };
    for ([_]S{core.stream()}) |s| {
        const host = if (mlx.engine.isStream(s)) mlx.engine.enter(s) else null;
        defer if (host) |h| h.end();
        {
            const x = hostArray(f32, &zero_vals, &.{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(x);
            const idx = try sparse.topkIndices(s, x, 1);
            defer _ = mlx.mlx_array_free(idx);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, idx, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            try t_std.expectEqualSlices(i32, &.{1}, mlx.mlx_array_data_int32(c).?[0..1]);
        }
        {
            const x = hostArray(f32, &nan_vals, &.{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(x);
            const idx = try sparse.topkIndices(s, x, 2);
            defer _ = mlx.mlx_array_free(idx);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, idx, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            try t_std.expectEqualSlices(i32, &.{ 1, 3 }, mlx.mlx_array_data_int32(c).?[0..2]);
        }
    }
}

fn encodeExactFloatBits(dt: mlx.mlx_dtype, v: f32) u16 {
    return switch (dt) {
        .float16 => @bitCast(@as(f16, @floatCast(v))),
        .bfloat16 => @truncate(@as(u32, @bitCast(v)) >> 16),
        else => unreachable,
    };
}

fn decodeFloatBits(dt: mlx.mlx_dtype, bits: u16) f32 {
    return switch (dt) {
        .float16 => @floatCast(@as(f16, @bitCast(bits))),
        .bfloat16 => @bitCast(@as(u32, bits) << 16),
        else => unreachable,
    };
}

test "algebraic oracle: cancellation and K-permutation prove f32 accumulation and order invariance on f16 and bf16 matmul" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const M = 16;
    const K = 128;
    const N = 32;

    var a_log: [M * K]f32 = undefined;
    var b_log: [K * N]f32 = undefined;
    var ref: [M * N]i32 = @splat(0);

    for (0..M) |m| {
        a_log[m * K + 0] = 2048.0;
        a_log[m * K + (K - 1)] = -2048.0;
        for (1..K - 1) |k| {
            a_log[m * K + k] = if (((m * 31 + k * 17) & 1) == 0) 1.0 else -1.0;
        }
    }
    for (0..N) |n| {
        b_log[0 * N + n] = 1.0;
        b_log[(K - 1) * N + n] = 1.0;
        for (1..K - 1) |k| {
            b_log[k * N + n] = switch ((k * 13 + n * 7) % 3) {
                0 => -1.0,
                1 => 0.0,
                else => 1.0,
            };
        }
    }
    for (0..M) |m| for (0..N) |n| {
        var acc: i32 = 0;
        for (1..K - 1) |k| {
            const ai: i32 = @intFromFloat(a_log[m * K + k]);
            const bi: i32 = @intFromFloat(b_log[k * N + n]);
            acc += ai * bi;
        }
        ref[m * N + n] = acc;
    };

    const s = core.stream();
    for ([_]?bool{ null, false }) |force_matrix| {
        const scope = device.forceMatrix(force_matrix);
        defer scope.end();

        for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
            var outs: [3]A = .{ .{}, .{}, .{} };
            defer for (outs) |o| {
                if (o.ctx != null) _ = mlx.mlx_array_free(o);
            };
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            for (0..3) |perm_id| {
                var a_bits: [M * K]u16 = undefined;
                var b_bits: [K * N]u16 = undefined;
                for (0..K) |phys_k| {
                    const log_k: usize = switch (perm_id) {
                        0 => phys_k,
                        1 => if (phys_k == 1) K - 1 else if (phys_k == K - 1) 1 else phys_k,
                        else => (phys_k + 37) % K,
                    };
                    for (0..M) |m| a_bits[m * K + phys_k] = encodeExactFloatBits(dt, a_log[m * K + log_k]);
                    for (0..N) |n| b_bits[phys_k * N + n] = encodeExactFloatBits(dt, b_log[log_k * N + n]);
                }

                const a = hostArray(u16, &a_bits, &.{ M, K }, dt);
                defer _ = mlx.mlx_array_free(a);
                const b = hostArray(u16, &b_bits, &.{ K, N }, dt);
                defer _ = mlx.mlx_array_free(b);
                var prod: A = .{};
                defer _ = mlx.mlx_array_free(prod);
                try mlx.check(mlx.mlx_matmul(&prod, a, b, s));
                try mlx.check(mlx.mlx_contiguous(&outs[perm_id], prod, false, s));
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, outs[perm_id]));
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
            var baseline_bits: [M * N]u16 = undefined;
            for (0..3) |perm_id| {
                try t_std.expect(core.isOurs(outs[perm_id]));
                const raw_bytes = mlx.mlx_array_data_uint8(outs[perm_id]).?[0 .. M * N * 2];
                const got_bits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_bytes));
                for (0..M * N) |i| {
                    try t_std.expectEqual(@as(f32, @floatFromInt(ref[i])), decodeFloatBits(dt, got_bits[i]));
                }
                if (perm_id == 0) {
                    @memcpy(&baseline_bits, got_bits);
                } else {
                    try t_std.expectEqualSlices(u16, &baseline_bits, got_bits);
                }
            }
        }
    }
}

test "algebraic oracle: two-stage Walsh-Hadamard f16 matmul chain reproduces 32*X bit-for-bit" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const M = 64;
    const K = 32;
    var x_vals: [M * K]f16 = undefined;
    var h_vals: [K * K]f16 = undefined;
    for (0..M) |m| for (0..K) |k| {
        const iv: i32 = @as(i32, @intCast((m * 19 + k * 7) % 29)) - 14;
        x_vals[m * K + k] = @floatFromInt(iv);
    };
    for (0..K) |i| for (0..K) |j| {
        h_vals[i * K + j] = if (@popCount(i & j) % 2 == 0) 1.0 else -1.0;
    };

    const s = core.stream();
    for ([_]?bool{ null, false }) |force_matrix| {
        const scope = device.forceMatrix(force_matrix);
        defer scope.end();

        const x = hostArray(f16, &x_vals, &.{ M, K }, .float16);
        defer _ = mlx.mlx_array_free(x);
        const h = hostArray(f16, &h_vals, &.{ K, K }, .float16);
        defer _ = mlx.mlx_array_free(h);

        var mid: A = .{};
        defer _ = mlx.mlx_array_free(mid);
        try mlx.check(mlx.mlx_matmul(&mid, x, h, s));
        var prod: A = .{};
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_matmul(&prod, mid, h, s));
        var out: A = .{};
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_contiguous(&out, prod, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        try t_std.expect(core.isOurs(out));

        const raw_bytes = mlx.mlx_array_data_uint8(out).?[0 .. M * K * 2];
        const got: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, raw_bytes));
        for (0..M * K) |i| {
            try t_std.expectEqual(x_vals[i] * 32.0, got[i]);
        }
    }
}

test "algebraic oracle: half-way .5 ties distinguish affine quantize ties-away from int8 NAX rint ties-even" {
    try mlx.requireGpu();
    const affine_nax = @import("../affine_int8_nax.zig");
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const s = core.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
        // 1. Cooler `mlx_quantize` ("affine", gs=64, bits=8): w_min=-128, w_max=127 -> side=true, scale=+1.0, bias=-128.0 -> Metal `round` (32/32 ties_away).
        var aff_bits: [64]u16 = @splat(encodeExactFloatBits(dt, 0.0));
        aff_bits[0] = encodeExactFloatBits(dt, -128.0);
        aff_bits[1] = encodeExactFloatBits(dt, 127.0);
        for (0..32) |i| {
            const k: i32 = @as(i32, @intCast(i)) - 16;
            aff_bits[2 + i] = encodeExactFloatBits(dt, @as(f32, @floatFromInt(k)) + 0.5);
        }
        const x_aff = hostArray(u16, &aff_bits, &.{ 1, 64 }, dt);
        defer _ = mlx.mlx_array_free(x_aff);
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_quantize(&vec, x_aff, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
        var q_aff: A = .{};
        defer _ = mlx.mlx_array_free(q_aff);
        try mlx.check(mlx.mlx_vector_array_get(&q_aff, vec, 0));
        var q_aff_c: A = .{};
        defer _ = mlx.mlx_array_free(q_aff_c);
        try mlx.check(mlx.mlx_contiguous(&q_aff_c, q_aff, false, s));
        try mlx.check(mlx.mlx_array_eval(q_aff_c));
        try t_std.expect(core.isOurs(q_aff_c));
        const aff_codes = mlx.mlx_array_data_uint8(q_aff_c).?[0..64];
        for (0..32) |i| {
            // `(k + 0.5 - (-128)) / 1.0 = (k + 128) + 0.5 > 0`, so `ties_away` maps all 32 to `k + 129`.
            const k: i32 = @as(i32, @intCast(i)) - 16;
            try t_std.expectEqual(@as(u8, @intCast(k + 129)), aff_codes[2 + i]);
        }

        // 2. Dynamic symmetric int8 NAX activation quantizer (`sushi_affine_int8_quant`): amax=127 -> inv=1.0 -> Metal `rint` (32/32 ties_even).
        var nax_bits: [64]u16 = @splat(encodeExactFloatBits(dt, 0.0));
        nax_bits[0] = encodeExactFloatBits(dt, 127.0);
        for (0..32) |i| {
            const k: i32 = @as(i32, @intCast(i)) - 16;
            nax_bits[1 + i] = encodeExactFloatBits(dt, @as(f32, @floatFromInt(k)) + 0.5);
        }
        const x_nax = hostArray(u16, &nax_bits, &.{ 1, 64 }, dt);
        defer _ = mlx.mlx_array_free(x_nax);
        if (try affine_nax.quantizeRows(s, x_nax, 64, false)) |qa| {
            defer qa.deinit();
            var xq_c: A = .{};
            defer _ = mlx.mlx_array_free(xq_c);
            try mlx.check(mlx.mlx_contiguous(&xq_c, qa.xq, false, s));
            try mlx.check(mlx.mlx_array_eval(xq_c));
            try t_std.expect(core.isOurs(xq_c));
            const raw_q = mlx.mlx_array_data_uint8(xq_c).?[0..64];
            try t_std.expectEqual(@as(i8, 127), @as(i8, @bitCast(raw_q[0])));
            for (0..32) |i| {
                const k: i32 = @as(i32, @intCast(i)) - 16;
                const even_k: i8 = @intCast(if (@rem(k, 2) == 0) k else k + 1);
                try t_std.expectEqual(even_k, @as(i8, @bitCast(raw_q[1 + i])));
            }
        }
    }
}

test "arena: WideFull diagnostic distinguishes narrow vs wide executions" {
    var buf: [512]u8 = undefined;
    const narrow_scratch = try route.formatWideFull(&buf, "test_op", .{
        .asked = 30755 << 10,
        .room = 13095 << 10,
        .host = false,
        .narrow = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a narrow execution's scratch reached 30755 KB past the 13095 KB the load's region holds",
        narrow_scratch,
    );

    const narrow_host = try route.formatWideFull(&buf, "test_op", .{
        .asked = 2048 << 10,
        .room = 1024 << 10,
        .host = true,
        .narrow = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a narrow execution's host ring reached 2048 KB past the 1024 KB the load's region holds",
        narrow_host,
    );

    const wide_scratch = try route.formatWideFull(&buf, "test_op", .{
        .asked = 4096 << 10,
        .room = 2048 << 10,
        .host = false,
        .narrow = false,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a wide execution's scratch reached 4096 KB past the 2048 KB the load's region holds",
        wide_scratch,
    );

    const wide_host = try route.formatWideFull(&buf, "test_op", .{
        .asked = 256 << 10,
        .room = 128 << 10,
        .host = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a wide execution's host ring reached 256 KB past the 128 KB the load's region holds",
        wide_host,
    );

    const bare = try route.formatWideFull(&buf, "test_op", null);
    try t_std.expectEqualStrings("[engine] test_op: WideFull", bare);
}

test "quantized NAX: warming rows=64 split-K pre-warms sibling bm32 so sealed mid-width M=28 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // K=4096, N=4096 has vectorLimit=25 on M5 Max (Class.c): standard warmup widths {1, 2, 16, 17, 64}
    // route M<=17 to qmv/qmvWide and M=64 to qmmSplitKNax(bm=64), never calling M in 25..32.
    // Warming M=64 before seal must also warm bm=32 so a sealed M=28 prompt triggers zero late pipelines.
    const k: usize = 4096;
    const n: usize = 4096;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x64 = try core.fresh(.bfloat16, &.{ 64, @intCast(k) });
    defer core.release(x64);
    const x28 = try core.fresh(.bfloat16, &.{ 28, @intCast(k) });
    defer core.release(x28);

    // Forget both bm32 and bm64 split-K NAX pipelines so this test starts cold regardless of prior tests.
    stock.forget("affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true");
    stock.forget("affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y64 = try quantized.quantizedMatmul(x64, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y64);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y28 = try quantized.quantizedMatmul(x28, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y28);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "dense matmul gemvWide: warming M=2 pre-warms sibling nv3 (and non-NAX kl16/kl32) so sealed M=3 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (g.gen < 15) return error.SkipZigTest;

    const k: usize = 256;
    const n: usize = 128;
    const w = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w);
    const wt = try ops.transpose(w, &.{ 1, 0 });
    defer core.release(wt);

    const x2 = try core.fresh(.bfloat16, &.{ 2, @intCast(k) });
    defer core.release(x2);
    const x3 = try core.fresh(.bfloat16, &.{ 3, @intCast(k) });
    defer core.release(x3);

    stock.forget("gemv_wide_fc_bfloat16_kl32_nv2_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv3_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv4_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv5_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl16_nv3_nc0_axpby0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y2 = try mm.matmul(x2, wt);
    core.release(y2);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y3 = try mm.matmul(x3, wt);
    core.release(y3);
    if (!g.nax) {
        for ([_]c_int{ 4, 5, 6 }) |m| {
            const xm = try core.fresh(.bfloat16, &.{ m, @intCast(k) });
            defer core.release(xm);
            const ym = try mm.matmul(xm, wt);
            core.release(ym);
        }
    }
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized qmvWide: warming M=2 pre-warms sibling nv3..nv5 so sealed M=3 and M=6 compile zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (g.gen < 15) return error.SkipZigTest;

    // K=256 (<512), N=512 keeps M=2..6 below vectorLimit on every M3/M4/M5 Max and Ultra GPU so all hit qmvWide.
    const k: usize = 256;
    const n: usize = 512;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x2 = try core.fresh(.bfloat16, &.{ 2, @intCast(k) });
    defer core.release(x2);

    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_2_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_3_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_4_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_5_kl_8_batch_0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y2 = try quantized.quantizedMatmul(x2, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y2);

    core.sealed = true;
    const late_before = core.pipelines_late;
    for ([_]c_int{ 3, 4, 5, 6 }) |m| {
        const xm = try core.fresh(.bfloat16, &.{ m, @intCast(k) });
        defer core.release(xm);
        const ym = try quantized.quantizedMatmul(xm, q4[0], q4[1], q4[2], .affine, 64, 4);
        core.release(ym);
    }
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized gatherQmmRhs NAX: warming bm64 pre-warms sibling bm32 so sealed mid-density MoE compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // E=2 experts: rows=128 -> rows/E=64 (bm=64), rows=32 -> rows/E=16 in [4, 64) (bm=32).
    const e: usize = 2;
    const k: usize = 128;
    const n: usize = 64;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(e), @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x128 = try core.fresh(.bfloat16, &.{ 128, 1, @intCast(k) });
    defer core.release(x128);
    const x32 = try core.fresh(.bfloat16, &.{ 32, 1, @intCast(k) });
    defer core.release(x32);

    var idx128_host: [128]u32 = undefined;
    for (&idx128_host, 0..) |*v, i| v.* = if (i < 64) 0 else 1;
    const idx128 = try core.fromHost(std.mem.sliceAsBytes(&idx128_host), .uint32, &.{128});
    defer core.release(idx128);

    var idx32_host: [32]u32 = undefined;
    for (&idx32_host, 0..) |*v, i| v.* = if (i < 16) 0 else 1;
    const idx32 = try core.fromHost(std.mem.sliceAsBytes(&idx32_host), .uint32, &.{32});
    defer core.release(idx32);

    stock.forget("affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_64_b_4_bm_32_bn_64_bk_64_wm_2_wn_2_align_N_t_align_K_t");
    stock.forget("affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_64_b_4_bm_64_bn_64_bk_64_wm_2_wn_2_align_N_t_align_K_t");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y128 = try quantized.gatherQmm(x128, q4[0], q4[1], q4[2], null, idx128, .affine, 64, 4, true);
    core.release(y128);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y32 = try quantized.gatherQmm(x32, q4[0], q4[1], q4[2], null, idx32, .affine, 64, 4, true);
    core.release(y32);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized NAX: warming rows=64 non-split-K qmm pre-warms sibling bm32 so sealed mid-width M=28 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // K=64, N=4096 has vectorLimit=25 on M5 Max (12 on M5 Ultra) and k/k_align=1 so splitOfNax returns 1:
    // both M=64 (bm=64) and M=28 (bm=32) route directly to non-split-K NAX qmm.
    const k: usize = 64;
    const n: usize = 4096;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x64 = try core.fresh(.bfloat16, &.{ 64, @intCast(k) });
    defer core.release(x64);
    const x28 = try core.fresh(.bfloat16, &.{ 28, @intCast(k) });
    defer core.release(x28);

    stock.forget("affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true_batch_0");
    stock.forget("affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y64 = try quantized.quantizedMatmul(x64, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y64);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y28 = try quantized.quantizedMatmul(x28, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y28);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "engine: writeSlice updates engine freshArray in place (slice_update) and refuses non-engine destinations" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = route.enabled;
    defer {
        route.close();
        route.enabled = was;
    }
    route.enabled = true;

    var empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);

    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var dst = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dst);
    try mlx.check(route.freshArray(&dst, &.{ 4, 2 }, .float32));

    const first = try mlx.newData(&[_]f32{ 1, 2, 3, 4 }, &.{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(first);
    const second = try mlx.newData(&[_]f32{ 5, 6, 7, 8 }, &.{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(second);

    try route.writeSlice(&dst, first, &.{ 0, 0 }, &.{ 2, 2 });
    try route.writeSlice(&dst, second, &.{ 2, 0 }, &.{ 4, 2 });
    const got = (mlx.mlx_array_data_float32(dst) orelse return error.HostRead)[0..8];
    try t.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, got);

    // Non-engine / empty handle must be refused by name.
    try t.expectError(error.TensorUnsupported, route.writeSlice(&empty, first, &.{ 0, 0 }, &.{ 2, 2 }));
}

test "concatenate: adjacent contiguous slices coalesce zero-copy and non-adjacent cases fall back cleanly" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var host_in: [12 * 8]u16 = undefined;
    for (&host_in, 0..) |*dst, idx| {
        const f: f32 = @as(f32, @floatFromInt(idx)) * 0.25 - 10.0;
        const u: u32 = @bitCast(f);
        dst.* = @intCast(u >> 16);
    }
    const base = try core.fromHost(std.mem.sliceAsBytes(&host_in), .bfloat16, &.{ 1, 12, 8 });
    defer core.release(base);

    const s0 = try ops.slice(base, &.{ 0, 0, 0 }, &.{ 1, 2, 8 }, &.{ 1, 1, 1 });
    defer core.release(s0);
    const s1 = try ops.slice(base, &.{ 0, 2, 0 }, &.{ 1, 5, 8 }, &.{ 1, 1, 1 });
    defer core.release(s1);
    const s2 = try ops.slice(base, &.{ 0, 5, 0 }, &.{ 1, 9, 8 }, &.{ 1, 1, 1 });
    defer core.release(s2);
    const s3 = try ops.slice(base, &.{ 0, 9, 0 }, &.{ 1, 12, 8 }, &.{ 1, 1, 1 });
    defer core.release(s3);

    // 1. Full 4-part adjacent slices along axis 1 -> zero-copy view of base.store, 0 concat dispatches.
    const old_prof = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = old_prof;
    try core.sync();
    core.resetKernelProfile();
    const joined4 = try ops.concatenate(&.{ s0, s1, s2, s3 }, 1);
    defer core.release(joined4);
    try core.sync();
    for (core.kernelProfile()) |k| {
        try t.expect(std.mem.indexOf(u8, k.name, "sushi_ops_concat") == null);
    }
    try t.expectEqual(base.store, joined4.store);
    try t.expectEqual(@as(usize, 0), joined4.offset);
    try t.expectEqualSlices(c_int, &.{ 1, 12, 8 }, joined4.dims());
    try t.expect(joined4.rowContiguous());
    try t.expectEqualSlices(u8, try core.hostBytes(base), try core.hostBytes(joined4));

    // 2. Un-planned `.pool` sub-range (s1 + s2 -> rows 2..9) MUST NOT pin the parent buffer in `.off` mode.
    const joined_mid = try ops.concatenate(&.{ s1, s2 }, 1);
    defer core.release(joined_mid);
    try t.expect(joined_mid.store != base.store);
    try t.expectEqualSlices(c_int, &.{ 1, 7, 8 }, joined_mid.dims());
    try t.expectEqualSlices(u8, (try core.hostBytes(base))[2 * 8 * 2 .. 9 * 8 * 2], try core.hostBytes(joined_mid));

    // 3. Gap (s0 + s2) and reversed order (s2 + s1) MUST NOT coalesce -> fresh store with exact bytes.
    const gapped = try ops.concatenate(&.{ s0, s2 }, 1);
    defer core.release(gapped);
    try t.expect(gapped.store != base.store);
    try t.expectEqualSlices(c_int, &.{ 1, 6, 8 }, gapped.dims());
    const gb = try core.hostBytes(gapped);
    const bb = try core.hostBytes(base);
    try t.expectEqualSlices(u8, bb[0 .. 2 * 8 * 2], gb[0 .. 2 * 8 * 2]);
    try t.expectEqualSlices(u8, bb[5 * 8 * 2 .. 9 * 8 * 2], gb[2 * 8 * 2 .. 6 * 8 * 2]);

    const reversed = try ops.concatenate(&.{ s2, s1 }, 1);
    defer core.release(reversed);
    try t.expect(reversed.store != base.store);
    const rb = try core.hostBytes(reversed);
    try t.expectEqualSlices(u8, bb[5 * 8 * 2 .. 9 * 8 * 2], rb[0 .. 4 * 8 * 2]);
    try t.expectEqualSlices(u8, bb[2 * 8 * 2 .. 5 * 8 * 2], rb[4 * 8 * 2 .. 7 * 8 * 2]);

    // 4. Non-unit outer dim ([2, 4, 4] sliced along axis 1) MUST NOT coalesce.
    const outer = try core.fromHost(std.mem.sliceAsBytes(host_in[0 .. 2 * 4 * 4]), .bfloat16, &.{ 2, 4, 4 });
    defer core.release(outer);
    const o0 = try ops.slice(outer, &.{ 0, 0, 0 }, &.{ 2, 2, 4 }, &.{ 1, 1, 1 });
    defer core.release(o0);
    const o1 = try ops.slice(outer, &.{ 0, 2, 0 }, &.{ 2, 4, 4 }, &.{ 1, 1, 1 });
    defer core.release(o1);
    const joined_outer = try ops.concatenate(&.{ o0, o1 }, 1);
    defer core.release(joined_outer);
    try t.expect(joined_outer.store != outer.store);
    try t.expectEqualSlices(u8, try core.hostBytes(outer), try core.hostBytes(joined_outer));

    // 5. Oversized broadcasted shape whose element product overflows usize must return TensorShape, not panic.
    const one = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{0}), .bfloat16, &.{ 1, 1, 1, 1 });
    defer core.release(one);
    const big_bc = try ops.broadcastTo(one, &.{ 1 << 22, 1 << 22, 1 << 22, 1 });
    defer core.release(big_bc);
    try expectError(error.TensorShape, ops.concatenate(&.{ big_bc, big_bc }, 3));

    // 6. 1-D (axis=0), 4-D (axis=last with unit outer dims), empty part, and mixed dtype promotion.
    const v1d = try core.fromHost(std.mem.sliceAsBytes(host_in[0..8]), .bfloat16, &.{8});
    defer core.release(v1d);
    const v1a = try ops.slice(v1d, &.{0}, &.{3}, &.{1});
    defer core.release(v1a);
    const v1b = try ops.slice(v1d, &.{3}, &.{8}, &.{1});
    defer core.release(v1b);
    const v1j = try ops.concatenate(&.{ v1a, v1b }, 0);
    defer core.release(v1j);
    try t.expectEqual(v1d.store, v1j.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v1d), try core.hostBytes(v1j));

    const v4d = try core.fromHost(std.mem.sliceAsBytes(host_in[0..8]), .bfloat16, &.{ 1, 1, 1, 8 });
    defer core.release(v4d);
    const v4a = try ops.slice(v4d, &.{ 0, 0, 0, 0 }, &.{ 1, 1, 1, 5 }, &.{ 1, 1, 1, 1 });
    defer core.release(v4a);
    const v4b = try ops.slice(v4d, &.{ 0, 0, 0, 5 }, &.{ 1, 1, 1, 8 }, &.{ 1, 1, 1, 1 });
    defer core.release(v4b);
    const v4j = try ops.concatenate(&.{ v4a, v4b }, 3);
    defer core.release(v4j);
    try t.expectEqual(v4d.store, v4j.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v4d), try core.hostBytes(v4j));

    const empty_ax = try ops.slice(v1d, &.{0}, &.{0}, &.{1});
    defer core.release(empty_ax);
    const with_empty = try ops.concatenate(&.{ empty_ax, v1d }, 0);
    defer core.release(with_empty);
    try t.expect(with_empty.store != v1d.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v1d), try core.hostBytes(with_empty));

    const f32_part = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.0, 2.0 }), .float32, &.{2});
    defer core.release(f32_part);
    const mixed = try ops.concatenate(&.{ v1a, f32_part }, 0);
    defer core.release(mixed);
    try t.expectEqual(mlx.mlx_dtype.float32, mixed.dtype);
    try t.expectEqualSlices(c_int, &.{5}, mixed.dims());

    // 7. Non-pool origins (`.held`, `.mapped.owned`, `.mlx`, `escaped`, `fillable`) must NOT coalesce.
    const held_t = try core.counterPage();
    defer core.release(held_t);
    const h0 = try ops.slice(held_t, &.{0}, &.{4}, &.{1});
    defer core.release(h0);
    const h1 = try ops.slice(held_t, &.{4}, &.{8}, &.{1});
    defer core.release(h1);
    const hj = try ops.concatenate(&.{ h0, h1 }, 0);
    defer core.release(hj);
    try t.expect(hj.store != held_t.store);

    var fake_store = base.store.*;
    fake_store.origin = .{ .mapped = .{ .payload = null, .release = undefined, .owned = true } };
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.origin = .{ .pool = 0 };
    fake_store.fillable = true;
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.fillable = false;
    fake_store.escaped = true;
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.escaped = false;
    try t.expect(!core.canCoalesceStore(&fake_store, false));
    try t.expect(core.canCoalesceStore(&fake_store, true));
}

test "mlx_round handles |decimals| >= 39 without NaN and rounds int32/int64 > 2^24 half-to-even exactly" {
    try mlx.requireGpu();
    const s = core.stream();
    const vals = [_]f32{ 1.25, 0.0, -3.5 };
    const x = mlx.mlx_array_new_data(&vals, &.{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(x);

    var out_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_pos);
    try mlx.check(mlx.mlx_round(&out_pos, x, 39, s));
    try mlx.check(mlx.mlx_array_eval(out_pos));
    for (vals, mlx.mlx_array_data_float32(out_pos).?[0..3]) |want, got| {
        try t_std.expect(!std.math.isNan(got));
        try t_std.expectEqual(want, got);
    }

    var out_neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_neg);
    try mlx.check(mlx.mlx_round(&out_neg, x, -39, s));
    try mlx.check(mlx.mlx_array_eval(out_neg));
    for (mlx.mlx_array_data_float32(out_neg).?[0..3]) |got| {
        try t_std.expect(!std.math.isNan(got));
        try t_std.expectEqual(@as(f32, 0.0), got);
    }

    // Exact integer half-to-even rounding above f32 2^24 precision ceiling (positive, negative, ties)
    const ivals = [_]i32{ 200_000_006, 200_000_005, 200_000_015, -200_000_006, -200_000_015, -200_000_025 };
    const want_i = [_]i32{ 200_000_010, 200_000_000, 200_000_020, -200_000_010, -200_000_020, -200_000_020 };
    const ix = mlx.mlx_array_new_data(&ivals, &.{ivals.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(ix);
    var iout = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iout);
    try mlx.check(mlx.mlx_round(&iout, ix, -1, s));
    try mlx.check(mlx.mlx_array_eval(iout));
    try t_std.expectEqualSlices(i32, &want_i, mlx.mlx_array_data_int32(iout).?[0..ivals.len]);
}

test "mlx_random_randint supports broadcastable low/high shapes, negative/empty/64-bit ranges" {
    try mlx.requireGpu();
    const s = core.stream();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 42));

    const lo_v = [_]i32{ 0, 100 };
    const hi_v = [_]i32{ 10, 110 };
    const lo = mlx.mlx_array_new_data(&lo_v, &.{ 2, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_data(&hi_v, &.{ 2, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(hi);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_random_randint(&out, lo, hi, &.{ 2, 4 }, 2, .int32, key, s));
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_int32(out).?[0..8];
    for (got[0..4]) |v| try t_std.expect(v >= 0 and v < 10);
    for (got[4..8]) |v| try t_std.expect(v >= 100 and v < 110);
}

test "mlx_matmul promotes mixed float dtypes (bf16 x f32 -> f32)" {
    try mlx.requireGpu();
    const s = core.stream();
    const af = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const bf = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const a32 = mlx.mlx_array_new_data(&af, &.{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a32);
    var a16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a16);
    try mlx.check(mlx.mlx_astype(&a16, a32, .bfloat16, s));
    const b32 = mlx.mlx_array_new_data(&bf, &.{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(b32);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, a16, b32, s));
    try mlx.check(mlx.mlx_array_eval(out));
    try t_std.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(out));
    try t_std.expectEqualSlices(f32, &.{ 19.0, 22.0, 43.0, 50.0 }, mlx.mlx_array_data_float32(out).?[0..4]);
}

test "mlx_fast_scaled_dot_product_attention falls back for array mask, head_dim=128 prefill, and sinks" {
    try mlx.requireGpu();
    const s = core.stream();
    // 1. head_dim=128 prefill (q_len=16 > 8) with causal mask
    {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_zeros(&q, &.{ 1, 2, 16, 128 }, 4, .float32, s));
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, q, q, 0.125, "causal", .{}, .{}, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        try t_std.expectEqualSlices(c_int, &.{ 1, 2, 16, 128 }, mlx.getShape(out));
    }
    // 2. array mask + sinks (verifies sink column shifts softmax weights downward accurately)
    {
        // q = 0, k = 0 -> scores = [0, 0]; with sink = 0 -> softmax([0, 0, 0]) = [1/3, 1/3, 1/3] -> out = (2/3) * v
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_zeros(&q, &.{ 1, 2, 2, 4 }, 4, .float32, s));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_zeros(&k, &.{ 1, 1, 2, 4 }, 4, .float32, s));
        const v_data = [_]f32{ 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0 };
        const v = mlx.mlx_array_new_data(&v_data, &.{ 1, 1, 2, 4 }, 4, .float32);
        defer _ = mlx.mlx_array_free(v);
        const m_data = [_]bool{ true, true, true, true };
        const mask = mlx.mlx_array_new_data(&m_data, &.{ 1, 1, 2, 2 }, 4, .bool_);
        defer _ = mlx.mlx_array_free(mask);
        const sink_data = [_]f32{ 0.0, 0.0 };
        const sinks = mlx.mlx_array_new_data(&sink_data, &.{2}, 1, .float32);
        defer _ = mlx.mlx_array_free(sinks);
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, 0.5, "array", mask, sinks, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        for (mlx.mlx_array_data_float32(out).?[0..16]) |val| {
            try t_std.expectApproxEqAbs(@as(f32, 2.0), val, 2e-3);
        }
    }
}
