//! Legacy MLX custom-kernel & config twin helpers (`-Dmlx=true` only, imported ONLY by `src/mlx.zig`).
const std = @import("std");
const types = @import("../tensor/types.zig");
const bridge = @import("bridge.zig");
const engine = @import("../tensor/route.zig");
const kernel_keys = @import("../mlx_kernel_keys.zig");

const DType = types.DType;
const VS = types.VectorString;
const MK = types.MetalKernel;
const MKC = types.MetalKernelConfig;

/// Frees the MLX twin of a config of the engine's own: its contents changed, or it is freed.
pub fn dropConfigTwin(c: *engine.kernel.Config) void {
    const twin: MKC = .{ .ctx = c.twin orelse return };
    kernel_keys.configFree(twin);
    c.twin = null;
    // A model on the engine drops a config a model on MLX launched: MLX frees its twin at its next turn.
    if (bridge.atRest() != null) if (bridge.owed.configs.append(std.heap.c_allocator, twin)) |_| return else |_| {};
    _ = bridge.call("mlx_fast_metal_kernel_config_free", fn (MKC) callconv(.c) c_int, .{twin});
}

/// MLX's config for a launch on MLX's side: `cls` itself, or the twin of a config of the engine's own, filled in the
/// order its maker filled it.
pub fn mlxConfig(cls: MKC) ?MKC {
    if (!engine.isConfig(cls)) {
        // A config of MLX's whose grid was last set inside the engine's scope gets it now.
        if (engine.enabled) if (engine.caughtUp(cls)) |m| {
            if (bridge.call("mlx_fast_metal_kernel_config_set_grid", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ cls, m.grid[0], m.grid[1], m.grid[2] }) != 0) return null;
            if (bridge.call("mlx_fast_metal_kernel_config_set_thread_group", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ cls, m.group[0], m.group[1], m.group[2] }) != 0) return null;
        };
        return cls;
    }
    const c = engine.configOf(cls);
    if (c.twin) |twin| {
        if (c.behind) {
            c.behind = false;
            if (bridge.call("mlx_fast_metal_kernel_config_set_grid", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ .{ .ctx = twin }, c.grid[0], c.grid[1], c.grid[2] }) != 0) return null;
            if (bridge.call("mlx_fast_metal_kernel_config_set_thread_group", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ .{ .ctx = twin }, c.group[0], c.group[1], c.group[2] }) != 0) return null;
        }
        return .{ .ctx = twin };
    }
    const twin = bridge.call("mlx_fast_metal_kernel_config_new", fn () callconv(.c) MKC, .{});
    if (twin.ctx == null) return null;
    var out: usize = 0;
    var targ: usize = 0;
    var failed = false;
    for (c.order[0 .. c.n_out + c.n_targs]) |is_output| {
        if (is_output) {
            kernel_keys.configNote(twin, " ->{t}", .{c.out_dtypes[out]});
            failed = failed or bridge.call("mlx_fast_metal_kernel_config_add_output_arg", fn (MKC, [*]const c_int, usize, DType) callconv(.c) c_int, .{ twin, &c.out_shapes[out], c.out_ndims[out], c.out_dtypes[out] }) != 0;
            out += 1;
            continue;
        }
        const arg = &c.targs[targ];
        targ += 1;
        var name_buf: [arg.name.len + 1]u8 = undefined;
        @memcpy(name_buf[0..arg.name_len], arg.name[0..arg.name_len]);
        name_buf[arg.name_len] = 0;
        const name: [*:0]const u8 = @ptrCast(&name_buf);
        failed = failed or switch (arg.value) {
            .int => |v| blk: {
                kernel_keys.configNote(twin, " {s}={d}", .{ name, v });
                break :blk bridge.call("mlx_fast_metal_kernel_config_add_template_arg_int", fn (MKC, [*:0]const u8, c_int) callconv(.c) c_int, .{ twin, name, v });
            },
            .dtype => |v| blk: {
                kernel_keys.configNote(twin, " {s}={t}", .{ name, v });
                break :blk bridge.call("mlx_fast_metal_kernel_config_add_template_arg_dtype", fn (MKC, [*:0]const u8, DType) callconv(.c) c_int, .{ twin, name, v });
            },
            .boolean => |v| bridge.call("mlx_fast_metal_kernel_config_add_template_arg_bool", fn (MKC, [*:0]const u8, bool) callconv(.c) c_int, .{ twin, name, v }),
        } != 0;
    }
    failed = failed or bridge.call("mlx_fast_metal_kernel_config_set_grid", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ twin, c.grid[0], c.grid[1], c.grid[2] }) != 0;
    failed = failed or bridge.call("mlx_fast_metal_kernel_config_set_thread_group", fn (MKC, c_int, c_int, c_int) callconv(.c) c_int, .{ twin, c.group[0], c.group[1], c.group[2] }) != 0;
    if (failed) {
        kernel_keys.configFree(twin);
        _ = bridge.call("mlx_fast_metal_kernel_config_free", fn (MKC) callconv(.c) c_int, .{twin});
        return null;
    }
    c.twin = twin.ctx;
    return twin;
}

/// A list of names as MLX's own vector: the list itself, or a copy of one the engine holds.
pub const MlxStrings = struct {
    vec: VS,
    copied: bool,

    pub fn of(v: VS) ?MlxStrings {
        if (!engine.isStrings(v)) return .{ .vec = v, .copied = false };
        return ofItems(engine.stringsItems(v));
    }

    pub fn ofItems(items: anytype) ?MlxStrings {
        var ptrs: [engine.kernel.max_inputs][*:0]const u8 = undefined;
        if (items.len > ptrs.len) return null;
        for (items, 0..) |text, i| ptrs[i] = text.ptr;
        const vec = bridge.call("mlx_vector_string_new_data", fn ([*]const [*:0]const u8, usize) callconv(.c) VS, .{ &ptrs, items.len });
        return if (vec.ctx == null) null else .{ .vec = vec, .copied = true };
    }

    pub fn deinit(m: MlxStrings) void {
        if (m.copied) _ = bridge.call("mlx_vector_string_free", fn (VS) callconv(.c) c_int, .{m.vec});
    }
};

/// MLX's kernel for a launch on MLX's side: `cls` itself, or the twin of a kernel of the engine's own.
pub fn mlxKernel(cls: MK) ?MK {
    if (!engine.isKernel(cls)) return cls;
    const def = engine.kernelOf(cls);
    if (def.twin) |twin| return .{ .ctx = twin };
    const alloc = std.heap.page_allocator;
    var texts: [3][:0]u8 = undefined;
    for ([_][]const u8{ def.name, def.source, def.header }, 0..) |text, i| {
        texts[i] = alloc.dupeSentinel(u8, text, 0) catch {
            for (texts[0..i]) |held| alloc.free(held);
            return null;
        };
    }
    defer for (texts) |held| alloc.free(held);
    var names: [2][engine.kernel.max_inputs][:0]u8 = undefined;
    var counts = [2]usize{ 0, 0 };
    defer for (names, counts) |list, n| for (list[0..n]) |held| alloc.free(held);
    for ([_][]const []u8{ def.inputs, def.outputs }, 0..) |list, which| {
        if (list.len > names[which].len) return null;
        for (list) |text| {
            names[which][counts[which]] = alloc.dupeSentinel(u8, text, 0) catch return null;
            counts[which] += 1;
        }
    }
    const ins = MlxStrings.ofItems(names[0][0..counts[0]]) orelse return null;
    defer ins.deinit();
    const outs = MlxStrings.ofItems(names[1][0..counts[1]]) orelse return null;
    defer outs.deinit();
    const twin = bridge.call(
        "mlx_fast_metal_kernel_new",
        fn ([*:0]const u8, VS, VS, [*:0]const u8, [*:0]const u8, bool, bool) callconv(.c) MK,
        .{ texts[0].ptr, ins.vec, outs.vec, texts[1].ptr, texts[2].ptr, def.ensure_row_contiguous, def.atomic_outputs },
    );
    if (twin.ctx == null) return null;
    kernel_keys.kernelNew(twin, texts[0].ptr, texts[1].ptr, texts[2].ptr, def.ensure_row_contiguous, def.atomic_outputs);
    def.twin = twin.ctx;
    return twin;
}
