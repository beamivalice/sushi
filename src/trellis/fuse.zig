//! Two independent decode kernels in one launch: the threadgroups of part A run A's statements, the rest run B's, each
//! on its own inputs, outputs and codec helpers, so every output element has the bytes of its kernel run alone. Only
//! the grid changes (A's and B's threadgroups laid end to end), which saves a dispatch and lets B's threadgroups fill
//! the tail of A's.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const fuse_src = @import("sushi_trellis_sources").fuse;

pub const IntArg = fuse_src.IntArg;
pub const Out = struct { shape: []const c_int, dtype: mlx.mlx_dtype };

/// What a launch needs from its config: threadgroups per grid axis, threads per group, template ints, outputs.
pub const Launch = struct {
    tgs: [3]c_int,
    threads: c_int,
    ints: []const IntArg,
    outs: []const Out,

    fn count(self: Launch) c_int {
        return self.tgs[0] * self.tgs[1] * self.tgs[2];
    }

    pub fn config(self: Launch) !mlx.mlx_fast_metal_kernel_config {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        for (self.outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, o.shape.ptr, o.shape.len, o.dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, self.tgs[0] * self.threads, self.tgs[1], self.tgs[2]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, self.threads, 1, 1));
        for (self.ints) |i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, i.name.ptr, i.value));
        return c;
    }
};

pub const Part = struct {
    launch: Launch,
    body: []const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    header: []const u8 = "",
    fn toSourcePart(self: Part) fuse_src.SourcePart {
        return .{ .ints = self.launch.ints, .body = self.body, .ins = self.ins, .outs = self.outs, .header = self.header };
    }
};

const shared_int_prefix = fuse_src.shared_int_prefix;
/// A fused kernel's own template ints: A's grid in threadgroups, B's, and whether B's threadgroups come first.
const grid_ints = fuse_src.grid_ints;

/// The fused kernel's body: `a` where the threadgroup is A's, `b` (renamed) elsewhere.
pub fn source(alloc: std.mem.Allocator, a: Part, b: Part) ![:0]u8 {
    return fuse_src.source(alloc, a.toSourcePart(), b.toSourcePart());
}

/// A's header, then B's with its helpers renamed.
pub fn header(alloc: std.mem.Allocator, a: Part, b: Part) ![:0]u8 {
    return fuse_src.header(alloc, a.header, b.header);
}

pub fn insOf(alloc: std.mem.Allocator, a: Part, b: Part) ![]const [*:0]const u8 {
    return fuse_src.insOf(alloc, a.ins, b.ins);
}

pub fn outsOf(alloc: std.mem.Allocator, a: Part, b: Part) ![]const [*:0]const u8 {
    return fuse_src.outsOf(alloc, a.outs, b.outs);
}

/// The fused launch: A's outputs then B's, one grid of both parts' threadgroups, every template int of both.
pub fn config(alloc: std.mem.Allocator, a: Launch, b: Launch, b_first: bool) !mlx.mlx_fast_metal_kernel_config {
    return build(alloc, a, b, b_first, true);
}

/// The input that carries the grid split of a runtime-grid kernel (`sourceRuntime`), in `gridValues` order.
pub const grid_input = fuse_src.grid_input;

/// The grid split `configRuntime`'s launch needs: A's grid in threadgroups, B's, and whether B's come first.
pub fn gridValues(a: Launch, b: Launch, b_first: bool) [grid_ints.len]u32 {
    return .{ @intCast(a.tgs[0]), @intCast(a.tgs[1]), @intCast(b.tgs[0]), @intCast(b.tgs[1]), @intCast(a.count()), @intCast(b.count()), @intFromBool(b_first) };
}

/// `source` reading the grid split from the `grid_input` array, so one compiled kernel serves every launch width.
pub fn sourceRuntime(alloc: std.mem.Allocator, a: Part, b: Part) ![:0]u8 {
    return fuse_src.sourceRuntime(alloc, a.toSourcePart(), b.toSourcePart());
}

/// `insOf` with the grid input last.
pub fn insOfRuntime(alloc: std.mem.Allocator, a: Part, b: Part) ![]const [*:0]const u8 {
    return fuse_src.insOfRuntime(alloc, a.ins, b.ins);
}

/// `config` without the grid template ints: the launch's width is data, not part of the kernel's name.
pub fn configRuntime(alloc: std.mem.Allocator, a: Launch, b: Launch, b_first: bool) !mlx.mlx_fast_metal_kernel_config {
    return build(alloc, a, b, b_first, false);
}

fn build(alloc: std.mem.Allocator, a: Launch, b: Launch, b_first: bool, grid_template: bool) !mlx.mlx_fast_metal_kernel_config {
    if (a.threads != b.threads) return error.FuseThreadsDiffer;
    const na = a.count();
    const nb = b.count();
    var ints: std.ArrayList(IntArg) = .empty;
    defer ints.deinit(alloc);
    try ints.appendSlice(alloc, a.ints);
    for (b.ints) |i| {
        try ints.ensureUnusedCapacity(alloc, 1);
        ints.appendAssumeCapacity(.{ .name = try std.fmt.allocPrintSentinel(alloc, "{s}{s}", .{ shared_int_prefix, i.name }, 0), .value = i.value });
    }
    const values = [_]c_int{ a.tgs[0], a.tgs[1], b.tgs[0], b.tgs[1], na, nb, @intFromBool(b_first) };
    if (grid_template) for (grid_ints, values) |name, v| try ints.append(alloc, .{ .name = name, .value = v });
    const outs = try std.mem.concat(alloc, Out, &.{ a.outs, b.outs });
    defer alloc.free(outs);
    return (Launch{ .tgs = .{ na + nb, 1, 1 }, .threads = a.threads, .ints = ints.items, .outs = outs }).config();
}
