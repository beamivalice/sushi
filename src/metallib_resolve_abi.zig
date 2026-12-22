//! Link-root ABI for `metallib_catalog.resolve` so `cooler.o` (`src/tensor/kernel.zig`)
//! never imports `src/metallib_catalog.zig`, `src/arch/metallib_registry.zig`, or `sushi_trellis`.
//!
//! Link roots (`main.zig`, `host_unit.zig`, `tool_root.zig`, `bento_main.zig`, `engine_dylib.zig`,
//! `ubench_main.zig`, and engine/GPU `tests*.zig`) emit the C-ABI provider symbol via
//! `metallib_resolve_root.zig` (`exportRoot` / `exportAlways`).
const custom = @import("tensor/metallib_custom.zig");

pub const Dtype = custom.Dtype;
pub const CtVal = custom.CtVal;
pub const Resolved = custom.Resolved;
pub const RuntimeInput = custom.RuntimeInput;
pub const RuntimeTarg = custom.RuntimeTarg;
pub const max_fc_ints = custom.max_fc_ints;
pub const max_fc_bools = custom.max_fc_bools;

extern fn sushi_metallib_resolve(
    name_ptr: [*]const u8,
    name_len: usize,
    inputs_ptr: *const anyopaque,
    inputs_len: usize,
    out_dtypes_ptr: *const anyopaque,
    out_dtypes_len: usize,
    targs_ptr: *const anyopaque,
    targs_len: usize,
    out: *anyopaque,
) callconv(.c) bool;

pub fn resolve(
    name: []const u8,
    inputs: []const custom.RuntimeInput,
    out_dtypes: []const custom.Dtype,
    targs: []const custom.RuntimeTarg,
    out: *custom.Resolved,
) bool {
    return sushi_metallib_resolve(
        name.ptr,
        name.len,
        @ptrCast(inputs.ptr),
        inputs.len,
        @ptrCast(out_dtypes.ptr),
        out_dtypes.len,
        @ptrCast(targs.ptr),
        targs.len,
        @ptrCast(out),
    );
}

/// Emits the C-ABI `sushi_metallib_resolve` symbol backed by `catalog.resolve`.
pub fn exportProvider(comptime catalog: type) void {
    const Impl = struct {
        fn resolveFn(
            name_ptr: [*]const u8,
            name_len: usize,
            inputs_ptr: *const anyopaque,
            inputs_len: usize,
            out_dtypes_ptr: *const anyopaque,
            out_dtypes_len: usize,
            targs_ptr: *const anyopaque,
            targs_len: usize,
            out: *anyopaque,
        ) callconv(.c) bool {
            const inputs: [*]const custom.RuntimeInput = @ptrCast(@alignCast(inputs_ptr));
            const out_dtypes: [*]const custom.Dtype = @ptrCast(@alignCast(out_dtypes_ptr));
            const targs: [*]const custom.RuntimeTarg = @ptrCast(@alignCast(targs_ptr));
            const resolved: *custom.Resolved = @ptrCast(@alignCast(out));
            return catalog.resolve(
                name_ptr[0..name_len],
                inputs[0..inputs_len],
                out_dtypes[0..out_dtypes_len],
                targs[0..targs_len],
                resolved,
            );
        }
    };
    comptime {
        @export(&Impl.resolveFn, .{ .name = "sushi_metallib_resolve", .visibility = .hidden });
    }
}
