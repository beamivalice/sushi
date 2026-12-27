// Cooler-routed tensor/stream facade (zero libmlxc / zero @extern("mlx_*")).
// Preserves the `mlx_*` call surface backed directly by Sushi Cooler (`src/tensor/route.zig`).

const std = @import("std");
const build_options = @import("build_options");
const log_mod = @import("log.zig");
const metal = @import("metal.zig");
const io_util = @import("io_util.zig");
const metal_minify = @import("metal_minify.zig");
const expectError = @import("test_expect.zig").expectError;
pub const shared_cell = @import("shared_cell.zig");
const err_name = @import("err_name.zig");
const unit_split = @import("unit_split.zig");
const cooler_call = @import("cooler_call.zig");
const types = @import("tensor/types.zig");

// ── Opaque handle types (shared zero-import leaf `src/tensor/types.zig`) ──
pub const Array = types.Array;
pub const Stream = types.Stream;
pub const ArrayVec = types.ArrayVec;
pub const StringVec = types.StringVec;
pub const MetalKernel = types.MetalKernel;
pub const MetalKernelConfig = types.MetalKernelConfig;
pub const Dtype = types.Dtype;
pub const OptionalInt = types.OptionalInt;
pub const OptionalFloat = types.OptionalFloat;
pub const OptionalDtype = types.OptionalDtype;
// Temporary compatibility aliases until facade retirement (PR R1).
pub const mlx_array = types.Array;
pub const mlx_stream = types.Stream;
pub const mlx_vector_array = types.ArrayVec;

/// The engine of our own (`src/tensor`): every tensor/stream op routes here.
pub const engine = @import("tensor/route.zig");

/// Explicit declaration table of every `routed(...)` op exported under `-Dunits=true`
/// (`src/cooler_unit.zig`). Kept explicit instead of scanning `mlx_*` prefixes so renames
/// can never silently drop a `sushi_cooler_r_*` C-ABI symbol.
pub const routed_ops = [_][:0]const u8{
    "array_is_available",
    "array_free",
    "array_strides",
    "array_itemsize",
    "array_data_bool",
    "array_data_float32",
    "array_data_float16",
    "array_data_bfloat16",
    "array_data_int32",
    "array_data_uint16",
    "array_data_uint32",
    "array_data_uint8",
    "vector_array_free",
    "vector_array_size",
    "vector_array_get",
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "negative",
    "maximum",
    "floor",
    "round",
    "sign",
    "minimum",
    "matmul",
    "square",
    "sqrt",
    "rsqrt",
    "exp",
    "log",
    "abs",
    "tanh",
    "cos",
    "sin",
    "erf",
    "reshape",
    "transpose",
    "transpose_axes",
    "expand_dims",
    "squeeze",
    "broadcast_to",
    "take",
    "take_axis",
    "concatenate_axis",
    "pad",
    "softmax_axis",
    "argmax_axis",
    "copy",
    "view",
    "sort_axis",
    "argsort_axis",
    "topk_axis",
    "cumsum",
    "mean_axis",
    "astype",
    "equal",
    "array_equal",
    "remainder",
    "where",
    "arange",
    "full",
    "zeros",
    "ones",
    "slice",
    "slice_update",
    "power",
    "less",
    "greater",
    "greater_equal",
    "less_equal",
    "quantized_matmul",
    "gather_qmm",
    "gather_mm",
    "dequantize",
    "quantize",
    "sigmoid",
    "sum_axis",
    "max_axis",
    "sum",
    "conv1d",
    "random_normal",
    "argpartition_axis",
    "take_along_axis",
    "put_along_axis",
    "logical_and",
    "logical_or",
    "repeat_axis",
    "tile",
    "log1p",
    "logaddexp",
    "stack_axis",
    "split",
    "fast_rms_norm",
    "fast_layer_norm",
    "fast_rope",
    "fast_rope_dynamic",
    "fast_scaled_dot_product_attention",
    "any_axes",
    "random_categorical",
    "random_uniform",
    "random_bits",
    "random_randint",
    "logsumexp_axis",
    "all",
    "isfinite",
    "contiguous",
    "max",
};

fn engineDeclName(comptime name: [:0]const u8) [:0]const u8 {
    if (comptime std.mem.eql(u8, name, "array_is_available")) return "_mlx_array_is_available";
    return "mlx_" ++ name;
}

fn isListedRoutedOp(comptime name: []const u8) bool {
    @setEvalBranchQuota(10_000);
    for (routed_ops) |op_name| {
        if (std.mem.eql(u8, op_name, name)) return true;
    }
    return false;
}

fn checkEngineDecl(comptime eng_name: [:0]const u8) void {
    if (!@hasDecl(engine, eng_name)) {
        @compileError("routed_ops: engine missing '" ++ eng_name ++ "'");
    }
}

/// `name` routed directly to Sushi Cooler (`src/tensor/route.zig`).
/// Under `-Dunits=true`: `cooler.o` exports `sushi_cooler_r_<name>`; all other units call it via `@extern`.
fn routed(comptime name: [:0]const u8, comptime F: type) Spread(F, Routed(name, engineDeclName(name), F).go).Fn {
    if (comptime !isListedRoutedOp(name)) {
        @compileError("routed: '" ++ name ++ "' is not listed in routed_ops");
    }
    const R = Routed(name, engineDeclName(name), F);
    if (comptime unit_split.export_cooler) {
        @export(&R.exportRun, .{ .name = "sushi_cooler_r_" ++ name, .visibility = .hidden });
    }
    return Spread(F, R.go).pick();
}

/// Comptime check that `routed_ops` has zero duplicates and every entry is a real declaration
/// backed by `engine`.
fn validateRoutedOps() void {
    comptime {
        @setEvalBranchQuota(100_000);
        for (routed_ops, 0..) |op_name, i| {
            for (routed_ops[0..i]) |prev| {
                if (std.mem.eql(u8, prev, op_name)) {
                    @compileError("routed_ops: duplicate entry '" ++ op_name ++ "'");
                }
            }
            if (!@hasDecl(@This(), op_name)) {
                @compileError("routed_ops: unknown declaration '" ++ op_name ++ "'");
            }
            checkEngineDecl(engineDeclName(op_name));
        }
    }
}

/// Called from `src/cooler_unit.zig` under `-Dunits=true` to force-export every `routed(...)` symbol.
pub fn exportAllRouted() void {
    comptime {
        validateRoutedOps();
        for (routed_ops) |op_name| {
            if (std.mem.eql(u8, op_name, "array_free")) {
                _ = array_free_routed;
            } else {
                _ = @field(@This(), op_name);
            }
        }
    }
}

/// Comptime check that every `routed(...)` declaration in `tensor.zig` is listed in `routed_ops`,
/// `routed_ops` has zero duplicates or missing entries, and all shared C-ABI types match `tensor/types.zig`.
pub fn verifyRoutedOps() void {
    comptime {
        @setEvalBranchQuota(100_000);
        for (std.meta.declarations(@This())) |decl_name| {
            _ = &@field(@This(), decl_name);
        }
        _ = &array_free_routed;
        validateRoutedOps();

        if (mlx_array != types.Array) @compileError("mlx_array != types.Array");
        if (mlx_stream != types.Stream) @compileError("mlx_stream != types.Stream");
        if (mlx_vector_array != types.ArrayVec) @compileError("mlx_vector_array != types.ArrayVec");
        if (mlx_vector_string != types.StringVec) @compileError("mlx_vector_string != types.StringVec");
        if (mlx_fast_metal_kernel != types.MetalKernel) @compileError("mlx_fast_metal_kernel != types.MetalKernel");
        if (mlx_fast_metal_kernel_config != types.MetalKernelConfig) @compileError("mlx_fast_metal_kernel_config != types.MetalKernelConfig");
        if (mlx_dtype != types.Dtype) @compileError("mlx_dtype != types.Dtype");
        if (mlx_optional_int != types.OptionalInt) @compileError("mlx_optional_int != types.OptionalInt");
        if (mlx_optional_float != types.OptionalFloat) @compileError("mlx_optional_float != types.OptionalFloat");
        if (mlx_optional_dtype != types.OptionalDtype) @compileError("mlx_optional_dtype != types.OptionalDtype");
        if (@typeInfo(types.Dtype).@"enum".tag_type != c_int) @compileError("types.Dtype tag_type != c_int");
    }
}

/// A call `fault` may take: one that reports failure by its `c_int` and carries a stream, so it makes a result. A call
/// on the stream handle itself makes none: a fault there would skip a free and take the fault the next op is owed.
fn faultable(comptime name: []const u8, comptime F: type) bool {
    if (std.mem.startsWith(u8, name, "stream_") or std.mem.startsWith(u8, name, "mlx_stream_")) return false;
    const info = @typeInfo(F).@"fn";
    if (info.return_type.? != c_int) return false;
    for (info.param_types) |T| if (T == mlx_stream) return true;
    return false;
}

/// TEST-ONLY: whether the armed `fault` fails this call. It fails at the call's entry, before anything runs, as a
/// refusal of the engine leaves a result slot unassigned.
inline fn faultAtEntry() bool {
    return if (comptime build_options.test_seams) fault.hit() else false;
}

const disabled_shape_sentinel: [8]c_int = @splat(0);
const disabled_stride_sentinel: [8]usize = @splat(0);

/// Fail-closed stub returned when an unrouted non-engine handle reaches a zero-MLX entry point.
fn mlxDisabled(comptime name: [:0]const u8, comptime R: type) R {
    latchError("[mlx] disabled in this build: " ++ name);
    if (R == void) return;
    if (R == c_int) return 1;
    if (R == bool) return false;
    if (R == usize) return 0;
    if (R == mlx_dtype) return .float32;
    if (R == [*:0]const u8) return "";
    if (R == [*]const c_int) return &disabled_shape_sentinel;
    if (R == [*]const usize) return &disabled_stride_sentinel;
    return switch (@typeInfo(R)) {
        .optional => null,
        .@"struct" => .{},
        else => @compileError("mlxDisabled: unsupported return type " ++ @typeName(R) ++ " for " ++ name),
    };
}

/// Returns an empty handle with a null `ctx`.
fn emptyHandle(comptime T: type) fn () T {
    return struct {
        fn f() T {
            return .{};
        }
    }.f;
}

fn Routed(comptime name: [:0]const u8, comptime eng_name: [:0]const u8, comptime F: type) type {
    const info = @typeInfo(F).@"fn";
    const R = info.return_type.?;
    return struct {
        const Args = std.meta.ArgsTuple(F);
        const sym = "sushi_cooler_r_" ++ name;

        fn exportRun(a_ptr: *const anyopaque, o_ptr: *anyopaque) callconv(.c) void {
            const args: Args = if (comptime @sizeOf(Args) == 0)
                .{}
            else
                @as(*const Args, @ptrCast(@alignCast(a_ptr))).*;
            const res = goLocal(args);
            if (comptime @sizeOf(R) != 0) {
                @as(*R, @ptrCast(@alignCast(o_ptr))).* = res;
            }
        }

        inline fn go(args: Args) R {
            if (comptime unit_split.call_cooler_extern) {
                const entry = @extern(*const fn (*const anyopaque, *anyopaque) callconv(.c) void, .{ .name = sym });
                var dummy_a: u8 = 0;
                const a_ptr: *const anyopaque = if (comptime @sizeOf(Args) == 0)
                    @ptrCast(&dummy_a)
                else
                    @ptrCast(&args);
                var out: R = undefined;
                var dummy_o: u8 = 0;
                const o_ptr: *anyopaque = if (comptime @sizeOf(R) == 0)
                    @ptrCast(&dummy_o)
                else
                    @ptrCast(&out);
                entry(a_ptr, o_ptr);
                return out;
            }
            return goLocal(args);
        }

        inline fn goLocal(args: Args) R {
            if (comptime faultable(name, F)) if (faultAtEntry()) return 1;
            if (comptime std.mem.eql(u8, name, "array_free")) {
                if (engine.isOurs(args[0])) return engine.mlx_array_free(args[0]);
                return 0;
            }
            switch (engine.side(args)) {
                .engine => {
                    if (@hasDecl(engine, eng_name)) return @call(.auto, @field(engine, eng_name), args);
                    @compileError("routed: the engine has no " ++ eng_name);
                },
                .leak => return if (R == c_int) blk: {
                    engine.traceRefusal();
                    break :blk engine.refuse(name, "an MLX stream inside a forward of the engine");
                } else mlxDisabled(name, R),
                .mlx => return if (R == c_int)
                    engine.refuse(name, "mlx disabled in this build")
                else
                    mlxDisabled(name, R),
            }
        }
    };
}

/// A function of F's parameters that hands them to `go` as a tuple.
fn Spread(comptime F: type, comptime go: anytype) type {
    const info = @typeInfo(F).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    return struct {
        const Fn = @TypeOf(pick());

        fn f0() R {
            return go(.{});
        }
        fn f1(a: P[0].?) R {
            return go(.{a});
        }
        fn f2(a: P[0].?, b: P[1].?) R {
            return go(.{ a, b });
        }
        fn f3(a: P[0].?, b: P[1].?, c: P[2].?) R {
            return go(.{ a, b, c });
        }
        fn f4(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?) R {
            return go(.{ a, b, c, d });
        }
        fn f5(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?) R {
            return go(.{ a, b, c, d, e });
        }
        fn f6(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?) R {
            return go(.{ a, b, c, d, e, f });
        }
        fn f7(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?) R {
            return go(.{ a, b, c, d, e, f, g });
        }
        fn f8(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?) R {
            return go(.{ a, b, c, d, e, f, g, h });
        }
        fn f11(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?, j: P[9].?, k: P[10].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i, j, k });
        }
        fn f13(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?, j: P[9].?, k: P[10].?, l: P[11].?, m: P[12].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i, j, k, l, m });
        }
        fn f14(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?, j: P[9].?, k: P[10].?, l: P[11].?, m: P[12].?, n: P[13].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i, j, k, l, m, n });
        }
        fn f17(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?, j: P[9].?, k: P[10].?, l: P[11].?, m: P[12].?, n: P[13].?, o: P[14].?, p: P[15].?, q: P[16].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q });
        }
        fn f9(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i });
        }
        fn f10(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?, e: P[4].?, f: P[5].?, g: P[6].?, h: P[7].?, i: P[8].?, j: P[9].?) R {
            return go(.{ a, b, c, d, e, f, g, h, i, j });
        }
        fn pick() switch (P.len) {
            0 => @TypeOf(f0),
            1 => @TypeOf(f1),
            2 => @TypeOf(f2),
            3 => @TypeOf(f3),
            4 => @TypeOf(f4),
            5 => @TypeOf(f5),
            6 => @TypeOf(f6),
            7 => @TypeOf(f7),
            8 => @TypeOf(f8),
            9 => @TypeOf(f9),
            10 => @TypeOf(f10),
            11 => @TypeOf(f11),
            13 => @TypeOf(f13),
            14 => @TypeOf(f14),
            17 => @TypeOf(f17),
            else => @compileError("add an arity of " ++ std.fmt.comptimePrint("{d}", .{P.len})),
        } {
            return switch (P.len) {
                0 => f0,
                1 => f1,
                2 => f2,
                3 => f3,
                4 => f4,
                5 => f5,
                6 => f6,
                7 => f7,
                8 => f8,
                9 => f9,
                10 => f10,
                11 => f11,
                13 => f13,
                14 => f14,
                17 => f17,
                else => unreachable,
            };
        }
    };
}

// ── Enums ──
pub const mlx_dtype = types.Dtype;

// ── Optional types ──
pub const mlx_optional_int = types.OptionalInt;
pub const mlx_optional_float = types.OptionalFloat;

// ── Stream ──
pub const mlx_stream_new = emptyHandle(mlx_stream);
pub fn mlx_stream_free(_: mlx_stream) c_int {
    return 0;
}

/// True when the stream targets the Cooler GPU engine.
pub fn streamIsGpu(s: mlx_stream) bool {
    return engine.isStream(s);
}
pub fn mlx_synchronize(s: mlx_stream) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_synchronize", @TypeOf(mlx_synchronize), .{s});
    if (engine.isStream(s)) return engine.mlx_synchronize(s);
    return 0;
}

// Metal
pub const array_is_available = routed("array_is_available", fn (res: *bool, arr: mlx_array) callconv(.c) c_int);
pub const _mlx_array_is_available = array_is_available;

// Array creation
pub const mlx_array_new = emptyHandle(mlx_array);
pub fn mlx_array_new_int(val: c_int) mlx_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_new_int", @TypeOf(mlx_array_new_int), .{val});
    return engine.mlx_array_new_int(val);
}
pub fn mlx_array_new_float(val: f32) mlx_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_new_float", @TypeOf(mlx_array_new_float), .{val});
    return engine.mlx_array_new_float(val);
}
pub fn mlx_array_new_bool(val: bool) mlx_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_new_bool", @TypeOf(mlx_array_new_bool), .{val});
    return engine.mlx_array_new_bool(val);
}
pub fn mlx_array_new_data(data: ?*const anyopaque, shape: [*]const c_int, dim: c_int, dtype: mlx_dtype) mlx_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_new_data", @TypeOf(mlx_array_new_data), .{ data, shape, dim, dtype });
    return engine.mlx_array_new_data(data, shape, dim, dtype);
}
/// An engine maker may fail when its pool refuses a buffer and hands back an empty handle.
pub const HostArrayRefused = error{HostArrayRefused};

/// A host array just made, or the error of a host that could not make it.
pub fn made(a: mlx_array) HostArrayRefused!mlx_array {
    return if (a.ctx == null) error.HostArrayRefused else a;
}
pub fn newData(data: ?*const anyopaque, shape: []const c_int, dtype: mlx_dtype) HostArrayRefused!mlx_array {
    return made(mlx_array_new_data(data, shape.ptr, @intCast(shape.len), dtype));
}
pub fn newInt(val: c_int) HostArrayRefused!mlx_array {
    return made(mlx_array_new_int(val));
}
pub fn newFloat(val: f32) HostArrayRefused!mlx_array {
    return made(mlx_array_new_float(val));
}
pub fn newBool(val: bool) HostArrayRefused!mlx_array {
    return made(mlx_array_new_bool(val));
}
const array_free_routed = routed("array_free", fn (arr: mlx_array) callconv(.c) c_int);

/// An empty handle holds nothing.
pub fn array_free(arr: mlx_array) c_int {
    return if (arr.ctx == null) 0 else array_free_routed(arr);
}
pub const mlx_array_free = array_free;
pub fn mlx_array_set(arr: *mlx_array, src: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_set", @TypeOf(mlx_array_set), .{ arr, src });
    if (engine.isOurs(src) or engine.isOurs(arr.*)) return engine.mlx_array_set(arr, src);
    return if (src.ctx == null) 0 else engine.refuse("mlx_array_set", "mlx disabled in this build");
}

// Array info
/// TEST-ONLY count of the array shape, size and dtype queries; a release build carries no counter.
pub inline fn queryCount() u64 {
    if (comptime !build_options.test_seams) return 0;
    return test_state_cell.get().query_count;
}

pub inline fn mlx_array_ndim(arr: mlx_array) usize {
    if (comptime build_options.test_seams) test_state_cell.get().query_count += 1;
    if (engine.isOurs(arr)) return engine.ndim(arr);
    return mlxDisabled("mlx_array_ndim", usize);
}
pub inline fn mlx_array_shape(arr: mlx_array) [*]const c_int {
    if (comptime build_options.test_seams) test_state_cell.get().query_count += 1;
    if (engine.isOurs(arr)) return engine.shape(arr);
    return mlxDisabled("mlx_array_shape", [*]const c_int);
}
pub inline fn mlx_array_size(arr: mlx_array) usize {
    if (comptime build_options.test_seams) test_state_cell.get().query_count += 1;
    if (engine.isOurs(arr)) return engine.size(arr);
    return mlxDisabled("mlx_array_size", usize);
}
pub inline fn mlx_array_dtype(arr: mlx_array) mlx_dtype {
    if (comptime build_options.test_seams) test_state_cell.get().query_count += 1;
    if (engine.isOurs(arr)) return engine.dtypeOf(arr);
    return mlxDisabled("mlx_array_dtype", mlx_dtype);
}
pub const array_strides = routed("array_strides", fn (arr: mlx_array) callconv(.c) [*]const usize);
pub const mlx_array_strides = array_strides;
pub fn mlx_array_eval(arr: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_eval", @TypeOf(mlx_array_eval), .{arr});
    if (faultAtEntry()) return 1;
    if (arr.ctx == null) {
        latchError("[mlx] eval: an empty handle, the result of an op that failed");
        return 1;
    }
    if (engine.isOurs(arr)) return engine.mlx_array_eval(arr);
    return engine.refuse("mlx_array_eval", "mlx disabled in this build");
}
pub const array_itemsize = routed("array_itemsize", fn (arr: mlx_array) callconv(.c) usize);
pub const mlx_array_itemsize = array_itemsize;

// Scalar access
pub fn mlx_array_item_float32(res: *f32, arr: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_item_float32", @TypeOf(mlx_array_item_float32), .{ res, arr });
    if (engine.isOurs(arr)) return engine.item(f32, res, arr);
    return engine.refuse("mlx_array_item_float32", "mlx disabled in this build");
}
pub fn mlx_array_item_int32(res: *i32, arr: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_item_int32", @TypeOf(mlx_array_item_int32), .{ res, arr });
    if (engine.isOurs(arr)) return engine.item(i32, res, arr);
    return engine.refuse("mlx_array_item_int32", "mlx disabled in this build");
}

// Data access
pub const array_data_bool = routed("array_data_bool", fn (arr: mlx_array) callconv(.c) ?[*]const bool);
pub const mlx_array_data_bool = array_data_bool;
pub const array_data_float32 = routed("array_data_float32", fn (arr: mlx_array) callconv(.c) ?[*]const f32);
pub const mlx_array_data_float32 = array_data_float32;
pub const array_data_float16 = routed("array_data_float16", fn (arr: mlx_array) callconv(.c) ?[*]const f16);
pub const mlx_array_data_float16 = array_data_float16;
pub const array_data_bfloat16 = routed("array_data_bfloat16", fn (arr: mlx_array) callconv(.c) ?[*]const u16);
pub const mlx_array_data_bfloat16 = array_data_bfloat16;
pub const array_data_int32 = routed("array_data_int32", fn (arr: mlx_array) callconv(.c) ?[*]const i32);
pub const mlx_array_data_int32 = array_data_int32;
pub const array_data_uint16 = routed("array_data_uint16", fn (arr: mlx_array) callconv(.c) ?[*]const u16);
pub const mlx_array_data_uint16 = array_data_uint16;
pub const array_data_uint32 = routed("array_data_uint32", fn (arr: mlx_array) callconv(.c) ?[*]const u32);
pub const mlx_array_data_uint32 = array_data_uint32;
pub const array_data_uint8 = routed("array_data_uint8", fn (arr: mlx_array) callconv(.c) ?[*]const u8);
pub const mlx_array_data_uint8 = array_data_uint8;

/// `arr`'s evaluated elements for a readback that steers no shape (docs/bill_redesign.md#recorder): in a dry recording
/// on the engine, made-up ones, each word below `below` when given (`engine.hostResult`); elsewhere its bytes.
pub fn hostResult(comptime T: type, arr: mlx_array, below: ?u32) ![]const T {
    if (engine.isOurs(arr)) return engine.hostResult(T, arr, below);
    return error.HostRead;
}

// Vector array
pub fn mlx_vector_array_new() mlx_vector_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_array_new", @TypeOf(mlx_vector_array_new), .{});
    return engine.mlx_vector_array_new();
}
pub fn mlx_vector_array_new_data(data: [*]const mlx_array, size: usize) mlx_vector_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_array_new_data", @TypeOf(mlx_vector_array_new_data), .{ data, size });
    return engine.mlx_vector_array_new_data(data, size);
}
pub const vector_array_free = routed("vector_array_free", fn (vec: mlx_vector_array) callconv(.c) c_int);
pub const mlx_vector_array_free = vector_array_free;
pub const vector_array_size = routed("vector_array_size", fn (vec: mlx_vector_array) callconv(.c) usize);
pub const mlx_vector_array_size = vector_array_size;
pub const vector_array_get = routed("vector_array_get", fn (res: *mlx_array, vec: mlx_vector_array, idx: usize) callconv(.c) c_int);
pub const mlx_vector_array_get = vector_array_get;
pub fn mlx_vector_array_new_value(val: mlx_array) mlx_vector_array {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_array_new_value", @TypeOf(mlx_vector_array_new_value), .{val});
    return engine.mlx_vector_array_new_value(val);
}
pub fn mlx_vector_array_append_value(vec: mlx_vector_array, val: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_array_append_value", @TypeOf(mlx_vector_array_append_value), .{ vec, val });
    if (engine.isVec(vec)) return engine.mlx_vector_array_append_value(vec, val);
    return engine.refuse("mlx_vector_array_append_value", "mlx disabled in this build");
}

// ── Ops ──
pub const add = routed("add", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_add = add;
pub const subtract = routed("subtract", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_subtract = subtract;
pub const multiply = routed("multiply", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_multiply = multiply;
pub const divide = routed("divide", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_divide = divide;
pub const floor_divide = routed("floor_divide", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_floor_divide = floor_divide;
pub const negative = routed("negative", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_negative = negative;
pub const maximum = routed("maximum", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_maximum = maximum;
pub const floor = routed("floor", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_floor = floor;
pub const round = routed("round", fn (res: *mlx_array, a: mlx_array, decimals: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_round = round;
pub const sign = routed("sign", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sign = sign;
pub const minimum = routed("minimum", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_minimum = minimum;
pub const matmul = routed("matmul", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_matmul = matmul;
pub const square = routed("square", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_square = square;
pub const sqrt = routed("sqrt", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sqrt = sqrt;
pub const rsqrt = routed("rsqrt", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_rsqrt = rsqrt;
pub const exp = routed("exp", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_exp = exp;
pub const log = routed("log", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_log = log;
pub const abs = routed("abs", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_abs = abs;
pub const tanh = routed("tanh", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_tanh = tanh;
pub const cos = routed("cos", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_cos = cos;
pub const sin = routed("sin", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sin = sin;
pub const erf = routed("erf", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_erf = erf;

pub const reshape = routed("reshape", fn (res: *mlx_array, a: mlx_array, shape: [*]const c_int, shape_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_reshape = reshape;
pub const transpose = routed("transpose", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_transpose = transpose;
pub const transpose_axes = routed("transpose_axes", fn (res: *mlx_array, a: mlx_array, axes: [*]const c_int, axes_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_transpose_axes = transpose_axes;
pub const expand_dims = routed("expand_dims", fn (res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_expand_dims = expand_dims;
pub const squeeze = routed("squeeze", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_squeeze = squeeze;
pub const broadcast_to = routed("broadcast_to", fn (res: *mlx_array, a: mlx_array, shape: [*]const c_int, shape_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_broadcast_to = broadcast_to;

pub const take = routed("take", fn (res: *mlx_array, a: mlx_array, indices: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_take = take;
pub const take_axis = routed("take_axis", fn (res: *mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_take_axis = take_axis;

pub const concatenate_axis = routed("concatenate_axis", fn (res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_concatenate_axis = concatenate_axis;
pub const pad = routed("pad", fn (res: *mlx_array, a: mlx_array, axes: [*]const c_int, axes_num: usize, low_pad: [*]const c_int, low_pad_num: usize, high_pad: [*]const c_int, high_pad_num: usize, pad_value: mlx_array, mode: [*:0]const u8, s: mlx_stream) callconv(.c) c_int);
pub const mlx_pad = pad;

pub const softmax_axis = routed("softmax_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, precise: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_softmax_axis = softmax_axis;
pub const argmax_axis = routed("argmax_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_argmax_axis = argmax_axis;

pub const copy = routed("copy", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_copy = copy;
pub const view = routed("view", fn (res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_view = view;
pub const sort_axis = routed("sort_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sort_axis = sort_axis;
pub const argsort_axis = routed("argsort_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_argsort_axis = argsort_axis;
pub const topk_axis = routed("topk_axis", fn (res: *mlx_array, a: mlx_array, k: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_topk_axis = topk_axis;
pub const cumsum = routed("cumsum", fn (res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_cumsum = cumsum;

pub const mean_axis = routed("mean_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_mean_axis = mean_axis;

pub const astype = routed("astype", fn (res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_astype = astype;

pub const equal = routed("equal", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_equal = equal;
pub const array_equal = routed("array_equal", fn (res: *mlx_array, a: mlx_array, b: mlx_array, equal_nan: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_array_equal = array_equal;
pub const remainder = routed("remainder", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_remainder = remainder;
pub const where = routed("where", fn (res: *mlx_array, condition: mlx_array, x: mlx_array, y: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_where = where;

pub const arange = routed("arange", fn (res: *mlx_array, start: f64, stop: f64, step: f64, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_arange = arange;
pub const full = routed("full", fn (res: *mlx_array, shape: [*]const c_int, shape_num: usize, val: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_full = full;
pub const zeros = routed("zeros", fn (res: *mlx_array, shape: [*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_zeros = zeros;
pub const ones = routed("ones", fn (res: *mlx_array, shape: [*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_ones = ones;

pub const slice = routed("slice", fn (res: *mlx_array, a: mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_slice = slice;
pub const slice_update = routed("slice_update", fn (res: *mlx_array, src: mlx_array, update: mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_slice_update = slice_update;

pub const power = routed("power", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_power = power;
pub const less = routed("less", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_less = less;
pub const greater = routed("greater", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_greater = greater;
pub const greater_equal = routed("greater_equal", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_greater_equal = greater_equal;
pub const less_equal = routed("less_equal", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_less_equal = less_equal;

// Quantized matmul
pub const quantized_matmul = routed("quantized_matmul", fn (res: *mlx_array, x: mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, transpose_w: bool, group_size: mlx_optional_int, bits: mlx_optional_int, mode: [*:0]const u8, s: mlx_stream) callconv(.c) c_int);
pub const mlx_quantized_matmul = quantized_matmul;

// Gathered quantized matmul (for MoE expert dispatch)
pub const gather_qmm = routed("gather_qmm", fn (res: *mlx_array, x: mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, lhs_indices: mlx_array, rhs_indices: mlx_array, transpose_w: bool, group_size: mlx_optional_int, bits: mlx_optional_int, mode: [*:0]const u8, sorted_indices: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_gather_qmm = gather_qmm;
// Dense gathered matmul — the unquantized analog of gather_qmm, used for bf16
// MoE expert dispatch. No transpose flag: `b` must already be [..., in, out].
pub const gather_mm = routed("gather_mm", fn (res: *mlx_array, a: mlx_array, b: mlx_array, lhs_indices: mlx_array, rhs_indices: mlx_array, sorted_indices: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_gather_mm = gather_mm;

// Dequantize (fallback)
pub const dequantize = routed("dequantize", fn (res: *mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, group_size: mlx_optional_int, bits: mlx_optional_int, mode: [*:0]const u8, global_scale: mlx_array, dtype: mlx_optional_dtype, s: mlx_stream) callconv(.c) c_int);
pub const mlx_dequantize = dequantize;

// Quantize (affine group-wise). Returns a vector_array of [q, scales, biases].
// Used by the KV cache quantization path; see src/kv_quant.zig.
pub const quantize = routed("quantize", fn (res: *mlx_vector_array, w: mlx_array, group_size: mlx_optional_int, bits: mlx_optional_int, mode: [*:0]const u8, global_scale: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_quantize = quantize;

// Additional ops for MoE / GatedDeltaNet
pub const sigmoid = routed("sigmoid", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sigmoid = sigmoid;
pub const sum_axis = routed("sum_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sum_axis = sum_axis;
pub const max_axis = routed("max_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_max_axis = max_axis;
pub const sum = routed("sum", fn (res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_sum = sum;
pub const conv1d = routed("conv1d", fn (res: *mlx_array, input: mlx_array, weight: mlx_array, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_conv1d = conv1d;
// Seed-exact normal noise: pair with mlx_random_key(seed).
pub const random_normal = routed("random_normal", fn (res: *mlx_array, shape: [*]const c_int, shape_num: usize, dtype: mlx_dtype, loc: f32, scale: f32, key: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_random_normal = random_normal;
pub const argpartition_axis = routed("argpartition_axis", fn (res: *mlx_array, a: mlx_array, kth: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_argpartition_axis = argpartition_axis;
pub const take_along_axis = routed("take_along_axis", fn (res: *mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_take_along_axis = take_along_axis;
pub const put_along_axis = routed("put_along_axis", fn (res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_put_along_axis = put_along_axis;
pub const logical_and = routed("logical_and", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_logical_and = logical_and;
pub const logical_or = routed("logical_or", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_logical_or = logical_or;
pub const repeat_axis = routed("repeat_axis", fn (res: *mlx_array, arr: mlx_array, repeats: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_repeat_axis = repeat_axis;
pub const tile = routed("tile", fn (res: *mlx_array, arr: mlx_array, reps: [*]const c_int, reps_num: usize, s: mlx_stream) callconv(.c) c_int);
pub const mlx_tile = tile;
pub const log1p = routed("log1p", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_log1p = log1p;
pub const logaddexp = routed("logaddexp", fn (res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_logaddexp = logaddexp;
pub const stack_axis = routed("stack_axis", fn (res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_stack_axis = stack_axis;
pub const split = routed("split", fn (res: *mlx_vector_array, a: mlx_array, num_splits: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int);
pub const mlx_split = split;

pub const mlx_optional_dtype = types.OptionalDtype;

// ── Fast ops ──
pub const fast_rms_norm = routed("fast_rms_norm", fn (res: *mlx_array, x: mlx_array, weight: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int);
pub const mlx_fast_rms_norm = fast_rms_norm;
pub const fast_layer_norm = routed("fast_layer_norm", fn (res: *mlx_array, x: mlx_array, weight: mlx_array, bias: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int);
pub const mlx_fast_layer_norm = fast_layer_norm;
pub const fast_rope = routed("fast_rope", fn (res: *mlx_array, x: mlx_array, dims: c_int, traditional: bool, base: mlx_optional_float, scale: f32, offset: c_int, freqs: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_fast_rope = fast_rope;
// `mlx_fast_rope_dynamic` accepts a per-row offset array (shape [B], int32) so a single
// kernel launch handles N requests at different KV positions during batched decode.
pub const fast_rope_dynamic = routed("fast_rope_dynamic", fn (res: *mlx_array, x: mlx_array, dims: c_int, traditional: bool, base: mlx_optional_float, scale: f32, offset: mlx_array, freqs: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_fast_rope_dynamic = fast_rope_dynamic;
pub const fast_scaled_dot_product_attention = routed("fast_scaled_dot_product_attention", fn (res: *mlx_array, queries: mlx_array, keys: mlx_array, values: mlx_array, scale: f32, mask_mode: [*:0]const u8, mask_arr: mlx_array, sinks: mlx_array, force_fused: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_fast_scaled_dot_product_attention = fast_scaled_dot_product_attention;

// ── Vector of strings (for custom metal kernels) ──
pub const mlx_vector_string = types.StringVec;
pub fn mlx_vector_string_new_data(data: [*]const [*:0]const u8, size: usize) mlx_vector_string {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_string_new_data", @TypeOf(mlx_vector_string_new_data), .{ data, size });
    return engine.stringsNew(data, size);
}
pub fn mlx_vector_string_free(vec: mlx_vector_string) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_vector_string_free", @TypeOf(mlx_vector_string_free), .{vec});
    if (engine.isStrings(vec)) engine.stringsFree(vec);
    return 0;
}

// ── Custom Metal kernels ──
pub const mlx_fast_metal_kernel_config = types.MetalKernelConfig;
pub fn mlx_fast_metal_kernel_config_new() mlx_fast_metal_kernel_config {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_new", @TypeOf(mlx_fast_metal_kernel_config_new), .{});
    return engine.configNew();
}

pub fn mlx_fast_metal_kernel_config_free(cls: mlx_fast_metal_kernel_config) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_free", @TypeOf(mlx_fast_metal_kernel_config_free), .{cls});
    if (engine.isConfig(cls)) engine.configFree(cls);
    return 0;
}
pub fn mlx_fast_metal_kernel_config_add_output_arg(cls: mlx_fast_metal_kernel_config, shape: [*]const c_int, size: usize, dtype: mlx_dtype) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_add_output_arg", @TypeOf(mlx_fast_metal_kernel_config_add_output_arg), .{ cls, shape, size, dtype });
    if (engine.isConfig(cls)) return engine.configOutput(cls, shape, size, dtype);
    return engine.refuse("mlx_fast_metal_kernel_config_add_output_arg", "mlx disabled in this build");
}
pub fn mlx_fast_metal_kernel_config_set_grid(cls: mlx_fast_metal_kernel_config, g1: c_int, g2: c_int, g3: c_int) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_set_grid", @TypeOf(mlx_fast_metal_kernel_config_set_grid), .{ cls, g1, g2, g3 });
    if (engine.isConfig(cls)) {
        engine.configOf(cls).grid = .{ g1, g2, g3 };
        return 0;
    }
    return engine.refuse("mlx_fast_metal_kernel_config_set_grid", "mlx disabled in this build");
}
pub fn mlx_fast_metal_kernel_config_set_thread_group(cls: mlx_fast_metal_kernel_config, t1: c_int, t2: c_int, t3: c_int) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_set_thread_group", @TypeOf(mlx_fast_metal_kernel_config_set_thread_group), .{ cls, t1, t2, t3 });
    if (engine.isConfig(cls)) {
        engine.configOf(cls).group = .{ t1, t2, t3 };
        return 0;
    }
    return engine.refuse("mlx_fast_metal_kernel_config_set_thread_group", "mlx disabled in this build");
}
pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(cls: mlx_fast_metal_kernel_config, name: [*:0]const u8, dtype: mlx_dtype) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_add_template_arg_dtype", @TypeOf(mlx_fast_metal_kernel_config_add_template_arg_dtype), .{ cls, name, dtype });
    if (engine.isConfig(cls)) return engine.configTemplate(cls, name, .{ .dtype = dtype });
    return engine.refuse("mlx_fast_metal_kernel_config_add_template_arg_dtype", "mlx disabled in this build");
}
pub const any_axes = routed("any_axes", fn (res: *mlx_array, a: mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_any_axes = any_axes;
pub fn mlx_fast_metal_kernel_config_add_template_arg_int(cls: mlx_fast_metal_kernel_config, name: [*:0]const u8, value: c_int) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_add_template_arg_int", @TypeOf(mlx_fast_metal_kernel_config_add_template_arg_int), .{ cls, name, value });
    if (engine.isConfig(cls)) return engine.configTemplate(cls, name, .{ .int = value });
    return engine.refuse("mlx_fast_metal_kernel_config_add_template_arg_int", "mlx disabled in this build");
}
pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(cls: mlx_fast_metal_kernel_config, name: [*:0]const u8, value: bool) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_config_add_template_arg_bool", @TypeOf(mlx_fast_metal_kernel_config_add_template_arg_bool), .{ cls, name, value });
    if (engine.isConfig(cls)) return engine.configTemplate(cls, name, .{ .boolean = value });
    return engine.refuse("mlx_fast_metal_kernel_config_add_template_arg_bool", "mlx disabled in this build");
}

pub const mlx_fast_metal_kernel = types.MetalKernel;
var raw_source_env: ?bool = null;

/// Every custom kernel enters the engine with its source and header minified once, the header without unused helpers.
/// `SUSHI_KERNEL_RAW_SOURCE=1` passes them as written, so a Metal compile error names the source lines.
pub fn mlx_fast_metal_kernel_new(name: [*:0]const u8, input_names: mlx_vector_string, output_names: mlx_vector_string, source: [*:0]const u8, header: [*:0]const u8, ensure_row_contiguous: bool, atomic_outputs: bool) mlx_fast_metal_kernel {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_new", @TypeOf(mlx_fast_metal_kernel_new), .{ name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs });
    if (io_util.diagEnvOnCached(&raw_source_env, "SUSHI_KERNEL_RAW_SOURCE")) return kernelNewSource(name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
    const alloc = std.heap.page_allocator;
    const text = minifiedText(alloc, source, header) catch return kernelNewSource(name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
    defer alloc.free(text.source);
    defer alloc.free(text.header);
    return kernelNewSource(name, input_names, output_names, text.source, text.header, ensure_row_contiguous, atomic_outputs);
}

/// A kernel's source and header minified, the header without the helpers the source never reaches.
fn minifiedText(alloc: std.mem.Allocator, source: [*:0]const u8, header: [*:0]const u8) !struct { source: [:0]u8, header: [:0]u8 } {
    const src = try metal_minify.minify(alloc, std.mem.span(source));
    errdefer alloc.free(src);
    const whole = try metal_minify.minify(alloc, std.mem.span(header));
    defer alloc.free(whole);
    return .{ .source = src, .header = try metal_minify.shake(alloc, whole, src) };
}

/// The kernel exactly as given, its strings copied, owned by the Cooler engine.
pub fn kernelNewSource(name: [*:0]const u8, input_names: mlx_vector_string, output_names: mlx_vector_string, source: [*:0]const u8, header: [*:0]const u8, ensure_row_contiguous: bool, atomic_outputs: bool) mlx_fast_metal_kernel {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_kernelNewSource", @TypeOf(kernelNewSource), .{ name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs });
    return engine.kernelNative(name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
}

pub fn mlx_fast_metal_kernel_free(cls: mlx_fast_metal_kernel) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_free", @TypeOf(mlx_fast_metal_kernel_free), .{cls});
    if (cls.ctx == null) return 0;
    engine.kernelFree(cls);
    return 0;
}
/// A kernel's one output written over `into` on the engine's stream (`engine.kernelApplyInto`).
pub fn kernelApplyInto(outputs: *mlx_vector_array, cls: mlx_fast_metal_kernel, inputs: mlx_vector_array, config: mlx_fast_metal_kernel_config, s: mlx_stream, into: mlx_array) ?c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_kernelApplyInto", @TypeOf(kernelApplyInto), .{ outputs, cls, inputs, config, s, into });
    return switch (engine.side(.{ inputs, config, s })) {
        .engine => if (faultAtEntry()) 1 else engine.kernelApplyInto(outputs, cls, inputs, config, into),
        else => null,
    };
}

/// A custom kernel applied into `dsts` on the engine's stream (`engine.kernelApplyInPlace`).
pub fn kernelApplyInPlace(cls: mlx_fast_metal_kernel, inputs: mlx_vector_array, config: mlx_fast_metal_kernel_config, s: mlx_stream, dsts: []const mlx_array) ?c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_kernelApplyInPlace", @TypeOf(kernelApplyInPlace), .{ cls, inputs, config, s, dsts });
    return switch (engine.side(.{ inputs, config, s })) {
        .engine => if (faultAtEntry()) 1 else engine.kernelApplyInPlace(cls, inputs, config, dsts),
        else => null,
    };
}

/// A kernel whose last output is the engine's counter page on the engine's stream (`engine.kernelApplyCounted`).
pub fn kernelApplyCounted(outputs: *mlx_vector_array, cls: mlx_fast_metal_kernel, inputs: mlx_vector_array, config: mlx_fast_metal_kernel_config, s: mlx_stream) ?c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_kernelApplyCounted", @TypeOf(kernelApplyCounted), .{ outputs, cls, inputs, config, s });
    return switch (engine.side(.{ inputs, config, s })) {
        .engine => if (faultAtEntry()) 1 else engine.kernelApplyCounted(outputs, cls, inputs, config),
        else => null,
    };
}

/// 32-byte horizontal multi-kernel grid geometry passed inline via `kernel.ConstParams.of(...)`
/// (zero arena allocation, zero FC slots, single PSO across all grid widths).
pub const HorizontalGridParams = @import("metal_compose.zig").HorizontalGridParams;

pub fn mlx_fast_metal_kernel_apply(outputs: *mlx_vector_array, cls: mlx_fast_metal_kernel, inputs: mlx_vector_array, config: mlx_fast_metal_kernel_config, s: mlx_stream) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_fast_metal_kernel_apply", @TypeOf(mlx_fast_metal_kernel_apply), .{ outputs, cls, inputs, config, s });
    return switch (engine.side(.{ inputs, config, s })) {
        .engine => if (faultAtEntry()) 1 else engine.mlx_fast_metal_kernel_apply(outputs, cls, inputs, config, s),
        .leak => engine.refuse("mlx_fast_metal_kernel_apply", "an MLX stream inside a forward of the engine"),
        .mlx => engine.refuse("mlx_fast_metal_kernel_apply", "mlx disabled in this build"),
    };
}

/// Applies a horizontally fused kernel with inline 32-byte `HorizontalGridParams` bound via
/// `kernel.ConstParams.of(...)` (`Pass.bytes`, zero arena allocation, zero grid FCs).
pub fn kernelApplyHorizontal(
    outputs: *mlx_vector_array,
    cls: mlx_fast_metal_kernel,
    inputs: mlx_vector_array,
    config: mlx_fast_metal_kernel_config,
    s: mlx_stream,
    grid: *const HorizontalGridParams,
) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_kernelApplyHorizontal", @TypeOf(kernelApplyHorizontal), .{ outputs, cls, inputs, config, s, grid });
    return switch (engine.side(.{ inputs, config, s })) {
        .engine => if (faultAtEntry()) 1 else engine.kernelApplyHorizontal(outputs, cls, inputs, config, s, grid),
        .leak => engine.refuse("kernelApplyHorizontal", "an MLX stream inside a forward of the engine"),
        .mlx => engine.refuse("kernelApplyHorizontal", "mlx disabled in this build"),
    };
}

// ── Random ──
pub const random_categorical = routed("random_categorical", fn (res: *mlx_array, logits: mlx_array, axis: c_int, key: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_random_categorical = random_categorical;
pub fn mlx_random_key(res: *mlx_array, seed: u64) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_random_key", @TypeOf(mlx_random_key), .{ res, seed });
    return engine.mlx_random_key(res, seed);
}
pub const random_uniform = routed("random_uniform", fn (res: *mlx_array, low: mlx_array, high: mlx_array, shape: [*]const c_int, shape_num: usize, dtype: mlx_dtype, key: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_random_uniform = random_uniform;
pub const random_bits = routed("random_bits", fn (res: *mlx_array, shape: [*]const c_int, shape_num: usize, width: c_int, key: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_random_bits = random_bits;
pub const random_randint = routed("random_randint", fn (res: *mlx_array, low: mlx_array, high: mlx_array, shape: [*]const c_int, shape_num: usize, dtype: mlx_dtype, key: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_random_randint = random_randint;

// ── Reductions and elementwise ops ──
pub const logsumexp_axis = routed("logsumexp_axis", fn (res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_logsumexp_axis = logsumexp_axis;
pub const all = routed("all", fn (res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_all = all;
pub const isfinite = routed("isfinite", fn (res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int);
pub const mlx_isfinite = isfinite;
pub const contiguous = routed("contiguous", fn (res: *mlx_array, a: mlx_array, allow_col_major: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_contiguous = contiguous;
pub const max = routed("max", fn (res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int);
pub const mlx_max = max;
pub fn mlx_array_item_bool(res: *bool, arr: mlx_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_array_item_bool", @TypeOf(mlx_array_item_bool), .{ res, arr });
    if (engine.isOurs(arr)) return engine.item(bool, res, arr);
    return engine.refuse("mlx_array_item_bool", "mlx disabled in this build");
}

// ── Batch eval ──
pub fn mlx_eval(outputs: mlx_vector_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_eval", @TypeOf(mlx_eval), .{outputs});
    if (faultAtEntry()) return 1;
    if (engine.isVec(outputs)) return engine.mlx_eval(outputs);
    return engine.refuse("mlx_eval", "mlx disabled in this build");
}
pub fn mlx_async_eval(outputs: mlx_vector_array) c_int {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_async_eval", @TypeOf(mlx_async_eval), .{outputs});
    if (faultAtEntry()) return 1;
    if (engine.isVec(outputs)) return engine.mlx_async_eval(outputs);
    return engine.refuse("mlx_async_eval", "mlx disabled in this build");
}

// ── Memory management (Cooler owns all GPU memory directly) ──
pub fn mlx_clear_cache() c_int {
    engine.trim();
    return 0;
}
pub fn mlx_get_active_memory(res: *usize) c_int {
    res.* = @intCast((engine.poolTotal() -| engine.poolFree()) + engine.mappedTotal() + engine.arenaTotal());
    return 0;
}
pub fn mlx_get_cache_memory(res: *usize) c_int {
    res.* = @intCast(engine.poolFree());
    return 0;
}
pub fn mlx_get_peak_memory(res: *usize) c_int {
    res.* = @intCast(engine.poolPeak(.process) + engine.mappedTotal() + engine.arenaTotal());
    return 0;
}
pub fn mlx_reset_peak_memory() c_int {
    engine.resetPoolPeak(.process);
    return 0;
}

// ── Zig helper wrappers ──

var no_gpu_backend_cache: ?bool = null;

/// True when Metal GPU is unavailable (or `SUSHI_TEST_NO_GPU=1` in tests).
pub fn noGpuBackend() bool {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_noGpuBackend", @TypeOf(noGpuBackend), .{});
    if (no_gpu_backend_cache == null) {
        const avail = if (metal.device()) |_| true else |_| false;
        no_gpu_backend_cache = !avail or (build_options.test_seams and testNoGpuEnv());
    }
    return no_gpu_backend_cache.?;
}

/// A test build reads `SUSHI_TEST_NO_GPU` (empty or a leading `0` is off) as a machine without a Metal GPU.
fn testNoGpuEnv() bool {
    const v = std.c.getenv("SUSHI_TEST_NO_GPU") orelse return false;
    return v[0] != 0 and v[0] != '0';
}

/// The first line of a test that needs Metal kernels: it skips where no Metal GPU is available.
pub fn requireGpu() !void {
    if (noGpuBackend()) return error.SkipZigTest;
}

/// Returns the Cooler GPU stream.
pub fn gpuStream() mlx_stream {
    return engine.stream();
}

/// One synced pass on Cooler's GPU queue when it keeps weights resident.
pub fn gpuTouch() void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_gpuTouch", @TypeOf(gpuTouch), .{});
    engine.touch();
}

/// Get array shape as a Zig slice
/// The dims of `arr`, which must have `rank` of them: an empty handle (a refused host array) or another rank is an
/// error, where indexing `getShape` would read past its slice.
pub fn shapeOf(arr: mlx_array, comptime rank: usize) error{ EmptyArray, ShapeRank }![rank]c_int {
    if (arr.ctx == null) return error.EmptyArray;
    const dims = getShape(arr);
    if (dims.len != rank) return error.ShapeRank;
    return dims[0..rank].*;
}

pub fn getShape(arr: mlx_array) []const c_int {
    if (arr.ctx == null) return &.{};
    const ndim = mlx_array_ndim(arr);
    if (ndim == 0) return &.{};
    return mlx_array_shape(arr)[0..ndim];
}

/// How a residual's dtype moved between two observation points.
pub const DtypeStep = enum { quiet, widened, narrowed, changed };

/// Bytes per element, for deciding whether a dtype change WIDENED the stream.
/// Only the dtypes a residual can actually hold are named; anything else is
/// reported as a plain change rather than guessed at.
pub fn dtypeBytes(d: mlx_dtype) ?u8 {
    return switch (d) {
        .float16, .bfloat16 => 2,
        .float32 => 4,
        .float64 => 8,
        else => null,
    };
}

pub fn dtypeStep(prev: mlx_dtype, cur: mlx_dtype) DtypeStep {
    if (prev == cur) return .quiet;
    const pb = dtypeBytes(prev) orelse return .changed;
    const cb = dtypeBytes(cur) orelse return .changed;
    if (cb > pb) return .widened;
    if (cb < pb) return .narrowed;
    return .changed; // same width, different kernel selection (bf16 vs f16)
}

/// One-shot latches for `[dtype-trace]`, keyed by forward-path name. A vision
/// tower and its text trunk are different paths and latch independently.
var dtype_trace_seen: [12]?[]const u8 = @splat(null);

/// True the FIRST time `path` is seen, false forever after. After the first
/// forward the trace costs nothing — a per-layer FFI dtype read on every token
/// would be a real (if small) tax, and identical repeated lines would bury the
/// one line that matters.
pub fn dtypeTraceArm(path: []const u8) bool {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_dtypeTraceArm", @TypeOf(dtypeTraceArm), .{path});
    for (&dtype_trace_seen) |*slot| {
        if (slot.*) |seen| {
            if (std.mem.eql(u8, seen, path)) return false;
            continue;
        }
        slot.* = path;
        return true;
    }
    return false; // table full — stop tracing rather than spam
}

pub fn resetDtypeTraceForTest() void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_resetDtypeTraceForTest", @TypeOf(resetDtypeTraceForTest), .{});
    dtype_trace_seen = @splat(null);
}

/// DIAGNOSTIC (`[dtype-trace]`): watch the residual stream's dtype across one
/// forward pass.
///
/// A residual wider than the weights promotes EVERY projection's weight on
/// read, so the cost lands as a UNIFORM multiple across attention, MLP and
/// lm_head — which reads like a platform problem, not a bug. A YaRN
/// mscale table (f32 constant multiplied into bf16 q/k) cost 3x and was
/// invisible to op count, kernel choice, KV ablation and the CPU/GPU split.
/// Endpoints alone say THAT it widened; per-layer lines on every layer are
/// unreadable. So: log both endpoints, and in between log only where the dtype
/// actually moves — one line that names the layer responsible.
pub const DtypeTrace = struct {
    path: []const u8,
    on: bool,
    last: mlx_dtype,

    pub fn begin(path: []const u8, h: mlx_array, weight: ?mlx_array) DtypeTrace {
        const on = dtypeTraceArm(path);
        const d = mlx_array_dtype(h);
        if (on) {
            log_mod.info("[dtype-trace] {s}: residual in = {s}, first weight = {s}\n", .{
                path,
                @tagName(d),
                if (weight) |w| (if (w.ctx == null) "null" else @tagName(mlx_array_dtype(w))) else "n/a",
            });
        }
        return .{ .path = path, .on = on, .last = d };
    }

    pub fn layer(self: *DtypeTrace, h: mlx_array, layer_idx: usize) void {
        if (!self.on) return;
        const d = mlx_array_dtype(h);
        const step = dtypeStep(self.last, d);
        if (step == .quiet) return;
        log_mod.info("[dtype-trace] {s}: residual {s} at layer {d}: {s} -> {s}\n", .{
            self.path,
            @tagName(step),
            layer_idx,
            @tagName(self.last),
            @tagName(d),
        });
        self.last = d;
    }

    pub fn end(self: *DtypeTrace, h: mlx_array) void {
        if (!self.on) return;
        log_mod.info("[dtype-trace] {s}: residual out = {s}\n", .{ self.path, @tagName(mlx_array_dtype(h)) });
    }
};

/// Check if an mlx-c call succeeded (returns 0 on success)
/// DIAGNOSTIC op counter. Every graph-building op funnels through `check`, so
/// this counts ops ISSUED (not kernels dispatched — MLX fuses some). Only read
/// by the decode forward probe; the increment is a single relaxed add on a
/// path that already does an FFI call, so it does not move any benchmark.
pub const op_count_cell = shared_cell.SharedOwned(.cooler, std.atomic.Value(u64), "tensor_op_count", .init(0));
pub const op_count = struct {
    pub inline fn load(comptime order: std.builtin.AtomicOrder) u64 {
        return op_count_cell.get().load(order);
    }
    pub inline fn fetchAdd(val: u64, comptime order: std.builtin.AtomicOrder) u64 {
        return op_count_cell.get().fetchAdd(val, order);
    }
    pub inline fn store(val: u64, comptime order: std.builtin.AtomicOrder) void {
        op_count_cell.get().store(val, order);
    }
};

/// TEST-ONLY fault injection: `fault.arm(k)` makes the k-th SUBSEQUENT op (a call that carries a stream and reports
/// by its `c_int`) or eval fail at its entry, without running, so an ownership audit can walk every error path of a
/// function without patching it. The result slot is left as a real failure leaves it: unassigned. Compiled only under
/// `build_options.test_seams`, so a release build carries neither the branch nor the symbols.
/// TEST-ONLY: a fault's recording, for a sweep by site. While `list` is set, every call the fault counts appends its site
/// in call order and fails none; between a `disarm` and the next `arm` it notes nothing, as an armed fault counts nothing. A site is the stack of the call, hashed over `frames` frames: from the call itself
/// (`.leaf`), so each op under each caller is a site, or from the sweep's root down (`.root`), so a site is where in the
/// swept code the call sits, `frames` calls deep, and the frames below are the units' own tests' to sweep.
pub const FaultSites = struct {
    list: ?*std.ArrayList(u64) = null,
    gpa: std.mem.Allocator = undefined,
    frames: usize = 4,
    from: enum { leaf, root } = .leaf,
    /// Each site's last call is armed too, not only its first: worth it where the run is short.
    lasts: bool = true,
    /// The return address of the sweep's root frame: a call's stack holds it just outside the swept code.
    root_ret: usize = 0,
    failed: bool = false,
    paused: bool = false,
    /// Armed by site (`armAt`): the call that fails is the target site's n-th, whatever order the run's calls come in.
    target: ?SitePoint = null,
    target_seen: u64 = 0,

    /// A site and which of its calls (from 1): a sweep's point where a run's call order is not the same every time.
    pub const SitePoint = struct {
        site: u64,
        n: u64,
        /// Every run reaches it: a point that does not fire is a run that made other calls than recorded.
        strict: bool = true,
    };

    pub fn armAt(self: *FaultSites, p: SitePoint) void {
        self.target = p;
        self.target_seen = 0;
    }
    /// What a fault does with a call: recording notes it; armed by site, the target's n-th call fails and any other
    /// passes; otherwise the fault's own count decides. One entry for both, so a call's site is the same stack either way.
    pub const Take = enum { count, noted, fail, pass };
    pub noinline fn take(self: *FaultSites) Take {
        if (self.list == null and self.target == null) return .count;
        if (self.list != null and self.paused) return .noted;
        // One walk, from one place in this frame, so recording and matching hash the same stack.
        const site = self.siteHere(@returnAddress());
        if (self.list) |list| {
            list.append(self.gpa, site) catch {
                self.failed = true;
            };
            return .noted;
        }
        const t = self.target.?;
        if (site != t.site) return .pass;
        self.target_seen += 1;
        if (self.target_seen != t.n) return .pass;
        self.target = null;
        return .fail;
    }

    noinline fn siteHere(self: *const FaultSites, first_addr: usize) u64 {
        var addrs: [256]usize = undefined;
        const all_addrs = std.debug.captureCurrentStackTrace(.{ .first_address = first_addr }, &addrs).return_addresses;
        const st = switch (self.from) {
            .leaf => all_addrs[0..@min(self.frames, all_addrs.len)],
            .root => blk: {
                // The trampoline's own frame sits just inside the root's return address; the swept code inside that.
                const at = std.mem.indexOfScalar(usize, all_addrs, self.root_ret) orelse all_addrs.len;
                const below = at -| 1;
                break :blk all_addrs[below -| self.frames..below];
            },
        };
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(st));
    }
    /// A fault's `arm` while recording: calls count from here, as the armed fault's do.
    pub fn armed(self: *FaultSites) void {
        if (self.list) |l| l.clearRetainingCapacity();
        self.paused = false;
    }
    pub fn disarmed(self: *FaultSites) void {
        self.paused = true;
        self.target = null;
    }
};

/// A fault sweep's points: the call number (from 1) of the first and the last call of each distinct site in `sites`,
/// ascending. The first proves the site's unwinding; the last proves it again with all the run built before it held,
/// as a later prefill chunk or layer holds more than the first.
pub fn sweepPointsOf(gpa: std.mem.Allocator, sites: []const u64, lasts: bool) ![]u64 {
    var span: std.AutoArrayHashMapUnmanaged(u64, [2]u64) = .empty;
    defer span.deinit(gpa);
    for (sites, 1..) |site, k| {
        const g = try span.getOrPut(gpa, site);
        if (!g.found_existing) g.value_ptr.* = .{ k, k } else g.value_ptr[1] = k;
    }
    var points: std.ArrayList(u64) = .empty;
    errdefer points.deinit(gpa);
    for (span.values()) |ends| {
        try points.append(gpa, ends[0]);
        if (lasts and ends[1] != ends[0]) try points.append(gpa, ends[1]);
    }
    std.mem.sort(u64, points.items, {}, std.sort.asc(u64));
    return points.toOwnedSlice(gpa);
}

/// Records the calls `run(ctx)` makes through `rec` (from the leaf), none failed, twice, and returns each site's first
/// call and, with `rec.lasts`, its last, as site points for `armAt`. A site whose count the two runs agree on is
/// `strict`: its points must fire. One they do not (a speculative request's rounds follow its load's acceptance so far)
/// has its last at the fewer, and that point, or the first of a site one run never reached, may not fire.
pub fn sweepSites(gpa: std.mem.Allocator, rec: *FaultSites, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) ![]FaultSites.SitePoint {
    std.debug.assert(rec.from == .leaf);
    if (comptime build_options.test_seams and unit_split.call_cooler_extern) {
        if (rec == &engine.fault.sites) engine.fault.bindSites();
    }
    var counts: [2]std.AutoArrayHashMapUnmanaged(u64, u64) = .{ .empty, .empty };
    defer for (&counts) |*c| c.deinit(gpa);
    const Pass = struct {
        // One non-inlined call site across both passes so ReleaseFast unrolling/inlining cannot give pass 0 and pass 1
        // distinct caller return addresses.
        noinline fn one(r: *FaultSites, list: *std.ArrayList(u64), gpa_: std.mem.Allocator, c: @TypeOf(ctx)) anyerror!void {
            r.* = .{ .list = list, .gpa = gpa_, .frames = r.frames, .lasts = r.lasts };
            defer std.mem.doNotOptimizeAway(r.frames);
            return @call(.never_inline, run, .{c});
        }
    };
    var pass: usize = 0;
    var passes: usize = counts.len;
    std.mem.doNotOptimizeAway(&passes);
    while (pass < passes) : (pass += 1) {
        const count = &counts[pass];
        var list: std.ArrayList(u64) = .empty;
        defer list.deinit(gpa);
        const r = Pass.one(rec, &list, gpa, ctx);
        const failed = rec.failed;
        rec.* = .{ .frames = rec.frames, .lasts = rec.lasts };
        try r;
        if (failed) return error.OutOfMemory;
        for (list.items) |site| {
            const g = try count.getOrPut(gpa, site);
            g.value_ptr.* = if (g.found_existing) g.value_ptr.* + 1 else 1;
        }
    }
    var points: std.ArrayList(FaultSites.SitePoint) = .empty;
    errdefer points.deinit(gpa);
    for (counts, 0..) |count, i| {
        const other = counts[1 - i];
        var it = count.iterator();
        while (it.next()) |e| {
            const site = e.key_ptr.*;
            const theirs = other.get(site);
            if (i == 1 and theirs != null) continue; // Both runs reached it: the first pass took it.
            const n = @min(e.value_ptr.*, theirs orelse e.value_ptr.*);
            const strict = theirs == e.value_ptr.*;
            try points.append(gpa, .{ .site = site, .n = 1, .strict = theirs != null });
            if (rec.lasts and n > 1) try points.append(gpa, .{ .site = site, .n = n, .strict = strict });
        }
    }
    return points.toOwnedSlice(gpa);
}

/// Records the sites of the calls `run(ctx)` makes through `rec` (`mlx.fault.sites`, or the engine pool's
/// `fault.sites`), none failed, and returns their `sweepPointsOf`. `run` must make the same calls in the same order each
/// time; the sweep proves it, as every armed point must fire.
pub fn sweepPoints(gpa: std.mem.Allocator, rec: *FaultSites, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) ![]u64 {
    if (comptime build_options.test_seams and unit_split.call_cooler_extern) {
        if (rec == &engine.fault.sites) engine.fault.bindSites();
    }
    var list: std.ArrayList(u64) = .empty;
    defer list.deinit(gpa);
    const Root = struct {
        // A frame of its own whose return address marks, in every call's stack, where the swept code begins.
        noinline fn go(r: *FaultSites, list_: *std.ArrayList(u64), gpa_: std.mem.Allocator, c: @TypeOf(ctx)) anyerror!void {
            r.* = .{ .list = list_, .gpa = gpa_, .frames = r.frames, .from = r.from, .lasts = r.lasts, .root_ret = @returnAddress() };
            // Work after the call keeps it from being a tail call, which would take this frame off the stack.
            defer std.mem.doNotOptimizeAway(r.root_ret);
            return @call(.never_inline, run, .{c});
        }
    };
    const r = Root.go(rec, &list, gpa, ctx);
    const failed = rec.failed;
    rec.* = .{ .frames = rec.frames, .from = rec.from, .lasts = rec.lasts };
    try r;
    if (failed) return error.OutOfMemory;
    return sweepPointsOf(gpa, list.items, rec.lasts);
}

test "a fault sweep arms each site's first call, and its last unless told not to, once each, in call order" {
    const a = std.testing.allocator;
    const points = try sweepPointsOf(a, &.{ 7, 9, 7, 7, 4, 9, 5 }, true);
    defer a.free(points);
    // 7 at 1..4, 9 at 2..6, 4 once at 5, 5 once at 7.
    try std.testing.expectEqualSlices(u64, &.{ 1, 2, 4, 5, 6, 7 }, points);
    const firsts = try sweepPointsOf(a, &.{ 7, 9, 7, 7, 4, 9, 5 }, false);
    defer a.free(firsts);
    try std.testing.expectEqualSlices(u64, &.{ 1, 2, 5, 7 }, firsts);
    const none = try sweepPointsOf(a, &.{}, true);
    defer a.free(none);
    try std.testing.expectEqual(@as(usize, 0), none.len);
}

test "a fault armed at a site fails that site's n-th call, whatever calls come before it" {
    const a = std.testing.allocator;
    const Run = struct {
        var run_calls: u64 = 0;
        var failed_at: u64 = 0;
        var extra: bool = false;
        var vary: bool = false;
        var runs: usize = 0;
        noinline fn at(r: *FaultSites) void {
            run_calls += 1;
            if (r.take() == .fail) failed_at = run_calls;
            std.mem.doNotOptimizeAway(run_calls);
        }
        noinline fn viaOne(r: *FaultSites) void {
            at(r);
            std.mem.doNotOptimizeAway(r.frames);
        }
        noinline fn viaTwo(r: *FaultSites) void {
            // A body of its own, so the linker does not fold it into viaOne.
            at(r);
            std.mem.doNotOptimizeAway(r.frames *% 3);
        }
        noinline fn run(r: *FaultSites) anyerror!void {
            run_calls = 0;
            // A run may make a call another did not: the site's n-th call is still the one armed.
            if (extra) viaTwo(r);
            // With `vary`, each run takes one more step than the last, as a speculative request's rounds may.
            var n: usize = 3 + (if (vary) runs else 0);
            runs += 1;
            std.mem.doNotOptimizeAway(&n);
            var i: usize = 0;
            while (i < n) : (i += 1) step(r, i);
            std.mem.doNotOptimizeAway(run_calls);
        }
        noinline fn step(r: *FaultSites, i: usize) void {
            viaOne(r);
            if (i == 1) viaTwo(r);
            std.mem.doNotOptimizeAway(i);
        }
    };
    var rec: FaultSites = .{};
    const points = try sweepSites(a, &rec, &rec, Run.run);
    defer a.free(points);
    // viaOne at calls 1, 2 and 4 (first and last), viaTwo at 3 (once); both runs agree, so every point is strict.
    try std.testing.expectEqual(@as(usize, 3), points.len);
    for (points) |p| try std.testing.expect(p.strict);
    {
        // Runs that disagree on a site's count: its last is the fewer, and need not fire.
        Run.vary = true;
        Run.runs = 0;
        defer Run.vary = false;
        const varied = try sweepSites(a, &rec, &rec, Run.run);
        defer a.free(varied);
        try std.testing.expectEqual(@as(usize, 3), varied.len);
        try std.testing.expectEqual(FaultSites.SitePoint{ .site = varied[0].site, .n = 1, .strict = true }, varied[0]);
        try std.testing.expectEqual(FaultSites.SitePoint{ .site = varied[0].site, .n = 3, .strict = false }, varied[1]);
        try std.testing.expect(varied[2].strict and varied[2].n == 1);
    }
    Run.extra = true;
    defer Run.extra = false;
    // With a viaTwo call first, from another caller: viaOne's first call is call 2, its third call 5, and the step's
    // viaTwo is call 4.
    const want = [_]u64{ 2, 5, 4 };
    for (points, want) |p, w| {
        Run.failed_at = 0;
        rec.armAt(p);
        try Run.run(&rec);
        try std.testing.expectEqual(w, Run.failed_at);
        try std.testing.expect(rec.target == null);
    }
}

test "a fault's recording fails no call and tells a call's site by its callers" {
    const a = std.testing.allocator;
    var rec: FaultSites = .{};
    const Run = struct {
        fn at(r: *FaultSites) void {
            _ = r.take();
        }
        // Each call is followed by work, so none is a tail call that takes its caller's frame away.
        noinline fn viaOne(r: *FaultSites) void {
            at(r);
            std.mem.doNotOptimizeAway(r.frames);
        }
        noinline fn viaTwo(r: *FaultSites) void {
            // A body of its own, so the linker does not fold it into viaOne.
            at(r);
            std.mem.doNotOptimizeAway(r.frames *% 3);
        }
        fn run(r: *FaultSites) anyerror!void {
            // A trip count the compiler cannot see, so the loop's one call stays one site.
            var n: usize = 3;
            std.mem.doNotOptimizeAway(&n);
            var i: usize = 0;
            while (i < n) : (i += 1) step(r, i);
        }
        noinline fn step(r: *FaultSites, i: usize) void {
            viaOne(r);
            if (i == 1) viaTwo(r);
            std.mem.doNotOptimizeAway(i);
        }
    };
    const points = try sweepPoints(a, &rec, &rec, Run.run);
    defer a.free(points);
    // viaOne's site at calls 1, 2 and 4, viaTwo's at 3.
    try std.testing.expectEqualSlices(u64, &.{ 1, 3, 4 }, points);
    // From the root: one frame down every call sits in the loop's step, one site; two frames down, viaOne's and viaTwo's.
    rec = .{ .from = .root, .frames = 1 };
    const one = try sweepPoints(a, &rec, &rec, Run.run);
    defer a.free(one);
    try std.testing.expectEqualSlices(u64, &.{ 1, 4 }, one);
    rec = .{ .from = .root, .frames = 2 };
    const two = try sweepPoints(a, &rec, &rec, Run.run);
    defer a.free(two);
    try std.testing.expectEqualSlices(u64, &.{ 1, 3, 4 }, two);
    try std.testing.expect(rec.list == null);
}

pub const TestState = struct {
    fault_remaining: u64 = 0,
    fault_fired: bool = false,
    fault_trace: bool = false,
    fault_sites: FaultSites = .{},
    latch_remaining: u64 = 0,
    latch_msg: [*:0]const u8 = LATCH_FAULT_MSG.ptr,
    latch_fired: bool = false,
    query_count: u64 = 0,
};

pub const test_state_cell = if (build_options.test_seams)
    shared_cell.SharedOwned(.cooler, TestState, "tensor_test_state", .{})
else
    struct {
        pub const is_shared_cell: bool = false;
        pub inline fn keep() void {}
    };

pub const fault = struct {
    /// Print the stack of the call the fault fails, so a sweep that finds a leak names the op.
    pub inline fn tracePtr() *bool {
        comptime std.debug.assert(build_options.test_seams);
        return &test_state_cell.get().fault_trace;
    }
    /// Recording for a sweep by site (`sweepPoints`).
    pub inline fn sitesPtr() *FaultSites {
        comptime std.debug.assert(build_options.test_seams);
        return &test_state_cell.get().fault_sites;
    }

    /// Fail the k-th checked call from here (k >= 1). `arm(0)` is a no-op arm.
    pub fn arm(k: u64) void {
        if (comptime !build_options.test_seams) return;
        const st = test_state_cell.get();
        st.fault_remaining = k;
        st.fault_fired = false;
        st.fault_sites.armed();
    }
    pub fn disarm() void {
        if (comptime !build_options.test_seams) return;
        const st = test_state_cell.get();
        st.fault_remaining = 0;
        st.fault_sites.disarmed();
    }
    pub fn armed() bool {
        if (comptime !build_options.test_seams) return false;
        return test_state_cell.get().fault_remaining != 0;
    }
    /// Did the armed fault actually fire? False means the call under test
    /// returned before reaching its k-th checked op — an assertion the test
    /// needs, or the sweep silently stops covering anything.
    pub fn didFire() bool {
        if (comptime !build_options.test_seams) return false;
        return test_state_cell.get().fault_fired;
    }
    fn hit() bool {
        if (comptime !build_options.test_seams) return false;
        const st = test_state_cell.get();
        switch (st.fault_sites.take()) {
            .noted, .pass => return false,
            .fail => {
                st.fault_fired = true;
                if (st.fault_trace) std.debug.dumpCurrentStackTrace(.{});
                return true;
            },
            .count => {},
        }
        if (st.fault_remaining == 0) return false;
        st.fault_remaining -= 1;
        if (st.fault_remaining != 0) return false;
        st.fault_fired = true;
        if (st.fault_trace) std.debug.dumpCurrentStackTrace(.{});
        return true;
    }
};

/// Test-only: like `fault`, but the injected failure also LATCHES the process-wide
/// error — the state a real mlx-c raise leaves behind, which a best-effort caller
/// must drop before returning.
const LATCH_FAULT_MSG = "injected latching mlx-c raise (test only)";
const LATCH_MEMORY_FAULT_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected latching raise, test only)";

fn latchFaultHit() bool {
    if (comptime !build_options.test_seams) return false;
    const st = test_state_cell.get();
    if (st.latch_remaining == 0) return false;
    st.latch_remaining -= 1;
    if (st.latch_remaining != 0) return false;
    st.latch_fired = true;
    return true;
}

pub fn armLatchingFaultForTest(k: u64) void {
    if (comptime !build_options.test_seams) return;
    const st = test_state_cell.get();
    st.latch_remaining = k;
    st.latch_fired = false;
    st.latch_msg = LATCH_FAULT_MSG.ptr;
}
/// `armLatchingFaultForTest` whose raise is a Metal out-of-memory.
pub fn armLatchingMemoryFaultForTest(k: u64) void {
    if (comptime !build_options.test_seams) return;
    armLatchingFaultForTest(k);
    test_state_cell.get().latch_msg = LATCH_MEMORY_FAULT_MSG.ptr;
}
pub fn latchingFaultFiredForTest() bool {
    if (comptime !build_options.test_seams) return false;
    return test_state_cell.get().latch_fired;
}

pub fn check(ret: c_int) !void {
    _ = op_count.fetchAdd(1, .monotonic);
    if (ret != 0) return error.TensorError;
    if (comptime build_options.test_seams) {
        if (latchFaultHit()) {
            latchError(std.mem.span(test_state_cell.get().latch_msg));
            return error.TensorError;
        }
    }
}

// ---------------------------------------------------------------------------
// Metal device facts.

/// What the default Metal device says of itself. It does not change, so it is asked once a process (a failed query is
/// asked again).
const DeviceFacts = struct {
    working_set: usize = 0,
};
var device_facts: DeviceFacts = .{};
var device_known: std.atomic.Value(bool) = .init(false);

/// A test's process as one that has not asked the device yet.
pub fn forgetDeviceForTest() void {
    if (comptime unit_split.call_cooler_extern) {
        comptime std.debug.assert(build_options.test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(forgetDeviceForTest);
        return uc.callTyped("sushi_cooler_test_tensor_forget_device_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    no_gpu_backend_cache = null;
    device_known.store(false, .release);
}

fn deviceFacts() ?*const DeviceFacts {
    if (device_known.load(.acquire)) return &device_facts;
    if (noGpuBackend()) return null;
    const ws = metal.Device.recommendedMaxWorkingSetSize();
    if (ws == 0) return null;
    device_facts = .{ .working_set = ws };
    device_known.store(true, .release);
    return &device_facts;
}

pub fn maxRecommendedWorkingSet() usize {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_maxRecommendedWorkingSet", @TypeOf(maxRecommendedWorkingSet), .{});
    return (deviceFacts() orelse return 0).working_set;
}

// mlx-c error latch. mlx-c's default error handler calls exit(-1) after the C boundary
// already caught the exception, so a Metal working-set OOM killed the server (#353).
// Our handler latches the message and returns; the engine raises a named error at its
// next checkpoint and the process stays serviceable.
var mlx_error_latched = std.atomic.Value(bool).init(false);
var mlx_error_buf: [512]u8 = undefined;
var mlx_error_len: usize = 0;
/// pthread mutex: mlx-c calls the handler from whatever thread raised, none carry an `Io`.
var mlx_error_mtx: std.c.pthread_mutex_t = .{};
fn lockErrBuf() void {
    _ = std.c.pthread_mutex_lock(&mlx_error_mtx);
}
fn unlockErrBuf() void {
    _ = std.c.pthread_mutex_unlock(&mlx_error_mtx);
}

/// Opens the message of an allocation the transient cap refused.
pub const transient_cap_tag = "[tensor-transient-cap]";

/// In the message of an allocation the engine's pool refused under its cap (`engine.fail`).
pub const pool_cap_tag = "PoolOverBudget";

/// A refusal under a forward's cap, MLX's transient cap or the engine's pool cap: the bill did not cover the forward.
pub fn mlxErrorIsTransientCap(msg: []const u8) bool {
    return std.mem.startsWith(u8, msg, transient_cap_tag) or std.mem.indexOf(u8, msg, pool_cap_tag) != null;
}

/// Memory-class latched messages become a memory 503 (`[METAL] ... Insufficient Memory`,
/// `[malloc]`/`[metal::malloc]` failures, `Resource limit exceeded`).
pub fn mlxErrorIsMemory(msg: []const u8) bool {
    const needles = [_][]const u8{
        "Insufficient Memory",
        "insufficient memory",
        "Unable to allocate",
        "Resource limit",
        "out of memory",
        "Out of memory",
        "maximum allowed buffer size",
    };
    for (needles) |n| {
        if (std.mem.indexOf(u8, msg, n) != null) return true;
    }
    return false;
}

/// MLX raises of the memory class, counted whether or not they won the latch.
var memory_raises = std.atomic.Value(u64).init(0);

/// Refusals for memory so far, MLX's raises and the engine's pool both: a step that saw this move failed for room,
/// whatever error it returned and whoever settled the latch since.
pub fn memoryRefusals() u64 {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_memoryRefusals", @TypeOf(memoryRefusals), .{});
    return memory_raises.load(.monotonic) + engine.poolRefusals();
}

fn latchMlxError(msg: [*:0]const u8, data: ?*anyopaque) callconv(.c) void {
    _ = data;
    const span = std.mem.span(msg);
    if (mlxErrorIsTransientCap(span) or mlxErrorIsMemory(span)) _ = memory_raises.fetchAdd(1, .monotonic);
    lockErrBuf();
    defer unlockErrBuf();
    // First error wins: follow-on noise from a poisoned stream must not hide the cause.
    if (!mlx_error_latched.load(.acquire)) {
        const n = @min(span.len, mlx_error_buf.len);
        @memcpy(mlx_error_buf[0..n], span[0..n]);
        mlx_error_len = n;
        mlx_error_latched.store(true, .release);
    }
    log_mod.atLevel(errorLogLevel(span), "[mlx] {s}\n", .{span});
}

/// Text of the refusal a probe on this thread is about to provoke and will settle itself (it names its step in a
/// line of its own): MLX's raise of it is logged at debug, not as an error.
pub const expected_refusal_tls = shared_cell.SharedThreadLocalOwned(.cooler, ?[]const u8, "tensor_expected_refusal", null);
pub const side_cache_enrolled_cell = shared_cell.SharedOwned(.cooler, ?*anyopaque, "side_cache_enrolled", null);

pub inline fn setExpectedRefusal(v: ?[]const u8) void {
    expected_refusal_tls.get().* = v;
}

fn errorLogLevel(span: []const u8) log_mod.Level {
    const want = expected_refusal_tls.get().* orelse return .err;
    return if (std.mem.indexOf(u8, span, want) != null) .debug else .err;
}

/// True when an MLX call has failed since the last `takeError`.
pub fn errorPending() bool {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_errorPending", @TypeOf(errorPending), .{});
    return mlx_error_latched.load(.acquire);
}

/// Peek the latch without consuming it: the name of the error `checkError` would raise, or
/// null. A slot finish must not answer 200 over a failed forward, yet must leave the latch
/// for the decode-tick wrapper that fails the rest of a batched group.
pub fn peekErrorName() ?[]const u8 {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_peekErrorName", @TypeOf(peekErrorName), .{});
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    const msg = mlx_error_buf[0..mlx_error_len];
    if (mlxErrorIsTransientCap(msg)) return "TransientCapExceeded";
    return if (mlxErrorIsMemory(msg)) "OutOfMemory" else "TensorFailure";
}

/// Consume the latched message into `buf` (copied), clearing the latch.
pub fn takeError(buf: []u8) ?[]const u8 {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_takeError", @TypeOf(takeError), .{buf});
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    const n = @min(mlx_error_len, buf.len);
    @memcpy(buf[0..n], mlx_error_buf[0..n]);
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return buf[0..n];
}

/// Whether an error is latched, left for its reader.
pub fn errorLatched() bool {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_errorLatched", @TypeOf(errorLatched), .{});
    return mlx_error_latched.load(.acquire);
}

/// The latched message copied into `buf` without clearing it, for a log line that names the cause of a failure.
pub fn peekErrorMessage(buf: []u8) ?[]const u8 {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_peekErrorMessage", @TypeOf(peekErrorMessage), .{buf});
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    const n = @min(mlx_error_len, buf.len);
    @memcpy(buf[0..n], mlx_error_buf[0..n]);
    return buf[0..n];
}

/// The limit MLX names when it refuses a custom-kernel launch that asks for more threads per threadgroup than
/// the compiled pipeline allows; it varies with the kernel's register and threadgroup-memory use.
pub fn threadgroupLimit(msg: []const u8) ?u32 {
    const marker = "maximum allowed threads per threadgroup (";
    const at = std.mem.indexOf(u8, msg, marker) orelse return null;
    const digits = msg[at + marker.len ..];
    const end = std.mem.indexOfScalar(u8, digits, ')') orelse return null;
    return std.fmt.parseInt(u32, digits[0..end], 10) catch null;
}

/// Consume the latch and return its limit when it is a threadgroup-size refusal; any other error stays latched.
pub fn takeThreadgroupLimit() ?u32 {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_takeThreadgroupLimit", @TypeOf(takeThreadgroupLimit), .{});
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    const limit = threadgroupLimit(mlx_error_buf[0..mlx_error_len]) orelse return null;
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return limit;
}

/// Consume the latch only when its message contains `needle`; any other error stays latched.
pub fn takeErrorIf(needle: []const u8) bool {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_takeErrorIf", @TypeOf(takeErrorIf), .{needle});
    if (!mlx_error_latched.load(.acquire)) return false;
    lockErrBuf();
    defer unlockErrBuf();
    if (std.mem.indexOf(u8, mlx_error_buf[0..mlx_error_len], needle) == null) return false;
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return true;
}

/// Drop a latch a best-effort op raised and its caller already reported, so an
/// optional write or a diagnostic can never become an unrelated request's
/// `TensorFailure`. `had_error` is the caller's `errorPending()` from BEFORE the op:
/// an error that was already latched belongs to someone else and stays.
pub fn dropLatchedErrorUnless(had_error: bool) void {
    if (!had_error and errorPending()) {
        var buf: [512]u8 = undefined;
        _ = takeError(&buf);
    }
}

/// Release-build fault injection: `SUSHI_TENSOR_FAULT_CHUNK=<n>` (legacy `SUSHI_MLX_FAULT_CHUNK=<n>`)
/// latches a synthetic Metal OOM at the n-th `checkError` of the process, then disarms.
const FAULT_CHUNK_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected by SUSHI_TENSOR_FAULT_CHUNK). at transforms.cpp:15";
const FAULT_STEP_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected by SUSHI_TENSOR_FAULT_STEP). at transforms.cpp:15";

/// One armed, self-disarming injector; prefill and decode checkpoints count separately.
const FaultSite = struct {
    env: [:0]const u8,
    legacy_env: [:0]const u8,
    msg: [:0]const u8,
    at: ?u64 = null,
    seen: u64 = 0,

    fn target(self: *FaultSite) u64 {
        if (self.at) |v| return v;
        var v: u64 = 0;
        if (std.c.getenv(self.env.ptr) orelse std.c.getenv(self.legacy_env.ptr)) |pz| {
            v = std.fmt.parseInt(u64, std.mem.span(pz), 10) catch 0;
        }
        self.at = v;
        if (v > 0) log_mod.warn("[mlx] FAULT INJECTION armed: {s}=#{d}\n", .{ self.env, v });
        return v;
    }

    fn maybeFire(self: *FaultSite) void {
        const t = self.target();
        if (t == 0) return;
        self.seen += 1;
        if (self.seen != t) return;
        self.at = 0;
        latchErrorForTest(self.msg);
    }

    fn reset(self: *FaultSite) void {
        self.at = null;
        self.seen = 0;
    }
};

var fault_chunk = FaultSite{ .env = "SUSHI_TENSOR_FAULT_CHUNK", .legacy_env = "SUSHI_MLX_FAULT_CHUNK", .msg = FAULT_CHUNK_MSG };
var fault_step = FaultSite{ .env = "SUSHI_TENSOR_FAULT_STEP", .legacy_env = "SUSHI_MLX_FAULT_STEP", .msg = FAULT_STEP_MSG };

pub const LatchError = error{ TransientCapExceeded, OutOfMemory, TensorFailure };

comptime {
    err_name.assertKnown(LatchError);
    err_name.assertKnown(HostArrayRefused);
}

/// Consume a latched failure: `error.TransientCapExceeded` for a refused allocation, `error.OutOfMemory`
/// for the memory class, else `error.TensorFailure`.
fn consumeLatch() LatchError!void {
    if (!mlx_error_latched.load(.acquire)) return;
    var buf: [512]u8 = undefined;
    const msg = takeError(&buf) orelse return;
    if (mlxErrorIsTransientCap(msg)) return error.TransientCapExceeded;
    if (mlxErrorIsMemory(msg)) return error.OutOfMemory;
    return error.TensorFailure;
}

/// A caught failure settled for its report: the error it is reported as, and the restriction behind it when one was
/// recorded (the latched MLX message, else the engine's refusal reason, else what Metal said of a failed pass).
pub const SettledDetail = struct { err: anyerror, detail: ?[]const u8 = null };

/// `settledError` with the restriction behind the failure: consumes the latch and drains the engine's refusal reason,
/// so `core.refused_why` never goes stale across ticks. `detail` is the latched message when there is one, else the
/// drained refusal reason.
pub fn settledErrorDetail(err: anyerror, buf: []u8) SettledDetail {
    const msg = takeError(buf);
    const refusal = engine.takeRefusal();
    defer metal.setError("");
    // The engine's pool refused the buffer: the same refusal its latched message names.
    if (err == error.PoolOverBudget) return .{ .err = error.TransientCapExceeded, .detail = msg orelse refusal };
    const m = msg orelse said: {
        // A failed pass or buffer allocation latches nothing; Metal's own words are on this thread.
        const from_metal = (err == error.MetalCommand or err == error.MetalBuffer) and refusal == null;
        const text = if (from_metal) metal.lastError() else "";
        if (text.len == 0) return .{ .err = err, .detail = refusal };
        const len = @min(text.len, buf.len);
        @memcpy(buf[0..len], text[0..len]);
        break :said buf[0..len];
    };
    if (mlxErrorIsTransientCap(m)) return .{ .err = error.TransientCapExceeded, .detail = m };
    return .{ .err = if (mlxErrorIsMemory(m)) error.OutOfMemory else err, .detail = m };
}

/// The error a caught failure is reported as, its latch settled whatever the error: on the inference thread a latch
/// pending at a failure is that failure's cause (`check`'s `TensorError`, an engine maker's `HostArrayRefused`), and left
/// set it fails the next request's first checkpoint. A refusal or a Metal out-of-memory behind it is that failure.
pub fn settledError(err: anyerror) anyerror {
    var buf: [512]u8 = undefined;
    return settledErrorDetail(err, &buf).err;
}

pub fn settledErrorName(err: anyerror) []const u8 {
    return err_name.format(settledError(err));
}

/// The end of a unit of a request's work that returned no error (a prefill, a decode tick): a latch a step of it left
/// fails the unit here, not the next request.
pub fn checkLatch() LatchError!void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_checkLatch", @TypeOf(checkLatch), .{});
    return consumeLatch();
}

/// The end of a step that handles its own failure (a commit or an SSD flush skipped): takes a latch it left, logged
/// under `what`. Called only where no latch was pending as the step began, so the latch is the step's own.
pub fn settleHandled(what: []const u8) void {
    var buf: [512]u8 = undefined;
    const msg = takeError(&buf) orelse return;
    log_mod.warn("{s} left an MLX error, settled: {s}\n", .{ what, msg });
}

/// Prefill checkpoint: once per chunk plus once after the last.
pub fn checkError() LatchError!void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_checkError", @TypeOf(checkError), .{});
    fault_chunk.maybeFire();
    return consumeLatch();
}

/// Decode checkpoint: once per decode tick, after the forward. Without it a failed decode
/// forward finished 200 with garbage and handed the latch to the NEXT request's prefill.
pub fn checkErrorDecode() LatchError!void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_checkErrorDecode", @TypeOf(checkErrorDecode), .{});
    fault_step.maybeFire();
    return consumeLatch();
}

/// Latches an error of the engine's own as an mlx-c error is latched.
pub fn latchError(msg: [:0]const u8) void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("tensor_latchError", @TypeOf(latchError), .{msg});
    latchMlxError(msg.ptr, null);
}

pub fn latchErrorForTest(msg: [:0]const u8) void {
    latchError(msg);
}

pub fn resetFaultChunkForTest() void {
    if (comptime unit_split.call_cooler_extern) {
        comptime std.debug.assert(build_options.test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(resetFaultChunkForTest);
        return uc.callTyped("sushi_cooler_test_tensor_reset_fault_chunk_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    fault_chunk.reset();
    fault_step.reset();
    var buf: [512]u8 = undefined;
    _ = takeError(&buf);
}

test "a refusal the thread's probe expects logs at debug, any other error and an unexpected one as errors" {
    const t = std.testing;
    const refusal = "[engine] Thread group size (1024) is greater than the maximum allowed threads per threadgroup (832).";
    try t.expectEqual(log_mod.Level.err, errorLogLevel(refusal));
    setExpectedRefusal("Thread group size");
    defer setExpectedRefusal(null);
    try t.expectEqual(log_mod.Level.debug, errorLogLevel(refusal));
    try t.expectEqual(log_mod.Level.err, errorLogLevel("[matmul] Last dimension of first input must match."));
}

test "a threadgroup-size refusal names the pipeline limit and only it is consumed" {
    const t = std.testing;
    const refusal = "Thread group size (1024) is greater than  the maximum allowed threads per threadgroup (832).";
    try t.expectEqual(@as(?u32, 832), threadgroupLimit(refusal));
    try t.expectEqual(@as(?u32, null), threadgroupLimit("[slice_update] Invalid slice sizes."));
    try t.expectEqual(@as(?u32, null), threadgroupLimit("maximum allowed threads per threadgroup (x)"));

    // A refusal an earlier test left latched is that test's failure, not this one's.
    var buf: [512]u8 = undefined;
    _ = takeError(&buf);
    try t.expectEqual(@as(?u32, null), takeThreadgroupLimit());
    latchErrorForTest("[matmul] Last dimension of first input must match.");
    try t.expectEqual(@as(?u32, null), takeThreadgroupLimit());
    try t.expect(errorPending());
    _ = takeError(&buf);
    latchErrorForTest(refusal);
    try t.expectEqual(@as(?u32, 832), takeThreadgroupLimit());
    try t.expect(!errorPending());
}

test "an MLX memory failure is classified as a memory error, an argument error is not" {
    const t = std.testing;
    try t.expect(mlxErrorIsMemory("[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory). at transforms.cpp:15"));
    try t.expect(mlxErrorIsMemory("[malloc] Unable to allocate 8589934592 bytes."));
    try t.expect(mlxErrorIsMemory("[metal::malloc] Resource limit (128000) exceeded."));
    try t.expect(mlxErrorIsMemory("[metal::malloc] Attempting to allocate 99 bytes which is greater than the maximum allowed buffer size of 5 bytes."));
    try t.expect(!mlxErrorIsMemory("[slice_update] Invalid slice sizes."));
    try t.expect(!mlxErrorIsMemory("[matmul] Last dimension of first input must match."));
}

test "the latch turns an mlx-c error into a Zig error instead of exiting, once" {
    const t = std.testing;
    try t.expect(!errorPending());
    try checkError();

    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
    try t.expect(errorPending());
    latchErrorForTest("[slice_update] Invalid slice sizes.");
    try expectError(error.OutOfMemory, checkError());
    try t.expect(!errorPending());
    try checkError();

    latchErrorForTest("[matmul] Last dimension of first input must match.");
    try expectError(error.TensorFailure, checkError());
    try t.expect(!errorPending());
}

test "the injected MLX error costs ONE checkError and the engine keeps working after it" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    try checkError();
    try checkError();

    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
    try expectError(error.OutOfMemory, checkError());

    try t.expect(!errorPending());
    try checkError();
    const s = gpuStream();
    const shape = [_]c_int{2};
    const data = [_]f32{ 1.5, 2.5 };
    const a = mlx_array_new_data(@ptrCast(&data), &shape, 1, .float32);
    defer _ = mlx_array_free(a);
    var sum_arr = mlx_array_new();
    defer _ = mlx_array_free(sum_arr);
    try t.expectEqual(@as(c_int, 0), mlx_sum(&sum_arr, a, false, s));
    _ = mlx_array_eval(sum_arr);
    var out: f32 = 0;
    _ = mlx_array_item_float32(&out, sum_arr);
    try t.expectApproxEqAbs(@as(f32, 4.0), out, 1e-6);
    try checkError();
}

test "peekErrorName names the class WITHOUT consuming the latch" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    try t.expect(peekErrorName() == null);

    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
    try t.expectEqualStrings("OutOfMemory", peekErrorName().?);
    try t.expectEqualStrings("OutOfMemory", peekErrorName().?);
    try t.expect(errorPending());
    try expectError(error.OutOfMemory, checkErrorDecode());
    try t.expect(peekErrorName() == null);

    latchErrorForTest("[matmul] Last dimension of first input must match.");
    try t.expectEqualStrings("TensorFailure", peekErrorName().?);
    try expectError(error.TensorFailure, checkErrorDecode());
    try t.expect(peekErrorName() == null);
}

test "a DECODE-time MLX failure is attributed to the decoding request, not the next one" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    try checkError();
    try checkErrorDecode();
    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
    try expectError(error.OutOfMemory, checkErrorDecode());
    try t.expect(!errorPending());
    try checkError();

    try checkError();
    try checkError();
    try checkErrorDecode();
    try t.expect(!errorPending());
}

test "a failure caught as TensorError settles the latch, so the next request's first checkpoint is clean" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    // The real route: a routed op fails, latches, and `check` returns TensorError.
    const s = gpuStream();
    defer _ = mlx_stream_free(s);
    const shape = [_]c_int{4};
    const data = [_]f32{ 1, 2, 3, 4 };
    const a = mlx_array_new_data(@ptrCast(&data), &shape, 1, .float32);
    defer _ = mlx_array_free(a);
    const bad = [_]c_int{ 3, 3 };
    var out = mlx_array_new();
    defer _ = mlx_array_free(out);
    try expectError(error.TensorError, check(mlx_reshape(&out, a, &bad, 2, s)));
    try t.expect(errorPending());

    try t.expectEqualStrings("TensorError", settledErrorName(error.TensorError));
    try t.expect(!errorPending());
    try checkError();
}

test "a Metal out-of-memory behind a TensorError is a memory failure and leaves no latch" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory). at transforms.cpp:73");
    try t.expectEqualStrings("OutOfMemory", settledErrorName(error.TensorError));
    try t.expect(!errorPending());
    try checkError();
    try checkErrorDecode();
}

test "settledErrorName takes the latch whatever the error, and names a refusal behind an engine maker's error by it" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    try t.expectEqualStrings("TensorError", settledErrorName(error.TensorError));
    try t.expectEqualStrings("Cancelled", settledErrorName(error.Cancelled));
    latchErrorForTest("[matmul] Last dimension of first input must match.");
    try t.expectEqualStrings("Cancelled", settledErrorName(error.Cancelled));
    try t.expect(!errorPending());
    latchErrorForTest("[engine] array_new_data: PoolOverBudget: a buffer of 16 KB under a limit of 4 MB");
    try t.expectEqualStrings("TransientCapExceeded", settledErrorName(error.HostArrayRefused));
    try t.expect(!errorPending());
    try t.expectEqualStrings("TransientCapExceeded", settledErrorName(error.PoolOverBudget));
    try checkError();
}

test "settledErrorDetail surfaces a refusal reason, drains it, and keeps the latch's mapping" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();
    // A failing expectation must not leave a refusal behind for the next test.
    defer _ = engine.takeRefusal();
    var buf: [512]u8 = undefined;

    // A bare TensorUnsupported with an engine refusal behind it names the site and its reason.
    engine.setRefusal("kv_quant.appendAffineInPlace: an append whose keys and values do not fit the affine kernel");
    const d = settledErrorDetail(error.TensorUnsupported, &buf);
    try t.expectEqual(error.TensorUnsupported, d.err);
    try t.expectEqualStrings("kv_quant.appendAffineInPlace: an append whose keys and values do not fit the affine kernel", d.detail.?);
    // Consumed: a second failure sees no stale reason.
    const again = settledErrorDetail(error.TensorUnsupported, &buf);
    try t.expectEqual(error.TensorUnsupported, again.err);
    try t.expect(again.detail == null);

    // The latch's mapping is preserved, and its message is the detail.
    latchErrorForTest(transient_cap_tag ++ " Allocating 4096 bytes needs 8192 bytes of transient memory; the limit is 4096.");
    const cap = settledErrorDetail(error.TensorError, &buf);
    try t.expectEqual(error.TransientCapExceeded, cap.err);
    try t.expect(cap.detail != null);
    try t.expect(!errorPending());

    latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory). at transforms.cpp:73");
    const oom = settledErrorDetail(error.TensorError, &buf);
    try t.expectEqual(error.OutOfMemory, oom.err);
    try t.expect(!errorPending());

    // A pass or buffer failure latches nothing: what Metal said is the detail, is drained, and names the memory class.
    defer metal.setError("");
    metal.setError("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)");
    const pass = settledErrorDetail(error.MetalCommand, &buf);
    try t.expectEqual(error.OutOfMemory, pass.err);
    try t.expectEqualStrings("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", pass.detail.?);
    const pass_drained = settledErrorDetail(error.MetalCommand, &buf);
    try t.expectEqual(error.MetalCommand, pass_drained.err);
    try t.expect(pass_drained.detail == null);
    metal.setError("the Metal 4 command buffer timed out");
    const stalled = settledErrorDetail(error.MetalCommand, &buf);
    try t.expectEqual(error.MetalCommand, stalled.err);
    try t.expectEqualStrings("the Metal 4 command buffer timed out", stalled.detail.?);
    metal.setError("MTLBuffer allocation failed: out of memory");
    const buf_oom = settledErrorDetail(error.MetalBuffer, &buf);
    try t.expectEqual(error.OutOfMemory, buf_oom.err);
    try t.expectEqualStrings("MTLBuffer allocation failed: out of memory", buf_oom.detail.?);
    const buf_drained = settledErrorDetail(error.MetalBuffer, &buf);
    try t.expectEqual(error.MetalBuffer, buf_drained.err);
    try t.expect(buf_drained.detail == null);

    // A pool over-budget is the transient cap, and the drained reason is its detail; stale metal.lastError() is also drained.
    metal.setError("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)");
    engine.setRefusal("pool: a buffer past the budget");
    const pool = settledErrorDetail(error.PoolOverBudget, &buf);
    try t.expectEqual(error.TransientCapExceeded, pool.err);
    try t.expectEqualStrings("pool: a buffer past the budget", pool.detail.?);
    try t.expect(!errorPending());
    const after_pool = settledErrorDetail(error.MetalCommand, &buf);
    try t.expectEqual(error.MetalCommand, after_pool.err);
    try t.expect(after_pool.detail == null);

    // A latched MLX error also drains any thread-local Metal error so later bare MetalCommand failures stay clean.
    metal.setError("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)");
    latchErrorForTest("[engine] matmul: MetalCommand: Insufficient Memory");
    const latched_metal = settledErrorDetail(error.TensorError, &buf);
    try t.expectEqual(error.OutOfMemory, latched_metal.err);
    const after_latched = settledErrorDetail(error.MetalCommand, &buf);
    try t.expectEqual(error.MetalCommand, after_latched.err);
    try t.expect(after_latched.detail == null);
}

test "a transient-cap refusal is its own failure, at every checkpoint, and is consumed once" {
    const t = std.testing;
    resetFaultChunkForTest();
    defer resetFaultChunkForTest();

    const refusal = transient_cap_tag ++ " Allocating 4096 bytes needs 8192 bytes of transient memory; the limit is 4096.";
    try t.expect(!mlxErrorIsMemory(refusal));
    try t.expect(mlxErrorIsTransientCap(refusal));
    try t.expect(mlxErrorIsTransientCap("[engine] kernel_apply: PoolOverBudget: a buffer of 16 KB with 10 MB held for the pool, 4 MB of it asked by tensors in use, under a limit of 4 MB"));
    try t.expect(!mlxErrorIsTransientCap("[METAL] Insufficient Memory"));

    latchErrorForTest(refusal);
    try t.expectEqualStrings("TransientCapExceeded", peekErrorName().?);
    try expectError(error.TransientCapExceeded, checkError());
    try t.expect(!errorPending());
    try checkError();

    latchErrorForTest(refusal);
    try expectError(error.TransientCapExceeded, checkErrorDecode());
    try t.expect(!errorPending());

    latchErrorForTest(refusal);
    try t.expectEqualStrings("TransientCapExceeded", settledErrorName(error.TensorError));
    try t.expect(!errorPending());
}

test "takeErrorIf leaves unrelated errors latched" {
    var buf: [512]u8 = undefined;
    _ = takeError(&buf);
    defer _ = takeError(&buf);
    latchErrorForTest("unrelated allocation failure");
    try std.testing.expect(!takeErrorIf("maximum allowed threads per threadgroup"));
    try std.testing.expectEqualStrings("unrelated allocation failure", takeError(&buf).?);
    latchErrorForTest("exceeds maximum allowed threads per threadgroup");
    try std.testing.expect(takeErrorIf("maximum allowed threads per threadgroup"));
    try std.testing.expect(!errorPending());
}

test "requireGpu skips a test when MLX has no GPU backend" {
    const saved = no_gpu_backend_cache;
    defer no_gpu_backend_cache = saved;
    no_gpu_backend_cache = true;
    try expectError(error.SkipZigTest, requireGpu());
    no_gpu_backend_cache = false;
    try requireGpu();
}

test "a minified kernel gives the bytes of the same kernel as written" {
    try requireGpu();
    const header =
        \\// a comment with an open /* and a // inside
        \\#define SCALE(v) \
        \\    ((v) * 1.5f + /* inline */ 0.25f)
        \\template <typename T, int N>
        \\struct Acc { T v; };
        \\static inline float blend(float a, float b) {
        \\    /* two blank lines follow */
        \\
        \\
        \\    return SCALE(a) - b * 0.5f;
        \\}
        \\#if 1
        \\#define K 3
        \\#else
        \\#define K 4
        \\#endif
        \\struct Unused { float v; };
        \\static inline float never_called(float v) { return Unused{v}.v * 7.0f; }
        \\
    ;
    const source =
        \\uint i = thread_position_in_grid.x;   // lane
        \\Acc<float, K> acc;
        \\acc.v = blend(x[i], 2.0f) + float(K);
        \\out[i] = acc.v - -x[i] * 0.5f;
    ;
    const t = std.testing;
    const alloc = t.allocator;
    const min = try minifiedText(alloc, source, header);
    defer alloc.free(min.source);
    defer alloc.free(min.header);
    try t.expect(std.mem.indexOf(u8, min.header, "never_called") == null);
    try t.expect(std.mem.indexOf(u8, min.header, "Unused") == null);

    const dev = try metal.device();
    var q = try dev.newQueue();
    defer q.deinit();

    const in_buf = try dev.alloc(256 * @sizeOf(f32));
    defer in_buf.release();
    const out_buf = try dev.alloc(256 * @sizeOf(f32));
    defer out_buf.release();
    const data: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()));
    for (data, 0..) |*v, i| v.* = 0.37 * @as(f32, @floatFromInt(i)) - 11.0;

    var results: [2][256]f32 = undefined;
    const variants = [_]struct { hdr: []const u8, body: []const u8 }{
        .{ .hdr = header, .body = source },
        .{ .hdr = min.header, .body = min.source },
    };
    for (variants, 0..) |v, which| {
        const full_src = try std.fmt.allocPrintSentinel(alloc,
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\{s}
            \\kernel void sushi_minify_probe(
            \\    const device float* x [[buffer(0)]],
            \\    device float* out [[buffer(1)]],
            \\    uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
            \\{s}
            \\}}
            \\
        , .{ v.hdr, v.body }, 0);
        defer alloc.free(full_src);
        const lib = try dev.compileSource(full_src, true);
        defer lib.release();
        const pipe = try dev.pipelineOf(lib, "sushi_minify_probe");
        defer pipe.release();

        const pass = q.begin();
        pass.pipeline(pipe);
        pass.buffer(in_buf, 0, 0);
        pass.buffer(out_buf, 0, 1);
        pass.dispatch(.{ .x = 256 }, .{ .x = 64 });
        try pass.commit().wait();

        const out_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_buf.bytes()));
        @memcpy(&results[which], out_f32[0..256]);
    }
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&results[0]), std.mem.sliceAsBytes(&results[1]));
    try t.expectApproxEqAbs(1.5 * data[5] + 0.25 - 1.0 + 3.0 + 0.5 * data[5], results[0][5], 1e-4);
}

test "mlx_fast_metal_kernel_free destroys Cooler native kernel.Def and is null-safe" {
    const t = std.testing;
    try t.expectEqual(@as(c_int, 0), mlx_fast_metal_kernel_free(.{ .ctx = null }));
    const before = engine.liveKernelDefs();
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx_vector_string_free(iv);
    const ov = mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx_vector_string_free(ov);
    const k = mlx_fast_metal_kernel_new("sushi_free_leak_probe", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x];", "", true, false);
    try t.expect(k.ctx != null);
    try t.expect(engine.isKernel(k));
    try t.expectEqual(before + 1, engine.liveKernelDefs());
    try t.expectEqual(@as(c_int, 0), mlx_fast_metal_kernel_free(k));
    try t.expectEqual(before, engine.liveKernelDefs());
}

test "Cooler routed ops: mlx_sum, mlx_topk_axis, and mlx_round" {
    const t = std.testing;
    try requireGpu();
    const s = gpuStream();
    defer _ = mlx_stream_free(s);

    const mat_data = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const mat = mlx_array_new_data(&mat_data, &[_]c_int{ 3, 3 }, 2, .float32);
    defer _ = mlx_array_free(mat);

    // mlx_sum: full reduction, keepdims=false and keepdims=true
    {
        var sum0 = mlx_array_new();
        defer _ = mlx_array_free(sum0);
        try check(mlx_sum(&sum0, mat, false, s));
        try check(mlx_array_eval(sum0));
        var v: f32 = 0;
        try check(mlx_array_item_float32(&v, sum0));
        try t.expectEqual(@as(f32, 45.0), v);

        var sum1 = mlx_array_new();
        defer _ = mlx_array_free(sum1);
        try check(mlx_sum(&sum1, mat, true, s));
        try check(mlx_array_eval(sum1));
        try t.expectEqual(@as(usize, 2), mlx_array_ndim(sum1));
        try t.expectEqual(@as(c_int, 1), mlx_array_shape(sum1)[0]);
        try t.expectEqual(@as(c_int, 1), mlx_array_shape(sum1)[1]);
    }

    // mlx_topk_axis: top 2 along last axis of 2x5 matrix
    {
        const scores_data = [_]f32{ 3.0, 9.5, -1.0, 7.25, 2.0, -5.0, -2.0, -8.0, 0.5, -1.5 };
        const scores = mlx_array_new_data(&scores_data, &[_]c_int{ 2, 5 }, 2, .float32);
        defer _ = mlx_array_free(scores);
        var top2 = mlx_array_new();
        defer _ = mlx_array_free(top2);
        try check(mlx_topk_axis(&top2, scores, 2, -1, s));
        try check(mlx_array_eval(top2));
        try t.expectEqual(@as(c_int, 2), mlx_array_shape(top2)[0]);
        try t.expectEqual(@as(c_int, 2), mlx_array_shape(top2)[1]);
        const got = mlx_array_data_float32(top2).?[0..4];
        try t.expectEqualSlices(f32, &.{ 7.25, 9.5, -1.5, 0.5 }, got);
    }

    // mlx_round: ties-to-even at decimals=0 and decimal scaling at decimals=1 / -1
    {
        const vals_data = [_]f32{ -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.6, -2.6 };
        const vals = mlx_array_new_data(&vals_data, &[_]c_int{8}, 1, .float32);
        defer _ = mlx_array_free(vals);
        var r0 = mlx_array_new();
        defer _ = mlx_array_free(r0);
        try check(mlx_round(&r0, vals, 0, s));
        try check(mlx_array_eval(r0));
        try t.expectEqualSlices(f32, &.{ -2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 3.0, -3.0 }, mlx_array_data_float32(r0).?[0..8]);

        const dec_data = [_]f32{ 1.24, 1.26, 12.0, 17.0 };
        const dec = mlx_array_new_data(&dec_data, &[_]c_int{4}, 1, .float32);
        defer _ = mlx_array_free(dec);
        var r1 = mlx_array_new();
        defer _ = mlx_array_free(r1);
        try check(mlx_round(&r1, dec, 1, s));
        try check(mlx_array_eval(r1));
        const g1 = mlx_array_data_float32(r1).?[0..4];
        try t.expectApproxEqAbs(@as(f32, 1.2), g1[0], 1e-5);
        try t.expectApproxEqAbs(@as(f32, 1.3), g1[1], 1e-5);

        var rm1 = mlx_array_new();
        defer _ = mlx_array_free(rm1);
        try check(mlx_round(&rm1, dec, -1, s));
        try check(mlx_array_eval(rm1));
        const gm1 = mlx_array_data_float32(rm1).?[0..4];
        try t.expectEqual(@as(f32, 10.0), gm1[2]);
        try t.expectEqual(@as(f32, 20.0), gm1[3]);
    }
}

test "mlx_random_randint strictly stays in [low, high) with no float32 rounding up to high" {
    const t = std.testing;
    try requireGpu();
    const s = gpuStream();
    defer _ = mlx_stream_free(s);
    const n: c_int = 131_072;

    var key = mlx_array_new();
    defer _ = mlx_array_free(key);
    try check(mlx_random_key(&key, 0xCAFE_BABE_1234_5678));

    const Case = struct { lo: c_int, hi: c_int };
    for ([_]Case{
        .{ .lo = 1, .hi = 2 },
        .{ .lo = 100, .hi = 101 },
        .{ .lo = 100, .hi = 102 },
        .{ .lo = -5, .hi = -2 },
        .{ .lo = -100, .hi = -99 },
        .{ .lo = 0, .hi = 254 },
    }) |c| {
        const lo = mlx_array_new_int(c.lo);
        defer _ = mlx_array_free(lo);
        const hi = mlx_array_new_int(c.hi);
        defer _ = mlx_array_free(hi);
        var out = mlx_array_new();
        defer _ = mlx_array_free(out);
        try check(mlx_random_randint(&out, lo, hi, &[_]c_int{n}, 1, .int32, key, s));
        try check(mlx_array_eval(out));
        const got = mlx_array_data_int32(out).?[0..@intCast(n)];
        for (got) |v| {
            try t.expect(v >= c.lo);
            try t.expect(v < c.hi);
        }
    }
}

test "routed_ops table matches every routed declaration and shared tensor/types ABI" {
    verifyRoutedOps();
    try std.testing.expectEqual(@as(usize, 109), routed_ops.len);
}

test "SUSHI_TENSOR_FAULT_{CHUNK,STEP} reads canonical with SUSHI_MLX_FAULT_* fallback and canonical precedence" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const pairs = [_]struct { site: *FaultSite, canon: [:0]const u8, legacy: [:0]const u8 }{
        .{ .site = &fault_chunk, .canon = "SUSHI_TENSOR_FAULT_CHUNK", .legacy = "SUSHI_MLX_FAULT_CHUNK" },
        .{ .site = &fault_step, .canon = "SUSHI_TENSOR_FAULT_STEP", .legacy = "SUSHI_MLX_FAULT_STEP" },
    };
    for (pairs) |p| {
        const saved_c = if (std.c.getenv(p.canon.ptr)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_c) |v| {
            _ = env.setenv(p.canon.ptr, v, 1);
            t.allocator.free(v);
        } else {
            _ = env.unsetenv(p.canon.ptr);
        };
        const saved_l = if (std.c.getenv(p.legacy.ptr)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_l) |v| {
            _ = env.setenv(p.legacy.ptr, v, 1);
            t.allocator.free(v);
        } else {
            _ = env.unsetenv(p.legacy.ptr);
        };
        defer p.site.reset();

        _ = env.unsetenv(p.canon.ptr);
        _ = env.unsetenv(p.legacy.ptr);
        p.site.reset();
        try t.expectEqual(@as(u64, 0), p.site.target());

        // Legacy-only fallback.
        _ = env.setenv(p.legacy.ptr, "3", 1);
        p.site.reset();
        try t.expectEqual(@as(u64, 3), p.site.target());

        // Canonical beats legacy (including canonical=0 disabling legacy).
        _ = env.setenv(p.canon.ptr, "7", 1);
        p.site.reset();
        try t.expectEqual(@as(u64, 7), p.site.target());
        _ = env.setenv(p.canon.ptr, "0", 1);
        p.site.reset();
        try t.expectEqual(@as(u64, 0), p.site.target());

        // Canonical-only.
        _ = env.unsetenv(p.legacy.ptr);
        _ = env.setenv(p.canon.ptr, "5", 1);
        p.site.reset();
        try t.expectEqual(@as(u64, 5), p.site.target());
    }
}
