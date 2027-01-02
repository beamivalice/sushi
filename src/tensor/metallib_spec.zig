//! Single source of truth for Sushi Cooler's precompiled Metal kernel catalog (`sushi.metallib`).
//! Imported by:
//! - `metallib_gen_main.zig` (build-time codegen emitting `.metal` units compiled into `sushi.metallib`),
//! - `ops.zig` and `metallib_{custom,trellis}.zig` (runtime lookup of precompiled function names + function constants),
//! - `stock.zig` (completeness test verifying every catalogued function exists in `sushi.metallib`).
//!
//! Pure Zig — imports no MLX, Metal, or Apple framework symbols so host-only build tools compile it directly.

const std = @import("std");
const chains = @import("chains.zig");

/// Global `[[function_constant(idx)]]` slot layout shared by every Sushi-generated `.metal` unit.
/// Metal only binds constants ODR-used by a specific kernel function, so declaring one shared block
/// at file scope lets multiple kernels coexist in a single `.metal` unit without duplicate indices.
pub const fc_int_base: u32 = 0;
pub const fc_int_count: u32 = 48;
pub const fc_bool_base: u32 = 48;
pub const fc_bool_count: u32 = 16;

/// Dedicated `ops_all` function-constant slots within the shared global layout above:
/// - `FC_OP` (int slot 0): op selector inside folded families (`BinSameOp`, `BinCmpOp`, `UnSameOp`,
///   `TernSameOp`, `RedOp`, `cast`/`copy_into` target dtype or predicate code, `take`/`put_along` index dtype).
/// - `FC_B0..FC_B2` (bool slots 48..50): per-input scalar broadcast flags on `.flat` (`_v`) kernels.
/// - `FC_G3` (bool slot 51): 3-D direct stride dot vs general `sushi_loc32` on `.i32` kernels.
pub const fc_op: u32 = fc_int_base + 0;
pub const fc_g3: u32 = fc_bool_base + 3;

/// Mirror of `mlx.mlx_dtype` values supported on Sushi Cooler (kept dependency-free for host codegen).
pub const Dtype = enum(u8) {
    bool_ = 0,
    uint8 = 1,
    uint16 = 2,
    uint32 = 3,
    uint64 = 4,
    int8 = 5,
    int16 = 6,
    int32 = 7,
    int64 = 8,
    float16 = 9,
    float32 = 10,
    bfloat16 = 12,

    pub const all = [_]Dtype{
        .bool_,   .uint8, .uint16, .uint32, .uint64, .int8,
        .int16,   .int32, .int64,  .float16, .bfloat16, .float32,
    };
    pub const numeric = [_]Dtype{
        .uint8, .uint16, .uint32, .uint64, .int8, .int16,
        .int32, .int64,  .float16, .bfloat16, .float32,
    };
    pub const ints = [_]Dtype{
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64,
    };
    pub const floats = [_]Dtype{ .float16, .bfloat16, .float32 };

    pub fn fromInt(raw: anytype) ?Dtype {
        const v: u32 = @intCast(raw);
        return switch (v) {
            0 => .bool_,
            1 => .uint8,
            2 => .uint16,
            3 => .uint32,
            4 => .uint64,
            5 => .int8,
            6 => .int16,
            7 => .int32,
            8 => .int64,
            9 => .float16,
            10 => .float32,
            12 => .bfloat16,
            else => null,
        };
    }

    pub fn metalType(d: Dtype) []const u8 {
        return switch (d) {
            .bool_ => "bool",
            .uint8 => "uint8_t",
            .uint16 => "uint16_t",
            .uint32 => "uint32_t",
            .uint64 => "uint64_t",
            .int8 => "int8_t",
            .int16 => "int16_t",
            .int32 => "int32_t",
            .int64 => "int64_t",
            .float16 => "float16_t",
            .float32 => "float",
            .bfloat16 => "bfloat16_t",
        };
    }

    pub fn shortName(d: Dtype) []const u8 {
        return switch (d) {
            .bool_ => "b1",
            .uint8 => "u8",
            .uint16 => "u16",
            .uint32 => "u32",
            .uint64 => "u64",
            .int8 => "i8",
            .int16 => "i16",
            .int32 => "i32",
            .int64 => "i64",
            .float16 => "f16",
            .float32 => "f32",
            .bfloat16 => "bf16",
        };
    }

    pub fn isFloat(d: Dtype) bool {
        return d == .float16 or d == .bfloat16 or d == .float32;
    }

    pub fn isSignedInt(d: Dtype) bool {
        return d == .int8 or d == .int16 or d == .int32 or d == .int64;
    }

    pub fn isUnsignedInt(d: Dtype) bool {
        return d == .uint8 or d == .uint16 or d == .uint32 or d == .uint64;
    }

    pub fn isInt(d: Dtype) bool {
        return d.isSignedInt() or d.isUnsignedInt();
    }

    pub fn matchesRule(d: Dtype, rule: ElemDtypeRule) bool {
        return switch (rule) {
            .all_same, .all_cmp => true,
            .numeric_same => d != .bool_,
            .int_same => d.isInt(),
            .float_same, .float_cmp => d.isFloat(),
        };
    }

    pub fn sameBits(a: Dtype, b: Dtype) bool {
        const pairs = [_][2]Dtype{ .{ .int8, .uint8 }, .{ .int16, .uint16 }, .{ .int32, .uint32 }, .{ .int64, .uint64 } };
        for (pairs) |pair| {
            if ((a == pair[0] and b == pair[1]) or (a == pair[1] and b == pair[0])) return true;
        }
        return a == b;
    }
};

/// Element byte width for pure bit-copy kernels (`where`, `zeros`, `concat`, `take`, `put_along`, `pad`).
/// Every dtype in a width bucket shares identical size and alignment in MSL, so raw-bit copies are bit-exact.
pub const ByteWidth = enum(u8) {
    w1 = 1,
    w2 = 2,
    w4 = 4,
    w8 = 8,

    pub const all = [_]ByteWidth{ .w1, .w2, .w4, .w8 };

    pub fn of(d: Dtype) ByteWidth {
        return switch (d) {
            .bool_, .uint8, .int8 => .w1,
            .uint16, .int16, .float16, .bfloat16 => .w2,
            .uint32, .int32, .float32 => .w4,
            .uint64, .int64 => .w8,
        };
    }

    pub fn metalType(w: ByteWidth) []const u8 {
        return switch (w) {
            .w1 => "uint8_t",
            .w2 => "uint16_t",
            .w4 => "uint32_t",
            .w8 => "uint64_t",
        };
    }

    pub fn shortName(w: ByteWidth) []const u8 {
        return switch (w) {
            .w1 => "w1",
            .w2 => "w2",
            .w4 => "w4",
            .w8 => "w8",
        };
    }
};

// ── Ops & Chains Catalog ──

pub const OpsUnit = enum {
    ops_copy_cast,
    ops_elem,
    ops_gather,
    ops_misc,

    pub fn filename(u: OpsUnit) []const u8 {
        return switch (u) {
            .ops_copy_cast => "sushi_ops_copy_cast.metal",
            .ops_elem => "sushi_ops_elem.metal",
            .ops_gather => "sushi_ops_gather.metal",
            .ops_misc => "sushi_ops_misc.metal",
        };
    }
};

/// Precompiled elementwise addressing variants in `sushi.metallib`.
/// 3-D narrow strided (`.g3`) is folded into `.i32` via `FC_G3` (`fc_g3`).
pub const ElemVariant = enum {
    flat,
    i32,
    wide,

    pub const all = [_]ElemVariant{ .flat, .i32, .wide };

    pub fn suffix(v: ElemVariant) []const u8 {
        return switch (v) {
            .flat => "_v",
            .i32 => "_i32",
            .wide => "_w",
        };
    }
};

pub const ElemDtypeRule = enum {
    /// T -> T over all 12 dtypes.
    all_same,
    /// T -> T over 11 numeric dtypes.
    numeric_same,
    /// T -> T over 8 integer dtypes.
    int_same,
    /// T -> T over 3 float dtypes.
    float_same,
    /// (T, T) -> bool over all 12 dtypes.
    all_cmp,
    /// (T, T) -> bool over 3 float dtypes.
    float_cmp,
};

/// `FC_OP` selector values for `sushi_ops_bin_same_{v,i32,w}_{T}` (`(T, T) -> T`).
pub const BinSameOp = enum(i32) {
    add = 0,
    subtract = 1,
    multiply = 2,
    divide = 3,
    floor_divide = 4,
    maximum = 5,
    minimum = 6,
    logical_and = 7,
    logical_or = 8,
    chain_sigmoid_gate = 9,
    chain_ple_gate = 10,
    logaddexp = 11,
    power = 12,
    remainder = 13,
};

/// `FC_OP` selector values for `sushi_ops_bin_cmp_{v,i32,w}_{T}` (`(T, T) -> bool`).
pub const BinCmpOp = enum(i32) {
    less = 0,
    less_equal = 1,
    greater = 2,
    greater_equal = 3,
    equal = 4,
    eq_nan = 5,
};

/// `FC_OP` selector values for `sushi_ops_un_same_{v,i32,w}_{T}` (`(T) -> T`).
pub const UnSameOp = enum(i32) {
    copy = 0,
    square = 1,
    negative = 2,
    exp = 3,
    log = 4,
    abs = 5,
    sigmoid = 6,
    sqrt = 7,
    rsqrt = 8,
    floor = 9,
    chain_twice_sigmoid = 10,
    chain_silu = 11,
    erf = 12,
    tanh = 13,
    cos = 14,
    sin = 15,
    log1p = 16,
    sign = 17,
    round = 18,
};

/// `FC_OP` selector values for `sushi_ops_tern_same_{v,i32,w}_{T}` (`(T, T, T) -> T`, floats).
pub const TernSameOp = enum(i32) {
    chain_sigmoid_gated_add = 0,
    chain_multiply_add = 1,
};

/// Extra `FC_OP` selector values for `sushi_ops_cast_{v,i32,w}_{In}` beyond `@intFromEnum(out_dtype)` (0..12).
pub const cast_op_all_miss: i32 = 16;
pub const cast_op_all_none: i32 = 17;
pub const cast_op_isfinite: i32 = 18;

/// `FC_OP` selector values for `sushi_ops_red_{T}` (integer axis reduction).
pub const RedOp = enum(i32) {
    sum = 0,
    max = 1,
};

pub const FoldedCase = struct {
    op_id: i32,
    tag: []const u8,
    expr: []const u8,
    unsigned_expr: ?[]const u8 = null,
    rule: ElemDtypeRule,
};

pub const bin_same_cases = [_]FoldedCase{
    .{ .op_id = @intFromEnum(BinSameOp.add), .tag = "bin_add", .expr = "x + y", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.subtract), .tag = "bin_subtract", .expr = "x - y", .rule = .numeric_same },
    .{ .op_id = @intFromEnum(BinSameOp.multiply), .tag = "bin_multiply", .expr = "x * y", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.divide), .tag = "bin_divide", .expr = "x / y", .rule = .numeric_same },
    .{
        .op_id = @intFromEnum(BinSameOp.floor_divide),
        .tag = "bin_floor_divide",
        .expr = "$O(x / y - $O((x % y) != 0 && ((x < 0) != (y < 0))))",
        .unsigned_expr = "$O(x / y)",
        .rule = .int_same,
    },
    .{ .op_id = @intFromEnum(BinSameOp.maximum), .tag = "bin_maximum", .expr = "sushi_maximum(x, y)", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.minimum), .tag = "bin_minimum", .expr = "sushi_minimum(x, y)", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.logical_and), .tag = "bin_logical_and", .expr = "x && y", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.logical_or), .tag = "bin_logical_or", .expr = "x || y", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.chain_sigmoid_gate), .tag = "chain_" ++ chains.sigmoid_gate.tag, .expr = chains.sigmoid_gate.expr, .rule = .float_same },
    .{ .op_id = @intFromEnum(BinSameOp.chain_ple_gate), .tag = "chain_" ++ chains.ple_gate.tag, .expr = chains.ple_gate.expr, .rule = .float_same },
    .{ .op_id = @intFromEnum(BinSameOp.logaddexp), .tag = "bin_logaddexp", .expr = "sushi_logaddexp(x, y)", .rule = .float_same },
    .{ .op_id = @intFromEnum(BinSameOp.power), .tag = "bin_power", .expr = "sushi_power(x, y)", .rule = .all_same },
    .{ .op_id = @intFromEnum(BinSameOp.remainder), .tag = "bin_remainder", .expr = "sushi_remainder(x, y)", .rule = .all_same },
};

pub const bin_cmp_cases = [_]FoldedCase{
    .{ .op_id = @intFromEnum(BinCmpOp.less), .tag = "bin_less", .expr = "x < y", .rule = .all_cmp },
    .{ .op_id = @intFromEnum(BinCmpOp.less_equal), .tag = "bin_less_equal", .expr = "x <= y", .rule = .all_cmp },
    .{ .op_id = @intFromEnum(BinCmpOp.greater), .tag = "bin_greater", .expr = "x > y", .rule = .all_cmp },
    .{ .op_id = @intFromEnum(BinCmpOp.greater_equal), .tag = "bin_greater_equal", .expr = "x >= y", .rule = .all_cmp },
    .{ .op_id = @intFromEnum(BinCmpOp.equal), .tag = "bin_equal", .expr = "x == y", .rule = .all_cmp },
    .{ .op_id = @intFromEnum(BinCmpOp.eq_nan), .tag = "eq_nan", .expr = "x == y || (metal::isnan(float(x)) && metal::isnan(float(y)))", .rule = .float_cmp },
};

pub const un_same_cases = [_]FoldedCase{
    .{ .op_id = @intFromEnum(UnSameOp.copy), .tag = "copy", .expr = "x", .rule = .all_same },
    .{ .op_id = @intFromEnum(UnSameOp.square), .tag = "un_square", .expr = "x * x", .rule = .all_same },
    .{ .op_id = @intFromEnum(UnSameOp.negative), .tag = "un_negative", .expr = "-x", .rule = .numeric_same },
    .{ .op_id = @intFromEnum(UnSameOp.exp), .tag = "un_exp", .expr = "$O(metal::precise::exp(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.log), .tag = "un_log", .expr = "$O(metal::precise::log(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.abs), .tag = "un_abs", .expr = "sushi_abs(x)", .rule = .all_same },
    .{ .op_id = @intFromEnum(UnSameOp.sigmoid), .tag = "un_sigmoid", .expr = "sushi_sigmoid(x)", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.sqrt), .tag = "un_sqrt", .expr = "$O(metal::precise::sqrt(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.rsqrt), .tag = "un_rsqrt", .expr = "$O(metal::precise::rsqrt(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.floor), .tag = "un_floor", .expr = "sushi_floor(x)", .rule = .all_same },
    .{ .op_id = @intFromEnum(UnSameOp.chain_twice_sigmoid), .tag = "chain_" ++ chains.twice_sigmoid.tag, .expr = chains.twice_sigmoid.expr, .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.chain_silu), .tag = "chain_" ++ chains.silu.tag, .expr = chains.silu.expr, .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.erf), .tag = "un_erf", .expr = "sushi_erf(x)", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.tanh), .tag = "un_tanh", .expr = "$O(metal::precise::tanh(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.cos), .tag = "un_cos", .expr = "$O(metal::precise::cos(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.sin), .tag = "un_sin", .expr = "$O(metal::precise::sin(x))", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.log1p), .tag = "un_log1p", .expr = "sushi_log1p(x)", .rule = .float_same },
    .{ .op_id = @intFromEnum(UnSameOp.sign), .tag = "un_sign", .expr = "sushi_sign(x)", .rule = .all_same },
    .{ .op_id = @intFromEnum(UnSameOp.round), .tag = "un_round", .expr = "sushi_rint(x)", .rule = .all_same },
};

pub const tern_same_cases = [_]FoldedCase{
    .{ .op_id = @intFromEnum(TernSameOp.chain_sigmoid_gated_add), .tag = "chain_" ++ chains.sigmoid_gated_add.tag, .expr = chains.sigmoid_gated_add.expr, .rule = .float_same },
    .{ .op_id = @intFromEnum(TernSameOp.chain_multiply_add), .tag = "chain_" ++ chains.multiply_add.tag, .expr = chains.multiply_add.expr, .rule = .float_same },
};

pub const concat_widths = [_]usize{ 2, 3, 4, 8, 16 };
pub const flat_per_thread: u32 = 4;

/// Every precompiled Metal function in `sushi_gen_ops_all.metallib`.
pub const OpKernel = union(enum) {
    bin_same: struct { variant: ElemVariant, dtype: Dtype },
    bin_cmp: struct { variant: ElemVariant, dtype: Dtype },
    un_same: struct { variant: ElemVariant, dtype: Dtype },
    where: struct { variant: ElemVariant, width: ByteWidth },
    tern_same: struct { variant: ElemVariant, dtype: Dtype },
    cast: struct { variant: ElemVariant, in_dtype: Dtype },
    copy_into: Dtype,
    zeros: ByteWidth,
    red: Dtype,
    concat: struct { k: usize, width: ByteWidth },
    take: ByteWidth,
    put_along: ByteWidth,
    pad: ByteWidth,

    pub fn unit(k: OpKernel) OpsUnit {
        return switch (k) {
            .cast, .copy_into, .zeros => .ops_copy_cast,
            .bin_same, .bin_cmp, .un_same => .ops_elem,
            .take, .put_along, .pad => .ops_gather,
            .where, .tern_same, .red, .concat => .ops_misc,
        };
    }

    pub fn fnName(k: OpKernel, buf: []u8) error{OutOfMemory}![]const u8 {
        var w: std.ArrayList(u8) = .initBuffer(buf);
        try w.appendSliceBounded("sushi_ops_");
        switch (k) {
            .bin_same => |s| {
                try w.appendSliceBounded("bin_same");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.dtype.shortName());
            },
            .bin_cmp => |s| {
                try w.appendSliceBounded("bin_cmp");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.dtype.shortName());
            },
            .un_same => |s| {
                try w.appendSliceBounded("un_same");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.dtype.shortName());
            },
            .where => |s| {
                try w.appendSliceBounded("where");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.width.shortName());
            },
            .tern_same => |s| {
                try w.appendSliceBounded("tern_same");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.dtype.shortName());
            },
            .cast => |s| {
                try w.appendSliceBounded("cast");
                try w.appendSliceBounded(s.variant.suffix());
                try w.appendBounded('_');
                try w.appendSliceBounded(s.in_dtype.shortName());
            },
            .copy_into => |in_d| {
                try w.appendSliceBounded("copy_into_");
                try w.appendSliceBounded(in_d.shortName());
            },
            .zeros => |bw| {
                try w.appendSliceBounded("zeros_v_");
                try w.appendSliceBounded(bw.shortName());
            },
            .red => |d| {
                try w.appendSliceBounded("red_");
                try w.appendSliceBounded(d.shortName());
            },
            .concat => |c| {
                var num_buf: [16]u8 = undefined;
                const prefix = std.fmt.bufPrint(&num_buf, "concat{d}_", .{c.k}) catch return error.OutOfMemory;
                try w.appendSliceBounded(prefix);
                try w.appendSliceBounded(c.width.shortName());
            },
            .take => |bw| {
                try w.appendSliceBounded("take_");
                try w.appendSliceBounded(bw.shortName());
            },
            .put_along => |bw| {
                try w.appendSliceBounded("put_along_");
                try w.appendSliceBounded(bw.shortName());
            },
            .pad => |bw| {
                try w.appendSliceBounded("pad_");
                try w.appendSliceBounded(bw.shortName());
            },
        }
        return w.items;
    }
};

/// Canonical per-op cache/profile key name for `ops.zig` specializations.
pub fn opsFnName(buf: []u8, tag: []const u8, variant_suffix: []const u8, in_types: []const Dtype, out_type: Dtype) error{OutOfMemory}![]const u8 {
    var w: std.ArrayList(u8) = .initBuffer(buf);
    try w.appendSliceBounded("sushi_ops_");
    try w.appendSliceBounded(tag);
    try w.appendSliceBounded(variant_suffix);
    for (in_types) |d| {
        try w.appendBounded('_');
        try w.appendSliceBounded(d.shortName());
    }
    try w.appendBounded('_');
    try w.appendSliceBounded(out_type.shortName());
    return w.items;
}

/// Calls `onKernel(ctx, unit, fn_name, kernel)` for EVERY precompiled Metal kernel in `ops_all`.
/// Both `metallib_gen_main.zig` and `stock.zig`'s completeness test iterate this exact function so
/// the metallib and completeness test cannot drift apart by construction.
pub fn visitOps(
    ctx: anytype,
    comptime onKernel: fn (@TypeOf(ctx), OpsUnit, []const u8, OpKernel) anyerror!void,
) !void {
    var name_buf: [128]u8 = undefined;

    for (Dtype.all) |d| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .bin_same = .{ .variant = v, .dtype = d } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (Dtype.all) |d| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .bin_cmp = .{ .variant = v, .dtype = d } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (Dtype.all) |d| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .un_same = .{ .variant = v, .dtype = d } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (ByteWidth.all) |bw| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .where = .{ .variant = v, .width = bw } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (Dtype.floats) |d| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .tern_same = .{ .variant = v, .dtype = d } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (Dtype.all) |in_d| for (ElemVariant.all) |v| {
        const k: OpKernel = .{ .cast = .{ .variant = v, .in_dtype = in_d } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (Dtype.all) |in_d| {
        const k: OpKernel = .{ .copy_into = in_d };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
    for (ByteWidth.all) |bw| {
        const k: OpKernel = .{ .zeros = bw };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
    for (Dtype.ints) |d| {
        const k: OpKernel = .{ .red = d };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
    for (concat_widths) |cw| for (ByteWidth.all) |bw| {
        const k: OpKernel = .{ .concat = .{ .k = cw, .width = bw } };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    };
    for (ByteWidth.all) |bw| {
        const k: OpKernel = .{ .take = bw };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
    for (ByteWidth.all) |bw| {
        const k: OpKernel = .{ .put_along = bw };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
    for (ByteWidth.all) |bw| {
        const k: OpKernel = .{ .pad = bw };
        try onKernel(ctx, k.unit(), k.fnName(&name_buf) catch unreachable, k);
    }
}

pub const FcFlag = struct { index: u32, value: bool };

pub const ElemMode = union(enum) {
    flat: u3,
    g3,
    i32,
    wide,

    pub fn variant(m: ElemMode) ElemVariant {
        return switch (m) {
            .flat => .flat,
            .g3, .i32 => .i32,
            .wide => .wide,
        };
    }

    pub fn cacheSuffix(m: ElemMode, buf: *[4]u8) []const u8 {
        return switch (m) {
            .flat => |scalars| std.fmt.bufPrint(buf, "_v{d}", .{scalars}) catch unreachable,
            .g3 => "_g3",
            .i32 => "_i32",
            .wide => "_w",
        };
    }
};

pub const ElemResolved = struct {
    kernel: OpKernel,
    flags: [3]FcFlag = undefined,
    n_flags: u8 = 0,
    op_id: ?i32 = null,
    cache_tag: []const u8,
    width_key: ?ByteWidth = null,

    pub fn flagSlice(r: *const ElemResolved) []const FcFlag {
        return r.flags[0..r.n_flags];
    }

    pub fn cacheKey(r: *const ElemResolved, buf: []u8, mode: ElemMode, in_types: []const Dtype, out_type: Dtype) error{OutOfMemory}![]const u8 {
        var suf_buf: [4]u8 = undefined;
        const suf = mode.cacheSuffix(&suf_buf);
        if (r.width_key) |bw| {
            var w: std.ArrayList(u8) = .initBuffer(buf);
            try w.appendSliceBounded("sushi_ops_");
            try w.appendSliceBounded(r.cache_tag);
            try w.appendSliceBounded(suf);
            try w.appendBounded('_');
            try w.appendSliceBounded(bw.shortName());
            return w.items;
        }
        return opsFnName(buf, r.cache_tag, suf, in_types, out_type);
    }
};

fn fillModeFlags(r: *ElemResolved, mode: ElemMode, n_in: usize) void {
    switch (mode) {
        .flat => |scalars| {
            r.n_flags = @intCast(n_in);
            for (0..n_in) |i| {
                r.flags[i] = .{ .index = fc_bool_base + @as(u32, @intCast(i)), .value = ((scalars >> @intCast(i)) & 1) != 0 };
            }
        },
        .g3 => {
            r.n_flags = 1;
            r.flags[0] = .{ .index = fc_g3, .value = true };
        },
        .i32 => {
            r.n_flags = 1;
            r.flags[0] = .{ .index = fc_g3, .value = false };
        },
        .wide => {
            r.n_flags = 0;
        },
    }
}

/// Resolves any `ops.zig` elementwise call `(tag, mode, in_types, out_type)` to its precompiled `OpKernel`,
/// `FC_OP`, and boolean flags (`FC_B0..FC_B2` or `FC_G3`), validating dtype rules so invalid `(op, dtype)`
/// pairs are refused rather than silently falling through a Metal switch.
pub fn resolveElem(tag: []const u8, mode: ElemMode, in_types: []const Dtype, out_type: Dtype) ?ElemResolved {
    const v = mode.variant();

    if (in_types.len == 2) {
        const d = in_types[0];
        if (in_types[1] != d) return null;
        if (out_type == d) {
            for (bin_same_cases) |c| {
                if (std.mem.eql(u8, tag, c.tag)) {
                    if (!d.matchesRule(c.rule)) return null;
                    var r: ElemResolved = .{
                        .kernel = .{ .bin_same = .{ .variant = v, .dtype = d } },
                        .op_id = c.op_id,
                        .cache_tag = c.tag,
                    };
                    fillModeFlags(&r, mode, 2);
                    return r;
                }
            }
        }
        if (out_type == .bool_) {
            const eff_tag = if (std.mem.eql(u8, tag, "eq_all")) "bin_equal" else tag;
            for (bin_cmp_cases) |c| {
                if (std.mem.eql(u8, eff_tag, c.tag)) {
                    if (!d.matchesRule(c.rule)) return null;
                    var r: ElemResolved = .{
                        .kernel = .{ .bin_cmp = .{ .variant = v, .dtype = d } },
                        .op_id = c.op_id,
                        .cache_tag = c.tag,
                    };
                    fillModeFlags(&r, mode, 2);
                    return r;
                }
            }
        }
        return null;
    }

    if (in_types.len == 1) {
        const d = in_types[0];
        if (out_type == d) {
            for (un_same_cases) |c| {
                if (std.mem.eql(u8, tag, c.tag)) {
                    if (!d.matchesRule(c.rule)) return null;
                    var r: ElemResolved = .{
                        .kernel = .{ .un_same = .{ .variant = v, .dtype = d } },
                        .op_id = c.op_id,
                        .cache_tag = c.tag,
                    };
                    fillModeFlags(&r, mode, 1);
                    return r;
                }
            }
        }
        if (std.mem.eql(u8, tag, "cast")) {
            if (Dtype.sameBits(d, out_type)) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = d } },
                .op_id = @intFromEnum(out_type),
                .cache_tag = "cast",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        if (std.mem.eql(u8, tag, "any_bytes")) {
            if (d != .bool_ or out_type != .uint8) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = .bool_ } },
                .op_id = @intFromEnum(Dtype.uint8),
                .cache_tag = "cast",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        if (std.mem.eql(u8, tag, "any_true")) {
            if (d != .uint8 or out_type != .bool_) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = .uint8 } },
                .op_id = @intFromEnum(Dtype.bool_),
                .cache_tag = "cast",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        if (std.mem.eql(u8, tag, "all_miss")) {
            if (d != .bool_ or out_type != .uint8) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = .bool_ } },
                .op_id = cast_op_all_miss,
                .cache_tag = "all_miss",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        if (std.mem.eql(u8, tag, "all_none")) {
            if (d != .uint8 or out_type != .bool_) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = .uint8 } },
                .op_id = cast_op_all_none,
                .cache_tag = "all_none",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        if (std.mem.eql(u8, tag, "isfinite")) {
            if (!d.isFloat() or out_type != .bool_) return null;
            var r: ElemResolved = .{
                .kernel = .{ .cast = .{ .variant = v, .in_dtype = d } },
                .op_id = cast_op_isfinite,
                .cache_tag = "isfinite",
            };
            fillModeFlags(&r, mode, 1);
            return r;
        }
        return null;
    }

    if (in_types.len == 3) {
        if (std.mem.eql(u8, tag, "where")) {
            if (in_types[0] != .bool_ or in_types[1] != out_type or in_types[2] != out_type) return null;
            const bw = ByteWidth.of(out_type);
            var r: ElemResolved = .{
                .kernel = .{ .where = .{ .variant = v, .width = bw } },
                .op_id = null,
                .cache_tag = "where",
                .width_key = bw,
            };
            fillModeFlags(&r, mode, 3);
            return r;
        }
        const d = in_types[0];
        if (in_types[1] != d or in_types[2] != d or out_type != d) return null;
        for (tern_same_cases) |c| {
            if (std.mem.eql(u8, tag, c.tag)) {
                if (!d.matchesRule(c.rule)) return null;
                var r: ElemResolved = .{
                    .kernel = .{ .tern_same = .{ .variant = v, .dtype = d } },
                    .op_id = c.op_id,
                    .cache_tag = c.tag,
                };
                fillModeFlags(&r, mode, 3);
                return r;
            }
        }
    }

    return null;
}

comptime {
    // `sushi_read_index` in `ops_metal_helpers` switches directly on `@intFromEnum(Dtype)` for integer index types.
    std.debug.assert(@intFromEnum(Dtype.uint8) == 1);
    std.debug.assert(@intFromEnum(Dtype.uint16) == 2);
    std.debug.assert(@intFromEnum(Dtype.uint32) == 3);
    std.debug.assert(@intFromEnum(Dtype.uint64) == 4);
    std.debug.assert(@intFromEnum(Dtype.int8) == 5);
    std.debug.assert(@intFromEnum(Dtype.int16) == 6);
    std.debug.assert(@intFromEnum(Dtype.int32) == 7);
    std.debug.assert(@intFromEnum(Dtype.int64) == 8);
    // `cast_op_*` constants must remain disjoint from all `Dtype` enum values (0..12).
    for (Dtype.all) |d| {
        const v: i32 = @intFromEnum(d);
        std.debug.assert(v != cast_op_all_miss and v != cast_op_all_none and v != cast_op_isfinite);
    }
    // `ops_all` FC slots stay within the shared global ranges and never collide with `FC_B0..FC_B2`.
    std.debug.assert(fc_op >= fc_int_base and fc_op < fc_int_base + fc_int_count);
    std.debug.assert(fc_g3 >= fc_bool_base + 3 and fc_g3 < fc_bool_base + fc_bool_count);
}

pub fn formatTakeKernel(out: *std.ArrayList(u8), a: std.mem.Allocator, fn_name: []const u8, bw: ByteWidth) !void {
    const t = bw.metalType();
    try out.print(a,
        \\[[kernel]] void {s}(
        \\  const device {s}* table [[buffer(0)]],
        \\  const constant long* st [[buffer(1)]],
        \\  const device uchar* index [[buffer(2)]],
        \\  const constant long* si [[buffer(3)]],
        \\  device {s}* out [[buffer(4)]],
        \\  const constant int* shape [[buffer(5)]],
        \\  const constant int& ndim [[buffer(6)]],
        \\  const constant long& axis_stride [[buffer(7)]],
        \\  const constant int& axis_len [[buffer(8)]],
        \\  uint3 at [[thread_position_in_grid]],
        \\  uint3 grid [[threads_per_grid]]) {{
        \\  long pick = sushi_read_index(index, sushi_loc(at, shape, si, ndim), FC_OP, axis_len);
        \\  out[sushi_flat(at, grid)] = (pick >= 0 && pick < long(axis_len))
        \\    ? table[sushi_loc(at, shape, st, ndim) + pick * axis_stride]
        \\    : {s}(0);
        \\}}
        \\
    , .{ fn_name, t, t, t });
}

pub fn formatPutAlongKernel(out: *std.ArrayList(u8), a: std.mem.Allocator, fn_name: []const u8, bw: ByteWidth) !void {
    const t = bw.metalType();
    try out.print(a,
        \\[[kernel]] void {s}(
        \\  const device {s}* upd [[buffer(0)]],
        \\  const constant long* su [[buffer(1)]],
        \\  const device uchar* index [[buffer(2)]],
        \\  const constant long* si [[buffer(3)]],
        \\  device {s}* out [[buffer(4)]],
        \\  const constant long* so [[buffer(5)]],
        \\  const constant int* shape [[buffer(6)]],
        \\  const constant int& ndim [[buffer(7)]],
        \\  const constant long& axis_stride [[buffer(8)]],
        \\  const constant int& axis_len [[buffer(9)]],
        \\  uint3 at [[thread_position_in_grid]]) {{
        \\  long pick = sushi_read_index(index, sushi_loc(at, shape, si, ndim), FC_OP, axis_len);
        \\  if (pick >= 0 && pick < long(axis_len)) {{
        \\    out[sushi_loc(at, shape, so, ndim) + pick * axis_stride] = upd[sushi_loc(at, shape, su, ndim)];
        \\  }}
        \\}}
        \\
    , .{ fn_name, t, t });
}

/// Metal helper header shared by all `sushi_ops_*.metal` units.
/// Matches `ops.zig`'s exact arithmetic (`sushi_sigmoid`, `sushi_maximum`, `sushi_minimum`, `sushi_true`).
pub const ops_metal_helpers =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\typedef bfloat bfloat16_t;
    \\typedef half float16_t;
    \\
    \\constant int FC_OP [[function_constant(0)]];
    \\constant bool FC_B0 [[function_constant(48)]];
    \\constant bool FC_B1 [[function_constant(49)]];
    \\constant bool FC_B2 [[function_constant(50)]];
    \\constant bool FC_G3 [[function_constant(51)]];
    \\
    \\inline long sushi_loc(uint3 at, const constant int* shape, const constant long* strides, int ndim) {
    \\  long loc = long(at.x) * strides[ndim - 1] + long(at.y) * strides[ndim - 2];
    \\  uint z = at.z;
    \\  for (int d = ndim - 3; d >= 0; --d) {
    \\    loc += long(z % uint(shape[d])) * strides[d];
    \\    z /= uint(shape[d]);
    \\  }
    \\  return loc;
    \\}
    \\inline int sushi_loc32(uint3 at, const constant int* shape, const constant int* strides, int ndim) {
    \\  int loc = int(at.x) * strides[ndim - 1] + int(at.y) * strides[ndim - 2];
    \\  uint z = at.z;
    \\  for (int d = ndim - 3; d >= 0; --d) {
    \\    loc += int(z % uint(shape[d])) * strides[d];
    \\    z /= uint(shape[d]);
    \\  }
    \\  return loc;
    \\}
    \\inline long sushi_flat(uint3 at, uint3 grid) {
    \\  return long(at.x) + long(grid.x) * (long(at.y) + long(grid.y) * long(at.z));
    \\}
    \\inline long sushi_read_index(const device uchar* index, long loc, int idx_dtype, int axis_len) {
    \\  if (axis_len <= 0) return -1;
    \\  switch (idx_dtype) {
    \\    case 1: return long(reinterpret_cast<const device uint8_t*>(index)[loc]);
    \\    case 2: return long(reinterpret_cast<const device uint16_t*>(index)[loc]);
    \\    case 3: return long(reinterpret_cast<const device uint32_t*>(index)[loc]);
    \\    case 4: { uint64_t u = reinterpret_cast<const device uint64_t*>(index)[loc]; return u < uint64_t(axis_len) ? long(u) : -1; }
    \\    case 5: { long p = long(reinterpret_cast<const device int8_t*>(index)[loc]); return p < 0 ? p + axis_len : p; }
    \\    case 6: { long p = long(reinterpret_cast<const device int16_t*>(index)[loc]); return p < 0 ? p + axis_len : p; }
    \\    case 7: { long p = long(reinterpret_cast<const device int32_t*>(index)[loc]); return p < 0 ? p + axis_len : p; }
    \\    case 8: { long p = long(reinterpret_cast<const device int64_t*>(index)[loc]); return p < 0 ? p + axis_len : p; }
    \\    default: return -1;
    \\  }
    \\}
    \\// MLX's `cast_to<bool, T>` (mlx/backend/metal/kernels/utils.h): any bit under the sign, so a denormal is true.
    \\inline bool sushi_true(float v) { return (as_type<uint>(v) & 0x7FFFFFFF) != 0; }
    \\inline bool sushi_true(bfloat v) { return (as_type<ushort>(v) & 0x7FFF) != 0; }
    \\// MLX's Sigmoid, Maximum and Minimum (mlx/backend/metal/kernels/{unary,binary}_ops.h), statement for statement.
    \\template <typename T> T sushi_sigmoid(T x) {
    \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    \\  return T((x < 0) ? y : 1 - y);
    \\}
    \\// On bfloat16 MLX's math functions work in float and round their result (kernels/bf16_math.h); the rest is bfloat's.
    \\inline bfloat sushi_sigmoid(bfloat x) {
    \\  bfloat y = 1 / (1 + bfloat(metal::precise::exp(metal::abs(float(x)))));
    \\  return (x < 0) ? y : 1 - y;
    \\}
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T>, T> sushi_maximum(T x, T y) { return metal::max(x, y); }
    \\template <typename T> metal::enable_if_t<!metal::is_integral_v<T>, T> sushi_maximum(T x, T y) {
    \\  if (metal::isnan(x)) return x;
    \\  return x > y ? x : y;
    \\}
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T>, T> sushi_minimum(T x, T y) { return metal::min(x, y); }
    \\template <typename T> metal::enable_if_t<!metal::is_integral_v<T>, T> sushi_minimum(T x, T y) {
    \\  if (metal::isnan(x)) return x;
    \\  return x < y ? x : y;
    \\}
    \\// MLX's expm1f (mlx/backend/metal/kernels/expm1f.h), verbatim: erf's tail uses it.
    \\inline float sushi_expm1f_scaled_unchecked(float a, float b) {
    \\  float f, j, r, s, t, u, v, x, y;
    \\  int i;
    \\  j = metal::fma(1.442695f, a, 12582912.f);
    \\  j = j - 12582912.0f;
    \\  i = (int)j;
    \\  f = metal::fma(j, -6.93145752e-1f, a);
    \\  s = f * f;
    \\  if (a == 0.0f)
    \\    s = a;
    \\  r = 1.97350979e-4f;
    \\  r = metal::fma(r, f, 1.39309070e-3f);
    \\  r = metal::fma(r, f, 8.33343994e-3f);
    \\  r = metal::fma(r, f, 4.16668020e-2f);
    \\  r = metal::fma(r, f, 1.66666716e-1f);
    \\  r = metal::fma(r, f, 4.99999970e-1f);
    \\  u = (j == 1) ? (f + 0.5f) : f;
    \\  v = metal::fma(r, s, u);
    \\  s = 0.5f * b;
    \\  t = metal::ldexp(s, i);
    \\  y = t - s;
    \\  x = (t - y) - s;
    \\  r = metal::fma(v, t, x) + y;
    \\  r = r + r;
    \\  if (j == 0)
    \\    r = v;
    \\  if (j == 1)
    \\    r = v + v;
    \\  return r;
    \\}
    \\inline float sushi_expm1f(float a) {
    \\  float r = sushi_expm1f_scaled_unchecked(a, 1.0f);
    \\  if (metal::abs(a - 1.0f) > 88.0f) {
    \\    r = metal::pow(2.0f, a);
    \\    r = metal::fma(r, r, -1.0f);
    \\  }
    \\  return r;
    \\}
    \\// MLX's erf (mlx/backend/metal/kernels/erf.h), verbatim.
    \\inline float sushi_erf(float a) {
    \\  float r, s, t, u;
    \\  t = metal::abs(a);
    \\  s = a * a;
    \\  if (t > 0.927734375f) {
    \\    r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    \\    u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    \\    r = metal::fma(r, s, u);
    \\    r = metal::fma(r, t, -1.06777877e-1f);
    \\    r = metal::fma(r, t, -6.34846687e-1f);
    \\    r = metal::fma(r, t, -1.28717512e-1f);
    \\    r = metal::fma(r, t, -t);
    \\    r = -sushi_expm1f(r);
    \\    r = metal::copysign(r, a);
    \\  } else {
    \\    r = -5.96761703e-4f;
    \\    r = metal::fma(r, s, 4.99119423e-3f);
    \\    r = metal::fma(r, s, -2.67681349e-2f);
    \\    r = metal::fma(r, s, 1.12819925e-1f);
    \\    r = metal::fma(r, s, -3.76125336e-1f);
    \\    r = metal::fma(r, s, 1.28379166e-1f);
    \\    r = metal::fma(r, a, a);
    \\  }
    \\  return r;
    \\}
    \\inline float16_t sushi_erf(float16_t x) { return float16_t(sushi_erf(float(x))); }
    \\inline bfloat16_t sushi_erf(bfloat16_t x) { return bfloat16_t(sushi_erf(float(x))); }
    \\// MLX's log1p (mlx/backend/metal/kernels/utils.h), verbatim (`Limits<T>::max` is `+inf` for floats).
    \\// Uses `metal::precise::log` because `ops_all` compiles with `-fmetal-math-mode=safe` (unlike stock `-fno-fast-math`).
    \\inline float sushi_log1p(float x) {
    \\  float xp1 = 1.0f + x;
    \\  if (xp1 == metal::numeric_limits<float>::infinity()) return metal::numeric_limits<float>::infinity();
    \\  if (xp1 == 1.0f) return x;
    \\  return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
    \\}
    \\inline bfloat16_t sushi_log1p(bfloat16_t x) {
    \\  float xp1 = 1.0f + float(x);
    \\  if (xp1 == metal::numeric_limits<float>::infinity()) return metal::numeric_limits<bfloat16_t>::infinity();
    \\  if (xp1 == 1.0f) return x;
    \\  return bfloat16_t(float(x) * (metal::precise::log(xp1) / (xp1 - 1.0f)));
    \\}
    \\inline float16_t sushi_log1p(float16_t x) { return float16_t(sushi_log1p(float(x))); }
    \\// MLX's LogAddExp (mlx/backend/metal/kernels/binary_ops.h), statement for statement.
    \\inline float sushi_logaddexp(float x, float y) {
    \\  if (metal::isnan(x) || metal::isnan(y)) return metal::numeric_limits<float>::quiet_NaN();
    \\  constexpr float inf = metal::numeric_limits<float>::infinity();
    \\  float maxval = metal::max(x, y);
    \\  float minval = metal::min(x, y);
    \\  return (minval == -inf || maxval == inf)
    \\      ? maxval
    \\      : (maxval + sushi_log1p(metal::precise::exp(minval - maxval)));
    \\}
    \\inline float16_t sushi_logaddexp(float16_t x, float16_t y) {
    \\  if (metal::isnan(x) || metal::isnan(y)) return metal::numeric_limits<float16_t>::quiet_NaN();
    \\  constexpr float16_t inf = metal::numeric_limits<float16_t>::infinity();
    \\  float16_t maxval = metal::max(x, y);
    \\  float16_t minval = metal::min(x, y);
    \\  return (minval == -inf || maxval == inf)
    \\      ? maxval
    \\      : float16_t(float(maxval) + sushi_log1p(float(float16_t(metal::precise::exp(minval - maxval)))));
    \\}
    \\inline bfloat16_t sushi_logaddexp(bfloat16_t x, bfloat16_t y) {
    \\  if (metal::isnan(x) || metal::isnan(y)) return metal::numeric_limits<bfloat16_t>::quiet_NaN();
    \\  constexpr bfloat16_t inf = metal::numeric_limits<bfloat16_t>::infinity();
    \\  bfloat16_t maxval = (x > y) ? x : y;
    \\  bfloat16_t minval = (x < y) ? x : y;
    \\  return (minval == -inf || maxval == inf)
    \\      ? maxval
    \\      : bfloat16_t(maxval + sushi_log1p(bfloat16_t(metal::precise::exp(float(minval - maxval)))));
    \\}
    \\// Power, remaining and sign overloads over all 12 dtypes (bool handled apart, unsigned never compared to 0).
    \\inline float sushi_power(float x, float y) { return metal::precise::pow(x, y); }
    \\inline float16_t sushi_power(float16_t x, float16_t y) { return metal::precise::pow(x, y); }
    \\inline bfloat16_t sushi_power(bfloat16_t x, bfloat16_t y) { return bfloat16_t(metal::precise::pow(float(x), float(y))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && metal::is_signed_v<T>, T> sushi_power(T x, T y) {
    \\  if (y < T(0)) return T(0);
    \\  T res = T(1);
    \\  while (y) {
    \\    if (y & T(1)) res *= x;
    \\    y >>= T(1);
    \\    x *= x;
    \\  }
    \\  return res;
    \\}
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && !metal::is_signed_v<T>, T> sushi_power(T x, T y) {
    \\  T res = T(1);
    \\  while (y) {
    \\    if (y & T(1)) res *= x;
    \\    y >>= T(1);
    \\    x *= x;
    \\  }
    \\  return res;
    \\}
    \\inline bool sushi_power(bool x, bool y) { return !y || x; }
    \\inline float sushi_remainder(float x, float y) {
    \\  float r = metal::fmod(x, y);
    \\  if (r != 0.0f && ((r < 0.0f) != (y < 0.0f))) r += y;
    \\  return r;
    \\}
    \\inline float16_t sushi_remainder(float16_t x, float16_t y) {
    \\  float16_t r = metal::fmod(x, y);
    \\  if (r != float16_t(0) && ((r < float16_t(0)) != (y < float16_t(0)))) r += y;
    \\  return r;
    \\}
    \\inline bfloat16_t sushi_remainder(bfloat16_t x, bfloat16_t y) {
    \\  bfloat16_t r = bfloat16_t(metal::fmod(float(x), float(y)));
    \\  if (r != bfloat16_t(0) && ((r < bfloat16_t(0)) != (y < bfloat16_t(0)))) r += y;
    \\  return r;
    \\}
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && metal::is_signed_v<T>, T> sushi_remainder(T x, T y) {
    \\  T r = x % y;
    \\  if (r != T(0) && ((r < T(0)) != (y < T(0)))) r += y;
    \\  return r;
    \\}
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && !metal::is_signed_v<T>, T> sushi_remainder(T x, T y) {
    \\  return x % y;
    \\}
    \\inline bool sushi_remainder(bool x, bool y) { return x % y; }
    \\inline float sushi_sign(float x) { return float((x > 0.0f) - (x < 0.0f)); }
    \\inline float16_t sushi_sign(float16_t x) { return float16_t((x > float16_t(0)) - (x < float16_t(0))); }
    \\inline bfloat16_t sushi_sign(bfloat16_t x) { return bfloat16_t((x > bfloat16_t(0)) - (x < bfloat16_t(0))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && metal::is_signed_v<T>, T> sushi_sign(T x) { return T((x > T(0)) - (x < T(0))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && !metal::is_signed_v<T>, T> sushi_sign(T x) { return T(x != T(0)); }
    \\inline bool sushi_sign(bool x) { return x; }
    \\inline float sushi_abs(float x) { return metal::abs(x); }
    \\inline float16_t sushi_abs(float16_t x) { return float16_t(metal::abs(float(x))); }
    \\inline bfloat16_t sushi_abs(bfloat16_t x) { return bfloat16_t(metal::abs(float(x))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && metal::is_signed_v<T>, T> sushi_abs(T x) { return metal::abs(x); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T> && !metal::is_signed_v<T>, T> sushi_abs(T x) { return x; }
    \\inline bool sushi_abs(bool x) { return x; }
    \\inline float sushi_floor(float x) { return metal::floor(x); }
    \\inline float16_t sushi_floor(float16_t x) { return float16_t(metal::floor(float(x))); }
    \\inline bfloat16_t sushi_floor(bfloat16_t x) { return bfloat16_t(metal::floor(float(x))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T>, T> sushi_floor(T x) { return x; }
    \\inline bool sushi_floor(bool x) { return x; }
    \\inline float sushi_rint(float x) { return metal::rint(x); }
    \\inline float16_t sushi_rint(float16_t x) { return float16_t(metal::rint(float(x))); }
    \\inline bfloat16_t sushi_rint(bfloat16_t x) { return bfloat16_t(metal::rint(float(x))); }
    \\template <typename T> metal::enable_if_t<metal::is_integral_v<T>, T> sushi_rint(T x) { return x; }
    \\inline bool sushi_rint(bool x) { return x; }
    \\
;
