//! Canonical pure-Zig tensor scalar/handle ABI types shared across Cooler, the `1.x` MLX facade,
//! and build-time host stubs (`src/metallib_exl3_host.zig`).
//!
//! Tier 0 pure module: ZERO `build_options`, ZERO `metal.zig`, ZERO `mlx.zig` imports.

/// Element data types matching `mlx_dtype` (`c_int` ABI) bit-for-bit.
pub const DType = enum(c_int) {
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
    float64 = 11,
    bfloat16 = 12,
    complex64 = 13,
};

/// Bytes per element of `d`.
pub fn itemSize(d: DType) usize {
    return switch (d) {
        .bool_, .uint8, .int8 => 1,
        .uint16, .int16, .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64, .complex64 => 8,
    };
}

// ── Opaque 8-byte C-ABI handle types ──

pub const Array = extern struct { ctx: ?*anyopaque = null };
pub const Stream = extern struct { ctx: ?*anyopaque = null };
pub const VectorArray = extern struct { ctx: ?*anyopaque = null };
pub const VectorString = extern struct { ctx: ?*anyopaque = null };
pub const MetalKernel = extern struct { ctx: ?*anyopaque = null };
pub const MetalKernelConfig = extern struct { ctx: ?*anyopaque = null };

// ── Optional C-ABI parameter structs ──

pub const OptionalInt = extern struct {
    value: c_int = 0,
    has_value: bool = false,

    pub fn none() OptionalInt {
        return .{ .value = 0, .has_value = false };
    }

    pub fn some(v: c_int) OptionalInt {
        return .{ .value = v, .has_value = true };
    }
};

pub const OptionalFloat = extern struct {
    value: f32 = 0,
    has_value: bool = false,

    pub fn none() OptionalFloat {
        return .{ .value = 0, .has_value = false };
    }

    pub fn some(v: f32) OptionalFloat {
        return .{ .value = v, .has_value = true };
    }
};

pub const OptionalDType = extern struct {
    value: DType = .float32,
    has_value: bool = false,

    pub fn none() OptionalDType {
        return .{ .value = .float32, .has_value = false };
    }

    pub fn some(v: DType) OptionalDType {
        return .{ .value = v, .has_value = true };
    }
};

comptime {
    if (@sizeOf(DType) != @sizeOf(c_int)) @compileError("DType must have c_int ABI size");
    if (@typeInfo(DType).@"enum".field_names.len != 14) @compileError("DType must have exactly 14 variants");
    if (@backingInt(DType.bool_) != 0) @compileError("DType.bool_ != 0");
    if (@backingInt(DType.uint8) != 1) @compileError("DType.uint8 != 1");
    if (@backingInt(DType.uint16) != 2) @compileError("DType.uint16 != 2");
    if (@backingInt(DType.uint32) != 3) @compileError("DType.uint32 != 3");
    if (@backingInt(DType.uint64) != 4) @compileError("DType.uint64 != 4");
    if (@backingInt(DType.int8) != 5) @compileError("DType.int8 != 5");
    if (@backingInt(DType.int16) != 6) @compileError("DType.int16 != 6");
    if (@backingInt(DType.int32) != 7) @compileError("DType.int32 != 7");
    if (@backingInt(DType.int64) != 8) @compileError("DType.int64 != 8");
    if (@backingInt(DType.float16) != 9) @compileError("DType.float16 != 9");
    if (@backingInt(DType.float32) != 10) @compileError("DType.float32 != 10");
    if (@backingInt(DType.float64) != 11) @compileError("DType.float64 != 11");
    if (@backingInt(DType.bfloat16) != 12) @compileError("DType.bfloat16 != 12");
    if (@backingInt(DType.complex64) != 13) @compileError("DType.complex64 != 13");

    if (@sizeOf(Array) != 8) @compileError("Array handle must be 8 bytes");
    if (@sizeOf(Stream) != 8) @compileError("Stream handle must be 8 bytes");
    if (@sizeOf(VectorArray) != 8) @compileError("VectorArray handle must be 8 bytes");
    if (@sizeOf(VectorString) != 8) @compileError("VectorString handle must be 8 bytes");
    if (@sizeOf(MetalKernel) != 8) @compileError("MetalKernel handle must be 8 bytes");
    if (@sizeOf(MetalKernelConfig) != 8) @compileError("MetalKernelConfig handle must be 8 bytes");
    if (@sizeOf(OptionalInt) != 8) @compileError("OptionalInt must be 8 bytes");
    if (@sizeOf(OptionalFloat) != 8) @compileError("OptionalFloat must be 8 bytes");
    if (@sizeOf(OptionalDType) != 8) @compileError("OptionalDType must be 8 bytes");
}
