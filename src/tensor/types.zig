//! Zero-import C-ABI tensor handle, vector, kernel-handle, dtype, and optional types.
//!
//! Tier 0 leaf under `src/tensor/` (`tensor-leaf-import` lint): contains zero `@import`
//! statements so `mlx.zig`, `tensor/storage.zig`, `tensor/api.zig`, and build-time host stubs
//! (`metallib_trellis_host.zig`) share one exact nominal ABI with no circular imports.

pub const Array = extern struct { ctx: ?*anyopaque = null };
pub const Stream = extern struct { ctx: ?*anyopaque = null };
pub const ArrayVec = extern struct { ctx: ?*anyopaque = null };
pub const StringVec = extern struct { ctx: ?*anyopaque = null };
pub const MetalKernel = extern struct { ctx: ?*anyopaque = null };
pub const MetalKernelConfig = extern struct { ctx: ?*anyopaque = null };

pub const Dtype = enum(c_int) {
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

pub const OptionalDtype = extern struct {
    value: Dtype = .float32,
    has_value: bool = false,
};
