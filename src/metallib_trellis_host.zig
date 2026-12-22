//! Minimal pure-Zig `tensor_host` stub for the build-time `gen-metallib` tool.
//! Only provides the three top-level declarations `sushi_trellis` expects (`tensor`, `log`, `io_util`)
//! so `gen-metallib` can read `sushi_trellis`'s Metal source constants and codebook tables with
//! zero MLX, Metal, or Apple framework linkage.

const types = @import("tensor/types.zig");

pub const tensor = struct {
    pub const mlx_dtype = types.Dtype;
    pub const mlx_array = types.Array;
    pub const mlx_stream = types.Stream;
    pub const mlx_fast_metal_kernel = types.MetalKernel;
    pub const mlx_fast_metal_kernel_config = types.MetalKernelConfig;
    pub const mlx_vector_string = types.StringVec;
    pub const mlx_vector_array = types.ArrayVec;
};

pub const log = struct {};
pub const io_util = struct {};
