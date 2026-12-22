//! Pure, zero-`tensor_host` Trellis MSL sources, codebook tables, format codecs, and GPU dispatch policy.
//!
//! Exposed as Zig module `"sushi_trellis_sources"` so `gen-metallib`, `metallib_resolve.o`, and
//! `litegpu-test` never import runtime Trellis dispatch (`src/trellis/rate_groups.zig`, etc.) or
//! need a fake `tensor_host` stub.
pub const device = @import("sushi_device");
pub const policy = @import("policy.zig");
pub const format = @import("expert_trellis.zig");
pub const codebook_tables = @import("codebook_tables.zig");
pub const kernels_source_f16 = @import("kernels_source_f16.zig");
pub const kernels_source_i8 = @import("kernels_source_i8.zig");
pub const kernels_source_fused = @import("kernels_source_fused.zig");
pub const rate_groups_kernels = @import("rate_groups_kernels.zig");
pub const project_rows_source = @import("project_rows_source.zig");
pub const kernel_helpers = @import("kernel_helpers.zig");
pub const moe_i8 = @import("moe_i8.zig");
pub const trunk_gemm = @import("trunk_gemm_source.zig");
pub const prefill_grid = @import("prefill_grid_source.zig");
pub const stq_embed = @import("stq_embed_source.zig");
pub const sorted_windows = @import("sorted_windows_source.zig");
pub const coop_rows2 = @import("coop_rows2_source.zig");
pub const shared_trellis = @import("shared_trellis_source.zig");
pub const riders_gated = @import("riders_gated_source.zig");
pub const fuse = @import("fuse_source.zig");
pub const test_expect = @import("test_expect.zig");

/// Widened NAX chunk cap (`project_rows_dispatch.NAX_WIDE_CHUNK`).
pub const NAX_WIDE_CHUNK: c_int = 512;
