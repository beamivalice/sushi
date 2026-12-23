//! Standalone parallel bento codecs compilation unit (`bento_codecs.o`) under `-Dunits=true`.
//!
//! Owns the heavy GPU/quantization search & codec kernels in `src/bento/codecs/`
//! (`metal_search`, `pair_kernel`, `spec1_kernel`, `metal_ops`, `stq_tensor`, `quantize`,
//! `gpu_factor`, `vision_affine`, `pair_search`, `encode`, `affine`, `gptq`, `target`,
//! `fast_dense`) and exports the narrow `sushi_bento_codecs_*` C-ABI surface plus the
//! process-wide bento shared cells (`metal_ctx`, `pool`, `stages`).
pub const sushi_unit = .bento_codecs;

const host = @import("tensor_host");
const exports = @import("codecs/exports.zig");
const metal_ctx = @import("core/metal_ctx.zig");
const pool = @import("core/pool.zig");
const stages = @import("core/stages.zig");

const shared_cells = .{
    metal_ctx.default_state_cell,
    pool.cpu_cap_cell,
    stages.gpu_wait_ns_cell,
    stages.current_layer_cell,
};

fn keepShared() callconv(.c) void {
    host.shared_cell.keepAll(shared_cells);
}

comptime {
    host.shared_cell.validateRegistry(shared_cells);
    for (shared_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_bento_codecs_keep_shared", .visibility = .hidden });
    exports.exportAll();
}
