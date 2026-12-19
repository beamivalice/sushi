//! `mlx_host` root for the standalone `bento.o` compilation unit (`src/bento/unit.zig`).
//!
//! Imports ZERO `src/arch/registry.zig` and ZERO `src/<arch>/arch.zig` — all Cooler and EXL3
//! calls route through `sushi_cooler_*` / `sushi_exl3_*` extern C-ABI symbols because the root
//! (`src/bento/unit.zig`) sets `pub const sushi_unit = .bento;`.
pub const mlx = @import("mlx.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = @import("dsv41/dsv41_model.zig");
pub const dsv41_state = @import("dsv41/dsv41_state.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_engram = @import("dsv41/dsv41_engram.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const cooler_side = @import("cooler_side.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");

const step5_decls = struct {
    pub const config = @import("step5/step5_config.zig"); // arch:step5
    pub const census = @import("step5/step5_census.zig"); // arch:step5
};
pub const has_step5: bool = @hasDecl(step5_decls, "config");
pub const step5_config = if (has_step5) step5_decls.config else struct {};
pub const step5_census = if (has_step5) step5_decls.census else struct {};

pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
const mistral5_decls = struct {
    pub const fixtures = @import("mistral5/mistral5_fixtures.zig"); // arch:mistral5
    pub const calib_capture = @import("mistral5/mistral5_calib_capture.zig"); // arch:mistral5
};
pub const has_mistral5: bool = @hasDecl(mistral5_decls, "calib_capture");
pub const mistral5_fixtures = if (has_mistral5) mistral5_decls.fixtures else struct {};
pub const mistral5_calib_capture = if (has_mistral5) mistral5_decls.calib_capture else struct {};

comptime {
    if (mlx.enable_mlx) @compileError("bento.o must compile with enable_mlx = false (zero MLX)");
}
