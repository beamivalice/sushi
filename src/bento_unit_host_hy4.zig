//! Minimal scoped `tensor_host` root for `bento_hy4.o` (`src/bento/arch_hy4_unit.zig`).
//!
//! Exposes core host leaves + Hy4.1 config/census (zero MLX, zero `qwen4/*`, zero `dsv41/*`, zero `mistral5/*`).
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
const hy4_decls = struct {
    pub const config = @import("hy4flash/hy4_config.zig"); // arch:hy4flash
    pub const census = @import("hy4flash/hy4_census.zig"); // arch:hy4flash
};
pub const has_hy4: bool = @hasDecl(hy4_decls, "config");
pub const hy4_config = if (has_hy4) hy4_decls.config else struct {};
pub const hy4_census = if (has_hy4) hy4_decls.census else struct {};
