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
pub const hy4_config = @import("hy4flash/hy4_config.zig");
pub const hy4_census = @import("hy4flash/hy4_census.zig");
