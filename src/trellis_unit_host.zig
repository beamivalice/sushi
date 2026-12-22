//! Minimal `tensor_host` root for the standalone `trellis.o` compilation unit (`src/trellis/unit.zig`).
//!
//! Because `src/trellis/unit.zig` declares `pub const sushi_unit = .trellis`, every call through
//! `mlx` here routes across the C-ABI boundary (`sushi_cooler_*`) into `cooler.o` without
//! compiling any Cooler implementation bodies or globals into `trellis.o`.
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
