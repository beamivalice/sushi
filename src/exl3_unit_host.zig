//! Minimal `mlx_host` root for the standalone `exl3.o` compilation unit (`src/exl3/unit.zig`).
//!
//! Because `src/exl3/unit.zig` declares `pub const sushi_unit = .exl3`, every call through
//! `mlx` here routes across the C-ABI boundary (`sushi_cooler_*`) into `cooler.o` without
//! compiling any Cooler implementation bodies or globals into `exl3.o`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
