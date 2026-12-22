//! Entrypoint wrapper so `src/litegpu/` shares the `src/` module root (matching `src/ubench_main.zig`).
const exl3_host = @import("metallib_exl3_host.zig");
pub const mlx = exl3_host.mlx;
pub const log = exl3_host.log;
pub const io_util = exl3_host.io_util;

pub const main = @import("litegpu/main.zig").main;
