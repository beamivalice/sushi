//! Entrypoint wrapper so `src/litegpu/` shares the `src/` module root (matching `src/ubench_main.zig`).
const trellis_host = @import("metallib_trellis_host.zig");
pub const tensor = trellis_host.tensor;
pub const log = trellis_host.log;
pub const io_util = trellis_host.io_util;

pub const main = @import("litegpu/main.zig").main;
