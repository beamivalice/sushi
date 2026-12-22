//! Entrypoint wrapper so `src/litegpu/` shares the `src/` module root (matching `src/ubench_main.zig`).
pub const main = @import("litegpu/main.zig").main;
