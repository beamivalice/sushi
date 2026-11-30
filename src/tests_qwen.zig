// Test root for the `qwen` (`qwen4`) domain (`test-qwen`).
// Run with: zig build test -Dtest-step=test-qwen

// src/exl3 reaches these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("qwen4/arch_tests.zig").tests) |file| _ = file;
}
