// Test root for the `deepseek` (`dsv41`) domain (`test-deepseek`).
// Run with: zig build test -Dtest-step=test-deepseek

// src/exl3 reaches these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("dsv41/arch_tests.zig").tests) |file| _ = file;
}
