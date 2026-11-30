// Test root for the `mimo` (`mimo2`) domain (`test-mimo`).
// Run with: zig build test -Dtest-step=test-mimo

// src/exl3 reaches these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("mimo2/arch_tests.zig").tests) |file| _ = file;
}
