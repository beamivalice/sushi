// Test root for the `glm` (`glm5`) domain (`test-glm`).
// Run with: zig build test -Dtest-step=test-glm

// src/exl3 reaches these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("glm5/arch_tests.zig").tests) |file| _ = file;
}
