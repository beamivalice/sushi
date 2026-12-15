// Test root for the `hy4` (`hy4flash`) domain (`test-hy4`).
// Run with: zig build test -Dtest-step=test-hy4

// src/exl3 and src/encoder/vision_affine.zig reach these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const hy4_config = @import("hy4flash/hy4_config.zig");
pub const hy4_census = @import("hy4flash/hy4_census.zig");
pub const has_step5 = @hasField(@import("arch/registry.zig").Tag, "step5");
pub const step5_config = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_config else struct {};
pub const step5_census = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_census else struct {};

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("hy4flash/arch_tests.zig").tests) |file| _ = file;
}
