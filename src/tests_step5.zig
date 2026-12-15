// Test root for the `step5` domain (`test-step5`).
// Run with: zig build test -Dmodel=step5 -Dtest-step=test-step5

// src/exl3 and src/encoder reach these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const has_step5 = true;
pub const step5_config = @import("step5/step5_config.zig");
pub const step5_census = @import("step5/step5_census.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("step5/arch_tests.zig").tests) |file| _ = file;
}
