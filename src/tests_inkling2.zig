// Test root for the `inkling2` domain (`test-inkling2`).
// Run with: zig build test -Dmodel=inkling2 -Dtest-step=test-inkling2

// src/exl3 and src/encoder reach these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("inkling2/arch_tests.zig").tests) |file| _ = file;
}
