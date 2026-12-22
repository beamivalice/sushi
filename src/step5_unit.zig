//! Module-root shim in `src/` for compiling `step5.o` (`src/step5/unit.zig`).
pub const sushi_unit = .step5;

// What `sushi_trellis` reads from its `mlx_host` root.
pub const mlx = @import("mlx.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

comptime {
    _ = @import("step5/unit.zig");
}
