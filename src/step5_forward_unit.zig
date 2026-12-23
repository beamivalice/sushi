//! Top-level unit shim for `step5_forward.o` (`src/step5/forward_unit.zig`).
//!
//! Exists so `build.zig` passes `src/` as the root module directory (allowing `src/step5/*`
//! to reach `../tensor/`, `../arch/`, etc.). Deleted automatically by `tests/test_arch_drop.sh`
//! (`rm -f src/${arch}_*unit.zig`).
pub const sushi_unit = .step5_forward;

// What `sushi_trellis` reads from its `tensor_host` root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

comptime {
    _ = @import("step5/forward_unit.zig");
}
