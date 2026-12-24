//! Module-root shim in `src/` for compiling `mistral5_forward.o` (`src/mistral5/forward_unit.zig`).
pub const sushi_unit = .mistral5_forward;

// What `sushi_trellis` reads from its `tensor_host` root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

comptime {
    _ = @import("mistral5/forward_unit.zig");
}
