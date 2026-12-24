//! Module-root shim in `src/` for compiling `dsv41.o` (`src/dsv41/unit.zig`).
pub const sushi_unit = .dsv41;

// What `sushi_trellis` reads from its `tensor_host` root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const kld_mlb_backend = @import("kld_mlb_backend.zig");

comptime {
    _ = @import("dsv41/unit.zig");
}
