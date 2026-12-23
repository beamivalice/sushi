//! Test runner wrapper for `-Dunits=true` test binaries that link shared `*_test.o` units.
//!
//! Zig substitutes the test runner for `@import("root")` inside `zig test` compilations, hiding
//! the test root's own declarations. Setting `sushi_test_units = true` here lets standalone leaf
//! modules (`sushi_device`, `shared_cell.zig`, `io_util.zig`) see `unitsEnabled() == true`
//! without importing `build_options` (preserving standalone `sushibar` / `test-host-device`).
pub const sushi_test_units = true;

const impl = @import("test_runner.zig");

pub const std_options = impl.std_options;
pub const main = impl.main;
pub const log = impl.log;
pub const mainSimple = impl.mainSimple;
pub const fuzz = impl.fuzz;

comptime {
    _ = impl;
}
