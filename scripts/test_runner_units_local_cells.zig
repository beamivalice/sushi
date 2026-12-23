//! Test runner wrapper for `-Dunits=true` host test binaries that link `text_chat_test.o`
//! and `metallib_resolve_test.o` while keeping `.shared_cells` local (so tests like
//! `billing/machine_test.zig` that cache `wired_pin` / `gpu_mem` pointers at comptime work).
pub const sushi_test_units = true;
pub const sushi_test_local_shared_cells = true;

const impl = @import("test_runner.zig");

pub const std_options = impl.std_options;
pub const main = impl.main;
pub const log = impl.log;
pub const mainSimple = impl.mainSimple;
pub const fuzz = impl.fuzz;

comptime {
    _ = impl;
}
