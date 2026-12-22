//! Arch-agnostic engine compilation unit (`engine.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `cooler.o`, `exl3.o`, per-arch `.o` units, and `bento.o`.
//! Owns the continuous-batching scheduler, model loader, prefix cache / SSD disk tier, billing,
//! trunk, KV offload, expert streaming, MTP/drafter orchestration, KLD, offline runner, and TP
//! runtime, exporting hidden C-ABI `sushi_engine_*` symbols consumed by `host.o`.
pub const sushi_unit = .engine;

// What `sushi_trellis` reads from its `tensor_host` root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const arch_registry_test = struct {};

comptime {
    @import("engine_exports.zig").exportAll();
}
