//! Cooler compilation unit (`cooler.o`) under `-Dunits=true`.
//!
//! Owns `src/tensor/`, `src/metal.zig`, `src/timeline_trace.zig`, and the Cooler tensor/stream
//! implementation behind `src/mlx.zig`, keeping ~160+ stateful GPU/pool/kernel globals unit-private
//! and exporting the C-ABI `sushi_cooler_*` surface for all other units (`host.o`, `exl3.o`, `bento`,
//! `libsushi_engine.dylib`).
pub const sushi_unit = .cooler;
pub const unit_split = @import("unit_split.zig");

comptime {
    @import("mlx.zig").exportAllRouted();
    @import("cooler_call.zig").exportAll();
}
