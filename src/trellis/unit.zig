//! Trellis compilation unit (`trellis.o`) under `-Dunits=true`.
//!
//! Owns `src/trellis/` (~34k LOC, ~304 kernel/cache/config globals kept unit-private) and exports
//! the C-ABI `sushi_trellis_*` surface for callers (`host.o`, `bento`, `libsushi_engine.dylib`).
//! Inside `trellis.o`, all Cooler tensor/kernel calls go through Cooler's `extern` C-ABI surface.
pub const sushi_unit = .trellis;

comptime {
    @import("exports.zig").exportAll();
}
