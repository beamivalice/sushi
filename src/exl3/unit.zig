//! EXL3 compilation unit (`exl3.o`) under `-Dunits=true`.
//!
//! Owns `src/exl3/` (~34k LOC, ~304 kernel/cache/config globals kept unit-private) and exports
//! the C-ABI `sushi_exl3_*` surface for callers (`host.o`, `bento`, `libsushi_engine.dylib`).
//! Inside `exl3.o`, all Cooler tensor/kernel calls go through Cooler's `extern` C-ABI surface.
pub const sushi_unit = .exl3;

comptime {
    @import("call.zig").exportAll();
}
