//! Precompiled `sushi_metallib_resolve` object unit for `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `cooler.o`, `trellis.o`, per-arch `.o`, and
//! `bento.o`, and stays cached across edits outside shader catalogs so `sushi`, `bento`, and
//! `libsushi_engine.dylib` final link steps avoid recompiling `metallib_catalog.zig`.
pub const sushi_unit = .metallib_resolve;
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

comptime {
    @import("metallib_resolve_root.zig").exportAlways();
}
