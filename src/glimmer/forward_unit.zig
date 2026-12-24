//! Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`) standalone forward-compute
//! compilation unit (`glimmer_forward.o`) under `-Dunits=true`.
pub const sushi_unit = .glimmer_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
