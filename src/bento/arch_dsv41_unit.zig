//! Standalone parallel bento DeepSeek-V4.1 converter compilation unit (`bento_dsv41.o`) under `-Dunits=true`.
//!
//! Owns `arch/dsv41.zig`, `arch/dsv41_loop_fold.zig`, `arch/dsv41_dspark_fold.zig`, calls
//! `bento_codecs.o` via extern C-ABI, and exports the narrow `sushi_bento_dsv41_*` surface for `bento.o`.
pub const sushi_unit = .bento_dsv41;

const exports = @import("arch/dsv41_exports.zig");

comptime {
    exports.exportAll();
}
