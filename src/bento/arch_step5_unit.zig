//! Standalone parallel bento Step-5 converter compilation unit (`bento_step5.o`) under `-Dunits=true`.
//!
//! Owns `arch/step5.zig`, calls `bento_codecs.o` via extern C-ABI, and exports the narrow
//! `sushi_bento_step5_*` surface for `bento.o`. Built and linked conditionally when `src/step5/`
//! is present and selected.
pub const sushi_unit = .bento_step5;

const exports = @import("arch/step5_exports.zig");

comptime {
    exports.exportAll();
}
