//! Standalone parallel bento Hy4.1-Flash converter compilation unit (`bento_hy4.o`) under `-Dunits=true`.
//!
//! Owns `arch/hy4.zig`, calls `bento_codecs.o` via extern C-ABI (`codecs/call.zig`), and exports
//! the narrow `sushi_bento_hy4_*` surface for `bento.o`.
pub const sushi_unit = .bento_hy4;

const exports = @import("arch/hy4_exports.zig");

comptime {
    exports.exportAll();
}
