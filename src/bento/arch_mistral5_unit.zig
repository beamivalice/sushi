//! Standalone parallel bento Mistral-5 converter compilation unit (`bento_mistral5.o`) under `-Dunits=true`.
//!
//! Owns `arch/mistral5_{lossless_pack,stq_pack,stq_plan,stq_probe}.zig` and token backfill,
//! calls `bento_codecs.o` via extern C-ABI, and exports the narrow `sushi_bento_mistral5_*`
//! surface for `bento.o`. Built and linked conditionally when `src/mistral5/` is present and selected.
pub const sushi_unit = .bento_mistral5;

const exports = @import("arch/mistral5_exports.zig");

comptime {
    exports.exportAll();
}
