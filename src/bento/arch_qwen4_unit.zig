//! Standalone parallel bento Qwen4 converter compilation unit (`bento_qwen4.o`) under `-Dunits=true`.
//!
//! Owns `arch/qwen4*.zig` (`qwen4`, `qwen4_capture`, `qwen4_layer_stage`, `qwen4_loop_fold`,
//! `qwen4_slice`, `qwen4_trunk`, `qwen4_trunk_stq`), calls `bento_codecs.o` via extern C-ABI,
//! and exports the narrow `sushi_bento_qwen4_*` surface for `bento.o`.
pub const sushi_unit = .bento_qwen4;

const exports = @import("arch/qwen4_exports.zig");

comptime {
    exports.exportAll();
}
