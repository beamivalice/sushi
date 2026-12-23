//! DeepSeek-V4.1 KLD capture + static-bill plan + macro/snapshot
//! standalone parallel compilation unit (`dsv41_kld_aux.o`) under `-Dunits=true`.
//!
//! Exports `sushi_dsv41_kld_aux_*` hidden C-ABI symbols consumed by `dsv41.o` (`src/dsv41/dsv41_kld_aux_call.zig`).
pub const sushi_unit = .dsv41_kld_aux;

const kld_aux_exports = @import("kld_aux_exports.zig");

comptime {
    kld_aux_exports.exportAll();
}
