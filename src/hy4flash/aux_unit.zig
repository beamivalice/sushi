//! Hy4.1-Flash (`hy_v4_flash`) standalone KLD capture & layer-major calibration compilation
//! unit (`hy4flash_aux.o`) under `-Dunits=true`.
//!
//! Exports `sushi_hy4flash_aux_*` hidden C-ABI symbols consumed by `hy4flash.o`
//! (`src/hy4flash/hy4_aux_call.zig`).
pub const sushi_unit = .hy4flash_aux;

comptime {
    @import("aux_exports.zig").exportAll();
}
