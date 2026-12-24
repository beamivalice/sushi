//! Exported C-ABI entrypoints for `hy4flash_forward.o` (`src/hy4flash/forward_unit.zig`).
//!
//! Strictly imports lower-unit modules (`hy4_config.zig`, `hy4_forward_call.zig`,
//! `forward_host_policy_exports.zig`) to satisfy `unit_closure.py --strict`.
const kv_quant = @import("../kv_quant.zig");
const unit_call = @import("../unit_call.zig");
const hy4_config = @import("hy4_config.zig");
const fwd_call = @import("hy4_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");

const sym_i8_gs: u64 = 16;

pub const fns = struct {
    /// DFly2.1 `sample_from_anchor = true` -> `query_width = 7` (NOT 8).
    pub fn dflyQueryWidth() u32 {
        return hy4_config.verify_rows_max - 1;
    }
    /// DFly2.1 target verify block width (`verify_width = 8`: `[t_bonus, d0..d6]`).
    pub fn dflyVerifyWidth() u32 {
        return hy4_config.verify_rows_max;
    }
    /// Exact per-sparse-token latent+rope bytes (`sym_i8_gs16`: 704 B/tok/L; BF16: 1,152 B/tok/L).
    pub fn kvBytesPerSparseToken(kv: kv_quant.KVQuantConfig) u64 {
        const lat: u64 = 512;
        const rope: u64 = 64;
        const latent: u64 = switch (kv.scheme) {
            .sym_i8 => lat + (lat / sym_i8_gs) * 2,
            else => lat * 2,
        };
        return latent + rope * 2;
    }
};

pub fn exportAll() void {
    policy_exports.exportAll();
    unit_call.verifySigs(fwd_call.Sigs, fns);
    unit_call.exportAll("sushi_hy4flash_forward_", fns);
}
