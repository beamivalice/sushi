//! Pure-CPU Hy4.1-Flash policy C-ABI exports (`sushi_hy4flash_policy_*`).
//!
//! Strictly imports lower-unit modules (`hy4_forward.zig`, `hy4_forward_call.zig`) so
//! `hy4flash_forward.o` never pulls upper-unit files (`hy4_load.zig`, `hy4_ledger.zig`).
const unit_call = @import("../unit_call.zig");
const hy4_config = @import("hy4_config.zig");
const fwd = @import("hy4_forward.zig");
const hy4_vision = @import("hy4_vision.zig");
const fwd_call = @import("hy4_forward_call.zig");

pub const fns = struct {
    pub fn joinedRowsMax() c_int {
        return fwd.joinedRowsMax();
    }
    pub fn verifyRowsMax() c_int {
        return fwd.verify_rows_max;
    }
    pub fn groupRows(drafts: usize, cap: usize, slots: usize) usize {
        return fwd.groupRows(drafts, cap, slots);
    }
    pub fn visionEncodeHeldBytes(v: hy4_config.Vision, attn_rows: u64, grid_h: u64, grid_w: u64) anyerror!u64 {
        return hy4_vision.encodeHeldBytes(v, attn_rows, grid_h, grid_w);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_hy4flash_policy_", fns);
}
