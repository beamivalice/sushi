//! Temporary Wave B compatibility bridge for Track 2B (`dsv41_sched.zig`, `hy4_sched.zig`).
//! Delete once Track 2B merges and updates imports to `src/billing/static_bill.zig`.
const sb = @import("billing/static_bill.zig");
pub const cedeFromDonor = sb.cedeFromDonor;
pub const requestEnded = sb.requestEnded;
