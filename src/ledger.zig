//! Temporary Wave B compatibility bridge for Track 2A/2B (`memory_bill.zig`, `dsv41_sched.zig`, `hy4_sched.zig`).
//! Delete once Tracks 2A/2B merge and update imports to `src/billing/ledger.zig`.
const ledger = @import("billing/ledger.zig");
pub const Ledger = ledger.Ledger;
pub const RequestTerms = ledger.RequestTerms;
pub const contextFor = ledger.contextFor;
