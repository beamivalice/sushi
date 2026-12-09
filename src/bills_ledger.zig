//! Temporary Wave B compatibility bridge for Track 2A/2B (`memory_bill.zig`, `arch/handle.zig`, `*/arch.zig`, `dsv41_sched.zig`).
//! Delete once Tracks 2A/2B merge and update imports to `src/billing/ledger_plan.zig`.
const ledger_plan = @import("billing/ledger_plan.zig");
pub const ledgerArch = ledger_plan.ledgerArch;
pub const ledgerAutoWindow = ledger_plan.ledgerAutoWindow;
pub const ledgerTermsAt = ledger_plan.ledgerTermsAt;
pub const loadChunkWithin = ledger_plan.loadChunkWithin;
pub const planReach = ledger_plan.planReach;
pub const prefillChunkBounds = ledger_plan.prefillChunkBounds;
pub const recordReach = ledger_plan.recordReach;
pub const staticChunkCandidates = ledger_plan.staticChunkCandidates;
