//! Temporary Wave B compatibility bridge for Track 2A (`cli_flags.zig`, `memory_bill.zig`).
//! Delete once Track 2A merges and updates imports to `src/billing/budget.zig`.
const budget = @import("billing/budget.zig");
pub const StreamingGeometry = budget.StreamingGeometry;
pub const StreamingPack = budget.StreamingPack;
pub const StreamingPlan = budget.StreamingPlan;
pub const TotalMemoryEval = budget.TotalMemoryEval;
pub const TotalMemorySolve = budget.TotalMemorySolve;
pub const applyStreamingPlan = budget.applyStreamingPlan;
pub const budget_flags_conflict_msg = budget.budget_flags_conflict_msg;
pub const checkBudgetFlagConflict = budget.checkBudgetFlagConflict;
pub const memoryBudgetTenthsToBytes = budget.memoryBudgetTenthsToBytes;
pub const packFromGeometry = budget.packFromGeometry;
pub const parseMemoryBudgetGbTenths = budget.parseMemoryBudgetGbTenths;
pub const parseSsdBudgetGb = budget.parseSsdBudgetGb;
pub const planFromPack = budget.planFromPack;
pub const solveMemoryBudgetForPack = budget.solveMemoryBudgetForPack;
