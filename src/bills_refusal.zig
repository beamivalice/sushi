//! Temporary Wave B compatibility bridge for Track 2A (`cli_flags.zig`, `memory_bill.zig`).
//! Delete once Track 2A merges and updates imports to `src/billing/refusal.zig`.
const refusal = @import("billing/refusal.zig");
pub const formatTenthsGb = refusal.formatTenthsGb;
