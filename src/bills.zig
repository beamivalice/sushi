//! Temporary Wave B compatibility bridge for Track 2A (`src/responses_api.zig`).
//! Delete once Track 2A merges and updates its import to `src/billing/root.zig`.
const root = @import("billing/root.zig");
pub const memoryContextRefusalMessage = root.memoryContextRefusalMessage;
