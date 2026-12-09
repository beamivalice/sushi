//! Temporary Wave B compatibility bridge for Track 2A (`completions.zig`, `memory_bill.zig`).
//! Delete once Track 2A merges and updates imports to `src/billing/legacy_mlx.zig`.
const legacy_mlx = @import("billing/legacy_mlx.zig");
pub const billedPrefillChunk = legacy_mlx.billedPrefillChunk;
pub const getEffectiveContextLength = legacy_mlx.getEffectiveContextLength;
pub const memoryContextAtChunk = legacy_mlx.memoryContextAtChunk;
pub const prefillTransientReserve = legacy_mlx.prefillTransientReserve;
pub const sizerCtxKvBytes = legacy_mlx.sizerCtxKvBytes;
pub const warmChunkPeakBytes = legacy_mlx.warmChunkPeakBytes;
