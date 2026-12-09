//! Temporary Wave B compatibility bridge for Track 2A/2B (`completions.zig`, `memory_bill.zig`, `settings_api.zig`, `*/arch.zig`, `*_prefix.zig`, `*_sched.zig`).
//! Delete once Tracks 2A/2B merge and update imports to `src/billing/policy.zig`.
const policy = @import("billing/policy.zig");
pub const configuredKvQuantFor = policy.configuredKvQuantFor;
pub const defaultKvBits = policy.defaultKvBits;
pub const forceMtpFor = policy.forceMtpFor;
pub const heldPointsBill = policy.heldPointsBill;
pub const kvCacheForLaunch = policy.kvCacheForLaunch;
pub const mbUp = policy.mbUp;
pub threadlocal var pricing_ablation: bool = false;
pub const serverDiskAsk = policy.serverDiskAsk;
pub const serverRamAsk = policy.serverRamAsk;
pub const sessionBytesPerToken = policy.sessionBytesPerToken;
pub const slotRingBytes = policy.slotRingBytes;
