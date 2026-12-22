//! Pure MLX/trunk/arch-free prefix-cache ABI handles and small value types shared across
//! `arch/vtable.zig`, `arch/traits.zig`, `arch/sched_types.zig`, and `prefix_cache_types.zig`.
const kv_disk_types = @import("kv_disk_types.zig");
const prefix_policy = @import("prefix_policy.zig");

pub const SpecAdopt = prefix_policy.SpecAdopt;
pub const MediaStamp = prefix_policy.MediaStamp;
pub const MediaSpan = prefix_policy.MediaSpan;

/// Type-erased handle to `prefix_cache.HotPrefixCache` across vtable and unit boundaries.
pub const HotPrefixCacheOpaque = opaque {};

/// Type-erased handle to `prefix_cache_types.Entry` across vtable and unit boundaries.
pub const EntryOpaque = opaque {};

/// Type-erased handle to `prefix_cache_types.SpecSnap` across vtable and unit boundaries.
pub const SpecSnapOpaque = opaque {};

/// The RAM entry a lookup matched: its index and the tokens it shares with the prompt.
pub const RamMatch = struct { idx: usize, shared: usize };

/// Result of a cache lookup.
pub const LookupResult = struct {
    matched: usize,
    full_match: bool,
    mtp_base: ?usize = null,
    checked_out: bool = false,
    slot_owned: bool = false,
    entry_id: u64 = 0,
    whole_entry: bool = false,
    disk_restore: ?kv_disk_types.RestoredRows = null,
    pending: bool = false,

    /// Are the restored rows the slot's own? Only those the admission bill credits (`WarmPrefix.will_donate`).
    pub fn ownsRestoredRows(self: LookupResult) bool {
        return self.checked_out or self.slot_owned;
    }
};
