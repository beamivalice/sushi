//! Pure std-only model weight ABI handle and resident-split breakdown shared across
//! `src/model_weights.zig`, `src/arch/vtable.zig`, `src/arch/traits.zig`, and `src/arch/config.zig`.
//! Zero internal imports.

const std = @import("std");

/// Type-erased handle to `model_weights.Weights` across vtable and unit boundaries.
pub const WeightsOpaque = opaque {};

/// Sub-allocation alignment and maximum slab size shared by `WeightArena` and `plannedMappedBytesWithPage`.
pub const suballoc_align: usize = 256;
pub const max_slab_bytes: usize = 128 << 20;

/// Computes exact total mapped bytes produced by planned slab packing of `sizes` for page size `page`.
pub fn plannedMappedBytesWithPage(sizes: []const u64, page: u64) u64 {
    const roundUp = struct {
        fn f(n: u64, p: u64) u64 {
            if (n > std.math.maxInt(u64) - (p - 1)) return std.math.maxInt(u64);
            return std.mem.alignForward(u64, n, p);
        }
    }.f;
    var total: u64 = 0;
    var cur: u64 = 0;
    for (sizes) |nbytes| {
        if (nbytes == 0) continue;
        const aligned = if (nbytes > std.math.maxInt(u64) - (suballoc_align - 1))
            std.math.maxInt(u64)
        else
            std.mem.alignForward(u64, nbytes, suballoc_align);
        if (cur > 0 and (cur > max_slab_bytes or aligned > max_slab_bytes - cur)) {
            total +|= roundUp(cur, page);
            cur = 0;
        }
        cur +|= aligned;
    }
    if (cur > 0) total +|= roundUp(cur, page);
    return total;
}

/// `vision`: the tower's bytes, kept apart from `trunk` where a streamed load decides on it.
/// `stq_head`: the pack stores the lm_head as a trellis bank, which keeps no coarse rerank copy.
pub const ResidentSplit = struct {
    trunk: u64,
    mtp: u64,
    vision: u64 = 0,
    stq_head: bool = false,
    /// Incremental mapped bytes when routed weights share the trunk arena.
    resident_experts: ?struct { text: u64, vision: u64 } = null,

    pub fn expertCharge(self: ResidentSplit, vision: bool, fallback: u64) u64 {
        const delta = self.resident_experts orelse return fallback;
        return if (vision and self.vision != 0) delta.vision else delta.text;
    }
};
