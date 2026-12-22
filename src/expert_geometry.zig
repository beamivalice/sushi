//! Pure routed-expert geometry and layout types shared across `src/model.zig`,
//! `src/arch/vtable.zig`, `src/arch/config.zig`, `src/expert_store.zig`, and `src/expert_quant.zig`.
//!
//! Zero imports of `arch/config.zig`, `model.zig`, `model_weights.zig`, or `expert_stream.zig`.
const expert_drop = @import("expert_drop.zig");
const pair1_slots = @import("pair1_slots.zig");
pub const expert_trellis = @import("sushi_trellis").format;

/// Type-erased handle to `expert_stream.Engine` across vtable and unit boundaries.
pub const EngineOpaque = opaque {};

/// What a streamed store bills beyond its mean expert.
pub const StoreShape = struct {
    pair1_slabs: ?pair1_slots.Slabs = null,
    /// The least a layer's cache can hold: one expert of every rate group, in the widest grouped layer.
    layer_floor_bytes: u64 = 0,
    /// The engine keeps one union workspace for the grouped layers and one for the uniform ones.
    union_sets: u8 = 1,
    /// Each grouped layer's union `Ragged` meta table.
    union_meta_bytes: u64 = 0,
    /// Every routed expert with each layer's cache meta table, when every routed layer is rate-grouped; else 0.
    all_bytes: u64 = 0,
    /// MLX's freed-buffer pool, capped for the load and billed beside the resident terms (`Config.expertPoolBytes`).
    pool_bytes: u64 = 0,
    /// The scale vectors of every expert of the rate-grouped layers: what `expert_stream.KeptScales` holds at most.
    scale_bytes: u64 = 0,
    /// `scale_bytes` where the load keeps them in host memory (`Config.expertKeepsScales`), billed beside the cache.
    kept_bytes: u64 = 0,
};

pub const TpMoeSlice = struct { lo: u32, hi: u32, grains: u32 };

pub const TpExpertRange = struct {
    lo: u16,
    hi: u16,
    total: u16,
};

pub const Geometry = struct {
    layers: u16,
    experts: u16,
    hidden: u32,
    intermediate: u32,
    /// Absolute layer at which routed expert banks begin; earlier layers stay
    /// addressable but get no bank (dense prefix).
    first_moe_layer: u16 = 0,
    /// Exclusive upper bound on routed expert layers (`[first_moe_layer .. moeEnd())`);
    /// null defaults to `layers` (no trailing dense layers).
    last_moe_layer_excl: ?u16 = null,
    /// Exact count of routed MoE layers when MoE blocks are non-contiguous inside `[first_moe_layer .. moeEnd())`.
    moe_layer_count: ?u16 = null,
    /// The arch never asks one route for more distinct experts than a layer's cache holds.
    union_within_cache: bool = false,
    /// The fused BF16 banks' tensor names.
    fused_prefix: []const u8 = "model.language_model.layers.",
    /// EXL3 halfwords per packed tile (K = n/16); ignored by every other layout.
    trellis_n: u32 = 64,
    /// The bank rates the config names decoders for (`Spec.rates`); null admits any up to `trellis_n`.
    trellis_rates: ?u128 = null,
    shape: StoreShape = .{},
    /// `--drop-expert`: experts a layer left unloaded, and which they are.
    drop_n: u16 = 0,
    drop: ?*const expert_drop.DropSet = null,
    /// `expert_quant.tile_order`: the order the pack's routed trellis tensors are stored in.
    tile_order: expert_trellis.TileOrder = .pack,
    /// When set, the shard holds unsplit routed experts and the store slices `[lo, hi)` of `grains` on the fly.
    tp_moe_slice: ?TpMoeSlice = null,
    /// When set, routed experts are sharded by expert ID `[lo, hi)` out of `total` (full intermediate width).
    tp_expert_range: ?TpExpertRange = null,

    /// Exclusive upper bound on routed MoE layers (`last_moe_layer_excl orelse layers`).
    pub fn moeEnd(self: Geometry) u16 {
        return self.last_moe_layer_excl orelse self.layers;
    }

    /// True when `layer` carries routed expert banks (`first_moe_layer <= layer < moeEnd()`).
    pub fn isMoeLayer(self: Geometry, layer: u16) bool {
        return layer < self.layers and layer >= self.first_moe_layer and layer < self.moeEnd();
    }

    /// Routed experts a layer that can still be picked.
    pub fn kept(self: Geometry) u16 {
        return self.experts - self.drop_n;
    }
};

/// Routed experts are leading-index banks or individual source tensors.
pub const Layout = enum { bf16_individual, bf16_fused, bf16_split, quantized_split, trellis_k4, mxfp4_split, mxfp4_individual, mxfp4_w123, mxfp4_w12, mxfp4_w12_ragged, fp8_individual, pair1_w12 };
