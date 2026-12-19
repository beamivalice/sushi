//! Architecture hooks for SSD KV-offload (`src/kv_offload/`), dispatched via `arch/registry.Tag` so
//! host billing/CLI code carries zero architecture names and never imports `src/<arch>/*`.
//! 100% MLX-free host tier: this file must NOT import `arch/traits.zig` (which imports `mlx.zig`);
//! runtime hooks that need tensors live on `RuntimeTraits` instead. `-Darchs=...` safe: only the
//! enabled `registry.Tag` set is enumerated, and every arch defaults to *unsupported* (empty
//! `PageGeometry`) until it declares the optional decl below.
//!
//! An architecture's `arch.zig` may declare an optional `pub const kv_offload = struct { ... }` with:
//! - `pub fn pageGeometry(config: *const model.ModelConfig, kv_bits: u8) types.PageGeometry` — the offloadable
//!   per-layer page geometry at the KV width `kv_bits` (`16` = BF16, else the affine width); `offloaded_layers == 0`
//!   means "nothing offloadable". An arch re-exports a host-tier `kv_offload` struct from its MLX-free bill file;
//! - `pub const policy: types.Policy` — the scheduling policy the arch drives (default
//!   `.host_predictive_exact`).
const std = @import("std");
const model = @import("../model.zig");
const registry = @import("registry.zig");
const arch_config = @import("config.zig");
const types = @import("../kv_offload/types.zig");

const tags = std.enums.values(registry.Tag);

fn hasKvOffload(comptime t: registry.Tag) bool {
    return @hasDecl(registry.Mod(t), "kv_offload");
}

fn hasDecl(comptime t: registry.Tag, comptime name: []const u8) bool {
    return hasKvOffload(t) and @hasDecl(registry.Mod(t).kv_offload, name);
}

/// Comptime typed per-arch KV-offload traits. Archs without a `kv_offload` decl resolve to the
/// unsupported default (empty geometry), so adding or dropping an arch never changes this file.
pub fn KvOffloadTraits(comptime t: registry.Tag) type {
    return struct {
        pub const tag = t;
        pub const declared = hasKvOffload(t);
        pub const policy: types.Policy = if (hasDecl(t, "policy")) registry.Mod(t).kv_offload.policy else .host_predictive_exact;

        pub fn pageGeometry(config: *const model.ModelConfig, kv_bits: u8) types.PageGeometry {
            if (comptime hasDecl(t, "pageGeometry")) return registry.Mod(t).kv_offload.pageGeometry(config, kv_bits);
            return .{};
        }

        pub fn spillBytesPerRequest(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u64) u64 {
            if (comptime hasDecl(t, "spillBytesPerRequest")) {
                return registry.Mod(t).kv_offload.spillBytesPerRequest(config, kv_bits, ctx_tokens);
            }
            return @This().pageGeometry(config, kv_bits).spillBytesPerRequest(ctx_tokens);
        }
    };
}

/// Exact worst-case `.kvp` bytes for one active request at `ctx_tokens` (0 when arch has no offloadable KV).
pub fn spillBytesPerRequest(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u64) u64 {
    const tag = arch_config.tagOf(config) orelse return 0;
    return switch (tag) {
        inline else => |t| KvOffloadTraits(t).spillBytesPerRequest(config, kv_bits, ctx_tokens),
    };
}

/// Exact worst-case `.kvp` bytes across `max_concurrent` active slots at `ctx_tokens`.
pub fn spillBytesForContext(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u64, max_concurrent: u32) u64 {
    return @as(u64, @max(max_concurrent, 1)) *| spillBytesPerRequest(config, kv_bits, ctx_tokens);
}

/// Steady-state `.kvp` bytes per token (all offloaded layers combined, excluding the fixed 4 KiB header),
/// rounded up so WebUI / offline estimates never undercount slab padding.
pub fn bytesPerTokenRate(config: *const model.ModelConfig, kv_bits: u8) u64 {
    const sample_ctx: u64 = 1 << 20;
    const sample = spillBytesPerRequest(config, kv_bits, sample_ctx);
    if (sample <= types.kvp_header_bytes) return 0;
    return (sample - types.kvp_header_bytes +| (sample_ctx - 1)) / sample_ctx;
}

/// Largest context token count in `[0, window_cap]` whose total `.kvp` footprint across `max_concurrent`
/// slots fits within `budget_bytes` (exact via binary search for heterogeneous per-layer ratios/MTP).
pub fn maxContextForSsdBytes(config: *const model.ModelConfig, kv_bits: u8, budget_bytes: u64, max_concurrent: u32, window_cap: u32) u32 {
    if (window_cap == 0) return 0;
    if (spillBytesForContext(config, kv_bits, window_cap, max_concurrent) <= budget_bytes) return window_cap;
    var lo: u32 = 0;
    var hi: u32 = window_cap;
    while (lo < hi) {
        const mid: u32 = lo + (hi - lo + 1) / 2;
        if (spillBytesForContext(config, kv_bits, mid, max_concurrent) <= budget_bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

/// Evaluates the live SSD spill bill for `config` at `(ctx_tokens, max_concurrent)` against `free_bytes`
/// (`null` = volume unreadable, so `fits` stays true without spurious refusal).
pub fn ssdSpillBill(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u32, max_concurrent: u32, free_bytes: ?u64) types.SsdSpillBill {
    const conc: u32 = @max(max_concurrent, 1);
    const window_cap: u32 = @max(config.contextWindow(), ctx_tokens);
    const per_req = spillBytesPerRequest(config, kv_bits, ctx_tokens);
    const total = @as(u64, conc) *| per_req;
    const slab = config.kv_offload_slab_bytes;
    const live_spill: u64 = if (total <= slab) 0 else total;
    const avail: ?u64 = if (free_bytes) |f| f -| types.disk_free_reserve_bytes else null;
    const effective_room: u64 = if (avail) |a| @max(a, slab) else std.math.maxInt(u64);
    const max_ctx: u32 = if (avail != null)
        maxContextForSsdBytes(config, kv_bits, effective_room, conc, window_cap)
    else
        window_cap;
    const fits = if (avail) |a| live_spill <= a else true;
    return .{
        .active = supported(config),
        .per_request_bytes = per_req,
        .total_bytes = total,
        .live_spill_bytes = live_spill,
        .slab_pool_bytes = slab,
        .context_tokens = ctx_tokens,
        .max_concurrent = conc,
        .free_bytes = free_bytes,
        .avail_bytes = avail,
        .max_fitting_context = max_ctx,
        .fits = fits,
    };
}

/// Load and preview both shrink automatic contexts to the largest usable window.
pub fn loadSpillBill(config: *const model.ModelConfig, kv_bits: u8, target_ctx: u32, conc: u32, free_bytes: ?u64, auto_ctx: bool) types.SsdSpillBill {
    const bill = ssdSpillBill(config, kv_bits, target_ctx, conc, free_bytes);
    if (auto_ctx and !bill.fits and bill.max_fitting_context >= 256)
        return ssdSpillBill(config, kv_bits, bill.max_fitting_context, conc, free_bytes);
    return bill;
}

/// Page geometry for `config`'s architecture; empty (`offloaded_layers == 0`) when the arch is
/// unknown, disabled in this build, or declares no `kv_offload` support.
pub fn pageGeometry(config: *const model.ModelConfig, kv_bits: u8) types.PageGeometry {
    const tag = arch_config.tagOf(config) orelse return .{};
    return switch (tag) {
        inline else => |t| KvOffloadTraits(t).pageGeometry(config, kv_bits),
    };
}

/// Whether `config`'s architecture has anything offloadable to SSD.
pub fn supported(config: *const model.ModelConfig) bool {
    return pageGeometry(config, 16).offloaded_layers != 0;
}

/// Fast name-only check: true iff `model_type` belongs to an enabled arch that declares `kv_offload`.
pub fn archDeclared(model_type: []const u8) bool {
    if (model_type.len == 0) return false;
    var probe: model.ModelConfig = .{ .model_type = model_type };
    const tag = arch_config.tagOf(&probe) orelse return false;
    return switch (tag) {
        inline else => |t| KvOffloadTraits(t).declared,
    };
}

/// Scheduling policy for `config`'s architecture (`.host_predictive_exact` for unsupported archs).
pub fn policyOf(config: *const model.ModelConfig) types.Policy {
    const tag = arch_config.tagOf(config) orelse return .host_predictive_exact;
    return switch (tag) {
        inline else => |t| KvOffloadTraits(t).policy,
    };
}

/// Static admission floor (`PageGeometry.requiredSlabs * page_bytes`) and page alignment for `config`.
/// Returns `null` when `config` has no offloadable KV geometry.
pub fn minSlabPool(config: *const model.ModelConfig, kv_bits: u8) ?struct { min_bytes: u64, page_bytes: u64 } {
    const g = pageGeometry(config, kv_bits);
    if (g.offloaded_layers == 0 or g.page_bytes == 0) return null;
    const page: u64 = g.page_bytes;
    return .{
        .min_bytes = g.requiredSlabs(@max(config.max_concurrent, 1), types.auto_lru_headroom_slabs) *| page,
        .page_bytes = page,
    };
}

/// D97's pre-load KV-offload plan, stamped onto `config` before any ledger term is priced (live: `applyModelSettings`;
/// offline: `memory_bill.compute` via `BillEnv`): `--kv-offload on` on an arch with offloadable KV sets
/// `kv_offload_active` and the deterministic `kv_offload_slab_bytes` (`types.autoSlabPoolBytes` at `max_concurrent`,
/// `avail_room` the RAM the plan may use, `override_bytes` the benchmark-only `SUSHI_KV_OFFLOAD_RAM_MB`); every other
/// case clears both, so a stale plan never survives a mode change. Pure: reads only its arguments and `config`.
pub fn planOnConfig(config: *model.ModelConfig, cfg: types.Config, kv_bits: u8, avail_room: u64, override_bytes: u64) void {
    config.kv_offload_active = false;
    config.kv_offload_slab_bytes = 0;
    config.kv_offload_slab_pinned = false;
    if (cfg.mode != .on or !@import("../cooler_side.zig").onEngine(config)) return;
    const g = pageGeometry(config, kv_bits);
    if (g.offloaded_layers == 0) return;
    const bytes = types.autoSlabPoolBytes(g, @max(config.max_concurrent, 1), avail_room, override_bytes);
    if (bytes == 0) return;
    config.kv_offload_slab_bytes = bytes;
    config.kv_offload_slab_pinned = override_bytes != 0;
    config.kv_offload_active = true;
}

test "arch/kv_offload: every enabled arch defaults to unsupported empty geometry unless it declares kv_offload" {
    const testing = std.testing;
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(!supported(&unknown));
    try testing.expectEqual(@as(u16, 0), pageGeometry(&unknown, 16).offloaded_layers);
    inline for (tags) |t| {
        const cfg: model.ModelConfig = .{ .model_type = registry.Mod(t).model_types[0] };
        const Tr = KvOffloadTraits(t);
        if (comptime !Tr.declared) {
            try testing.expect(!supported(&cfg));
            try testing.expectEqual(types.PageGeometry{}, pageGeometry(&cfg, 8));
            try testing.expectEqual(types.Policy.host_predictive_exact, policyOf(&cfg));
        }
    }
}

test "arch/kv_offload: planOnConfig clears stale plans, ignores off, and leaves unsupported archs inactive" {
    const testing = std.testing;
    var cfg: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    cfg.kv_offload_active = true;
    cfg.kv_offload_slab_bytes = 123;
    planOnConfig(&cfg, .{ .mode = .off }, 8, 32 << 30, 0);
    try testing.expect(!cfg.kv_offload_active);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes);
    // `on` for an arch with nothing offloadable plans nothing.
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try testing.expect(!cfg.kv_offload_active);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes);
}

test "arch/kv_offload: ssdSpillBill distinguishes RAM-pool Direct-LUT, fitting SSD spill, and disk refusal" {
    const testing = std.testing;
    const GiB: u64 = 1 << 30;
    // Uniform PageGeometry helper check (arch-independent).
    const g: types.PageGeometry = .{ .page_bytes = 16384, .page_tokens = 12, .offloaded_layers = 10 };
    try testing.expectEqual(@as(u64, 0), g.spillBytesPerRequest(0));
    try testing.expectEqual(@as(u64, 4096 + 10 * 16384), g.spillBytesPerRequest(12));
    try testing.expectEqual(@as(u64, 4096 + 10 * 2 * 16384), g.spillBytesPerRequest(13));

    // When Qwen4 is enabled in this build, verify Qwen4 trunk-only spill calculation & binary-search max_fitting_context.
    if (comptime @hasField(registry.Tag, "qwen4")) {
        var cfg: model.ModelConfig = .{
            .model_type = "qwen4_exp",
            .num_hidden_layers = 40,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .full_attention_interval = 4, // 10 full-attention layers
            .indexer_compress_ratio = 4,
            .indexer_budget = 2048,
            .max_position_embeddings = 1_048_576,
            .stream_mtp_head = true,
            .kv_offload_active = true,
            .kv_offload_slab_bytes = 1 * GiB,
        };
        // 16K ctx @ kv8 (trunk-only; MTP stays RAM-only): ~213 MiB <= 1 GiB RAM slab pool -> 0 live spill, fits even on a 5 GiB free disk!
        const small = ssdSpillBill(&cfg, 8, 16_384, 1, 5 * GiB);
        try testing.expect(small.active);
        try testing.expectEqual(@as(u64, 0), small.live_spill_bytes);
        try testing.expect(small.fits);

        // 4 x 1M ctx @ kv8 (10 trunk QSA layers) needs ~50.9 GiB -> refuses on 30 GiB free (26 GiB usable after 4 GiB reserve).
        const big_refused = ssdSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB);
        try testing.expect(!big_refused.fits);
        try testing.expect(big_refused.live_spill_bytes > 50 * GiB and big_refused.live_spill_bytes < 55 * GiB);
        try testing.expectEqual(@as(u64, 26 * GiB), big_refused.avail_bytes.?);
        try testing.expect(big_refused.max_fitting_context > 500_000 and big_refused.max_fitting_context < 525_000);
        // Re-evaluating at `max_fitting_context` must fit strictly!
        const at_max = ssdSpillBill(&cfg, 8, big_refused.max_fitting_context, 4, 30 * GiB);
        try testing.expect(at_max.fits);
        try testing.expectEqual(at_max, loadSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB, true));
        try testing.expectEqual(big_refused, loadSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB, false));

        // Same 4 x 1M ctx fits when 80 GiB is free (76 GiB usable).
        const big_fits = ssdSpillBill(&cfg, 8, 1_000_000, 4, 80 * GiB);
        try testing.expect(big_fits.fits);
    }
}

test "arch/kv_offload: opting out of Cooler clears an active plan" {
    if (comptime !@hasField(registry.Tag, "qwen4")) return error.SkipZigTest;
    const side = @import("../cooler_side.zig");
    var cfg: model.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .max_position_embeddings = 1_048_576,
    };
    side.forTest(&cfg, true);
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try std.testing.expect(cfg.kv_offload_active);
    side.stamp(&cfg, false, true);
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try std.testing.expect(!cfg.kv_offload_active);
    try std.testing.expectEqual(0, cfg.kv_offload_slab_bytes);
}
