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
    };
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

/// Scheduling policy for `config`'s architecture (`.host_predictive_exact` for unsupported archs).
pub fn policyOf(config: *const model.ModelConfig) types.Policy {
    const tag = arch_config.tagOf(config) orelse return .host_predictive_exact;
    return switch (tag) {
        inline else => |t| KvOffloadTraits(t).policy,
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
    if (cfg.mode != .on) return;
    const g = pageGeometry(config, kv_bits);
    if (g.offloaded_layers == 0) return;
    const bytes = types.autoSlabPoolBytes(g, @max(config.max_concurrent, 1), avail_room, override_bytes);
    if (bytes == 0) return;
    config.kv_offload_slab_bytes = bytes;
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
