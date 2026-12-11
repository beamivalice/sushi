//! Architecture hooks for offline dry-load memory billing (`src/memory_bill.zig`), dispatched
//! via `arch/registry.Tag` so `src/memory_bill.zig` carries zero architecture names and never
//! imports `src/<arch>/*`. 100% MLX-free host tier.
//!
//! Each architecture's `arch.zig` may declare an optional `pub const memory_bill = struct { ... }`
//! with any subset of:
//! - `envelope_arch: []const u8` — arch name tag inside cached D97 `.plan.bin` envelopes;
//! - `hasMtpTensors(catalog)` — arch-specific prefix check for MTP/drafter weights;
//! - `disableDrafter(config)` — clear arch-specific drafter layers when MTP is dropped/off;
//! - `catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, engine)` —
//!   arch-specific header-only `(trunk, mtp, vision)` resident byte accounting;
//! - `OptionState`, `parseFlag`, `fillFlagUse`, optional `applyConfig(state, config)` — arch-owned
//!   dry-load CLI flags applied purely through `BillEnv` without mutating process globals.
const std = @import("std");
const builtin = @import("builtin");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const cooler_side = @import("../cooler_side.zig");
const loop_spec = @import("../loop_spec.zig");
const registry = @import("registry.zig");
const arch_config = @import("config.zig");
const arch_flags = @import("flags.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const arch_kv_offload = @import("kv_offload.zig");

const tags = std.enums.values(registry.Tag);

fn hasMemoryBill(comptime t: registry.Tag) bool {
    return @hasDecl(registry.Mod(t), "memory_bill");
}

fn hasDecl(comptime t: registry.Tag, comptime name: []const u8) bool {
    return hasMemoryBill(t) and @hasDecl(registry.Mod(t).memory_bill, name);
}

fn memoryBillOf(comptime t: registry.Tag) type {
    return registry.Mod(t).memory_bill;
}

fn DeclType(comptime t: registry.Tag, comptime name: []const u8) type {
    return if (hasDecl(t, name)) @field(memoryBillOf(t), name) else void;
}

fn defaultOf(comptime T: type) *const anyopaque {
    const v: T = if (T == void) {} else .{};
    return &v;
}

fn PerArch(comptime name: []const u8) type {
    var names: [tags.len][]const u8 = undefined;
    var types: [tags.len]type = undefined;
    var attrs: [tags.len]std.lang.Type.Struct.FieldAttributes = undefined;
    for (tags, &names, &types, &attrs) |t, *n, *ty, *a| {
        n.* = @tagName(t);
        ty.* = DeclType(t, name);
        a.* = .{ .default_value_ptr = defaultOf(ty.*) };
    }
    return @Struct(.auto, null, &names, &types, &attrs);
}

pub const FlagParseError = struct {
    code: enum { missing_value, bad_value },
    flag: []const u8,
    detail: []const u8,
};

pub const FlagParseResult = union(enum) {
    consumed,
    err: FlagParseError,
};

pub const Options = struct {
    cooler_off: std.EnumSet(registry.Tag) = .empty,
    per_arch: PerArch("OptionState") = .{},

    pub fn withCoolerOff(comptime name: []const u8) Options {
        var out: Options = .{};
        if (comptime @hasField(registry.Tag, name)) {
            out.cooler_off.insert(@field(registry.Tag, name));
        }
        return out;
    }
};

/// Pure per-call billing environment carrying dry-load arch options and `LaunchFlagUse`
/// explicitly through `memory-bill` without mutating process-wide globals.
pub const BillEnv = struct {
    arch: Options = .{},
    flag_use: arch_flags.LaunchFlagUse = .{},
    /// `--kv-offload` / `--kv-offload-dir` as plain values (`dir` borrows from the caller); pure like the rest of the
    /// env, so an offline `memory-bill` run and a live load price the same offload plan (the pool size is D97's:
    /// `kv_offload_types.autoSlabPoolBytes`, with `kv_offload_ram_override_bytes` the benchmark-only override).
    kv_offload: kv_offload_types.Config = .{},
    /// `SUSHI_KV_OFFLOAD_RAM_MB` as bytes (0 = unset): a benchmark knob that pins the auto pool, never a user flag.
    kv_offload_ram_override_bytes: u64 = 0,

    /// This env with SSD KV-offload settings; every other field is unchanged.
    pub fn withKvOffload(self: BillEnv, cfg: kv_offload_types.Config) BillEnv {
        var out = self;
        out.kv_offload = cfg;
        return out;
    }

    /// Whether `config`'s arch has anything to offload under this env's mode (`off` never; `on` needs a supported
    /// arch geometry).
    pub fn kvOffloadEligible(self: BillEnv, config: *const model.ModelConfig) bool {
        return self.kv_offload.mode != .off and arch_kv_offload.supported(config);
    }

    /// Stamps this env's D97 KV-offload plan onto `config` (`arch_kv_offload.planOnConfig`): call after
    /// `max_concurrent` is resolved, since the auto slab pool scales with it.
    pub fn planKvOffload(self: BillEnv, config: *model.ModelConfig, kv_bits: u8, avail_room: u64) void {
        arch_kv_offload.planOnConfig(config, self.kv_offload, kv_bits, avail_room, self.kv_offload_ram_override_bytes);
    }

    pub fn fromOptions(
        arch: Options,
        kv_quant_given: bool,
        mtp_head_kv_quant: bool,
        drop_expert: bool,
        loop: loop_spec.LoopSpec,
    ) BillEnv {
        var use: arch_flags.LaunchFlagUse = .{
            .kv_quant = kv_quant_given,
            .mtp_head_kv_quant = mtp_head_kv_quant,
            .drop_expert = drop_expert,
            .loop = loop,
        };
        fillFlagUse(arch, &use);
        return .{ .arch = arch, .flag_use = use };
    }

    /// Purely applies Cooler opt-outs and arch dry-load options directly onto `config`.
    pub fn applyToConfig(self: BillEnv, config: *model.ModelConfig) void {
        applyCoolerSide(config, self.arch);
        arch_flags.applyLaunchFlagsToConfig(config, self.flag_use);
        inline for (tags) |t| {
            if (comptime hasDecl(t, "applyConfig")) {
                memoryBillOf(t).applyConfig(@field(self.arch.per_arch, @tagName(t)), config);
            }
        }
    }

    /// Re-applies pure dry-load arch overrides after a budget solver replaces `config.*`.
    pub fn reapplyAfterSolve(self: BillEnv, config: *model.ModelConfig) void {
        reapplyTestCoolerSide(config, self.arch);
        arch_flags.applyLaunchFlagsToConfig(config, self.flag_use);
        inline for (tags) |t| {
            if (comptime hasDecl(t, "applyConfig")) {
                memoryBillOf(t).applyConfig(@field(self.arch.per_arch, @tagName(t)), config);
            }
        }
    }
};

/// Parses an arch-owned dry-load flag (`cooler.opt_out.flag` or `memory_bill.parseFlag`),
/// advancing `i` past any consumed value. Returns null when no enabled arch owns `args[i.*]`.
pub fn parseFlag(opts: *Options, args: []const []const u8, i: *usize) ?FlagParseResult {
    const a = args[i.*];
    inline for (tags) |t| {
        if (comptime arch_config.coolerOptOut(t)) |opt_out| {
            if (std.mem.eql(u8, a, opt_out.flag)) {
                opts.cooler_off.insert(t);
                return .consumed;
            }
        }
    }
    inline for (tags) |t| {
        if (comptime hasDecl(t, "parseFlag")) {
            if (memoryBillOf(t).parseFlag(&@field(opts.per_arch, @tagName(t)), args, i)) |res| {
                return res;
            }
        }
    }
    return null;
}

/// Populates arch-owned fields of `arch_flags.LaunchFlagUse` from dry-load options.
pub fn fillFlagUse(opts: Options, use: *arch_flags.LaunchFlagUse) void {
    inline for (tags) |t| {
        if (comptime hasDecl(t, "fillFlagUse")) {
            memoryBillOf(t).fillFlagUse(@field(opts.per_arch, @tagName(t)), use);
        }
    }
}

/// Whether `opts` explicitly opted `config`'s architecture off Sushi Cooler onto MLX.
pub fn coolerOptedOut(config: *const model.ModelConfig, opts: Options) bool {
    const tag = arch_config.tagOf(config) orelse return false;
    return opts.cooler_off.contains(tag);
}

/// Applies Sushi Cooler opt-out (or production test-build default) onto `config`.
pub fn applyCoolerSide(config: *model.ModelConfig, opts: Options) void {
    if (coolerOptedOut(config, opts)) {
        cooler_side.stamp(config, false, true);
        if (comptime builtin.is_test) cooler_side.forTest(config, false);
    } else if (comptime builtin.is_test) {
        // Match production default in test builds where dual-engine archs otherwise default to MLX.
        cooler_side.forTest(config, true);
    }
}

/// Re-applies the test-build Sushi Cooler default after a config copy from `solveMemoryBudgetForPack`.
pub fn reapplyTestCoolerSide(config: *model.ModelConfig, opts: Options) void {
    if (comptime builtin.is_test) {
        if (!coolerOptedOut(config, opts)) cooler_side.forTest(config, true);
    }
}

/// Architecture-specific header-only `(trunk, mtp, vision)` resident weight split; returns null
/// when the architecture uses the generic indexed/unindexed catalog split.
pub fn catalogResidentSplit(
    allocator: std.mem.Allocator,
    catalog: *const catalog_mod.CheckpointCatalog,
    config: *const model.ModelConfig,
    streamed: bool,
    want_vision: bool,
    mtp_on: bool,
    engine: bool,
) !?model_weights.ResidentSplit {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime hasDecl(t, "catalogResidentSplit"))
            try memoryBillOf(t).catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, engine)
        else
            null,
    };
}

/// Arch tag expected inside cached D97 `.plan.bin` envelopes for `config`; null when unsupported.
pub fn envelopeArchName(config: *const model.ModelConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime hasDecl(t, "envelope_arch"))
            memoryBillOf(t).envelope_arch
        else
            null,
    };
}

/// Pipeline manifest scope hex for `config`; null when the arch declares no `cooler_pipeline_scope`.
pub fn scopeHexForConfig(config: *const model.ModelConfig) ?[16]u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime registry.Mod(t).billing_traits.cooler_pipeline_scope) |f|
            f(config)
        else
            null,
    };
}

/// Whether `catalog` carries MTP/drafter tensors for `config`'s architecture.
pub fn hasMtpTensors(config: *const model.ModelConfig, catalog: *const catalog_mod.CheckpointCatalog) bool {
    if (arch_config.tagOf(config)) |tag| {
        switch (tag) {
            inline else => |t| {
                if (comptime hasDecl(t, "hasMtpTensorsForConfig")) {
                    return memoryBillOf(t).hasMtpTensorsForConfig(config, catalog);
                }
                if (comptime hasDecl(t, "hasMtpTensors")) {
                    return memoryBillOf(t).hasMtpTensors(catalog);
                }
            },
        }
    }
    return catalog.hasPrefix("language_model.mtp.") or catalog.hasPrefix("model.mtp.") or catalog.hasPrefix("mtp.");
}

/// Clears any arch-owned drafter layer count on `config` when MTP/drafter is disabled or dropped.
pub fn disableDrafter(config: *model.ModelConfig) void {
    const tag = arch_config.tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| {
            if (comptime hasDecl(t, "disableDrafter")) memoryBillOf(t).disableDrafter(config);
        },
    }
}

test "arch/memory_bill: cooler opt-out flags parse via registry without hardcoding arch names" {
    const testing = std.testing;
    inline for (tags) |t| {
        if (comptime arch_config.coolerOptOut(t)) |opt_out| {
            var opts: Options = .{};
            var i: usize = 0;
            const argv = [_][]const u8{opt_out.flag};
            const res = parseFlag(&opts, &argv, &i);
            try testing.expect(res != null and res.? == .consumed);
            try testing.expect(opts.cooler_off.contains(t));
            const cfg: model.ModelConfig = .{ .model_type = registry.Mod(t).model_types[0] };
            try testing.expect(coolerOptedOut(&cfg, opts));
        }
    }
}

test "arch/memory_bill: envelopeArchName resolves for static-bill archs and returns null for unknown archs" {
    const testing = std.testing;
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(envelopeArchName(&unknown) == null);
    try testing.expect(scopeHexForConfig(&unknown) == null);
    inline for (tags) |t| {
        const cfg: model.ModelConfig = .{ .model_type = registry.Mod(t).model_types[0] };
        if (comptime hasDecl(t, "envelope_arch")) {
            try testing.expectEqualStrings(memoryBillOf(t).envelope_arch, envelopeArchName(&cfg).?);
        } else {
            try testing.expect(envelopeArchName(&cfg) == null);
        }
    }
}

test "arch/memory_bill: BillEnv carries KV-offload settings as plain values and eligibility needs mode != off and a supported arch" {
    const testing = std.testing;
    const base: BillEnv = .{};
    try testing.expectEqual(kv_offload_types.Mode.off, base.kv_offload.mode);
    try testing.expectEqual(@as(?[]const u8, null), base.kv_offload.dir);
    try testing.expectEqual(@as(u64, 0), base.kv_offload_ram_override_bytes);
    const env = base.withKvOffload(.{ .mode = .on, .dir = "/var/kv" });
    try testing.expectEqual(kv_offload_types.Mode.on, env.kv_offload.mode);
    try testing.expectEqualStrings("/var/kv", env.kv_offload.dir.?);
    // `withKvOffload` leaves every other field alone and never mutates the receiver.
    try testing.expectEqual(kv_offload_types.Mode.off, base.kv_offload.mode);
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(!env.kvOffloadEligible(&unknown));
    try testing.expect(!base.withKvOffload(.{ .mode = .off }).kvOffloadEligible(&unknown));
}

test "arch/memory_bill: BillEnv applies Cooler opt-out onto config without mutating process globals" {
    const testing = std.testing;
    const saved_cooler_off = model.cooler_off;
    inline for (tags) |t| {
        if (comptime arch_config.coolerOptOut(t)) |opt_out| {
            var opts: Options = .{};
            var i: usize = 0;
            const argv = [_][]const u8{opt_out.flag};
            try testing.expect(parseFlag(&opts, &argv, &i).? == .consumed);
            const env = BillEnv.fromOptions(opts, false, false, false, .{});
            var cfg: model.ModelConfig = .{ .model_type = registry.Mod(t).model_types[0] };
            env.applyToConfig(&cfg);
            try testing.expectEqual(saved_cooler_off, model.cooler_off);
            try testing.expect(cfg.cooler.ask == .flag);
            try testing.expectEqual(@as(?bool, false), cfg.cooler.for_test);
        }
    }
}
