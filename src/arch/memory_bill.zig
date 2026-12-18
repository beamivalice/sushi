//! Architecture hooks for offline dry-load memory billing (`src/memory_bill.zig`), dispatched
//! via `arch/vtable.zig` so `src/memory_bill.zig` carries zero architecture names and never
//! imports `src/arch/registry.zig` or `src/<arch>/*`.
const std = @import("std");
const builtin = @import("builtin");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const cooler_side = @import("../cooler_side.zig");
const loop_spec = @import("../loop_spec.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const config_types = @import("config_types.zig");
const vtable = @import("vtable.zig");
const arch_config = @import("config.zig");
const arch_flags = @import("flags.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const arch_kv_offload = @import("kv_offload.zig");

pub const FlagParseError = config_types.FlagParseError;
pub const FlagParseResult = config_types.FlagParseResult;

pub const Options = struct {
    per_arch: [meta.enabled.len]handles.OptionStateBox = @splat(.{}),
};

/// Pure per-call billing environment carrying dry-load arch options and `LaunchFlagUse`
/// explicitly through `memory-bill` without mutating process-wide globals.
pub const BillEnv = struct {
    arch: Options = .{},
    flag_use: arch_flags.LaunchFlagUse = .{},
    kv_offload: kv_offload_types.Config = .{},
    kv_offload_ram_override_bytes: u64 = 0,

    pub fn withKvOffload(self: BillEnv, cfg: kv_offload_types.Config) BillEnv {
        var out = self;
        out.kv_offload = cfg;
        return out;
    }

    pub fn kvOffloadEligible(self: BillEnv, config: *const model.ModelConfig) bool {
        return self.kv_offload.mode != .off and arch_kv_offload.supported(config);
    }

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

    pub fn applyToConfig(self: BillEnv, config: *model.ModelConfig) void {
        applyCoolerSide(config);
        arch_flags.applyLaunchFlagsToConfig(config, self.flag_use);
        for (vtable.all()) |vt| {
            if (vt.memory_bill.apply_config) |f| {
                f(&self.arch.per_arch[@intFromEnum(vt.tag)], config);
            }
        }
    }

    pub fn reapplyAfterSolve(self: BillEnv, config: *model.ModelConfig) void {
        reapplyTestCoolerSide(config);
        arch_flags.applyLaunchFlagsToConfig(config, self.flag_use);
        for (vtable.all()) |vt| {
            if (vt.memory_bill.apply_config) |f| {
                f(&self.arch.per_arch[@intFromEnum(vt.tag)], config);
            }
        }
    }
};

/// Parses an arch-owned dry-load flag, advancing `i` past any consumed value.
pub fn parseFlag(opts: *Options, args: []const []const u8, i: *usize) ?FlagParseResult {
    for (vtable.all()) |vt| {
        if (vt.memory_bill.parse_flag) |f| {
            if (f(&opts.per_arch[@intFromEnum(vt.tag)], args, i)) |res| {
                return res;
            }
        }
    }
    return null;
}

/// Populates arch-owned fields of `arch_flags.LaunchFlagUse` from dry-load options.
pub fn fillFlagUse(opts: Options, use: *arch_flags.LaunchFlagUse) void {
    for (vtable.all()) |vt| {
        if (vt.memory_bill.fill_flag_use) |f| {
            f(&opts.per_arch[@intFromEnum(vt.tag)], use);
        }
    }
}

pub fn applyCoolerSide(config: *model.ModelConfig) void {
    if (comptime builtin.is_test) {
        cooler_side.forTest(config, true);
    }
}

pub fn reapplyTestCoolerSide(config: *model.ModelConfig) void {
    if (comptime builtin.is_test) {
        cooler_side.forTest(config, true);
    }
}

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
    if (vtable.get(tag).memory_bill.catalog_resident_split) |f| {
        return try f(allocator, catalog, config, streamed, want_vision, mtp_on, engine).unwrap();
    }
    return null;
}

pub fn envelopeArchName(config: *const model.ModelConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    return vtable.get(tag).memory_bill.envelope_arch;
}

pub fn scopeHexForConfig(config: *const model.ModelConfig) ?[16]u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    if (vtable.get(tag).billing.cooler_pipeline_scope) |f| return f(config);
    return null;
}

pub fn hasMtpTensors(config: *const model.ModelConfig, catalog: *const catalog_mod.CheckpointCatalog) bool {
    if (arch_config.tagOf(config)) |tag| {
        const mb = vtable.get(tag).memory_bill;
        if (mb.has_mtp_tensors_for_config) |f| return f(config, catalog);
        if (mb.has_mtp_tensors) |f| return f(catalog);
    }
    return catalog.hasPrefix("language_model.mtp.") or catalog.hasPrefix("model.mtp.") or catalog.hasPrefix("mtp.");
}

pub fn disableDrafter(config: *model.ModelConfig) void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).memory_bill.disable_drafter) |f| f(config);
}

test "arch/memory_bill: envelopeArchName resolves for static-bill archs and returns null for unknown archs" {
    const testing = std.testing;
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(envelopeArchName(&unknown) == null);
    try testing.expect(scopeHexForConfig(&unknown) == null);
    for (vtable.all()) |vt| {
        const cfg: model.ModelConfig = .{ .model_type = vt.model_types[0] };
        if (vt.memory_bill.envelope_arch) |want| {
            try testing.expectEqualStrings(want, envelopeArchName(&cfg).?);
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
    try testing.expectEqual(kv_offload_types.Mode.off, base.kv_offload.mode);
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(!env.kvOffloadEligible(&unknown));
    try testing.expect(!base.withKvOffload(.{ .mode = .off }).kvOffloadEligible(&unknown));
}
