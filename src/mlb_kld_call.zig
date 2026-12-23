//! Scheduler-free C-ABI client for the `kld_*` entrypoints of `model_load_billing.o`
//! (`sushi_mlb_*`). Kept free of `scheduler/*`, `model_registry.zig`, `model_load/*`, and
//! `billing/*` so `trunk_kld.o` never imports scheduler, generator, model-load, or billing files.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const kld_abi = @import("kld_abi.zig");
const trunk = @import("trunk.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;
const Trunk = trunk.Trunk;

pub const KldBudgetFlagKind = enum(u8) {
    memory_budget_gb,
    weight_budget_gb,
    ssd_budget_gb,
    wired_margin_gib,
};

pub const KldBudgetParseResult = struct {
    tenths: u32 = 0,
    bytes: u64 = 0,
};

pub const KldStreamingSummary = struct {
    cache_bytes: u64 = 0,
    slots_per_layer: u32 = 0,
};

pub const Sigs = struct {
    pub const kld_parseBudgetFlag = fn (KldBudgetFlagKind, []const u8) anyerror!KldBudgetParseResult;
    pub const kld_checkBudgetConflict = fn (u64, u64) anyerror!u32;
    pub const kld_prepareConfig = fn (std.Io, std.mem.Allocator, *ModelConfig, *const kld_abi.Options) anyerror!bool;
    pub const kld_resolveStreaming = fn (std.Io, std.mem.Allocator, *ModelConfig, ?*const CheckpointCatalog, *const kld_abi.Options) anyerror!KldStreamingSummary;
    pub const kld_loadTrunkAndSetup = fn (std.Io, std.mem.Allocator, []const u8, *ModelConfig, ?*const CheckpointCatalog, kv_quant_config.KVQuantConfig, *Weights, *Trunk) anyerror!void;
    pub const kld_wiredMarginRefusal = fn ([]u8) ?[]const u8;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mlb_" ++ name, @field(Sigs, name), args);
}

pub fn kldParseBudgetFlag(kind: KldBudgetFlagKind, raw: []const u8) anyerror!KldBudgetParseResult {
    return call("kld_parseBudgetFlag", .{ kind, raw });
}
pub fn kldCheckBudgetConflict(weight_bytes: u64, ssd_bytes: u64) anyerror!u32 {
    return call("kld_checkBudgetConflict", .{ weight_bytes, ssd_bytes });
}
pub fn kldPrepareConfig(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, opts: *const kld_abi.Options) anyerror!bool {
    return call("kld_prepareConfig", .{ io, allocator, config, opts });
}
pub fn kldResolveStreaming(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, catalog: ?*const CheckpointCatalog, opts: *const kld_abi.Options) anyerror!KldStreamingSummary {
    return call("kld_resolveStreaming", .{ io, allocator, config, catalog, opts });
}
pub fn kldLoadTrunkAndSetup(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *ModelConfig, catalog: ?*const CheckpointCatalog, kv_quant: kv_quant_config.KVQuantConfig, out_weights: *Weights, out_xfm: *Trunk) anyerror!void {
    return call("kld_loadTrunkAndSetup", .{ io, allocator, model_dir, config, catalog, kv_quant, out_weights, out_xfm });
}
pub fn kldWiredMarginRefusal(buf: []u8) ?[]const u8 {
    return call("kld_wiredMarginRefusal", .{buf});
}
