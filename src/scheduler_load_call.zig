//! Scheduler-state-free C-ABI client for the `cooler_warm_*`, `sampler_*`, `round_cost_*`,
//! and `mtp_policy_*` entrypoints of `scheduler.o` (`sushi_scheduler_*`).
//!
//! Kept free of `scheduler/state.zig` and `model_registry.zig` so `model_load/weights.zig`,
//! `model_load/warmup.zig`, and `model_load/cooler_lifecycle.zig` never pull `scheduler/*`
//! into arch units (such as `dsv41/kld_capture.zig`).
const std = @import("std");
const unit_call = @import("unit_call.zig");
const model_mod = @import("model.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const script_ban = @import("text_chat.zig").script_ban;
const spec_kind = @import("spec_kind.zig");
const trunk = @import("trunk.zig");

const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const Trunk = trunk.Trunk;

pub const Sigs = struct {
    pub const cooler_warm_served = fn (std.Io, std.mem.Allocator, *Trunk, bool, ?*anyopaque) anyerror!void;
    pub const sampler_installSuppressMaskWith = fn (*Trunk, *const Tokenizer, []const u32, script_ban.Script, []const u8) void;
    pub const round_cost_restoreTable = fn (std.mem.Allocator, std.Io, *const ModelConfig, []const u8, *Trunk) void;
    pub const mtp_policy_resolveDepthCap = fn (u32, spec_kind.MtpCostSurface) u32;
    pub const mtp_policy_depthCapFree = fn (u32) u32;
    pub const mtp_policy_warmVerifyCap = fn (*const ModelConfig, u32) u32;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_scheduler_" ++ name, @field(Sigs, name), args);
}

pub fn coolerWarmServed(io: std.Io, allocator: std.mem.Allocator, xfm: *Trunk, mtp_on: bool, aux_head: ?*anyopaque) anyerror!void {
    return call("cooler_warm_served", .{ io, allocator, xfm, mtp_on, aux_head });
}
pub fn samplerInstallSuppressMaskWith(xfm: *Trunk, tok: *const Tokenizer, exempt_ids: []const u32, ban_script: script_ban.Script, ban_source: []const u8) void {
    return call("sampler_installSuppressMaskWith", .{ xfm, tok, exempt_ids, ban_script, ban_source });
}
pub fn roundCostRestoreTable(allocator: std.mem.Allocator, io: std.Io, config: *const ModelConfig, model_dir: []const u8, xfm: *Trunk) void {
    return call("round_cost_restoreTable", .{ allocator, io, config, model_dir, xfm });
}
pub fn mtpPolicyResolveDepthCap(configured: u32, surface: spec_kind.MtpCostSurface) u32 {
    return call("mtp_policy_resolveDepthCap", .{ configured, surface });
}
pub fn mtpPolicyDepthCapFree(configured: u32) u32 {
    return call("mtp_policy_depthCapFree", .{configured});
}
pub fn mtpPolicyWarmVerifyCap(config: *const ModelConfig, depth_cap: u32) u32 {
    return call("mtp_policy_warmVerifyCap", .{ config, depth_cap });
}
