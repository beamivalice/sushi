//! Architecture hooks for adaptive serving, request variants and snapshot identity.
const std = @import("std");
const ds = @import("dsv41_state.zig");
const Trunk = @import("../trunk.zig").Trunk;
const ModelConfig = @import("../model.zig").ModelConfig;
pub const ablation = @import("../ablation.zig");
pub const snapshots = @import("dsv41_transfer.zig");
pub const follow = @import("dsv41_serving.zig").followLoop;

pub fn enabled(t: *Trunk) bool {
    const m = ds.modelOf(t) orelse return false;
    return m.adaptive_tp;
}

pub fn attachProfiles(t: *Trunk, reg: ?*const ablation.Registry) void {
    if (ds.modelOf(t)) |m| m.profile_registry = reg;
}

pub fn rebind(t: *Trunk, rank: u32, size: u32) !void {
    const m = ds.modelOf(t) orelse return error.UnsupportedModel;
    try @import("dsv41_forward_call.zig").rebindTpMode(m, rank, size);
}

pub fn stampIdentity(config: *ModelConfig, t: *Trunk, quant: @import("../kv_quant_config.zig").KVQuantConfig) void {
    const m = ds.modelOf(t) orelse return;
    if (m.loop != null) return;
    const sha = config.config_sha256 orelse return;
    const Hash = std.crypto.hash.sha2.Sha256;
    var pack = Hash.init(.{});
    pack.update(&sha);
    pack.update(config.model_type);
    pack.update(@tagName(config.expert_layout));
    var settings = Hash.init(.{});
    const c = &m.cfg;
    inline for (.{ c.rope_theta, c.compress_rope_theta, c.yarn_factor, c.yarn_orig, c.beta_fast, c.beta_slow, c.window, @as(u32, @intCast(@backingInt(m.act))), @as(u8, @backingInt(quant.scheme)), quant.bits, quant.group_size, @as(u8, @intFromBool(c.comp_i8)), c.comp_i8_group, @as(u8, @intFromBool(c.comp_i8_keep_fp4_qat)) }) |v| settings.update(std.mem.asBytes(&v));
    config.cache_identity = .{ .pack_identity = pack.finalResult(), .settings_key = settings.finalResult() };
}
