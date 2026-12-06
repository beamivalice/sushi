//! Dispatches adaptive serving to architectures supporting live mode changes.
const std = @import("std");
const registry = @import("registry.zig");
const Trunk = @import("../trunk.zig").Trunk;
const Config = @import("../model.zig").ModelConfig;
const transfer = @import("../cache_transfer.zig");
const Loaded = @import("../model_registry.zig").LoadedModel;
pub const ablation = @import("../ablation.zig");

pub fn enabled(t: *Trunk) bool {
    switch (t.arch) {
        inline else => |k| return if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.enabled(t) else false,
    }
}

pub fn attachProfiles(t: *Trunk, reg: ?*const ablation.Registry) void {
    switch (t.arch) {
        inline else => |k| if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.attachProfiles(t, reg),
    }
}

pub fn rebind(t: *Trunk, rank: u32, size: u32) !void {
    switch (t.arch) {
        inline else => |k| return if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.rebind(t, rank, size) else error.UnsupportedModel,
    }
}

pub fn follow(t: *Trunk) !void {
    switch (t.arch) {
        inline else => |k| return if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.follow(t) else error.UnsupportedModel,
    }
}

pub fn stampIdentity(c: *Config, t: *Trunk, quant: @import("../kv_quant_config.zig").KVQuantConfig) void {
    switch (t.arch) {
        inline else => |k| if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.stampIdentity(c, t, quant),
    }
}

pub fn served(c: *const Config) ablation.Served {
    const loop_on = c.loop.active or c.loop.planned_active or (!c.loop.probed and c.loop.spec.isRequested());
    const supports = !loop_on and if (registry.ofModelType(c.model_type)) |tag| switch (tag) {
        inline else => |k| @hasDecl(registry.Mod(k), "adaptive"),
    } else false;
    return .{ .hidden = c.hidden_size, .config_sha256 = if (supports and c.config_sha256 != null) std.fmt.bytesToHex(c.config_sha256.?, .lower) else null };
}

pub fn requestAblated(request: anytype) bool {
    const req = if (request.*) |*r| r else return false;
    if (comptime @hasField(@TypeOf(req.*), "member")) switch (req.member) {
        inline else => |*r| if (comptime @hasField(@TypeOf(r.*), "ablation")) return r.ablation != null,
    };
    return false;
}

pub fn stamp(req: anytype, active: ?ablation.Active, session: [32]u8) void {
    if (comptime @hasField(@TypeOf(req.*), "member")) switch (req.member) {
        inline else => |*r| if (comptime @hasField(@TypeOf(r.*), "ablation")) {
            r.ablation = active;
            r.session_tag = session;
        },
    };
}

pub fn capture(lm: *Loaded, a: std.mem.Allocator, session: []const u8, budget: transfer.Budget) !transfer.Snapshot {
    switch (@import("handle.zig").trunk(lm.handle.?).arch) {
        inline else => |k| return if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.snapshots.capture(lm, a, session, budget) else error.UnsupportedModel,
    }
}

pub fn attach(lm: *Loaded, session: []const u8, view: transfer.Decoded, budget: transfer.Budget, reg: ?*const ablation.Registry) !void {
    switch (@import("handle.zig").trunk(lm.handle.?).arch) {
        inline else => |k| return if (comptime @hasDecl(registry.Mod(k), "adaptive")) registry.Mod(k).adaptive.snapshots.attach(lm, session, view, budget, reg) else error.UnsupportedModel,
    }
}
