//! Serial decode with a distinct cache per scheduler slot.
const std = @import("std");
const model = @import("mistral5_model.zig");
const Config = @import("../model.zig").ModelConfig;
const sched = @import("../arch/sched.zig");
const Slot = @import("../scheduler.zig").Slot;
const Trunk = @import("../trunk.zig").Trunk;

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?model.Request {
    const c = config.mistral5 orelse return error.Mistral5ConfigMissing;
    return .{
        .spec = @import("mistral5_state.zig").Spec.fromConfig(&c),
        .dim = c.dim,
        .limit = c.max_pos,
        .mtp_enabled = config.stream_mtp_head and c.mtp != null,
    };
}

pub fn checkKvQuant(kv: @import("../kv_quant_config.zig").KVQuantConfig) !void {
    if (!@import("mistral5_flags.zig").storesKv(kv)) return error.Mistral5KvWidthUnsupported;
}

pub fn coolerRows(_: *const Config) sched.CoolerRows {
    return .{ .rows = 1, .why = "serial GDP state updates" };
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = model.of(xfm) catch return null;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse return null else &m.own;
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}
