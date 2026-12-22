//! What the offline tools (`sushi kld`, the imatrix capture, the hidden-state capture) ask of an arch.
//! Dispatches via `arch/vtable.zig` (zero `registry.zig`).
const std = @import("std");
const model = @import("../model.zig");
const mlx = @import("../tensor.zig");
const model_handle = @import("../model_handle.zig");
const trunk = @import("../trunk.zig");
const hidden_capture = @import("../hidden_capture.zig");
const imatrix = @import("../imatrix_types.zig");
const kld = @import("../kld_types.zig");
const meta = @import("meta.zig");
const vtable = @import("vtable.zig");
const arch_config = @import("config.zig");

pub fn hiddenCaptureWidth(config: *const model.ModelConfig) usize {
    const tag = arch_config.tagOf(config) orelse return config.hidden_size;
    if (vtable.get(tag).offline.hidden_capture_width) |f| return f(config);
    return config.hidden_size;
}

pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).offline.refuse) |f| try f(config, opts).unwrap();
}

pub fn beforeLoad(config: *model.ModelConfig, opts: kld.Options) !void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).offline.before_load) |f| try f(config, opts).unwrap();
}

pub fn afterUnload(config: *const model.ModelConfig) void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).offline.after_unload) |f| f(config);
}

pub fn tryRun(allocator: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    for (vtable.all()) |vt| {
        if (vt.offline.try_run) |f| {
            if (try f(allocator, io, opts, out).unwrap()) return true;
        }
    }
    return false;
}

pub fn afterLoad(xfm: *trunk.Trunk, config: model.ModelConfig, kv: trunk.KVQuantConfig) !void {
    if (vtable.get(xfm.arch).offline.after_load) |f| try f(xfm.toOpaque(), config, kv).unwrap();
}

pub fn setLoopArm(allocator: std.mem.Allocator, xfm: *trunk.Trunk, config: *model.ModelConfig, arm: @import("../loop_spec.zig").SweepArm) !void {
    if (vtable.get(xfm.arch).offline.set_loop_arm) |f| {
        try f(allocator, xfm.toOpaque(), config, arm).unwrap();
        return;
    }
    return error.LoopSweepUnsupported;
}

pub fn capturePrompt(
    allocator: std.mem.Allocator,
    l: *kld.Loaded,
    ctx: *model_handle.ForwardCtx,
    ids: []const u32,
    writer: *hidden_capture.Writer,
    chunk: usize,
) !?mlx.mlx_array {
    const tag = arch_config.tagOf(&l.config) orelse return null;
    if (vtable.get(tag).offline.capture_prompt_chunks) |f| return try f(allocator, l.toOpaque(), ctx, ids, writer, chunk).unwrap();
    return null;
}

/// The expert-block naming of a model_type the engine arms an imatrix capture for; null when its arch has none.
pub fn imatrixNaming(model_type: []const u8) ?imatrix.Naming {
    const tag = meta.ofModelType(model_type) orelse return null;
    const vt = vtable.getOpt(tag) orelse return null;
    return vt.offline.imatrix_naming;
}

test "a hidden capture row keeps every residual stream the arch carries and defaults to the hidden size" {
    const testing = std.testing;
    const rows = [_]struct { model_type: []const u8, hc: u32, want: usize }{
        .{ .model_type = "qwen4_exp", .hc = 4, .want = 10240 },
        .{ .model_type = "not_a_served_arch", .hc = 4, .want = 2560 },
    };
    for (rows) |r| {
        if (meta.ofModelType(r.model_type) == null and model.isServedArch(r.model_type)) continue;
        const config = model.ModelConfig{ .model_type = r.model_type, .hidden_size = 2560, .hc_count = r.hc };
        try testing.expectEqual(r.want, hiddenCaptureWidth(&config));
    }
}

test "every served architecture prefills a prompt in its serving start width, whatever the box" {
    const testing = std.testing;
    const rows = [_]struct { config: model.ModelConfig, want: usize }{
        .{ .config = .{ .model_type = "qwen4_exp" }, .want = 4096 },
    };
    for (rows) |r| {
        if (meta.ofModelType(r.config.model_type) == null) continue;
        try testing.expectEqual(r.want, r.config.prefillStartWidth());
    }
}

test "an imatrix naming resolves through the arch that claims the model type" {
    const testing = std.testing;
    if (meta.ofModelType("qwen4_exp") != null) {
        try testing.expectEqualStrings("model.language_model.layers.", imatrixNaming("qwen4_exp").?.layer_prefix);
    }
    try testing.expect(imatrixNaming("not_a_served_arch") == null);
}
