//! Flash-Next on the offline tools: the names its source checkpoint gives the imatrix, the width of a hidden-capture
//! row, and the state it sets up once a KLD model is loaded.
const std = @import("std");
const qwen4_mtp = @import("qwen4_forward_call.zig");
const qwen4_state = @import("qwen4_state.zig");
const model = @import("../model.zig");
const imatrix = @import("../imatrix.zig");
const kld = @import("../kld.zig");
const trunk_mod = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const imatrix_naming = imatrix.Naming{ .layer_prefix = "model.language_model.layers." };

/// Pre-load setup for `sushi kld` on Flash-Next:
/// - Teacher captures enforce exact FP32 (`SUSHI_ENABLE_TF32=0`, legacy `MLX_ENABLE_TF32`) so FP32 router, norm,
///   and GDN/QSA gate products stay full FP32 on NAX GPUs, refusing either var non-zero or a process that already read TF32 on.
pub fn beforeLoad(_: *model.ModelConfig, opts: kld.Options) !void {
    if (opts.command != .capture) return;
    @import("../tensor/matmul.zig").enforceExactF32ForKld() catch |e| return switch (e) {
        error.KldNeedsTf32Off => error.Qwen4KldNeedsTf32Off,
        error.KldEnvironmentFailed => error.Qwen4KldEnvironmentFailed,
        error.KldTf32AlreadyRead => error.Qwen4KldTf32AlreadyRead,
        else => e,
    };
}

/// Block boundaries precede the final mixer and keep every hyper-connection stream.
pub fn hiddenCaptureWidth(config: *const model.ModelConfig) usize {
    return @as(usize, config.hidden_size) * @max(config.hc_count, 1);
}

pub fn afterLoad(xfm: *trunk_mod.Trunk, config: model.ModelConfig, kv: trunk_mod.KVQuantConfig) !void {
    _ = config;
    try qwen4_mtp.qwen4MtpApplyKvQuant(xfm, kv);
}

/// Switches loop parameters (`depth`, `cd_omega`, `cd_ref`) in place on an already-loaded Qwen4 model
/// so `sushi kld --loop-sweep` chains arms without unloading/reloading weights.
pub fn setLoopArm(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, config: *model.ModelConfig, arm: @import("../loop_spec.zig").SweepArm) !void {
    const loop_spec = @import("../loop_spec.zig");
    const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
    if (arm.exit_cos < loop_spec.default_exit_cos) return error.LaunchFlagUnsupported;
    if (arm.depth < 1 or arm.depth > loop_spec.max_depth) return error.LoopDepth;
    try xfm.resetCache();
    const lp = qwen4_state.ofConst(xfm).loop orelse {
        if (arm.depth == 1 and arm.cd_omega == 0) {
            try qwen4_loop_rt.syncVisitScheduleWith(allocator, xfm, null);
            xfm.config.loop.active = false;
            xfm.config.loop.depth = 1;
            xfm.config.loop.cd_omega = 0;
            xfm.config.loop.cd_ref = .prev;
            config.loop = xfm.config.loop;
            return;
        }
        return error.LoopMissing;
    };
    const prev_depth = lp.depth;
    const prev_omega = lp.cd_omega;
    const prev_ref = lp.cd_ref;
    lp.depth = arm.depth;
    lp.cd_omega = if (arm.depth >= 2) arm.cd_omega else 0;
    lp.cd_ref = arm.cd_ref;
    errdefer {
        lp.depth = prev_depth;
        lp.cd_omega = prev_omega;
        lp.cd_ref = prev_ref;
    }
    try qwen4_loop_rt.syncVisitScheduleWith(allocator, xfm, lp);
    xfm.config.loop.active = lp.isActive();
    xfm.config.loop.depth = lp.depth;
    xfm.config.loop.cd_omega = lp.cd_omega;
    xfm.config.loop.cd_ref = lp.cd_ref;
    config.loop = xfm.config.loop;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "a hidden-capture row is the hidden size times every hyper-connection stream" {
    const config = model.ModelConfig{ .model_type = "qwen4_exp", .hidden_size = 2560, .hc_count = 4 };
    try std.testing.expectEqual(@as(usize, 10240), hiddenCaptureWidth(&config));
    const plain = model.ModelConfig{ .model_type = "qwen4_exp", .hidden_size = 2560 };
    try std.testing.expectEqual(@as(usize, 2560), hiddenCaptureWidth(&plain));
}

test "kld: qwen4_exp capture refuses TF32=1, sets TF32=0 cleanly, refuses already-read TF32, and leaves compare unrestricted" {
    const a = std.testing.allocator;
    const offline = @import("../arch/offline.zig");
    const matmul = @import("../tensor/matmul.zig");
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_canon) |v| {
        _ = setenv("SUSHI_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("SUSHI_ENABLE_TF32");
    };
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_legacy) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    defer {
        matmul.cacheTf32ForTest(null);
        matmul.testPtrs().mlx_tf32_for_test.* = null;
    }

    var config = model.ModelConfig{ .model_type = "qwen4_exp" };
    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    try expectError(error.Qwen4KldNeedsTf32Off, offline.beforeLoad(&config, .{}));
    try offline.beforeLoad(&config, .{ .command = .compare });

    _ = setenv("SUSHI_ENABLE_TF32", "0", 1);
    try expectError(error.Qwen4KldNeedsTf32Off, offline.beforeLoad(&config, .{}));

    _ = unsetenv("MLX_ENABLE_TF32");
    _ = setenv("SUSHI_ENABLE_TF32", "1", 1);
    try expectError(error.Qwen4KldNeedsTf32Off, offline.beforeLoad(&config, .{}));

    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = unsetenv("MLX_ENABLE_TF32");
    matmul.cacheTf32ForTest(true);
    matmul.testPtrs().mlx_tf32_for_test.* = false;
    try offline.beforeLoad(&config, .{ .command = .capture });
    try std.testing.expectEqualStrings("0", std.mem.span(std.c.getenv("SUSHI_ENABLE_TF32").?));
    try std.testing.expect(!(try matmul.gpu()).tf32);
    try std.testing.expect(!matmul.tf32Units());

    // Teacher baseline.json stamps tf32=false once beforeLoad enforces TF32 off.
    const io = std.Io.Threaded.global_single_threaded.io();
    const fixture_mod = @import("../kld_fixture.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try fixture_mod.writeBaseline(a, io, root, .{
        .label = "qwen-teacher",
        .model = "/m",
        .run = "qwen-teacher",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "standard4",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 4,
        .top_k = 10,
        .elapsed_secs = 0.1,
    }, &.{});
    try kld.stampBaselineTf32(a, io, root, kld.captureTf32Enabled());
    {
        const raw = try tmp.dir.readFileAlloc(io, "baseline.json", a, .limited(1 << 20));
        defer a.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(false, parsed.value.object.get("tf32").?.bool);
    }

    if ((try matmul.gpu()).nax) {
        _ = unsetenv("SUSHI_ENABLE_TF32");
        _ = unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.testPtrs().mlx_tf32_for_test.* = true;
        try expectError(error.Qwen4KldTf32AlreadyRead, offline.beforeLoad(&config, .{ .command = .capture }));
    }
}
