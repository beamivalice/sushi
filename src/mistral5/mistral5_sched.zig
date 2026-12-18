//! Joined plain decode with per-slot GDP and DSA caches. Solo slots can draft.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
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

pub const row_cap_override: sched.RowCapOverride = .{
    .rows = model.max_batch,
    .why = "Mistral 5 batched decode joins up to 16 concurrent slots",
};
pub const joined_rows_min = 2;

pub fn coolerRows(config: *const Config) sched.CoolerRows {
    return sched.joinedCoolerRows(.{
        .expert_resident = !@import("mistral5_load.zig").isStreamingActive(config),
        .experts = if (config.mistral5) |*c| c.moe.num_experts else 0,
        .top_k = if (config.mistral5) |*c| c.moe.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = true,
        .override = row_cap_override,
        .streamed_why = "expert cache too small for joined decode",
        .mlx_why = "Mistral 5 requires Cooler",
    });
}

pub fn batches(config: *const Config) bool {
    return coolerRows(config).rows > 1;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return batches(&xfm.config) and (model.of(xfm) catch null) != null;
}

pub fn rowCap(config: *const Config) ?usize {
    const n = coolerRows(config).rows;
    return if (n > 1) n else null;
}

pub fn padsBatch(_: *const Config) bool {
    return false;
}

pub fn tickClass(slot: *const Slot) sched.TickClass {
    const config = slot.model.config orelse return .none;
    if (slot.state != .decoding or !slot.enable_mtp or !batches(config)) return .none;
    // The spec bucket precedes the regular sampling guards.
    if (slot.sampling.constraint != null or @import("../sampler.zig").penaltyActive(slot.sampling) or slot.top_logprobs != null) return .none;
    if (slot.sampling.call_force) |cf| if (cf.pending()) return .none;
    return .rows_company;
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = model.of(xfm) catch return false;
    const r = m.request(ctx);
    return r.verify == null and r.cache.pos > 0 and r.cache.pos == ctx.cache.step;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (ctxs.len == 0 or ctxs.len > coolerRows(&xfm.config).rows) return null;
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = false };
}

pub fn batchedForward(
    _: *@import("../scheduler.zig").Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    _: []const u32,
    _: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    if (hidden_rows) |out| out.* = null;
    const n = ctxs.len;
    if (n != batch.len or n != next_tokens.len or n == 0 or n > model.max_batch) return error.InvalidMistral5Input;
    const m = try model.of(xfm);
    const scope = api.enter(m.s);
    defer scope.end();
    const prev = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = @intCast(n), .total_rows = @intCast(n) });
    defer _ = mlx.engine.setPassPhase(prev);
    var reqs: [model.max_batch]*model.Request = undefined;
    for (ctxs, 0..) |ctx, i| reqs[i] = m.request(ctx);
    const joined = try m.forwardBatch(reqs[0..n], next_tokens);
    defer api.free(joined);
    for (ctxs, 0..) |ctx, i| ctx.cache.step = reqs[i].cache.pos;
    const shaped = try api.reshape(joined, &.{ @intCast(n), 1, @intCast(m.config.vocab_size) });
    defer api.free(shaped);
    return Trunk.sliceBatchRows(allocator, m.s, shaped, n);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = model.of(xfm) catch return null;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse return null else &m.own;
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}

test "mistral5 joined decode resident and streamed row limits" {
    const fixtures = @import("mistral5_fixtures.zig");
    for ([_][]const u8{ fixtures.config, fixtures.flash_config }, [_][]const u8{ "mistral5", "mistral_large5" }) |json, name| {
        const c = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, json);
        var config: Config = .{ .model_type = name, .mistral5 = c };
        try std.testing.expect(sched.batches(&config));
        try std.testing.expectEqual(16, sched.rowCap(&config).?);
        try std.testing.expect(!sched.facts(&config).pads_batch);
        try std.testing.expectEqual(16, coolerRows(&config).rows);
        config.expert_streaming = true;
        config.expert_cache_slots = 2;
        try std.testing.expectEqual(1, coolerRows(&config).rows);
        config.expert_cache_slots = 128;
        try std.testing.expectEqual(sched.streamedRowsCap(c.moe.num_experts, c.moe.top_k, 128, 16), coolerRows(&config).rows);
        config.expert_resident = true;
        try std.testing.expectEqual(16, coolerRows(&config).rows);
    }
}

test "mistral5 joined decode eligibility and per-slot cache positions" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5", .mistral5 = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config) };
    defer xfm.config.mistral5.?.deinit(std.testing.allocator);
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    slot.ctx.cache = &slot.cache;
    var r: model.Request = .{ .limit = 32 };
    slot.ctx.arch_ctx.mistral5.request = &r;
    const group = [_]*ForwardCtx{&slot.ctx};
    try std.testing.expect(!modelBatches(&xfm));
    try std.testing.expect(batchArm(&xfm, &group) == null);
    var m: model.Model = undefined;
    xfm.arch_state.mistral5.model = &m;
    for ([_]bool{ false, true }) |stream| {
        xfm.config.expert_streaming = stream;
        xfm.config.expert_cache_slots = 128;
        try std.testing.expect(modelBatches(&xfm));
        try std.testing.expect(!padsBatch(&xfm.config));
        try std.testing.expectEqual(coolerRows(&xfm.config).rows, rowCap(&xfm.config).?);
        slot.state = .decoding;
        slot.enable_mtp = false;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        slot.enable_mtp = true;
        try std.testing.expectEqual(sched.TickClass.rows_company, sched.tickClass(&slot));
        const policy = @import("../sched_policy.zig");
        try std.testing.expectEqual(policy.TickBucket.rows, policy.bucketOf(.spec_active, tickClass(&slot), .{}));
        try std.testing.expectEqual(policy.TickBucket.batch, policy.bucketOf(.ok, .none, .{}));
        slot.sampling.presence_penalty = 1;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        slot.sampling.presence_penalty = 0;
        slot.state = .finished;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        r.cache.pos = 0;
        slot.cache.step = 0;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.cache.pos = 5;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        slot.cache.step = 5;
        const arm = batchArm(&xfm, &group).?;
        try std.testing.expect(!arm.moe_positions and !arm.advances_offset);
        try r.beginVerify(&.{1});
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.abortVerify();
    }
    xfm.config.expert_cache_slots = 2;
    slot.state = .decoding;
    try std.testing.expect(!batches(&xfm.config) and rowCap(&xfm.config) == null);
    try std.testing.expect(batchArm(&xfm, &.{}) == null);
    try std.testing.expect(batchArm(&xfm, &.{ &slot.ctx, &slot.ctx }) == null);
    try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
}
