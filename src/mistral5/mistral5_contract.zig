//! Cooler test hooks for a consolidated Mistral 5 text fixture.
const std = @import("std");
const api = @import("../tensor/api.zig");
const util = @import("../arch/contract_util.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const Trunk = @import("../trunk.zig").Trunk;
const Sampling = @import("../sampler.zig").SamplingParams;
const Allocator = std.mem.Allocator;

pub const fixtures = [_][:0]const u8{"MISTRAL5_TINY"};
pub const openTurn = @import("../test_support.zig").openTurn;
pub const mlx_arm = false;
pub const drafting_rides_rows = true;
pub const reads_out_last_row_only = true;

pub fn prepare(_: Allocator, config: *ModelConfig, _: []const u8) !void {
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return error.MissingMistral5Config;
    config.expert_streaming = false;
    config.stream_mtp_head = c.mtp != null;
}

pub fn prompt(a: Allocator, dir: []const u8) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    d.access(io, "oracle.safetensors", .{}) catch |err| switch (err) {
        error.FileNotFound => {
            const raw = try d.readFileAlloc(io, "params.json", a, .limited(1 << 20));
            defer a.free(raw);
            const parsed = try std.json.parseFromSlice(struct { vocab_size: u32 }, a, raw, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();
            if (parsed.value.vocab_size < 2) return error.InvalidVocabSize;
            const ids = try a.alloc(u32, 32);
            var prng = std.Random.DefaultPrng.init(0x4d35);
            for (ids) |*id| id.* = 1 + prng.random().uintLessThan(u32, parsed.value.vocab_size - 1);
            return ids;
        },
        else => return err,
    };
    return util.oraclePrompt(a, dir, null, 32, 0x4d35, error.Mistral5OracleIds);
}

pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const fwd_call = @import("mistral5_forward_call.zig");
    const model = @import("mistral5_state.zig").ofConst(xfm).model orelse return error.Mistral5ModelMissing;
    return util.weightsMapOutsideRegions(fwd_call.modelStorage(model));
}

pub fn headLoaded(xfm: *Trunk) bool {
    const fwd_call = @import("mistral5_forward_call.zig");
    const model = @import("mistral5_state.zig").ofConst(xfm).model orelse return false;
    return fwd_call.modelMtpEnabled(model);
}

pub fn specTokens(a: Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0 });
}

pub fn specTokensWith(a: Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: Sampling) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, .sweep);
}

pub fn specTokensAt(a: Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: Sampling, depth: u32) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, util.drafterDiagForDepth(depth));
}

fn specRounds(a: Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: Sampling, diag: @import("../drafter_rows.zig").Diag) !std.ArrayList(u32) {
    if (!headLoaded(xfm)) return error.SkipZigTest;
    return util.collectSpecTokens(a, xfm, ids, n, sampling, .{ .drafter_enabled = true }, diag, @import("mistral5_drafter.zig").nextDrafterRound);
}

fn argmaxRows(xfm: *Trunk, logits: api.Arr, into: []u32) !void {
    const mlx = @import("../tensor.zig");
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, xfm.outStream()));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const shape = [_]c_int{-1};
    try mlx.check(mlx.mlx_reshape(&flat, am, &shape, 1, xfm.outStream()));
    var as32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as32);
    try mlx.check(mlx.mlx_astype(&as32, flat, .int32, xfm.outStream()));
    try mlx.check(mlx.mlx_array_eval(as32));
    const all = (mlx.mlx_array_data_int32(as32) orelse return error.InvalidMistral5Input)[0..mlx.mlx_array_size(as32)];
    for (all[all.len - into.len ..], into) |v, *o| o.* = @intCast(v);
}

fn forwardIds(xfm: *Trunk, ctx: *@import("../trunk.zig").ForwardCtx, p: []const u32) !api.Arr {
    const mlx = @import("../tensor.zig");
    const ids = try std.heap.page_allocator.alloc(i32, p.len);
    defer std.heap.page_allocator.free(ids);
    for (p, ids) |t, *o| o.* = @intCast(t);
    const shape = [_]c_int{ 1, @intCast(p.len) };
    const host = mlx.engine.enter(xfm.outStream());
    const arr = mlx.newData(ids.ptr, &shape, .int32) catch |e| {
        host.end();
        return e;
    };
    host.end();
    defer _ = mlx.mlx_array_free(arr);
    return xfm.forwardWith(ctx, arr);
}

pub fn greedyRows(a: Allocator, xfm: *Trunk, prompts: []const []const u32, n: u32) ![]std.ArrayList(u32) {
    const trunk_mod = @import("../trunk.zig");
    const fwd_call = @import("mistral5_forward_call.zig");
    const sched = @import("mistral5_sched.zig");
    const m = try fwd_call.of(xfm);
    const k = prompts.len;
    const reqs = try a.alloc(fwd_call.Request, k);
    var reqs_made: usize = 0;
    defer {
        for (reqs[0..reqs_made]) |*r| r.deinit();
        a.free(reqs);
    }
    const caches = try a.alloc(trunk_mod.KVCache, k);
    var caches_made: usize = 0;
    defer {
        for (caches[0..caches_made]) |*c| c.deinit();
        a.free(caches);
    }
    const out = try a.alloc(std.ArrayList(u32), k);
    for (out) |*o| o.* = .empty;
    errdefer {
        for (out) |*o| o.deinit(a);
        a.free(out);
    }
    const next = try a.alloc(u32, k);
    defer a.free(next);
    const req_ptrs = try a.alloc(*fwd_call.Request, k);
    defer a.free(req_ptrs);

    for (prompts, 0..) |p, i| {
        reqs[i] = (try sched.initRequest(a, &xfm.config)) orelse return error.Mistral5ConfigMissing;
        reqs_made += 1;
        req_ptrs[i] = &reqs[i];
        caches[i] = try trunk_mod.KVCache.init(a, 0);
        caches_made += 1;
        var ctx = xfm.defaultCtx();
        ctx.cache = &caches[i];
        @import("mistral5_state.zig").ctxOf(&ctx).request = &reqs[i];
        if (p.len > 1) {
            ctx.skip_lm_head = true;
            api.free(try forwardIds(xfm, &ctx, p[0 .. p.len - 1]));
            ctx.skip_lm_head = false;
        }
        const logits = try forwardIds(xfm, &ctx, p[p.len - 1 ..]);
        defer api.free(logits);
        try argmaxRows(xfm, logits, next[i .. i + 1]);
        try out[i].append(a, next[i]);
    }
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    var step: u32 = 1;
    while (step < n) : (step += 1) {
        const joined = try fwd_call.modelJoinPlain(m, req_ptrs, next, false);
        defer api.free(joined);
        try argmaxRows(xfm, joined, next);
        for (out, next) |*o, t| try o.append(a, t);
    }
    return out;
}

/// Only the written prefix is deterministic. A cold GDP layer has no readable history.
pub fn stateRead(a: Allocator, m: anytype, r: anytype) !std.ArrayList(api.Arr) {
    const fwd_call = @import("mistral5_forward_call.zig");
    const s: api.Stream = if (@TypeOf(m) == *fwd_call.ModelOpaque or @TypeOf(m) == *const fwd_call.ModelOpaque) fwd_call.modelStream(m) else m.s;
    var out: std.ArrayList(api.Arr) = .empty;
    errdefer util.freeArrayList(a, &out);
    for (r.cache.gdpConst()) |*layer| {
        if (layer.cold) continue;
        try util.appendContiguous(a, &out, layer.state, s);
        try util.appendContiguous(a, &out, layer.hist, s);
    }
    const pos = r.cache.pos;
    if (pos != 0) {
        const dsa_n: usize = r.spec.dsa_count;
        for (r.cache.dsaConst(), 0..) |*slot, i| {
            if (slot.kv.ctx == null) continue;
            const n = if (i == dsa_n) pos -| 1 else pos;
            if (n == 0) continue;
            for ([_]api.Arr{ slot.kv, slot.index }) |buf| {
                const view = try api.slice(buf, &.{ 0, 0 }, &.{ @intCast(n), api.getShape(buf)[1] }, &.{ 1, 1 });
                defer api.free(view);
                try util.appendContiguous(a, &out, view, s);
            }
        }
    }
    if (r.hidden.ctx != null) try util.appendContiguous(a, &out, r.hidden, s);
    return out;
}
