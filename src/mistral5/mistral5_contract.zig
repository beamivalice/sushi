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
pub const reads_out_last_row_only = true;

pub fn prepare(_: Allocator, config: *ModelConfig, _: []const u8) !void {
    const c = config.mistral5 orelse return error.MissingMistral5Config;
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
    const model = xfm.arch_state.mistral5.model orelse return error.Mistral5ModelMissing;
    return util.weightsMapOutsideRegions(&model.storage);
}

pub fn headLoaded(xfm: *Trunk) bool {
    const model = xfm.arch_state.mistral5.model orelse return false;
    return model.mtp_enabled;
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

/// Only the written prefix is deterministic. A cold GDP layer has no readable history.
pub fn stateRead(a: Allocator, m: anytype, r: anytype) !std.ArrayList(api.Arr) {
    var out: std.ArrayList(api.Arr) = .empty;
    errdefer util.freeArrayList(a, &out);
    for (r.cache.gdpConst()) |*layer| {
        if (layer.cold) continue;
        try util.appendContiguous(a, &out, layer.state, m.s);
        try util.appendContiguous(a, &out, layer.hist, m.s);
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
                try util.appendContiguous(a, &out, view, m.s);
            }
        }
    }
    if (r.hidden.ctx != null) try util.appendContiguous(a, &out, r.hidden, m.s);
    return out;
}
