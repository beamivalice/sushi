//! One Megatron head reused at successive positions. The target owns both vocabulary matrices.
const std = @import("std");
const fwd = @import("mistral5_forward.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const Arr = api.Arr;
const Model = @import("mistral5_model.zig").Model;
const Request = @import("mistral5_model.zig").Request;
const Trunk = @import("../trunk.zig").Trunk;
const kind = @import("../spec_kind.zig");
pub const kinds = [_]kind.Kind{.mtp};
pub const head_kind: kind.Kind = .mtp;
pub const uses_drafter_rounds = true;
pub const Head = *Trunk;
pub const checkpoint_depth = 3;
pub const depth = 6;
pub const max_rows = depth + 1;

pub fn headOf(xfm: *Trunk, enabled: bool, _: ?*anyopaque) ?Head {
    if (!enabled) return null;
    const model = xfm.arch_state.mistral5.model orelse return null;
    return if (model.mtp_enabled) xfm else null;
}

pub const diag_env = "SUSHI_MISTRAL5_MTP_ROWS";
pub fn drafterDiag() @import("../drafter_rows.zig").Diag {
    const value = std.c.getenv(diag_env) orelse return .off;
    return @import("../drafter_rows.zig").parseDiag(std.mem.span(value), max_rows);
}

pub fn soloCostPriors(xfm: *const Trunk) ?@import("../drafter_rows.zig").CostPriors {
    return if (xfm.config.hidden_size <= 4096)
        .{ .plain_ms = 9.0, .step_ms = 0.9, .draft_ms = 1.2 }
    else
        .{ .plain_ms = 23.6, .step_ms = 2.8, .draft_ms = 2.0 };
}

pub fn stageBlock(_: *const Trunk) u32 {
    return depth;
}

const shortlist = @import("mistral5_shortlist.zig");
const Pick = shortlist.Pick;
const sampler = @import("../sampler.zig");
const spec = @import("../spec_commit.zig");
pub const early_stop_cum_p: f32 = 0.22;

const Sample = struct {
    sampling: sampler.SamplingParams,
    suppress: ?[]const bool,
    root: u64,
    base: u64,

    fn pick(self: *const Sample, allocator: std.mem.Allocator, row: []const f32, i: usize) !Pick {
        var q = try spec.FilteredRow.init(allocator, row, self.suppress, self.sampling);
        defer q.deinit(allocator);
        const u = spec.drawUniform(self.root, self.base +% i, spec.DRAFT_DRAW_SALT);
        const id = q.sample(row, self.suppress, u);
        const p = std.math.clamp(q.probOf(row, self.suppress, id), 1e-12, 1 - 1e-12);
        return .{ .id = id, .conf = @floatCast(std.math.clamp(@log(p / (1 - p)), -12, 12)) };
    }
};

pub const Draft = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    conf: []f32,
    logits: []f32 = &.{},

    pub fn deinit(self: *Draft) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.conf);
        self.allocator.free(self.logits);
    }
};

fn chain(allocator: std.mem.Allocator, session: anytype, pending: u32, limit: usize, vocab: usize, early_stop: bool) !Draft {
    const n: usize = @min(limit, depth);
    var ids: [max_rows]u32 = undefined;
    var conf: [depth]f32 = undefined;
    var logits = try allocator.alloc(f32, n * vocab);
    errdefer allocator.free(logits);
    ids[0] = pending;
    var cum_p: f32 = 1;
    var k: usize = 0;
    for (0..n) |i| {
        const pick = try session.step(ids[i], logits[i * vocab ..][0..vocab], i);
        k = i + 1;
        ids[k] = pick.id;
        conf[i] = pick.conf;
        if (early_stop and k < n) {
            const p = 1 / (1 + @exp(-pick.conf));
            cum_p *= p;
            if (cum_p < early_stop_cum_p or (i >= 1 and p < 0.30)) break;
        }
    }
    if (k < n and vocab != 0) logits = try allocator.realloc(logits, k * vocab);
    const tokens = try allocator.dupe(u32, ids[0 .. k + 1]);
    errdefer allocator.free(tokens);
    return .{ .allocator = allocator, .ids = tokens, .conf = try allocator.dupe(f32, conf[0..k]), .logits = logits };
}

/// When `shortcut_moe_pre_norm` is present (Nano), the routed branch reads the pre-attention projection;
/// otherwise (Flash) both branches read post-attention `ffn_norm(residual)` per `mtp.py`.
pub fn predict(m: *Model, req: *Request, pos: usize, embedding: Arr, hidden: Arr) !Arr {
    const w = &m.weights.mtp.?;
    const head_cfg = m.config.mtp.?;
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    const eps = m.config.norm_eps;
    const e = try o.rms(embedding, w.norm_e, eps);
    const h = try o.rms(hidden, w.norm_h, eps);
    const x = try fwd.linear(&o, try o.concat(&.{ e, h }, 1), w.linear);
    const attn_in = try o.rms(x, w.attention_norm, eps);
    const attn = try fwd.attention(&o, req, m.config.num_dsa_blocks, pos, attn_in, w.attention, head_cfg.dsa);
    const residual = try o.binary(.add, x, attn);
    const shared = try o.rms(residual, w.ffn_norm, eps);
    const routed = if (w.moe.shortcut_moe_pre_norm) |pre| try o.rms(x, pre, eps) else shared;
    const branches = try fwd.experts(&o, w.moe, shared, routed, &m.config, null);
    const update = try o.binary(.add, branches.routed, branches.shared);
    return api.retain(try o.rms(try o.binary(.add, residual, update), w.norm, eps));
}

const Session = struct {
    m: *Model,
    req: *Request,
    pos: usize,
    hidden: Arr,
    sample: ?Sample,

    fn step(self: *Session, id: u32, row: []f32, i: usize) !Pick {
        const emb = try self.m.embed(&.{id});
        defer api.free(emb);
        const h = try predict(self.m, self.req, self.pos, emb, self.hidden);
        api.free(self.hidden);
        self.hidden = h;
        self.pos += 1;
        if (self.sample) |sample| {
            const scores = try self.m.lmHead(h);
            defer api.free(scores);
            @memcpy(row, try api.hostResult(f32, scores, null));
            return sample.pick(self.m.allocator, row, i);
        }
        return shortlist.pickDraft(self.m, h);
    }
};

/// Drafts only overwrite the uncommitted tail. Target replay replaces those KV rows.
pub fn draft(m: *Model, req: *Request, pending: u32, limit: usize) !Draft {
    return run(m, req, pending, limit, null);
}

pub fn stochasticDraftEnabled() bool {
    return true;
}

pub fn draftSampled(m: *Model, req: *Request, pending: u32, limit: usize, sampling: sampler.SamplingParams, round_root: u64, draw_base: u64) !Draft {
    if (!spec.stochasticSpecEligible(sampling)) return draft(m, req, pending, limit);
    return run(m, req, pending, limit, .{
        .sampling = sampling,
        .suppress = if (sampling.suppress_mask) |mask| try api.hostResult(bool, mask, null) else null,
        .root = round_root,
        .base = draw_base,
    });
}

fn run(m: *Model, req: *Request, pending: u32, limit: usize, sample: ?Sample) !Draft {
    if (!m.mtp_enabled or req.cache.pos == 0 or req.hidden.ctx == null) return error.Mistral5MissingHistory;
    try req.reserve(@min(req.limit, req.cache.pos + @min(depth, limit) + 1));
    var session: Session = .{ .m = m, .req = req, .pos = req.cache.pos - 1, .hidden = try api.retain(req.hidden), .sample = sample };
    defer api.free(session.hidden);
    const cap = @min(limit, req.cache.capacity -| (req.cache.pos + 1));
    const early_stop = switch (drafterDiag()) {
        .rows, .sweep => false,
        .off, .log => true,
    };
    return chain(m.allocator, &session, pending, cap, if (sample != null) m.config.vocab_size else 0, early_stop);
}

test "mistral5 draft feeds each chosen token and the previous hidden back through one layer" {
    const Probe = struct {
        hidden: u32 = 1,
        fn step(self: *@This(), id: u32, _: []f32, _: usize) !Pick {
            self.hidden += id;
            return .{ .id = self.hidden + 1, .conf = 0.5 };
        }
    };
    var probe: Probe = .{};
    var d = try chain(std.testing.allocator, &probe, 3, 7, 0, false);
    defer d.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 10, 20, 40, 80, 160 }, d.ids);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 }, d.conf);
    var short = try chain(std.testing.allocator, &probe, 1, 1, 0, true);
    defer short.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 1, 161 }, short.ids);
}

test "mistral5 draft shortlist reranks strided buckets and reuses model storage" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    try shortlist.checkGpu();
}

test "mistral5 draft coarse2 signed thresholds and little-endian packing" {
    try shortlist.checkPacking();
}

test "mistral5 draft confidence uses the selected support and lowest token on ties" {
    try shortlist.checkConfidence();
}

test "mistral5 draft Gaussian 4096 x 3072 coarse2 bucket recall exceeds 99 percent" {
    try shortlist.checkRecall();
}

test "mistral5 draft chain stops on cumulative confidence and preserves confident depth" {
    const Probe = struct {
        p: f32,
        first: ?f32 = null,
        calls: usize = 0,
        fn step(self: *@This(), id: u32, _: []f32, _: usize) !Pick {
            self.calls += 1;
            const p = if (self.calls == 1) self.first orelse self.p else self.p;
            return .{ .id = id + 1, .conf = @log(p / (1 - p)) };
        }
    };
    for ([_]f32{ 0.90, 0.55, 0.45, 0.25, 0.20 }, [_]usize{ 6, 3, 2, 2, 1 }) |p, k| {
        var probe: Probe = .{ .p = p };
        var d = try chain(std.testing.allocator, &probe, 7, depth, 0, true);
        defer d.deinit();
        try std.testing.expectEqual(k, probe.calls);
        try std.testing.expectEqual(k, d.conf.len);
        try std.testing.expectEqual(k + 1, d.ids.len);
        try std.testing.expectEqual(7 + k, d.ids[k]);
    }
    var weak: Probe = .{ .first = 0.95, .p = 0.28 };
    var d = try chain(std.testing.allocator, &weak, 7, depth, 0, true);
    defer d.deinit();
    try std.testing.expectEqual(2, weak.calls);
}

test "mistral5 draft chain keeps sampled rows paired through a stop and forced width" {
    const Probe = struct {
        sample: Sample,
        fn step(self: *@This(), id: u32, row: []f32, i: usize) !Pick {
            @memset(row, 0);
            row[3] = @floatFromInt(id + 10);
            return self.sample.pick(std.testing.allocator, row, i);
        }
    };
    var probe: Probe = .{ .sample = .{
        .sampling = .{ .temperature = 0.8 },
        .suppress = &.{ false, false, false, true },
        .root = 91,
        .base = 17,
    } };
    for ([_]bool{ true, false }, [_]usize{ 2, 6 }) |stop, k| {
        var d = try chain(std.testing.allocator, &probe, 7, depth, 4, stop);
        defer d.deinit();
        try std.testing.expectEqual(k * 4, d.logits.len);
        try std.testing.expectEqual(k + 1, d.ids.len);
        for (0..k) |i| {
            const row = d.logits[i * 4 ..][0..4];
            try std.testing.expectEqual(@as(f32, @floatFromInt(d.ids[i] + 10)), row[3]);
            try std.testing.expectEqual(try spec.sampleFromLogits(std.testing.allocator, row, probe.sample.suppress, probe.sample.sampling, 91, 17 + i), d.ids[i + 1]);
            try std.testing.expectApproxEqAbs(-@log(@as(f32, 2)), d.conf[i], 1e-6);
        }
    }
}

test "mistral5 draft solo priors split at Nano width" {
    const Priors = @import("../drafter_rows.zig").CostPriors;
    var xfm: Trunk = undefined;
    xfm.config = .{ .hidden_size = 4096 };
    try std.testing.expectEqual(Priors{ .plain_ms = 9.0, .step_ms = 0.9, .draft_ms = 1.2 }, soloCostPriors(&xfm).?);
    xfm.config.hidden_size = 4097;
    try std.testing.expectEqual(Priors{ .plain_ms = 23.6, .step_ms = 2.8, .draft_ms = 2.0 }, soloCostPriors(&xfm).?);
}
