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
        .{ .plain_ms = 11.0, .step_ms = 1.2, .draft_ms = 1.6 }
    else
        .{ .plain_ms = 26.0, .step_ms = 3.0, .draft_ms = 2.8 };
}

pub fn stageBlock(_: *const Trunk) u32 {
    return depth;
}

const shortlist = @import("mistral5_shortlist.zig");
const Pick = shortlist.Pick;

pub const Draft = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    conf: []f32,

    pub fn deinit(self: *Draft) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.conf);
    }
};

fn chain(allocator: std.mem.Allocator, session: anytype, pending: u32, limit: usize) !Draft {
    const n: usize = @min(limit, depth);
    const ids = try allocator.alloc(u32, n + 1);
    errdefer allocator.free(ids);
    const conf = try allocator.alloc(f32, n);
    errdefer allocator.free(conf);
    ids[0] = pending;
    for (conf, 0..) |*c, i| {
        const pick = try session.step(ids[i]);
        ids[i + 1] = pick.id;
        c.* = pick.conf;
    }
    return .{ .allocator = allocator, .ids = ids, .conf = conf };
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
    const branches = try fwd.experts(&o, w.moe, shared, routed, &m.config);
    const update = try o.binary(.add, branches.routed, branches.shared);
    return api.retain(try o.rms(try o.binary(.add, residual, update), w.norm, eps));
}

const Session = struct {
    m: *Model,
    req: *Request,
    pos: usize,
    hidden: Arr,

    fn step(self: *Session, id: u32) !Pick {
        const emb = try self.m.embed(&.{id});
        defer api.free(emb);
        const h = try predict(self.m, self.req, self.pos, emb, self.hidden);
        api.free(self.hidden);
        self.hidden = h;
        self.pos += 1;
        return shortlist.pickDraft(self.m, h);
    }
};

/// Drafts only overwrite the uncommitted tail. Target replay replaces those KV rows.
pub fn draft(m: *Model, req: *Request, pending: u32, limit: usize) !Draft {
    if (!m.mtp_enabled or req.cache.pos == 0 or req.hidden.ctx == null) return error.Mistral5MissingHistory;
    try req.reserve(@min(req.limit, req.cache.pos + @min(depth, limit) + 1));
    var session: Session = .{ .m = m, .req = req, .pos = req.cache.pos - 1, .hidden = try api.retain(req.hidden) };
    defer api.free(session.hidden);
    return chain(m.allocator, &session, pending, @min(limit, req.cache.capacity -| (req.cache.pos + 1)));
}

test "mistral5 draft feeds each chosen token and the previous hidden back through one layer" {
    const Probe = struct {
        hidden: u32 = 1,
        fn step(self: *@This(), id: u32) !Pick {
            self.hidden += id;
            return .{ .id = self.hidden + 1, .conf = 0.5 };
        }
    };
    var probe: Probe = .{};
    var d = try chain(std.testing.allocator, &probe, 3, 7);
    defer d.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 10, 20, 40, 80, 160 }, d.ids);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 }, d.conf);
    var short = try chain(std.testing.allocator, &probe, 1, 1);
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
