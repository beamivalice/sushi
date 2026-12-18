//! Per-request recurrent state and the target/MTP boundary.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const state = @import("mistral5_state.zig");
const config = @import("mistral5_config.zig");
const schema = @import("mistral5_weights.zig");
const mtp = @import("mistral5_mtp.zig");
const fwd = @import("mistral5_forward.zig");
const media = @import("mistral5_media.zig");
const vision_mod = @import("mistral5_vision.zig");
const Arr = api.Arr;
const Allocator = std.mem.Allocator;
const Mode = enum { last, all, hidden };

const Verify = struct {
    mark: state.Snapshot,
    hidden: Arr,
    ids: [mtp.max_rows]u32 = undefined,
    n: usize,
};

pub const Request = struct {
    spec: state.Spec = .{},
    dim: u32 = 3072,
    cache: state.Cache = .{},
    hidden: Arr = api.none,
    verify: ?Verify = null,
    mtp_enabled: bool = false,
    limit: usize = 0,

    pub fn init(_: Allocator, _: usize) !Request {
        return .{};
    }

    pub fn position(self: *const Request) usize {
        return self.cache.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        const row: u64 = if (self.hidden.ctx != null) api.size(self.hidden) * api.itemsize(self.hidden) else 0;
        return self.cache.residentBytes() + row + if (self.verify != null) self.cache.fixedBytes() + row else 0;
    }

    pub fn reserve(self: *Request, need: usize) !void {
        if (need > self.limit) return error.Mistral5ContextExceeded;
        if (need <= self.cache.capacity) return;
        if (self.verify != null) return error.Mistral5VerifyOpen;
        var next = try state.Cache.init(self.spec, need, self.mtp_enabled);
        errdefer next.deinit();
        if (self.cache.pos != 0) {
            for (self.cache.dsaSlice(), next.dsaSlice(), 0..) |src, dst, i| {
                if (src.kv.ctx == null) continue;
                const committed = self.cache.pos - @as(usize, @intFromBool(i == self.spec.dsa_count));
                if (committed == 0) continue;
                try copyRows(dst.kv, src.kv, committed);
                try copyRows(dst.index, src.index, committed);
            }
            for (next.gdpSlice(), self.cache.gdpSlice()) |*dst, *src| std.mem.swap(@TypeOf(dst.*), dst, src);
            next.pos = self.cache.pos;
        }
        self.cache.deinit();
        self.cache = next;
    }

    fn dropVerify(self: *Request) void {
        if (self.verify) |*v| {
            v.mark.deinit();
            api.free(v.hidden);
            self.verify = null;
        }
    }

    pub fn reset(self: *Request) void {
        self.dropVerify();
        api.free(self.hidden);
        self.hidden = api.none;
        self.cache.reset();
    }

    pub fn deinit(self: *Request) void {
        self.reset();
        self.cache.deinit();
    }

    pub fn beginVerify(self: *Request, ids: []const u32) !void {
        if (self.verify != null) return error.Mistral5VerifyOpen;
        if (ids.len == 0 or ids.len > mtp.max_rows) return error.SpecDecodeUnsupported;
        try self.reserve(self.cache.pos + ids.len);
        var mark = try self.cache.snapshot();
        errdefer mark.deinit();
        self.verify = .{ .mark = mark, .hidden = if (self.hidden.ctx != null) try api.retain(self.hidden) else api.none, .n = ids.len };
        @memcpy(self.verify.?.ids[0..ids.len], ids);
    }

    pub fn abortVerify(self: *Request) void {
        const v = if (self.verify) |*p| p else return;
        self.cache.restore(&v.mark);
        api.free(self.hidden);
        self.hidden = v.hidden;
        self.verify = null;
    }
};

pub fn rows(x: Arr, start: usize, end: usize) !Arr {
    return api.slice(x, &.{ @intCast(start), 0 }, &.{ @intCast(end), api.getShape(x)[1] }, &.{ 1, 1 });
}

pub fn copyRows(dst: Arr, src: Arr, n: usize) !void {
    const from = try rows(src, 0, n);
    defer api.free(from);
    const to = try rows(dst, 0, n);
    defer api.free(to);
    try api.copyInto(to, from);
}

pub fn of(xfm: *trunk.Trunk) !*Model {
    return xfm.arch_state.mistral5.model orelse error.Mistral5ModelMissing;
}

pub const Mistral5Model = Model;
pub const Model = struct {
    allocator: Allocator,
    config: config.Config,
    storage: trunk.Weights,
    weights: schema.ModelWeights,
    s: api.Stream,
    mtp_enabled: bool,
    own: Request,

    pub fn init(a: Allocator, cfg: *const @import("../model.zig").ModelConfig, w: *trunk.Weights, s: api.Stream) !*Model {
        var c = cfg.mistral5 orelse return error.Mistral5ConfigMissing;
        if (!cfg.stream_mtp_head) c.mtp = null;
        const m = try a.create(Model);
        errdefer a.destroy(m);
        var vision_keys: std.ArrayList([]const u8) = .empty;
        defer vision_keys.deinit(a);
        const store = @import("mistral5_store.zig");
        {
            var it = w.map.keyIterator();
            while (it.next()) |k| {
                if (store.isVisionKey(k.*)) try vision_keys.append(a, k.*);
            }
        }
        var remaining = trunk.Weights.init(w.allocator);
        errdefer remaining.deinit();
        try remaining.map.ensureTotalCapacity(@intCast(vision_keys.items.len));
        const bound = try schema.ModelWeights.init(a, &c, w, cfg.has_vision);
        var storage = w.*;
        for (vision_keys.items) |k| {
            if (storage.map.fetchRemove(k)) |kv| {
                remaining.map.putAssumeCapacityNoClobber(kv.key, kv.value);
            }
        }
        m.* = .{
            .allocator = a,
            .config = c,
            .storage = storage,
            .weights = bound,
            .s = s,
            .mtp_enabled = c.mtp != null,
            .own = .{
                .spec = state.Spec.fromConfig(&c),
                .dim = c.dim,
                .limit = c.max_pos,
                .mtp_enabled = c.mtp != null,
            },
        };
        w.* = remaining;
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.own.deinit();
        self.weights.deinit(self.allocator);
        self.storage.deinit();
        self.allocator.destroy(self);
    }

    pub fn request(self: *Model, ctx: *const trunk.ForwardCtx) *Request {
        return ctx.arch_ctx.mistral5.request orelse &self.own;
    }

    pub fn embed(self: *Model, ids: []const u32) !Arr {
        if (ids.len == 0) return error.InvalidMistral5Input;
        for (ids) |id| if (id >= self.config.vocab_size) return error.InvalidMistral5Input;
        const idx = try api.newData(ids.ptr, &.{@intCast(ids.len)}, .uint32);
        defer api.free(idx);
        const e = self.weights.tok_embeddings;
        if (e.mode == .fast8) return @import("../fast8_dense.zig").gatherDequantRows(self.s, e.weight, e.scales, idx);
        return api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(e.weight), api.core_mod.of(idx), 0));
    }

    pub fn lmHead(self: *Model, x: Arr) !Arr {
        const mlp = @import("mistral5_mlp.zig");
        const t = try mlp.rows(x, @intCast(self.config.dim));
        const o = self.weights.output;
        if (o.mode == .fast8) return @import("../fast8_dense.zig").linearF32Out(self.s, x, o.weight, o.scales);
        const vocab: c_int = @intCast(self.config.vocab_size);
        var cfg: api.KernelConfig = .{ .grid = .{ 32 * vocab, t, 1 }, .group = .{ 32, 1, 1 } };
        try cfg.addOutput(&.{ t, vocab }, .float32);
        try cfg.addTemplate("D", .{ .int = @intCast(self.config.dim) });
        try cfg.addTemplate("V", .{ .int = vocab });
        return api.launch1(try mlp.kernel(@import("metallib.zig").head), &.{ x, o.weight }, &cfg);
    }

    /// At target position i, the head consumes (token[i], target_hidden[i-1]).
    fn prime(self: *Model, r: *Request, emb: Arr, h: Arr, n: usize) !void {
        const first: usize = @intFromBool(r.cache.pos == 0);
        if (n > first) {
            const e = try rows(emb, first, n);
            defer api.free(e);
            const prev = if (n > 1) try rows(h, 0, n - 1) else api.none;
            defer api.free(prev);
            const history = if (first != 0) try api.retain(prev) else if (n == 1) try api.retain(r.hidden) else try api.concat(&.{ r.hidden, prev }, 0);
            defer api.free(history);
            const y = try mtp.predict(self, r, r.cache.pos -| 1, e, history);
            api.free(y);
        }
        const last = try rows(h, n - 1, n);
        defer api.free(last);
        const saved = try api.copyOwned(last);
        api.free(r.hidden);
        r.hidden = saved;
    }

    pub fn forward(self: *Model, r: *Request, ids: []const u32, vision: ?media.VisionRows, mode: Mode) !Arr {
        if (r.mtp_enabled != self.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
        try r.reserve(r.cache.pos + ids.len);
        const text_emb = try self.embed(ids);
        defer api.free(text_emb);
        const emb = if (vision) |v| try media.scatter(self.allocator, text_emb, ids, v) else try api.retain(text_emb);
        defer api.free(emb);
        errdefer if (r.verify == null) r.reset();
        const h = try fwd.forward(self, r, emb);
        defer api.free(h);
        if (self.mtp_enabled) try self.prime(r, emb, h, ids.len);
        try r.cache.advance(ids.len);
        const take = if (mode == .all) ids.len else 1;
        const selected = try rows(h, ids.len - take, ids.len);
        defer api.free(selected);
        if (mode == .hidden) return api.copyOwned(selected);
        const logits = try self.lmHead(selected);
        defer api.free(logits);
        return api.reshape(logits, &.{ 1, @intCast(take), @intCast(self.config.vocab_size) });
    }

    pub fn finishVerify(self: *Model, r: *Request, accepted: usize) !void {
        const v = r.verify orelse return error.Mistral5VerifyNotOpen;
        if (accepted >= v.n) return error.SpecDecodeUnsupported;
        if (accepted + 1 == v.n) return r.dropVerify();
        r.abortVerify();
        const h = try self.forward(r, v.ids[0 .. accepted + 1], null, .hidden);
        api.free(h);
    }
};

pub fn forwardTrunk(xfm: *trunk.Trunk, ctx: *trunk.ForwardCtx, ids: Arr) !Arr {
    const m = try of(xfm);
    const r = m.request(ctx);
    const shape = api.getShape(ids);
    if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidMistral5Input;
    const scope = api.enter(m.s);
    defer scope.end();
    if (ctx.cache.step == 0) r.reset();
    if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
    const flat = try api.astype(ids, .uint32);
    defer api.free(flat);
    try api.eval(flat);
    const tokens = try api.hostResult(u32, flat, m.config.vocab_size);
    if (ctx.cache.end_tokens > 0) try r.reserve(@min(r.limit, ctx.cache.end_tokens));
    const vision: ?media.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const out = try m.forward(r, tokens, vision, if (ctx.skip_lm_head) .hidden else .last);
    ctx.cache.step = r.cache.pos;
    if (vision != null) {
        ctx.vision_splice_offset += std.mem.count(u32, tokens, &.{vision_mod.image_id});
    }
    return out;
}

test "mistral5 refuses invalid verify widths and context overflow before allocation" {
    var r: Request = .{ .limit = 4, .mtp_enabled = true };
    defer r.deinit();
    try std.testing.expectError(error.SpecDecodeUnsupported, r.beginVerify(&.{}));
    try std.testing.expectError(error.SpecDecodeUnsupported, r.beginVerify(&.{ 0, 1, 2, 3, 4 }));
    try std.testing.expectError(error.Mistral5ContextExceeded, r.reserve(5));
    try std.testing.expectEqual(0, r.residentBytes());
}
