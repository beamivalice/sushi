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
    mark_pos: usize,
    gdp_cold: [state.max_gdp]bool = @splat(false),
    hidden: Arr,
    ids: [mtp.max_rows]u32 = undefined,
    n: usize,
    hidden_seq: Arr = api.none,
    gdp_state_seq: [state.max_gdp]Arr = @splat(api.none),
    gdp_hist_seq: [state.max_gdp]Arr = @splat(api.none),
    gdp_count: u16 = 0,
    recorded: bool = false,

    pub fn clearSlot(v: *Verify, slot: usize) void {
        api.free(v.gdp_state_seq[slot]);
        api.free(v.gdp_hist_seq[slot]);
        v.gdp_state_seq[slot] = api.none;
        v.gdp_hist_seq[slot] = api.none;
    }

    fn commitPos(v: *const Verify, accepted: usize) !usize {
        if (accepted >= v.n) return error.SpecDecodeUnsupported;
        return v.mark_pos + accepted + 1;
    }
};

fn bytes(a: Arr) u64 {
    return if (a.ctx != null) api.size(a) * api.itemsize(a) else 0;
}

fn restoreRow(comptime rank: usize, dst: Arr, seq: Arr, checkpoint: usize) !void {
    const shape = api.getShape(dst);
    var start: [rank + 1]c_int = @splat(0);
    start[0] = @intCast(checkpoint);
    var end = start;
    end[0] += 1;
    @memcpy(end[1..], shape);
    const row = try api.slice(seq, &start, &end, &@as([rank + 1]c_int, @splat(1)));
    defer api.free(row);
    const view = try api.reshape(row, shape);
    defer api.free(view);
    try api.copyInto(dst, view);
}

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
        var total = self.cache.residentBytes() + bytes(self.hidden);
        if (self.verify) |*v| {
            total += bytes(v.hidden_seq);
            if (v.hidden.ctx != null and (self.hidden.ctx == null or api.core_mod.storeKey(v.hidden) != api.core_mod.storeKey(self.hidden))) total += bytes(v.hidden);
            for (0..v.gdp_count) |i| total += bytes(v.gdp_state_seq[i]) + bytes(v.gdp_hist_seq[i]);
        }
        return total;
    }

    pub fn reserve(self: *Request, need: usize) !void {
        if (need > self.limit) return error.Mistral5ContextExceeded;
        if (need <= self.cache.capacity) return;
        // Only the initial forward may grow an open round, before any trace runs.
        if (self.verify) |*v| {
            if (need != v.mark_pos + v.n) return error.Mistral5VerifyOpen;
        }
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
            api.free(v.hidden);
            api.free(v.hidden_seq);
            for (0..v.gdp_count) |i| v.clearSlot(i);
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
        if (self.cache.pos + ids.len > self.limit) return error.Mistral5ContextExceeded;
        if (self.spec.gdp_count > state.max_gdp) return error.TensorShape;
        self.verify = .{
            .mark_pos = self.cache.pos,
            .hidden = if (self.hidden.ctx != null) try api.retain(self.hidden) else api.none,
            .n = ids.len,
            .gdp_count = self.spec.gdp_count,
        };
        const v = &self.verify.?;
        for (self.cache.gdp[0..v.gdp_count], 0..) |layer, i|
            v.gdp_cold[i] = self.cache.capacity == 0 or layer.cold;
        @memcpy(v.ids[0..ids.len], ids);
    }

    pub fn abortVerify(self: *Request) void {
        const v = if (self.verify) |*p| p else return;
        for (self.cache.gdp[0..v.gdp_count], 0..) |*layer, i| {
            layer.cold = v.gdp_cold[i];
            if (layer.cold) continue;
            // Convolution may have run even if the recurrent step failed.
            if (v.gdp_hist_seq[i].ctx != null)
                restoreRow(2, layer.hist, v.gdp_hist_seq[i], 0) catch return self.reset();
            if (v.gdp_state_seq[i].ctx != null)
                restoreRow(3, layer.state, v.gdp_state_seq[i], 0) catch return self.reset();
        }
        self.cache.pos = v.mark_pos;
        api.free(self.hidden);
        self.hidden = v.hidden;
        v.hidden = api.none;
        self.dropVerify();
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
        if (r.verify) |*v| {
            if (v.recorded or ids.len != v.n) return error.SpecDecodeUnsupported;
        }
        const h = try fwd.forward(self, r, emb);
        defer api.free(h);
        if (r.verify) |*v| {
            v.hidden_seq = try api.copyOwned(h);
            v.recorded = true;
        }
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
        const v = if (r.verify) |*p| p else return error.Mistral5VerifyNotOpen;
        const pos = try v.commitPos(accepted);
        if (accepted + 1 == v.n) return r.dropVerify();
        if (v.recorded) {
            const row = try rows(v.hidden_seq, accepted, accepted + 1);
            defer api.free(row);
            const saved = try api.copyOwned(row);
            errdefer api.free(saved);
            for (r.cache.gdpSlice(), 0..) |*layer, slot| {
                try restoreRow(3, layer.state, v.gdp_state_seq[slot], accepted + 1);
                try restoreRow(2, layer.hist, v.gdp_hist_seq[slot], accepted + 1);
                layer.cold = false;
            }
            // Both DSA caches are append-only. The next write replaces the rejected suffix.
            r.cache.pos = pos;
            api.free(r.hidden);
            r.hidden = saved;
            return r.dropVerify();
        }
        const ids = v.ids;
        r.abortVerify();
        const h = try self.forward(r, ids[0 .. accepted + 1], null, .hidden);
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
    const prev_pp = @import("../mlx.zig").engine.setPassPhase(.{
        .kind = if (tokens.len > 1) .prefill else .decode,
        .active_slots = 1,
        .total_rows = @intCast(@min(tokens.len, std.math.maxInt(u16))),
    });
    defer _ = @import("../mlx.zig").engine.setPassPhase(prev_pp);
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
    try std.testing.expectError(error.SpecDecodeUnsupported, r.beginVerify(&@as([mtp.max_rows + 1]u32, @splat(0))));
    try std.testing.expectError(error.Mistral5ContextExceeded, r.reserve(5));
    r.limit = 1;
    try std.testing.expectError(error.Mistral5ContextExceeded, r.beginVerify(&.{ 1, 2 }));
    try std.testing.expectEqual(0, r.residentBytes());
}

test "mistral5 verify keeps the seed and exactly the accepted drafts" {
    for (1..mtp.max_rows + 1) |n| {
        var v: Verify = .{ .mark_pos = 17, .hidden = api.none, .n = n };
        try std.testing.expectError(error.SpecDecodeUnsupported, v.commitPos(n));
        try std.testing.expectError(error.SpecDecodeUnsupported, v.commitPos(std.math.maxInt(usize)));
        for (0..n) |accepted| {
            try std.testing.expectEqual(18 + accepted, try v.commitPos(accepted));
        }
    }
}

test "mistral5 GDP trace shapes match Nano and Flash cache rows" {
    try @import("mistral5_gdp_trace.zig").checkTraceShapes();
}

test "mistral5 GDP trace checkpoints equal fresh CPU prefixes" {
    try @import("mistral5_gdp_trace.zig").checkCpuPrefixes();
}

test "mistral5 recorded verify restores GDP and hidden without target weights" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const gdp = @import("mistral5_gdp.zig");
    const g = comptime gdp.Geometry.init(1);
    const ids = [_]u32{ 2, 1, 4, 3, 1, 2, 3 };
    const limit = 3 + 2 * ids.len;
    var r: Request = .{ .limit = limit, .spec = .{ .gdp_count = 1, .gdp_heads = 1, .dsa_count = 0 } };
    defer r.deinit();
    try r.reserve(limit);
    r.cache.pos = 3;
    const baseline = r.residentBytes();
    try r.beginVerify(&ids);
    const v = &r.verify.?;
    const before = r.residentBytes();
    try std.testing.expectEqual(baseline, before);
    var x: [ids.len][g.projected]f32 = undefined;
    for (&x, ids) |*row, id| @memset(row, @as(f32, @floatFromInt(id)) / 4);
    const xf = try api.newData(&x, &.{ ids.len, g.projected }, .float32);
    defer api.free(xf);
    const packed_w = g.projected + g.gate_dim;
    var packed_f: [ids.len][packed_w]f32 = @splat(@splat(0));
    for (&packed_f, &x) |*dst_row, *src_row| @memcpy(dst_row[0..g.projected], src_row);
    const pf = try api.newData(&packed_f, &.{ ids.len, packed_w }, .float32);
    defer api.free(pf);
    const packed_bf = try api.astype(pf, .bfloat16);
    defer api.free(packed_bf);
    const filter: [g.channels][4]f32 = @splat(.{ 0.125, 0.25, 0.5, 1 });
    const wf = try api.newData(&filter, &.{ g.channels, 4 }, .float32);
    defer api.free(wf);
    const conv = try api.astype(wf, .bfloat16);
    defer api.free(conv);
    const zero = try api.zeros(&.{1}, .float32);
    defer api.free(zero);
    const norm = try api.zeros(&.{64}, .bfloat16);
    defer api.free(norm);
    const layer = &r.cache.gdp[0];
    const original = layer.state.ctx;
    const trace = @import("mistral5_gdp_trace.zig");
    const params: gdp.Params = .{
        .conv = conv,
        .a_log = zero,
        .dt_bias = zero,
        .o_norm = norm,
    };
    const y = try trace.applyPackedTrace(layer, packed_bf, params, .{}, &v.gdp_state_seq[0], &v.gdp_hist_seq[0]);
    defer api.free(y);
    v.hidden_seq = try api.copyOwned(xf);
    v.recorded = true;
    try r.cache.advance(ids.len);
    try std.testing.expectEqual(before + (ids.len + 1) * r.cache.fixedBytes() + @sizeOf(@TypeOf(x)), r.residentBytes());

    var cpu: [1][64][128]f32 = @splat(@splat(@splat(0)));
    var hist: [3][g.channels]f32 = @splat(@splat(0));
    var out: [64]f32 = undefined;
    const accepted = ids.len - 2;
    for (x[0 .. accepted + 1]) |*row| {
        gdp.rowCpuFor(1, &cpu, &hist, row, &@splat(0), &filter, .{0}, .{0}, &@splat(0), .{}, &out);
    }
    var m: Model = undefined;
    try m.finishVerify(&r, accepted);
    try std.testing.expect(r.verify == null and !layer.cold and layer.state.ctx == original);
    try std.testing.expectEqual(3 + accepted + 1, r.position());
    try std.testing.expectEqualSlices(f32, &x[accepted], try api.data(f32, r.hidden));
    try std.testing.expectEqualSlices(f32, @as(*const [3 * g.channels]f32, @ptrCast(&hist)), try api.data(f32, layer.hist));
    for (try api.data(f32, layer.state), 0..) |val, i| try std.testing.expectApproxEqAbs(cpu[0][i / 128][i % 128], val, 1e-5);

    const warm_bytes = r.residentBytes();
    const saved_state = (try api.data(f32, layer.state))[0 .. 64 * 128].*;
    try r.beginVerify(&ids);
    try std.testing.expectEqual(warm_bytes, r.residentBytes());
    const warm = &r.verify.?;
    const next = try trace.applyPackedTrace(layer, packed_bf, params, .{}, &warm.gdp_state_seq[0], &warm.gdp_hist_seq[0]);
    defer api.free(next);
    try r.cache.advance(ids.len);
    api.free(r.hidden);
    r.hidden = api.none;
    r.abortVerify();
    try std.testing.expect(r.verify == null and !layer.cold and layer.state.ctx == original);
    try std.testing.expectEqual(3 + accepted + 1, r.position());
    try std.testing.expectEqualSlices(f32, &x[accepted], try api.data(f32, r.hidden));
    try std.testing.expectEqualSlices(f32, &saved_state, try api.data(f32, layer.state));
    try std.testing.expectEqualSlices(f32, @as(*const [3 * g.channels]f32, @ptrCast(&hist)), try api.data(f32, layer.hist));
}

test "mistral5 recorded verify abort handles cold, convolution-only and untouched layers" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    var r: Request = .{ .limit = 2, .spec = .{ .gdp_count = 3, .gdp_heads = 1, .dsa_count = 0 } };
    defer r.deinit();
    try r.beginVerify(&.{ 1, 2 });
    try std.testing.expectEqual(0, r.residentBytes());
    try r.reserve(2);
    r.abortVerify();
    try std.testing.expect(r.cache.gdp[0].cold);
    const layers = r.cache.gdpSlice();
    layers[1].cold = false;
    layers[2].cold = false;
    const untouched = layers[2].state.ctx;
    const state_ctx = layers[1].state.ctx;
    try r.beginVerify(&.{ 1, 2 });
    layers[0].cold = false;
    const ch = comptime @import("mistral5_gdp.zig").Geometry.init(1).channels;
    const history: [3][3 * ch]f32 = .{ @splat(1), @splat(2), @splat(3) };
    r.verify.?.gdp_hist_seq[1] = try api.newData(&history, &.{ 3, 3, ch }, .float32);
    try restoreRow(2, layers[1].hist, r.verify.?.gdp_hist_seq[1], 1);
    r.abortVerify();
    try std.testing.expect(r.verify == null and layers[0].cold);
    try std.testing.expect(!layers[1].cold and layers[1].state.ctx == state_ctx);
    try std.testing.expectEqualSlices(f32, &history[0], try api.data(f32, layers[1].hist));
    try std.testing.expect(!layers[2].cold and layers[2].state.ctx == untouched);
}
