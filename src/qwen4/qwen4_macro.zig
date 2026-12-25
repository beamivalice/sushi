//! Layer-major grouped prefill for single-GPU streamed Qwen4 loads: `K` chunks of the load's own width pass each
//! layer together, so the layer's routed experts are read from the SSD once per group instead of once per chunk.
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const core = @import("../tensor/core.zig");
const bills_policy = @import("../billing/policy.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const moe_stream_compute = @import("../moe_stream_compute.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_moe = @import("../trunk_moe.zig");
const tp = @import("../tp_types.zig");
const gdn_decode = @import("gdn_decode.zig");
const qwen4_attn = @import("qwen4_attn_call.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_store = @import("qwen4_store.zig");

const log = @import("../log.zig");
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const Arr = mlx.mlx_array;
const none: Arr = .{ .ctx = null };

/// Chunks one group holds. Each keeps about 100 MB of hidden state at 2,048 rows, billed against the expert cache.
pub const MAX_CHUNKS = 4;

const HEADROOM_MARGIN: u64 = 256 << 20;

pub fn eligible(self: *const Trunk, ctx: *const ForwardCtx) bool {
    if (tp.on()) return false;
    const eng = self.expert_stream orelse return false;
    const st = qwen4_state.ofConst(self);
    if (st.plans == null or st.kv_offload != null or qwen4_common.shared().qwen4_trace != null) return false;
    if (eng.plan.resident or eng.geometry.drop != null or self.imatrix != null) return false;
    if (self.config.expert_layout != .trellis_k4 or st.loop != null) return false;
    if (ctx.vision_embeddings != null or qwen4_state.ctxOfConst(ctx).mrope() != null) return false;
    if (ctx.batch_slots != null or ctx.capture_layers != null or ctx.capture_ssm_seq) return false;
    if (@as(u16, @bitCast(qwen4_common.qwen4Standin())) != 0) return false;
    for (self.moe_layers orelse return false) |*lw| if (lw.mlp != .moe) return false;
    return true;
}

/// The widest group whose buffers (one spare stream, `per_chunk` each) leave the margin free in `avail`.
fn chunksWithin(avail: u64, stream: u64, per_chunk: u64) usize {
    var k: usize = MAX_CHUNKS;
    while (k > 1 and stream + k * per_chunk + HEADROOM_MARGIN > avail) k -= 1;
    return k;
}

pub fn chunkMaxFor(self: *const Trunk, ctx: *const ForwardCtx, base_step: usize) usize {
    if (base_step < 512 or !eligible(self, ctx)) return base_step;
    if (qwen4_state.ofConst(self).plans.?.region_rows != base_step) return base_step;
    const cfg = &self.config;
    const row = 2 * @as(u64, cfg.hidden_size);
    const stream = base_step * row * cfg.hc_count;
    const per_chunk = stream + base_step * (row + 2 * cfg.hc_count + 6 * cfg.num_experts_per_tok);
    var avail = bills_policy.headroomNow(cfg, 0).bound();
    if (cfg.static_ledger) |l| {
        const snap = l.snapshot();
        if (snap.budget > 0) avail = @min(avail, snap.budget -| snap.committed);
    }
    return base_step * chunksWithin(avail, stream, per_chunk);
}

const Chunk = struct {
    off: usize,
    rows: c_int,
    gen: u64,
    h: ?Arr = null,
    mixed: ?Arr = null,
    inj: ?Arr = null,
    ids: ?Arr = null,
    scores: ?Arr = null,

    fn deinit(self: *Chunk) void {
        inline for (.{ &self.h, &self.mixed, &self.inj, &self.ids, &self.scores }) |slot| {
            if (slot.*) |a| _ = mlx.mlx_array_free(a);
            slot.* = null;
        }
    }
};

fn freeAll(arrs: []Arr) void {
    for (arrs) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = none;
    }
}

fn ring(n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Arr {
    return (try mlx_pages.ringBuffer(&.{ @intCast(n), 1 }, dt, s)).array;
}

fn store(slot: *?Arr, value: Arr, s: mlx.mlx_stream) !Arr {
    return fixed_ring.storeFixed(slot, value, @intCast(mlx.mlx_array_size(value)), s);
}

fn evalAll(arrs: []const Arr, entry: ?*trunk_mod.SSMCacheEntry, kv: ?*const trunk_mod.KVCache, li: usize) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrs) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
    if (entry) |e| if (e.initialized) trunk_mod.ssm_cache.appendEvalArrays(vec, e);
    if (kv) |c| if (li < c.entries.len and c.entries[li].initialized) {
        _ = mlx.mlx_vector_array_append_value(vec, c.entries[li].keys.array);
        _ = mlx.mlx_vector_array_append_value(vec, c.entries[li].values.array);
    };
    try mlx.check(mlx.mlx_eval(vec));
}

fn idsOf(self: *Trunk, ids: []const i32) !Arr {
    return (try qwen4_plan.idsInput(self, ids)) orelse try mlx.newData(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, .int32);
}

/// Runs `ids` (more rows than the wide region holds) as one group. No logits: every row is a prefill row.
pub fn forward(self: *Trunk, ctx: *ForwardCtx, ids: []const i32) !void {
    const gpa = self.allocator;
    const s = self.s;
    const cfg = &self.config;
    const ml = self.moe_layers.?;
    const engine = self.expert_stream.?;
    const entries = ctx.ssm_entries orelse return error.MissingSsmEntries;
    const width: usize = @intCast(qwen4_state.ofConst(self).plans.?.region_rows);
    const start = ctx.moe_seq_offset.*;
    errdefer ctx.moe_seq_offset.* = start;
    const n = (ids.len + width - 1) / width;
    if (n < 2 or n > MAX_CHUNKS) return error.TensorShape;
    const hc: c_int = @intCast(cfg.hc_count);
    const dim: c_int = @intCast(cfg.hidden_size);
    const top_k: usize = @intCast(cfg.num_experts_per_tok);

    if (plan_api.current().mode == .off) try qwen4_store.reserveFor(self, ctx.cache, entries, @max(ctx.cache.end_tokens, start + ids.len), null);
    engine.beginForward();
    if (!qwen4_common.qwen4_macro_logged) {
        qwen4_common.qwen4_macro_logged = true;
        log.info("[qwen4-macro] engaged: {d} rows in {d} chunks of {d}\n", .{ ids.len, n, width });
    }

    var chunks: [MAX_CHUNKS]Chunk = undefined;
    for (chunks[0..n], 0..) |*c, k| {
        self.fwd_gen +%= 1;
        const off = k * width;
        c.* = .{ .off = off, .rows = @intCast(@min(width, ids.len - off)), .gen = self.fwd_gen };
    }
    var spare: ?Arr = null;
    defer {
        for (chunks[0..n]) |*c| c.deinit();
        if (spare) |a| _ = mlx.mlx_array_free(a);
    }
    const act = mlx.mlx_dtype.bfloat16;
    {
        const phase = core.widePhase();
        defer phase.end();
        const stream: usize = width * @as(usize, @intCast(hc * dim));
        spare = try ring(stream, act, s);
        for (chunks[0..n]) |*c| {
            const rows: usize = @intCast(c.rows);
            c.h = try ring(stream, act, s);
            c.mixed = try ring(rows * @as(usize, @intCast(dim)), act, s);
            c.inj = try ring(rows * @as(usize, @intCast(hc)), act, s);
            c.ids = try ring(rows * top_k, .int32, s);
            c.scores = try ring(rows * top_k, act, s);
        }
    }

    for (chunks[0..n]) |*c| {
        const token_ids = try idsOf(self, ids[c.off..][0..@intCast(c.rows)]);
        defer _ = mlx.mlx_array_free(token_ids);
        try qwen4_hc.handOverIdsWriter(s, token_ids);
        var ex = try qwen4_plan.beginExec(self, true);
        errdefer qwen4_plan.abortExec(&ex);
        {
            const emb = try self.embedding(token_ids);
            defer _ = mlx.mlx_array_free(emb);
            var h = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, s));
            const kept = try store(&c.h, h, s);
            defer _ = mlx.mlx_array_free(kept);
            try evalAll(&.{kept}, null, null, 0);
        }
        try qwen4_plan.endExec(&ex);
    }

    if (ctx.macro_capture) |cap| if (cap.point_grid > 0) for (chunks[1..n]) |*c| {
        if ((cap.base + c.off) % cap.point_grid == 0) try addPoint(cap, cap.base + c.off, ml.len);
    };

    const picks = try gpa.alloc(u16, ids.len * top_k);
    defer gpa.free(picks);
    const slots = try gpa.alloc(i32, width * top_k);
    defer gpa.free(slots);

    for (ml, 0..) |*lw, li| {
        const mw = &lw.mlp.moe;
        for (chunks[0..n]) |*c| {
            ctx.moe_seq_offset.* = start + c.off;
            self.fwd_gen = c.gen;
            var ex = try qwen4_plan.beginExec(self, true);
            errdefer qwen4_plan.abortExec(&ex);
            {
                var h = try gdn_decode.viewFixed(c.h.?, &.{ 1, c.rows, hc * dim }, s);
                defer _ = mlx.mlx_array_free(h);
                try attend(self, ctx, lw, li, c, ids, &h);
                var kept: [5]Arr = @splat(none);
                defer freeAll(&kept);
                {
                    var pre = try qwen4_hc.hcRead(self, h, &lw.hc_mlp.?, 1, c.rows);
                    defer pre.deinit();
                    const route = try trunk_moe.moeWideRoute(self, pre.mixed, mw);
                    defer {
                        _ = mlx.mlx_array_free(route.inds);
                        _ = mlx.mlx_array_free(route.norm_scores);
                    }
                    var id32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(id32);
                    try mlx.check(mlx.mlx_astype(&id32, route.inds, .int32, s));
                    kept[0] = try store(&spare, h, s);
                    kept[1] = try store(&c.mixed, pre.mixed, s);
                    kept[2] = try store(&c.inj, pre.inj, s);
                    kept[3] = try store(&c.ids, id32, s);
                    kept[4] = try store(&c.scores, route.norm_scores, s);
                }
                try evalAll(&kept, &entries[li], ctx.cache, li);
                const host = mlx.mlx_array_data_int32(kept[3]) orelse return error.ExpertIdsUnreadable;
                const count = @as(usize, @intCast(c.rows)) * top_k;
                for (picks[c.off * top_k ..][0..count], host[0..count]) |*p, id| {
                    if (id < 0 or id >= cfg.num_experts) return error.ExpertOutOfRange;
                    p.* = @intCast(id);
                }
            }
            try qwen4_plan.endExec(&ex);
            std.mem.swap(?Arr, &c.h, &spare);
            if (ctx.macro_capture) |cap| try capturePoint(cap, &entries[li], li, cap.base + c.off + @as(usize, @intCast(c.rows)), s);
        }

        var prepared = blk: {
            const phase = core.widePhase();
            defer phase.end();
            break :blk try engine.prepareHost(@intCast(li), picks);
        };
        defer prepared.deinit();
        const bank = if (prepared.ragged) |r|
            moe_stream_compute.raggedMoeWeights(mw, &prepared.quant_raw, r)
        else
            moe_stream_compute.slabMoeWeights(mw, &prepared.quant_raw);

        for (chunks[0..n]) |*c| {
            var ex = try qwen4_plan.beginExec(self, true);
            errdefer qwen4_plan.abortExec(&ex);
            {
                const count = @as(usize, @intCast(c.rows)) * top_k;
                for (slots[0..count], prepared.remapped[c.off * top_k ..][0..count]) |*d, slot| d.* = slot;
                const shape = [_]c_int{ 1, c.rows, @intCast(top_k) };
                var v: [5]Arr = @splat(none);
                defer freeAll(&v);
                v[0] = try gdn_decode.viewFixed(c.h.?, &.{ 1, c.rows, hc * dim }, s);
                v[1] = try gdn_decode.viewFixed(c.mixed.?, &.{ 1, c.rows, dim }, s);
                v[2] = try gdn_decode.viewFixed(c.inj.?, &.{ 1, c.rows, hc, 1 }, s);
                v[3] = try mlx.newData(slots.ptr, &shape, .int32);
                v[4] = try gdn_decode.viewFixed(c.scores.?, &shape, s);
                const y = try self.moeMLP2WithRouter(v[1], v[1], &bank, null, false, null, .{ .inds = v[3], .norm_scores = v[4] });
                defer _ = mlx.mlx_array_free(y);
                const stream = v[0];
                v[0] = none;
                const next = try qwen4_hc.hcWrite(self, stream, y, v[2], 1, c.rows);
                defer _ = mlx.mlx_array_free(next);
                const kept = try store(&spare, next, s);
                defer _ = mlx.mlx_array_free(kept);
                try evalAll(&.{kept}, null, null, 0);
            }
            try qwen4_plan.endExec(&ex);
            std.mem.swap(?Arr, &c.h, &spare);
        }
    }
    engine.finishForward(@intCast(ids.len));
    ctx.moe_seq_offset.* = start + ids.len;
    const cap = ctx.macro_capture orelse return;
    if (cap.want_hidden) for (chunks[0..n]) |*c| {
        try cap.hidden.ensureUnusedCapacity(cap.allocator, 1);
        cap.hidden.appendAssumeCapacity(try gdn_decode.viewFixed(c.h.?, &.{ 1, c.rows, hc * dim }, s));
    };
}

fn addPoint(cap: *trunk_mod.MacroCapture, pos: usize, n_layers: usize) !void {
    try cap.points.ensureUnusedCapacity(cap.allocator, 1);
    const layers = try cap.allocator.alloc(trunk_mod.SSMCacheEntrySnapshot, n_layers);
    for (layers) |*l| l.* = .{ .conv_state = none, .ssm_state = none, .initialized = false };
    cap.points.appendAssumeCapacity(.{ .pos = pos, .layers = layers });
}

/// One layer's state right after the chunk that ends at `pos`: what the point there holds for that layer.
fn capturePoint(cap: *trunk_mod.MacroCapture, entry: *const trunk_mod.SSMCacheEntry, li: usize, pos: usize, s: mlx.mlx_stream) !void {
    for (cap.points.items) |*point| if (point.pos == pos) {
        var one = try trunk_mod.captureSsmCheckpoint(cap.allocator, entry[0..1], pos, s);
        defer one.deinit(cap.allocator);
        std.mem.swap(trunk_mod.SSMCacheEntrySnapshot, &point.layers[li], &one.layers[0]);
    };
}

/// PLE and attention of one layer over one chunk, written into the stream `h`.
fn attend(self: *Trunk, ctx: *ForwardCtx, lw: *trunk_mod.MoeLayerWeights, li: usize, c: *const Chunk, ids: []const i32, h: *Arr) !void {
    const entry = &ctx.ssm_entries.?[li];
    if (lw.ple) |*pw| {
        const token_ids = try mlx.newData(ids[c.off..].ptr, &[_]c_int{ 1, c.rows }, .int32);
        defer _ = mlx.mlx_array_free(token_ids);
        const add = try qwen4_hc.pleForward(self, ctx, h.*, token_ids, pw, entry, li, 1, c.rows);
        defer _ = mlx.mlx_array_free(add);
        var with_ple = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(with_ple);
        try mlx.check(mlx.mlx_add(&with_ple, h.*, add, self.s));
        _ = mlx.mlx_array_free(h.*);
        h.* = with_ple;
    }
    var pre = try qwen4_hc.hcRead(self, h.*, &lw.hc_attn.?, 1, c.rows);
    defer pre.deinit();
    const out = switch (lw.attn) {
        .linear => |*la| try qwen4_gdn.gatedDeltaNet(self, pre.mixed, la, entry, li, 1, c.rows, true),
        .full => |*fa| try qwen4_attn.qwen4AttnWith(self, ctx, pre.mixed, fa, entry, @intCast(li), @intCast(ctx.moe_seq_offset.*), 0, 1, c.rows, true),
    };
    defer _ = mlx.mlx_array_free(out);
    h.* = try qwen4_hc.hcWrite(self, h.*, out, pre.inj, 1, c.rows);
}

test "qwen4 macro: a group narrows to the chunks its buffers leave the margin beside, one at the least" {
    const mb: u64 = 1 << 20;
    try std.testing.expectEqual(@as(usize, 4), chunksWithin(HEADROOM_MARGIN + 200 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 3), chunksWithin(HEADROOM_MARGIN + 199 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 1), chunksWithin(HEADROOM_MARGIN + 40 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 1), chunksWithin(0, 32 * mb, 42 * mb));
}
