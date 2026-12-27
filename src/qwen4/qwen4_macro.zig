//! Layer-major grouped prefill for single-GPU streamed Qwen4 loads: `K` chunks of the load's own width pass each
//! layer together, so the layer's routed experts are read from the SSD once per group instead of once per chunk.
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const core = @import("../tensor/core.zig");
const pool_class = @import("../tensor/pool_class.zig");
const bills_policy = @import("../billing/policy.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const forward_diag = @import("../forward_diag.zig");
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
    if (tp.on() or plan_api.current().mode != .off) return false;
    const eng = self.expert_stream orelse return false;
    const st = qwen4_state.ofConst(self);
    const p = st.plans orelse return false;
    if (st.kv_offload != null or qwen4_common.shared().qwen4_trace != null) return false;
    if (st.stream_f32 or trunk_mod.diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) return false;
    if (trunk_mod.shared().linear_tap != null or forward_diag.moeDumpDir() != null) return false;
    if (trunk_mod.diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) return false;
    if (eng.plan.resident or eng.geometry.drop != null or eng.geometry.union_within_cache or self.imatrix != null) return false;
    const cfg = &self.config;
    if (cfg.expert_layout != .trellis_k4 or st.loop != null) return false;
    if (cfg.hidden_size == 0 or cfg.hc_count == 0 or cfg.num_experts_per_tok == 0 or cfg.num_hidden_layers == 0) return false;
    const qctx = qwen4_state.ctxOfConst(ctx);
    if (ctx.vision_embeddings != null or qctx.mrope() != null or qctx.skip_ple or qctx.stream_in != null or qctx.capture_stream_all != null) return false;
    if (ctx.batch_slots != null or ctx.capture_layers != null or ctx.capture_ssm_seq) return false;
    if (ctx.capture_hidden != null or ctx.capture_hidden_all != null) return false;
    if (!std.meta.eql(ctx.cache.config, p.kv)) return false;
    if (@as(u16, @bitCast(qwen4_common.qwen4Standin())) != 0) return false;
    const ml = self.moe_layers orelse return false;
    if (ml.len == 0 or ml.len != cfg.num_hidden_layers or forward_diag.layerCap(cfg.num_hidden_layers) != ml.len) return false;
    const entries = ctx.ssm_entries orelse return false;
    if (entries.len < ml.len or ml.len > eng.layers.len) return false;
    for (ml, 0..) |*lw, li| {
        if (lw.mlp != .moe or lw.hc_attn == null or lw.hc_mlp == null) return false;
        if (!eng.layers[li].active) return false;
    }
    return true;
}

/// The widest group whose buffers (one spare stream, `per_chunk` each) leave the margin free in `avail`.
fn chunksWithin(avail: u64, stream: u64, per_chunk: u64) usize {
    var k: usize = MAX_CHUNKS;
    while (k > 1 and stream +| (@as(u64, k) *| per_chunk) +| HEADROOM_MARGIN > avail) k -= 1;
    return k;
}

fn bufferFootprint(base_step: usize, hidden_size: u64, hc_count: u64, top_k: u64) struct { stream: u64, per_chunk: u64 } {
    const step: u64 = @intCast(base_step);
    const row = 2 *| hidden_size;
    const stream = pool_class.poolBytes(@intCast(step *| row *| hc_count));
    const mixed = pool_class.poolBytes(@intCast(step *| row));
    const inj = pool_class.poolBytes(@intCast(step *| 2 *| hc_count));
    const ids = pool_class.poolBytes(@intCast(step *| 4 *| top_k));
    const scores = pool_class.poolBytes(@intCast(step *| 2 *| top_k));
    return .{
        .stream = stream,
        .per_chunk = stream +| mixed +| inj +| ids +| scores,
    };
}

pub fn chunkMaxFor(self: *const Trunk, ctx: *const ForwardCtx, base_step: usize) usize {
    if (base_step < 512 or !eligible(self, ctx)) return base_step;
    const p = qwen4_state.ofConst(self).plans.?;
    if (p.region_rows != base_step or p.ids_cap < @as(c_int, @intCast(@min(base_step, std.math.maxInt(c_int))))) return base_step;
    const cfg = &self.config;
    const fp = bufferFootprint(base_step, cfg.hidden_size, cfg.hc_count, cfg.num_experts_per_tok);
    var avail = bills_policy.headroomNow(cfg, 0).bound();
    if (cfg.static_ledger) |l| {
        const snap = l.snapshot();
        if (snap.budget > 0) avail = @min(avail, snap.budget -| snap.committed);
    }
    return base_step * chunksWithin(avail, fp.stream, fp.per_chunk);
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
    if (entry) |e| trunk_mod.ssm_cache.appendEvalArrays(vec, e);
    if (kv) |c| if (li < c.entries.len and c.entries[li].initialized) {
        const ke = &c.entries[li];
        inline for (.{ ke.keys.array, ke.values.array, ke.keys_scales.array, ke.keys_biases.array, ke.values_scales.array, ke.values_biases.array }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
    };
    try mlx.check(mlx.mlx_eval(vec));
}

fn idsOf(self: *Trunk, ids: []const i32) !Arr {
    if (try qwen4_plan.idsInput(self, ids)) |a| return a;
    const phase = core.widePhase();
    defer phase.end();
    return try mlx.newData(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, .int32);
}

/// Runs `ids` (more rows than the wide region holds) as one group. No logits: every row is a prefill row.
pub fn forward(self: *Trunk, ctx: *ForwardCtx, ids: []const i32) !void {
    if (plan_api.current().mode != .off) return error.TensorUnsupported;
    const gpa = self.allocator;
    const s = self.s;
    const cfg = &self.config;
    const ml = self.moe_layers.?;
    const engine = self.expert_stream.?;
    const entries = ctx.ssm_entries orelse return error.MissingSsmEntries;
    if (entries.len < ml.len) return error.MissingSsmEntries;
    const width: usize = @intCast(qwen4_state.ofConst(self).plans.?.region_rows);
    const start = ctx.moe_seq_offset.*;
    errdefer ctx.moe_seq_offset.* = start;
    const saved_ahead = ctx.ahead_ids;
    const saved_ple_warmed = ctx.ple_ahead_warmed;
    defer {
        ctx.ahead_ids = saved_ahead;
        ctx.ple_ahead_warmed = saved_ple_warmed;
    }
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

    // Registered before allocating external macro buffers so LIFO cleanup frees all ring buffers before trimming Cooler's pool.
    defer core.trim();
    var chunks: [MAX_CHUNKS]Chunk = undefined;
    for (chunks[0..n], 0..) |*c, k| {
        self.fwd_gen +%= 1;
        const off = k * width;
        c.* = .{ .off = off, .rows = @intCast(@min(width, ids.len - off)), .gen = self.fwd_gen };
    }
    const final_gen = self.fwd_gen;
    errdefer self.fwd_gen = final_gen;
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
        for (chunks[0..n], 0..) |*c, k| {
            ctx.moe_seq_offset.* = start + c.off;
            ctx.ahead_ids = subchunkAheadIds(ids, chunks[0..n], k, saved_ahead, width);
            ctx.ple_ahead_warmed = false;
            self.fwd_gen = c.gen;
            var ex = try qwen4_plan.beginExec(self, true);
            errdefer qwen4_plan.abortExec(&ex);
            {
                var h = try gdn_decode.viewFixed(c.h.?, &.{ 1, c.rows, hc * dim }, s);
                defer _ = mlx.mlx_array_free(h);
                var pending: ?qwen4_hc.HcPending = null;
                defer if (pending) |*pd| pd.deinit();
                try attend(self, ctx, lw, li, c, ids, &h, &pending);
                var kept: [5]Arr = @splat(none);
                defer freeAll(&kept);
                {
                    var pre = try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, 1, c.rows, &pending);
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
                const next = try qwen4_hc.hcWrite(self, v[0], y, v[2], 1, c.rows);
                v[0] = none;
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

/// Next sub-chunk's token IDs for PLE ahead-warming inside a macro-chunk: interior sub-chunks
/// warm `chunks[k + 1]`, while the final sub-chunk caps `saved_ahead` to one `width`-row sub-chunk
/// so the next macro-chunk's sub-chunk 0 harvests 100% of warmed rows with zero wasted SSD preads.
fn subchunkAheadIds(ids: []const i32, chunks: []const Chunk, k: usize, saved_ahead: []const i32, width: usize) []const i32 {
    if (k + 1 < chunks.len) return ids[chunks[k + 1].off..][0..@intCast(chunks[k + 1].rows)];
    return saved_ahead[0..@min(saved_ahead.len, width)];
}

/// PLE and attention of one layer over one chunk, deferring the stream write into `pending` for `hc_mlp`'s read.
fn attend(
    self: *Trunk,
    ctx: *ForwardCtx,
    lw: *trunk_mod.MoeLayerWeights,
    li: usize,
    c: *const Chunk,
    ids: []const i32,
    h: *Arr,
    pending: *?qwen4_hc.HcPending,
) !void {
    const entry = &ctx.ssm_entries.?[li];
    const is_prefill = c.rows > 1;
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
    const attn_plan = switch (lw.attn) {
        .linear => |*la| qwen4_gdn.gdnInputPreQuantPlan(self, la, 1, c.rows, mlx.mlx_array_dtype(h.*)),
        .full => |*fa| qwen4_attn.attnInputPreQuantPlan(self, fa, 1, c.rows, mlx.mlx_array_dtype(h.*)),
    };
    if (attn_plan != .none) {
        if (try qwen4_hc.hcReadPendingPreQuant(self, h, &lw.hc_attn.?, 1, c.rows, pending, attn_plan)) |pre_pq_val| {
            var pre_pq = pre_pq_val;
            defer pre_pq.deinit();
            const out = switch (lw.attn) {
                .linear => |*la| try qwen4_gdn.gatedDeltaNetPreQuant(self, &pre_pq.qa, la, entry, li, 1, c.rows, is_prefill),
                .full => |*fa| try qwen4_attn.qwen4AttnPreQuant(self, ctx, &pre_pq.qa, fa, entry, @intCast(li), @intCast(ctx.moe_seq_offset.*), 0, 1, c.rows, is_prefill),
            };
            defer _ = mlx.mlx_array_free(out);
            try qwen4_hc.hcWriteOrDefer(self, h, out, pre_pq.inj, 1, c.rows, lw.hc_mlp.?.inject_flat, pending);
            return;
        }
    }
    var pre = try qwen4_hc.hcReadPending(self, h, &lw.hc_attn.?, 1, c.rows, pending);
    defer pre.deinit();
    const out = switch (lw.attn) {
        .linear => |*la| try qwen4_gdn.gatedDeltaNet(self, pre.mixed, la, entry, li, 1, c.rows, is_prefill),
        .full => |*fa| try qwen4_attn.qwen4AttnWith(self, ctx, pre.mixed, fa, entry, @intCast(li), @intCast(ctx.moe_seq_offset.*), 0, 1, c.rows, is_prefill),
    };
    defer _ = mlx.mlx_array_free(out);
    try qwen4_hc.hcWriteOrDefer(self, h, out, pre.inj, 1, c.rows, lw.hc_mlp.?.inject_flat, pending);
}

test "qwen4 macro: a group narrows to the chunks its buffers leave the margin beside, one at the least" {
    const mb: u64 = 1 << 20;
    try std.testing.expectEqual(@as(usize, 4), chunksWithin(HEADROOM_MARGIN + 200 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 3), chunksWithin(HEADROOM_MARGIN + 199 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 1), chunksWithin(HEADROOM_MARGIN + 40 * mb, 32 * mb, 42 * mb));
    try std.testing.expectEqual(@as(usize, 1), chunksWithin(0, 32 * mb, 42 * mb));
    // Saturating arithmetic never overflows on extreme buffer sizes.
    try std.testing.expectEqual(@as(usize, 1), chunksWithin(std.math.maxInt(u64) - 1, std.math.maxInt(u64) / 2, std.math.maxInt(u64) / 2));
}

test "qwen4 macro: eligible and chunkMaxFor reject stream_f32, captures, missing layers, and mismatched plan/kv" {
    const EnginePtr = @typeInfo(@FieldType(Trunk, "expert_stream")).optional.child;
    const Engine = @typeInfo(EnginePtr).pointer.child;
    const LayerState = @typeInfo(@FieldType(Engine, "layers")).pointer.child;

    var layer_states = [_]LayerState{undefined};
    layer_states[0].active = true;
    var eng: Engine = undefined;
    eng.plan = std.mem.zeroes(@TypeOf(eng.plan));
    eng.geometry = .{ .layers = 1, .experts = 8, .hidden = 2560, .intermediate = 640 };
    eng.layers = &layer_states;

    var plans: qwen4_state.Plans = .{ .gpa = std.testing.allocator, .reach = 8192, .ids_cap = 2048, .region_rows = 2048 };
    var moe_layers = [_]trunk_mod.MoeLayerWeights{undefined};
    moe_layers[0].mlp = .{ .moe = undefined };
    moe_layers[0].hc_attn = @as(trunk_mod.HcWeights, undefined);
    moe_layers[0].hc_mlp = @as(trunk_mod.HcWeights, undefined);

    var xfm: Trunk = undefined;
    xfm.config = .{
        .model_type = "qwen4_exp",
        .expert_layout = .trellis_k4,
        .hidden_size = 2560,
        .hc_count = 4,
        .num_experts_per_tok = 10,
        .num_hidden_layers = 1,
    };
    xfm.arch_state = .{};
    xfm.imatrix = null;
    xfm.expert_stream = &eng;
    xfm.moe_layers = &moe_layers;
    qwen4_state.of(&xfm).plans = &plans;

    var cache: trunk_mod.KVCache = undefined;
    cache.config = trunk_mod.KVQuantConfig.dense;
    var offset: usize = 0;
    var ssm_entries = [_]trunk_mod.SSMCacheEntry{.{ .conv_state = none, .ssm_state = none, .initialized = false }};
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = &ssm_entries,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    // Baseline streamed STQ configuration is eligible.
    try std.testing.expect(eligible(&xfm, &ctx));

    // stream_f32 oracle must decline (macro hardcodes bf16).
    qwen4_state.of(&xfm).stream_f32 = true;
    try std.testing.expect(!eligible(&xfm, &ctx));
    qwen4_state.of(&xfm).stream_f32 = false;

    // Context overrides & captures must decline.
    qwen4_state.ctxOf(&ctx).skip_ple = true;
    try std.testing.expect(!eligible(&xfm, &ctx));
    qwen4_state.ctxOf(&ctx).skip_ple = false;

    var dummy_arr: Arr = .{ .ctx = null };
    ctx.capture_hidden = &dummy_arr;
    try std.testing.expect(!eligible(&xfm, &ctx));
    ctx.capture_hidden = null;

    ctx.capture_hidden_all = &dummy_arr;
    try std.testing.expect(!eligible(&xfm, &ctx));
    ctx.capture_hidden_all = null;

    qwen4_state.ctxOf(&ctx).capture_stream_all = &dummy_arr;
    try std.testing.expect(!eligible(&xfm, &ctx));
    qwen4_state.ctxOf(&ctx).capture_stream_all = null;

    // Cache-only stores (no union workspace) or inactive/missing layers decline.
    eng.geometry.union_within_cache = true;
    try std.testing.expect(!eligible(&xfm, &ctx));
    eng.geometry.union_within_cache = false;

    layer_states[0].active = false;
    try std.testing.expect(!eligible(&xfm, &ctx));
    layer_states[0].active = true;

    ctx.ssm_entries = null;
    try std.testing.expect(!eligible(&xfm, &ctx));
    ctx.ssm_entries = &ssm_entries;

    // KV scheme mismatch with planned arena declines.
    cache.config.scheme = .affine;
    try std.testing.expect(!eligible(&xfm, &ctx));
    cache.config.scheme = .off;

    // chunkMaxFor declines when ids_cap < base_step or region_rows != base_step or base_step < 512.
    plans.ids_cap = 1024;
    try std.testing.expectEqual(@as(usize, 2048), chunkMaxFor(&xfm, &ctx, 2048));
    plans.ids_cap = 2048;
    try std.testing.expectEqual(@as(usize, 1024), chunkMaxFor(&xfm, &ctx, 1024));
    try std.testing.expectEqual(@as(usize, 256), chunkMaxFor(&xfm, &ctx, 256));

    // bufferFootprint accounts for Cooler pool size-class rounding.
    const fp = bufferFootprint(2048, 2560, 4, 10);
    try std.testing.expect(fp.stream >= 2048 * 2 * 2560 * 4);
    try std.testing.expect(fp.per_chunk >= fp.stream + 2048 * (2 * 2560 + 2 * 4 + 6 * 10));

    // subchunkAheadIds threads each interior sub-chunk to the next and caps the final sub-chunk's
    // saved_ahead to one `width`-row sub-chunk (preventing 4x wasted PLE preads across macro boundaries).
    const ids_m = [_]i32{ 10, 11, 12, 13, 14, 15 };
    const chunks_m = [_]Chunk{
        .{ .off = 0, .rows = 2, .gen = 1 },
        .{ .off = 2, .rows = 2, .gen = 2 },
        .{ .off = 4, .rows = 2, .gen = 3 },
    };
    const next_macro = [_]i32{ 20, 21, 22, 23, 24, 25 };
    try std.testing.expectEqualSlices(i32, &.{ 12, 13 }, subchunkAheadIds(&ids_m, &chunks_m, 0, &next_macro, 2));
    try std.testing.expectEqualSlices(i32, &.{ 14, 15 }, subchunkAheadIds(&ids_m, &chunks_m, 1, &next_macro, 2));
    try std.testing.expectEqualSlices(i32, &.{ 20, 21 }, subchunkAheadIds(&ids_m, &chunks_m, 2, &next_macro, 2));
    try std.testing.expectEqualSlices(i32, &.{99}, subchunkAheadIds(&ids_m, &chunks_m, 2, &.{99}, 2));
}
