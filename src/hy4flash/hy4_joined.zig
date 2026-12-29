//! Hy4.1-Flash joined-row and joined-group batched decode/verify forwards (`extendRows`, `extendGroups`,
//! `writeGroupBlock`) with 2-plane `sym_i8_gs16` KV cache (zero `c_biases`) and DFly2.1 8-row group verify.
//!
//! Tier-3 orchestrator of the `src/hy4flash/` model split: imports `hy4_model.zig` and lower leaves;
//! never imported by `hy4_weights`, `hy4_kv`, `hy4_moe`, or `hy4_model`.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = @import("../tensor/plan/plan_host.zig").fixed_ring;
const api = @import("../tensor/api.zig");
const tp_mod = @import("../tp_types.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_latent = @import("hy4_forward_call.zig").latent;
const joined_msl = @import("hy4_joined_msl.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_moe = @import("hy4_forward_call.zig").moe;
const hy4_model = @import("hy4_model.zig");
const trellis = @import("sushi_trellis");

const Arr = api.Arr;
const none: Arr = .{ .ctx = null };
const Model = hy4_model.Model;
const Request = hy4_model.Request;
const EngramRows = Model.EngramRows;
const Front = Model.Front;
const FrontIn = Model.FrontIn;

pub const Seg = struct { request: *Request, id: u32 };
pub const Group = struct { request: *Request, ids: []const u32 };

pub fn writeGroupBlock(req: *Request, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: api.Stream) !Arr {
    return fixed_ring.writeGroupBlock(&req.logits_fixed, &req.logits_turn, joined, start, stop, rows, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Hy4LogitsBlocksHeld,
        else => e,
    };
}

const engram = @import("../engram_types.zig");
const config = @import("hy4_config.zig");

pub fn transposeEngram(out: []u32, mixed: []const u32, total: usize, mods: usize, cols: usize) void {
    for (0..total) |t| for (0..mods) |m| {
        @memcpy(out[(m * total + t) * cols ..][0..cols], mixed[(t * mods + m) * cols ..][0..cols]);
    };
}

pub const startMissingEngram = JoinedEngram.startMissing;

// Both layouts are bounded by joined admission and the validated hash geometry.
// Prefetch copies its spec before returning, so no worker borrows this frame.
const JoinedEngram = struct {
    const max_rows: usize = @intCast(trellis.project_rows.NAX_ROWS_MAX);
    const capacity = max_rows * config.max_engram * config.max_engram_primes;
    ids: [capacity]u32,
    live: [max_rows]f32,
    pf: ?*engram.Prefetch,

    fn prepare(buf: *JoinedEngram, self: *Model, batch: anytype, total: usize) ?EngramRows {
        buf.pf = null;
        const hash = self.hash orelse return null;
        const env = self.kvEnv();
        const cols = hash.cols();
        const mods = hash.n_layers;
        var mixed_buf: [capacity]u32 = undefined;
        const mixed = mixed_buf[0 .. total * mods * cols];
        var at: usize = 0;
        for (batch) |entry| {
            const ids: []const u32 = if (@TypeOf(entry) == Seg) &.{entry.id} else entry.ids;
            var comp: [fwd.verify_rows_max]u32 = undefined;
            for (ids, 0..) |id, k| {
                comp[k] = env.historyId(id);
                buf.live[at + k] = if (env.engramId(id) == self.config.engram.pad_id) 0 else 1;
            }
            hash.rows(entry.request.history.items, comp[0..ids.len], mixed[at * mods * cols ..][0 .. ids.len * mods * cols]);
            at += ids.len;
        }
        const out = buf.ids[0..mixed.len];
        transposeEngram(out, mixed, total, mods, cols);
        if (!api.engine.dryOn() and mods != 0 and self.engram_store.len == mods)
            buf.pf = startMissing(self, mixed, out, total, cols);
        return .{ .ids = out, .live = buf.live[0..total] };
    }

    fn startMissing(self: *Model, mixed: []const u32, out: []const u32, total: usize, cols: usize) ?*engram.Prefetch {
        var tables: [config.max_engram]*const engram.Table = undefined;
        const width = total * cols;
        var cached = true;
        for (self.engram_store, 0..) |*store, m| {
            const table = if (store.disk) |*d| d else return null;
            tables[m] = table;
            if (cached) cached = if (table.cache) |cache| cache.hasAll(out[m * width ..][0..width]) else false;
        }
        const obs = self.projectionObserver(total);
        if (cached and obs == null) return null;
        const spec = engram.Prefetch.Spec{ .at = 0, .len = total, .ids = mixed, .observer = obs };
        return engram.Prefetch.startPriority(self.engram_pool, self.gpa, tables[0..self.engram_store.len], &.{spec}, cols, total) catch null;
    }
};

noinline fn attendLatentSingleRow(
    self: *Model,
    o: *Ops,
    l: usize,
    q_lat_rows: Arr,
    q_pe_rows: Arr,
    c_all: Arr,
    kpe_all: Arr,
    keys_joined: ?Arr,
    idx_q_joined: ?Arr,
    idx_hw_joined: ?Arr,
    ri: c_int,
    p0_i: c_int,
) !Arr {
    var row: Ops = .{ .s = self.s };
    defer row.deinit();
    const L = &self.layers[l];
    const req_ = self.req();
    const st = &req_.state[l];
    const kv = req_.kv;
    req_.version += 1;
    const c_i = try row.slice(c_all, 0, ri, ri + 1);
    const kpe_i = try row.slice(kpe_all, 0, ri, ri + 1);
    const ql_i = try row.reshape(try row.slice(q_lat_rows, 0, ri, ri + 1), &.{ L.geometry.heads, 1, L.geometry.latent });
    const qp_i = try row.reshape(try row.slice(q_pe_rows, 0, ri, ri + 1), &.{ L.geometry.heads, 1, L.geometry.rope });
    const u: Arr = if (L.indexer) |iw| blk: {
        try hy4_kv.appendLatent(kv, &row, st, c_i, kpe_i);
        const ig = self.indexerGeometry();
        const keys_i = try row.slice(keys_joined.?, 0, ri, ri + 1);
        try hy4_kv.poolClosed(&row, st, keys_i, iw, ig, null, fwd.verify_rows_max);
        const keys = hy4_kv.sparseKeys(kv, st);
        const sp = &st.sparse;
        const n_pos = p0_i + 1;
        const thr = ig.group_topk * ig.ratio;
        if (n_pos <= thr or sp.pooled == null) {
            break :blk try fwd.causalLatent(&row, ql_i, qp_i, try hy4_kv.latentRange(kv, &row, &keys, 0, n_pos), try row.slice(keys.k_pe.?, 0, 0, n_pos), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
        }
        const all = try row.slice(sp.pooled.?.buf(0), 0, 0, @intCast(sp.pooled.?.used));
        const idx_q_i = try row.slice(idx_q_joined.?, 0, ri, ri + 1);
        const idx_hw_i = try row.slice(idx_hw_joined.?, 0, ri, ri + 1);
        const sel = try fwd.recalledFromProjected(&row, idx_q_i, idx_hw_i, all, ig, p0_i, n_pos);
        if (self.keep_hidden) try hy4_kv.keepPicks(self.kvEnv(), req_.kvMut(), &row, l, sel.rows, sel.keep, 0, false);
        const flat = try row.reshape(sel.rows, &.{fwd.selectedWidth(sel.rows)});
        break :blk try fwd.rowsLatent(&row, ql_i, qp_i, try hy4_kv.latentAt(kv, &row, &keys, flat), try row.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry);
    } else blk: {
        const w: c_int = @intCast(self.config.window);
        const c_bf = try row.cast(c_i, .bfloat16);
        const pe_bf = try row.cast(kpe_i, .bfloat16);
        if (kv.scheme != .off and hy4_latent.appendApplies(row.s, c_bf, pe_bf, kv.group_size, kv.bits, w)) {
            try hy4_kv.writeRingLatent(self.s, self.config.window, kv, st, c_bf, pe_bf, p0_i, 1);
        } else {
            const fresh = try hy4_kv.freshRows(kv, &row, &row, c_bf, pe_bf);
            try hy4_kv.writeRing(self.s, self.config.window, st, &fresh, p0_i, 1);
        }
        const sl = &st.sliding;
        const n_pos = p0_i + 1;
        const k = @min(n_pos, w);
        const keys_c = try hy4_kv.latentRange(kv, &row, sl, 0, k);
        const keys_pe = try row.slice(sl.k_pe.?, 0, 0, k);
        break :blk try fwd.causalLatent(&row, ql_i, qp_i, keys_c, keys_pe, L.attn, L.geometry, .{ .causal = .{ .p0 = k - 1, .window = 0, .steel = n_pos > w } });
    };
    return o.own(try row.result(try row.reshape(try row.contiguous(u), &.{ 1, L.geometry.heads, L.geometry.latent })));
}

pub fn extendRows(self: *Model, segs: []const Seg) !Arr {
    const max_rows: usize = @intCast(trellis.project_rows.NAX_ROWS_MAX);
    const n = segs.len;
    if (n == 0 or n > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Hy4RowsWidth;
    const prev_phase = Model.beginPass(.decode, n, n);
    defer _ = api.engine.setPassPhase(prev_phase);
    for (segs, 0..) |sg, i| for (segs[0..i]) |other| {
        if (other.request == sg.request) return error.Hy4RowsSameRequest;
    };
    errdefer {
        for (segs) |sg| sg.request.reset();
    }
    const c = self.config;
    const hc: c_int = @intCast(c.hc_mult);
    var ids_buf: [max_rows]u32 = undefined;
    var p0: [max_rows]c_int = undefined;
    var rope_pos: [max_rows]c_int = undefined;
    for (segs, 0..) |sg, i| {
        p0[i] = @intCast(sg.request.pos);
        rope_pos[i] = sg.request.ropePosition(sg.request.pos);
        ids_buf[i] = sg.id;
        sg.request.dropPicks();
    }
    var scratch: JoinedEngram = undefined;
    const engram_joined = scratch.prepare(self, segs, n);
    const engram_pf = scratch.pf;
    defer if (engram_pf) |pf| pf.finish();
    var hs = try self.embedStreams(ids_buf[0..n]);
    defer api.free(hs);
    var bindings: WaveBindings = .{};
    defer bindings.deinit();
    var ahead: ?fwd.Mixed = null;
    defer hy4_kv.freeMixed(ahead);
    const kv = segs[0].request.kv;
    const same_kv = for (segs[1..]) |sg| {
        if (!std.meta.eql(sg.request.kv, kv)) break false;
    } else true;
    const win_w: c_int = @intCast(c.window);
    const all_past_pos = blk: {
        var ok = true;
        for (p0[0..n]) |p| ok = ok and p + 1 > win_w;
        break :blk ok;
    };
    for (0..c.layers) |l| {
        const exact = api.engine.exactF32();
        defer exact.end();
        const L = &self.layers[l];
        if (L.engram != null and engram_joined != null) {
            const d = try self.engramDeltaWith(l, hs, engram_joined, @intCast(n), engram_pf);
            api.free(hs);
            hs = d;
        }
        var mid: Arr = none;
        var post_f: Arr = none;
        var fx: Arr = none;
        defer {
            api.free(mid);
            api.free(post_f);
            api.free(fx);
        }
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const mixed = ahead orelse try fwd.mixNorm(&o, hs, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
            const x_joined = mixed.x;
            const project = if (self.tap == null) &fwd.projectRowsJoined else &fwd.projectRowsJoinedFull;
            const proj = try project(&o, x_joined, L.attn, L.geometry, rope_pos[0..n], .bfloat16, .float32);
            const gate_joined = try fwd.linearSpans(&o, x_joined, L.attn.gate, self.span_rows);
            const fast_joined = proj.q_pe_rows != null and self.tap == null;
            var keys_joined: ?Arr = null;
            var idx_hw_joined: ?Arr = null;
            if (L.indexer) |iw| {
                if (fast_joined and fwd.horizFrontOn()) {
                    const th = try fwd.tokenKeysAndHeadWeights(&o, x_joined, iw, self.indexerGeometry());
                    keys_joined = th.keys;
                    idx_hw_joined = th.hw;
                } else {
                    keys_joined = try fwd.tokenKeys(&o, x_joined, iw, self.indexerGeometry());
                }
            }
            const can_join = n >= 2 and L.indexer == null and self.tap == null and same_kv and kv.scheme != .off and
                hy4_latent.appendFits(self.s, 1, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits, win_w);
            const all_past = all_past_pos or self.warm_grouped;
            const joined_attn = can_join and plan.choose(@src(), bool, all_past);
            var gated_joined: Arr = undefined;
            if (fast_joined) {
                const q_lat_rows = try fwd.absorbQueryRows(&o, proj.q_raw.?, L.attn, L.geometry);
                const idx_q_joined: ?Arr = if (L.indexer) |iw| try fwd.linearF32(&o, proj.q_resid, iw.query) else null;
                if (idx_hw_joined == null) {
                    idx_hw_joined = if (L.indexer) |iw| try o.cast(try fwd.linearF32(&o, x_joined, iw.head_weight), .float32) else null;
                }
                const u_joined = if (fusedFits(self, l, n, n, same_kv, kv))
                    try fusedAttention(self, &o, &bindings, l, segs, p0[0..n], proj, q_lat_rows, keys_joined, idx_q_joined, idx_hw_joined)
                else blk: {
                    var u_rows: [max_rows]Arr = @splat(none);
                    var u_made: usize = 0;
                    defer for (u_rows[0..u_made]) |u| {
                        api.free(u);
                    };
                    if (joined_attn) {
                        var cs: [max_rows]Arr = @splat(none);
                        var pes: [max_rows]Arr = @splat(none);
                        defer for (cs[0..n], pes[0..n]) |a, b| {
                            api.free(a);
                            api.free(b);
                        };
                        for (segs, 0..) |sg, i| {
                            var row: Ops = .{ .s = self.s };
                            defer row.deinit();
                            const lent = self.lend(sg.request);
                            defer lent.end();
                            const ri: c_int = @intCast(i);
                            const st = &sg.request.state[l];
                            const c_bf = try row.cast(try row.slice(proj.c, 0, ri, ri + 1), .bfloat16);
                            const pe_bf = try row.cast(try row.slice(proj.k_pe, 0, ri, ri + 1), .bfloat16);
                            sg.request.version += 1;
                            try hy4_kv.writeRingLatent(self.s, c.window, sg.request.kv, st, c_bf, pe_bf, p0[i], 1);
                            const sl = &st.sliding;
                            cs[i] = try Ops.share(try hy4_kv.latentRange(sg.request.kv, &row, sl, 0, win_w));
                            pes[i] = try Ops.share(try row.slice(sl.k_pe.?, 0, 0, win_w));
                        }
                        const u_all = try fwd.attendJoinedLatent(self.gpa, &o, q_lat_rows, proj.q_pe_rows.?, cs[0..n], pes[0..n], L.attn, L.geometry);
                        for (0..n) |i| {
                            const ri: c_int = @intCast(i);
                            try api.set(&u_rows[i], try o.slice(u_all, 0, ri, ri + 1));
                            u_made = i + 1;
                        }
                    } else {
                        var row_o: Ops = .{ .s = self.s };
                        defer row_o.deinit();
                        for (segs, 0..) |sg, i| {
                            const ri: c_int = @intCast(i);
                            const lent = self.lend(sg.request);
                            defer lent.end();
                            const u_i = try attendLatentSingleRow(self, &row_o, l, q_lat_rows, proj.q_pe_rows.?, proj.c, proj.k_pe, keys_joined, idx_q_joined, idx_hw_joined, ri, p0[i]);
                            try api.set(&u_rows[i], u_i);
                            u_made = i + 1;
                        }
                    }
                    break :blk try o.concat(u_rows[0..n], 0);
                };
                gated_joined = try fwd.absorbValueGatedRows(&o, u_joined, gate_joined, L.attn, L.geometry);
            } else {
                var gated: [max_rows]Arr = undefined;
                var gated_made: usize = 0;
                defer for (gated[0..gated_made]) |g| {
                    api.free(g);
                };
                var front: [max_rows]Front = undefined;
                var front_made: usize = 0;
                defer for (front[0..front_made]) |*f| f.deinit();
                const q_full = proj.q_full.?;
                if (joined_attn) {
                    var qs: [max_rows]Arr = undefined;
                    var raws: [max_rows]?Arr = undefined;
                    var gts: [max_rows]Arr = @splat(none);
                    var cs: [max_rows]Arr = @splat(none);
                    var pes: [max_rows]Arr = @splat(none);
                    defer for (cs[0..n], pes[0..n], gts[0..n]) |a, b, d| {
                        api.free(a);
                        api.free(b);
                        api.free(d);
                    };
                    for (segs, 0..) |sg, i| {
                        var row: Ops = .{ .s = self.s };
                        defer row.deinit();
                        const lent = self.lend(sg.request);
                        defer lent.end();
                        const ri: c_int = @intCast(i);
                        const st = &sg.request.state[l];
                        const c_bf = try row.cast(try row.slice(proj.c, 0, ri, ri + 1), .bfloat16);
                        const pe_bf = try row.cast(try row.slice(proj.k_pe, 0, ri, ri + 1), .bfloat16);
                        sg.request.version += 1;
                        try hy4_kv.writeRingLatent(self.s, c.window, sg.request.kv, st, c_bf, pe_bf, p0[i], 1);
                        const sl = &st.sliding;
                        qs[i] = try o.slice(q_full, 1, ri, ri + 1);
                        raws[i] = if (proj.q_raw) |qr| try o.slice(qr, 1, ri, ri + 1) else null;
                        gts[i] = try Ops.share(try row.slice(gate_joined, 0, ri, ri + 1));
                        cs[i] = try Ops.share(try hy4_kv.latentRange(sg.request.kv, &row, sl, 0, win_w));
                        pes[i] = try Ops.share(try row.slice(sl.k_pe.?, 0, 0, win_w));
                    }
                    @memset(gated[0..n], none);
                    gated_made = n;
                    try fwd.attendJoinedGated(self.gpa, &o, gated[0..n], qs[0..n], raws[0..n], gts[0..n], cs[0..n], pes[0..n], L.attn, L.geometry);
                } else for (segs, 0..) |sg, i| {
                    const ri: c_int = @intCast(i);
                    gated[i] = none;
                    gated_made += 1;
                    const fi: FrontIn = .{
                        .h = try o.slice(hs, 0, ri, ri + 1),
                        .post_a = try o.slice(mixed.post, 0, ri, ri + 1),
                        .x = try o.slice(x_joined, 0, ri, ri + 1),
                        .x_bf = null,
                        .p = .{
                            .q = try o.slice(q_full, 1, ri, ri + 1),
                            .c = try o.slice(proj.c, 0, ri, ri + 1),
                            .k_pe = try o.slice(proj.k_pe, 0, ri, ri + 1),
                            .q_resid = try o.slice(proj.q_resid, 0, ri, ri + 1),
                            .q_raw = if (proj.q_raw) |qr| try o.slice(qr, 1, ri, ri + 1) else null,
                        },
                        .gate = try o.slice(gate_joined, 0, ri, ri + 1),
                        .keys = if (keys_joined) |k| try o.slice(k, 0, ri, ri + 1) else null,
                        .gated = &gated[i],
                    };
                    const lent = self.lend(sg.request);
                    defer lent.end();
                    front[i] = try self.layerFrontWith(l, fi.h, null, null, 1, p0[i] + 1, p0[i], fi, null);
                    front_made += 1;
                }
                gated_joined = try o.concat(gated[0..n], 0);
            }
            var o_left: fwd.OLeft = .normed;
            const offered: ?*fwd.OLeft = if (tp_mod.on())
                (if (api.streamIsGpu(self.s)) &o_left else null)
            else if (fwd.oPartsReady(&o, hs, L.mix_ffn, L.attn))
                &o_left
            else
                null;
            const y_joined = try fwd.outputWhole(&o, gated_joined, L.attn, L.geometry, offered);
            const em = try fwd.expandWhole(&o, hs, mixed.post, y_joined, o_left, L.attn, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
            mid = try o.result(em.m);
            post_f = try o.result(em.mixed.post);
            fx = try o.result(em.mixed.x);
        }
        const want_ahead = l + 1 < c.layers and (self.layers[l + 1].engram == null or engram_joined == null);
        const next_mix: ?fwd.NextMix = if (want_ahead) .{ .mix = self.layers[l + 1].mix_attn, .n = hc, .magnitude = c.hc_magnitude, .eps = c.hc_eps, .norm_eps = c.eps, .norm_w = self.layers[l + 1].input_norm } else null;
        var mctx = self.moeCtx();
        mctx.routed_nax = self.rows_lm_head_nax orelse false;
        const fy = try hy4_moe.ffnFor(mctx, l, fx, .{ .h = mid, .post = post_f, .next = next_mix });
        var next_hs: Arr = undefined;
        var next_ahead: ?fwd.Mixed = null;
        if (fy.expanded) {
            next_hs = fy.y;
            next_ahead = fy.next;
        } else {
            defer api.free(fy.y);
            var bo: Ops = .{ .s = self.s };
            defer bo.deinit();
            next_hs = try bo.result(try fwd.expand(&bo, mid, post_f, fy.y));
        }
        hy4_kv.freeMixed(ahead);
        ahead = next_ahead;
        api.free(hs);
        hs = next_hs;
    }
    const logits = try self.readoutStreams(hs, .all);
    errdefer if (logits.ctx != null) api.free(logits);
    if (logits.ctx == null and !api.engine.dryOn()) try api.eval(hs);
    const env = self.kvEnv();
    for (segs, 0..) |sg, i| {
        const lent = self.lend(sg.request);
        defer lent.end();
        if (self.keep_hidden) {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            try hy4_kv.keepHiddenRow(env, sg.request.kvMut(), &o, try o.slice(hs, 0, @intCast(i), @intCast(i + 1)));
        }
        try hy4_kv.appendHistory(env, sg.request.kvMut(), &.{sg.id});
        sg.request.pos += 1;
    }
    // Persistent writes land eagerly. Keep the pass open for the scheduler's
    // per-request logits writes and subsequent evaluation.
    return logits;
}

noinline fn attendLatentGroup(
    self: *Model,
    o: *Ops,
    l: usize,
    q_lat_rows: Arr,
    q_pe_rows: Arr,
    c_all: Arr,
    kpe_all: Arr,
    keys_joined: ?Arr,
    idx_q_joined: ?Arr,
    idx_hw_joined: ?Arr,
    r0: c_int,
    r1: c_int,
    p0_i: c_int,
) !Arr {
    const t = r1 - r0;
    if (t == 1) return attendLatentSingleRow(self, o, l, q_lat_rows, q_pe_rows, c_all, kpe_all, keys_joined, idx_q_joined, idx_hw_joined, r0, p0_i);
    var row: Ops = .{ .s = self.s };
    defer row.deinit();
    const L = &self.layers[l];
    const req_ = self.req();
    const st = &req_.state[l];
    const kv = req_.kv;
    const env = self.kvEnv();
    req_.version += 1;
    const n_pos = p0_i + t;
    const c_g = try row.slice(c_all, 0, r0, r1);
    const kpe_g = try row.slice(kpe_all, 0, r0, r1);
    const ql_g = try row.transpose(try row.slice(q_lat_rows, 0, r0, r1), &.{ 1, 0, 2 });
    const qp_g = try row.transpose(try row.slice(q_pe_rows, 0, r0, r1), &.{ 1, 0, 2 });
    const u: Arr = if (L.indexer) |iw| blk: {
        try hy4_kv.appendLatent(kv, &row, st, c_g, kpe_g);
        const ig = self.indexerGeometry();
        const keys_g = try row.slice(keys_joined.?, 0, r0, r1);
        try hy4_kv.poolClosed(&row, st, keys_g, iw, ig, if (env.journals(t)) &req_.key_journal[l] else null, env.journal_rows_cap);
        const keys = hy4_kv.sparseKeys(kv, st);
        const sp = &st.sparse;
        const thr = ig.group_topk * ig.ratio;
        if (n_pos <= thr or sp.pooled == null) {
            break :blk try fwd.causalLatent(&row, ql_g, qp_g, try hy4_kv.latentRange(kv, &row, &keys, 0, n_pos), try row.slice(keys.k_pe.?, 0, 0, n_pos), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
        }
        const all = try row.slice(sp.pooled.?.buf(0), 0, 0, @intCast(sp.pooled.?.used));
        if (p0_i < thr) {
            const cut = thr - p0_i;
            const idx_q_s = try row.slice(idx_q_joined.?, 0, r0 + cut, r1);
            const idx_hw_s = try row.slice(idx_hw_joined.?, 0, r0 + cut, r1);
            const sel = try fwd.recalledFromProjected(&row, idx_q_s, idx_hw_s, all, ig, thr, n_pos);
            if (self.keep_hidden) try hy4_kv.keepPicks(env, req_.kvMut(), &row, l, sel.rows, sel.keep, cut, env.journals(t));
            const flat = try row.reshape(sel.rows, &.{(t - cut) * fwd.selectedWidth(sel.rows)});
            const u_dense = try fwd.causalLatent(&row, try row.slice(ql_g, 1, 0, cut), try row.slice(qp_g, 1, 0, cut), try hy4_kv.latentRange(kv, &row, &keys, 0, thr), try row.slice(keys.k_pe.?, 0, 0, thr), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
            const u_sparse = try fwd.rowsLatent(&row, try row.slice(ql_g, 1, cut, t), try row.slice(qp_g, 1, cut, t), try hy4_kv.latentAt(kv, &row, &keys, flat), try row.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry);
            break :blk try row.concat(&.{ u_dense, u_sparse }, 1);
        }
        const idx_q_g = try row.slice(idx_q_joined.?, 0, r0, r1);
        const idx_hw_g = try row.slice(idx_hw_joined.?, 0, r0, r1);
        const sel = try fwd.recalledFromProjected(&row, idx_q_g, idx_hw_g, all, ig, p0_i, n_pos);
        if (self.keep_hidden) try hy4_kv.keepPicks(env, req_.kvMut(), &row, l, sel.rows, sel.keep, 0, env.journals(t));
        const flat = try row.reshape(sel.rows, &.{t * fwd.selectedWidth(sel.rows)});
        break :blk try fwd.rowsLatent(&row, ql_g, qp_g, try hy4_kv.latentAt(kv, &row, &keys, flat), try row.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry);
    } else blk: {
        const w: c_int = @intCast(self.config.window);
        const c_bf = try row.cast(c_g, .bfloat16);
        const pe_bf = try row.cast(kpe_g, .bfloat16);
        const fresh = try hy4_kv.freshRows(kv, &row, &row, c_bf, pe_bf);
        var win = try hy4_kv.windowKeys(self.s, self.config.window, &row, st, &fresh, p0_i);
        const s0: c_int = @max(0, p0_i - w + 1);
        const c_win = try hy4_kv.latentRange(kv, &row, &win, s0 - win.base, n_pos - win.base);
        const pe_win = try row.slice(win.k_pe.?, 0, s0 - win.base, n_pos - win.base);
        const out_u = try fwd.causalLatent(&row, ql_g, qp_g, c_win, pe_win, L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i - s0, .window = w, .ring_p0 = p0_i } });
        if (kv.scheme != .off and hy4_latent.appendApplies(row.s, c_bf, pe_bf, kv.group_size, kv.bits, w)) {
            try hy4_kv.writeRingLatent(self.s, self.config.window, kv, st, c_bf, pe_bf, p0_i, t);
        } else {
            try hy4_kv.writeRing(self.s, self.config.window, st, &fresh, p0_i, t);
        }
        break :blk out_u;
    };
    return o.own(try row.result(try row.contiguous(try row.transpose(u, &.{ 1, 0, 2 }))));
}

pub fn extendGroups(self: *Model, groups: []const Group) !Arr {
    const max_rows: usize = @intCast(trellis.project_rows.NAX_ROWS_MAX);
    const n = groups.len;
    var total: usize = 0;
    for (groups) |g| {
        const t = g.ids.len;
        if (t == 0 or t > @as(usize, @intCast(fwd.verify_rows_max))) return error.Hy4RowsWidth;
        total += t;
    }
    if (n == 0 or n > max_rows or total > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Hy4RowsWidth;
    const prev_phase = Model.beginPass(if (total == n) .decode else .mtp_verify, n, total);
    defer _ = api.engine.setPassPhase(prev_phase);
    for (groups, 0..) |g, i| for (groups[0..i]) |other| {
        if (other.request == g.request) return error.Hy4RowsSameRequest;
    };
    errdefer {
        for (groups) |g| g.request.reset();
    }
    const c = self.config;
    const hc: c_int = @intCast(c.hc_mult);
    var ids_buf: [max_rows]u32 = undefined;
    var flat_pos: [max_rows]c_int = undefined;
    var p0: [max_rows]c_int = undefined;
    var start: [max_rows + 1]usize = undefined;
    var at: usize = 0;
    for (groups, 0..) |g, i| {
        p0[i] = @intCast(g.request.pos);
        start[i] = at;
        for (g.ids, 0..) |id, k| {
            ids_buf[at + k] = id;
            flat_pos[at + k] = g.request.ropePosition(g.request.pos + k);
        }
        at += g.ids.len;
        g.request.dropPicks();
    }
    start[n] = at;
    var scratch: JoinedEngram = undefined;
    const engram_joined = scratch.prepare(self, groups, total);
    const engram_pf = scratch.pf;
    defer if (engram_pf) |pf| pf.finish();
    var hs = try self.embedStreams(ids_buf[0..total]);
    defer api.free(hs);
    var bindings: WaveBindings = .{};
    defer bindings.deinit();
    var ahead: ?fwd.Mixed = null;
    defer hy4_kv.freeMixed(ahead);
    const kv = groups[0].request.kv;
    const same_kv = for (groups[1..]) |g| {
        if (!std.meta.eql(g.request.kv, kv)) break false;
    } else true;
    const win_w: c_int = @intCast(c.window);
    const all_past_pos = blk: {
        var ok = true;
        for (p0[0..n]) |p| ok = ok and p >= win_w;
        break :blk ok;
    };
    var max_t: c_int = 0;
    for (groups) |g| max_t = @max(max_t, @as(c_int, @intCast(g.ids.len)));
    for (0..c.layers) |l| {
        const exact = api.engine.exactF32();
        defer exact.end();
        const L = &self.layers[l];
        if (L.engram != null and engram_joined != null) {
            const d = try self.engramDeltaWith(l, hs, engram_joined, @intCast(total), engram_pf);
            api.free(hs);
            hs = d;
        }
        var mid: Arr = none;
        var post_f: Arr = none;
        var fx: Arr = none;
        defer {
            api.free(mid);
            api.free(post_f);
            api.free(fx);
        }
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const mixed = ahead orelse try fwd.mixNorm(&o, hs, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
            const x_joined = mixed.x;
            const project = if (self.tap == null) &fwd.projectRowsJoined else &fwd.projectRowsJoinedFull;
            const proj = try project(&o, x_joined, L.attn, L.geometry, flat_pos[0..total], .bfloat16, .float32);
            const gate_joined = try fwd.linearSpans(&o, x_joined, L.attn.gate, self.span_rows);
            const fast_joined = proj.q_pe_rows != null and self.tap == null;
            var keys_joined: ?Arr = null;
            var idx_hw_joined: ?Arr = null;
            if (L.indexer) |iw| {
                if (fast_joined and fwd.horizFrontOn()) {
                    const th = try fwd.tokenKeysAndHeadWeights(&o, x_joined, iw, self.indexerGeometry());
                    keys_joined = th.keys;
                    idx_hw_joined = th.hw;
                } else {
                    keys_joined = try fwd.tokenKeys(&o, x_joined, iw, self.indexerGeometry());
                }
            }
            const can_join = total >= 2 and L.indexer == null and self.tap == null and same_kv and kv.scheme != .off and
                hy4_latent.appendFits(self.s, max_t, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits, win_w) and
                hy4_latent.ringWindowsFits(self.s, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits);
            const all_past = all_past_pos or self.warm_grouped;
            const joined_attn = can_join and plan.choose(@src(), bool, all_past);
            var gated_joined: Arr = undefined;
            if (fast_joined) {
                const q_lat_rows = try fwd.absorbQueryRows(&o, proj.q_raw.?, L.attn, L.geometry);
                const idx_q_joined: ?Arr = if (L.indexer) |iw| try fwd.linearF32(&o, proj.q_resid, iw.query) else null;
                if (idx_hw_joined == null) {
                    idx_hw_joined = if (L.indexer) |iw| try o.cast(try fwd.linearF32(&o, x_joined, iw.head_weight), .float32) else null;
                }
                const u_joined: Arr = if (fusedFits(self, l, n, total, same_kv, kv))
                    try fusedAttention(self, &o, &bindings, l, groups, p0[0..n], proj, q_lat_rows, keys_joined, idx_q_joined, idx_hw_joined)
                else blk_attn: {
                    if (joined_attn) {
                        var c_parts: [max_rows]Arr = @splat(none);
                        var pe_parts: [max_rows]Arr = @splat(none);
                        defer for (c_parts[0..n], pe_parts[0..n]) |a, b| {
                            api.free(a);
                            api.free(b);
                        };
                        for (groups, 0..) |g, i| {
                            var row: Ops = .{ .s = self.s };
                            defer row.deinit();
                            const lent = self.lend(g.request);
                            defer lent.end();
                            const r0: c_int = @intCast(start[i]);
                            const r1: c_int = @intCast(start[i + 1]);
                            const t: c_int = r1 - r0;
                            const st = &g.request.state[l];
                            const c_bf = try row.cast(try row.slice(proj.c, 0, r0, r1), .bfloat16);
                            const pe_bf = try row.cast(try row.slice(proj.k_pe, 0, r0, r1), .bfloat16);
                            g.request.version += 1;
                            if (t == 1) {
                                try hy4_kv.writeRingLatent(self.s, c.window, g.request.kv, st, c_bf, pe_bf, p0[i], 1);
                                const sl = &st.sliding;
                                c_parts[i] = try Ops.share(try row.reshape(try hy4_kv.latentRange(g.request.kv, &row, sl, 0, win_w), &.{ 1, win_w, L.geometry.latent }));
                                pe_parts[i] = try Ops.share(try row.reshape(try row.slice(sl.k_pe.?, 0, 0, win_w), &.{ 1, win_w, L.geometry.rope }));
                            } else {
                                const sl = &st.sliding;
                                var idx_vals: [fwd.verify_rows_max]u32 = undefined;
                                const n_save: usize = @intCast(t - 1);
                                for (0..n_save) |k| idx_vals[k] = @intCast(@mod(p0[i] + 1 + @as(c_int, @intCast(k)), win_w));
                                const idx_arr = try row.own(try api.newData(&idx_vals, &[_]c_int{@intCast(n_save)}, .uint32));
                                const saved_c = try hy4_kv.latentAt(g.request.kv, &row, sl, idx_arr);
                                const saved_pe = try row.take(sl.k_pe.?, idx_arr, 0);
                                try hy4_kv.writeRingLatent(self.s, c.window, g.request.kv, st, c_bf, pe_bf, p0[i], t);
                                // 2-plane `sym_i8_gs16`: `c` (uint8) + `c_scales` (f16), zero `c_biases`.
                                const built = try hy4_latent.ringWindows(row.s, sl.c.?, sl.c_scales.?, sl.k_pe.?, saved_c, saved_pe, p0[i], t, win_w, kv.group_size);
                                c_parts[i] = built.c;
                                pe_parts[i] = built.pe;
                            }
                        }
                        var join_o: Ops = .{ .s = self.s };
                        defer join_o.deinit();
                        const c_l = if (n == 1) c_parts[0] else try join_o.concat(c_parts[0..n], 0);
                        const pe_l = if (n == 1) pe_parts[0] else try join_o.concat(pe_parts[0..n], 0);
                        break :blk_attn try o.own(try join_o.result(try fwd.attendJoinedLatentStacked(&join_o, q_lat_rows, proj.q_pe_rows.?, c_l, pe_l, L.attn, L.geometry)));
                    }
                    var u_rows: [max_rows]Arr = @splat(none);
                    var u_made: usize = 0;
                    defer for (u_rows[0..u_made]) |u| {
                        api.free(u);
                    };
                    var row_o: Ops = .{ .s = self.s };
                    defer row_o.deinit();
                    for (groups, 0..) |g, i| {
                        const r0: c_int = @intCast(start[i]);
                        const r1: c_int = @intCast(start[i + 1]);
                        const lent = self.lend(g.request);
                        defer lent.end();
                        const u_i = try attendLatentGroup(self, &row_o, l, q_lat_rows, proj.q_pe_rows.?, proj.c, proj.k_pe, keys_joined, idx_q_joined, idx_hw_joined, r0, r1, p0[i]);
                        try api.set(&u_rows[i], u_i);
                        u_made = i + 1;
                    }
                    break :blk_attn try o.concat(u_rows[0..n], 0);
                };
                gated_joined = try fwd.absorbValueGatedRows(&o, u_joined, gate_joined, L.attn, L.geometry);
            } else {
                var gated: [max_rows]Arr = undefined;
                var gated_made: usize = 0;
                defer for (gated[0..gated_made]) |g| {
                    api.free(g);
                };
                var front: [max_rows]Front = undefined;
                var front_made: usize = 0;
                defer for (front[0..front_made]) |*f| f.deinit();
                const q_full = proj.q_full.?;
                for (groups, 0..) |g, i| {
                    const r0: c_int = @intCast(start[i]);
                    const r1: c_int = @intCast(start[i + 1]);
                    const t: c_int = r1 - r0;
                    gated[i] = none;
                    gated_made += 1;
                    const fi: FrontIn = .{
                        .h = try o.slice(hs, 0, r0, r1),
                        .post_a = try o.slice(mixed.post, 0, r0, r1),
                        .x = try o.slice(x_joined, 0, r0, r1),
                        .x_bf = null,
                        .p = .{
                            .q = try o.slice(q_full, 1, r0, r1),
                            .c = try o.slice(proj.c, 0, r0, r1),
                            .k_pe = try o.slice(proj.k_pe, 0, r0, r1),
                            .q_resid = try o.slice(proj.q_resid, 0, r0, r1),
                            .q_raw = if (proj.q_raw) |qr| try o.slice(qr, 1, r0, r1) else null,
                        },
                        .gate = try o.slice(gate_joined, 0, r0, r1),
                        .keys = if (keys_joined) |k| try o.slice(k, 0, r0, r1) else null,
                        .gated = &gated[i],
                    };
                    const lent = self.lend(g.request);
                    defer lent.end();
                    front[i] = try self.layerFrontWith(l, fi.h, null, null, t, p0[i] + t, p0[i], fi, null);
                    front_made += 1;
                }
                gated_joined = try o.concat(gated[0..n], 0);
            }
            var o_left: fwd.OLeft = .normed;
            const offered: ?*fwd.OLeft = if (tp_mod.on())
                (if (api.streamIsGpu(self.s)) &o_left else null)
            else if (fwd.oPartsReady(&o, hs, L.mix_ffn, L.attn))
                &o_left
            else
                null;
            const y_joined = try fwd.outputWhole(&o, gated_joined, L.attn, L.geometry, offered);
            const em = try fwd.expandWhole(&o, hs, mixed.post, y_joined, o_left, L.attn, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
            mid = try o.result(em.m);
            post_f = try o.result(em.mixed.post);
            fx = try o.result(em.mixed.x);
        }
        const want_ahead = l + 1 < c.layers and (self.layers[l + 1].engram == null or engram_joined == null);
        const next_mix: ?fwd.NextMix = if (want_ahead) .{ .mix = self.layers[l + 1].mix_attn, .n = hc, .magnitude = c.hc_magnitude, .eps = c.hc_eps, .norm_eps = c.eps, .norm_w = self.layers[l + 1].input_norm } else null;
        var mctx = self.moeCtx();
        mctx.routed_nax = self.rows_lm_head_nax orelse false;
        const fy = try hy4_moe.ffnFor(mctx, l, fx, .{ .h = mid, .post = post_f, .next = next_mix });
        var next_hs: Arr = undefined;
        var next_ahead: ?fwd.Mixed = null;
        if (fy.expanded) {
            next_hs = fy.y;
            next_ahead = fy.next;
        } else {
            defer api.free(fy.y);
            var bo: Ops = .{ .s = self.s };
            defer bo.deinit();
            next_hs = try bo.result(try fwd.expand(&bo, mid, post_f, fy.y));
        }
        hy4_kv.freeMixed(ahead);
        ahead = next_ahead;
        api.free(hs);
        hs = next_hs;
    }
    const logits = try self.readoutStreams(hs, .all);
    errdefer if (logits.ctx != null) api.free(logits);
    if (logits.ctx == null and !api.engine.dryOn()) try api.eval(hs);
    const env = self.kvEnv();
    for (groups, 0..) |g, i| {
        const lent = self.lend(g.request);
        defer lent.end();
        if (self.keep_hidden) {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            try hy4_kv.keepHidden(env, g.request.kvMut(), try o.slice(hs, 0, @intCast(start[i]), @intCast(start[i + 1])));
        }
        try hy4_kv.appendHistory(env, g.request.kvMut(), g.ids);
        g.request.pos += g.ids.len;
    }
    // Persistent writes land eagerly. Keep the pass open for the scheduler's
    // per-request logits writes and subsequent evaluation.
    return logits;
}

const JoinedSlot = struct {
    req: *Request,
    start: c_int,
    t: c_int,
    p0: c_int,
};

const Planes = struct {
    c: Arr,
    scales: ?Arr,
    pe: Arr,

    fn from(ring: *const hy4_kv.SlidingRing) Planes {
        return .{ .c = ring.c.?, .scales = ring.c_scales, .pe = ring.k_pe.? };
    }
};

// Sliding layers share the same positions, window and wave partition for one forward.
// Sparse picks can vary by layer, so only their unused bindings are shared.
const WaveBindings = struct {
    sliding: [16 / joined_msl.ring_wave]Arr = @splat(none),
    picks: Arr = none,
    keep: Arr = none,

    fn deinit(self: *WaveBindings) void {
        for (self.sliding) |a| api.free(a);
        api.free(self.picks);
        api.free(self.keep);
    }

    fn empty(dst: *Arr, dtype: api.Dtype) !Arr {
        const zero: u32 = 0;
        if (dst.ctx == null) dst.* = try api.newData(&zero, &.{1}, dtype);
        return dst.*;
    }
};

const Wave = struct {
    caches: [joined_msl.wave]Planes = undefined,
    meta: joined_msl.Meta,
    picks: [joined_msl.wave]Arr = undefined,
    keep: [joined_msl.wave]Arr = undefined,
    selected: usize = 0,
    offset: c_int = 0,

    fn prepareSparse(w: *Wave, self: *Model, hold: *Ops, l: usize, slot: JoinedSlot, i: usize, rows: []joined_msl.Row, proj: fwd.ProjectedJoined, keys: Arr, iq: Arr, hw: Arr) !void {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const req = slot.req;
        const st = &req.state[l];
        var ig = self.indexerGeometry();
        ig.rotary = req.rotary();
        const end = slot.start + slot.t;
        const n = slot.p0 + slot.t;
        const env = self.kvEnv();
        const journal = env.journals(slot.t);
        try hy4_kv.appendLatent(req.kv, &o, st, try o.slice(proj.c, 0, slot.start, end), try o.slice(proj.k_pe, 0, slot.start, end));
        try hy4_kv.poolClosed(&o, st, try o.slice(keys, 0, slot.start, end), self.layers[l].indexer.?, ig, if (journal) &req.key_journal[l] else null, env.journal_rows_cap);
        w.caches[i] = Planes.from(&hy4_kv.sparseKeys(req.kv, st));
        const sp = &st.sparse;
        const thr = ig.group_topk * ig.ratio;
        const cut = if (sp.pooled == null) slot.t else std.math.clamp(thr - slot.p0, 0, slot.t);
        var width: c_int = 0;
        if (cut < slot.t) {
            const pool = try o.slice(sp.pooled.?.buf(0), 0, 0, @intCast(sp.pooled.?.used));
            const sel = try fwd.recalledFromProjected(&o, try o.slice(iq, 0, slot.start + cut, end), try o.slice(hw, 0, slot.start + cut, end), pool, ig, slot.p0 + cut, n);
            if (self.keep_hidden) try hy4_kv.keepPicks(env, req.kvMut(), &o, l, sel.rows, sel.keep, cut, journal);
            width = fwd.selectedWidth(sel.rows);
            const shape = [_]c_int{(slot.t - cut) * width};
            w.picks[w.selected] = try hold.own(try o.result(try o.reshape(sel.rows, &shape)));
            w.keep[w.selected] = try hold.own(try o.result(try o.reshape(sel.keep, &shape)));
            w.selected += 1;
        }
        for (rows, 0..) |*r, j| r.* = joined_msl.Row.sparse(@intCast(i), slot.p0, @intCast(j), cut, width, w.offset);
        w.offset += (slot.t - cut) * width;
    }

    fn launch(w: *Wave, o: *Ops, bindings: *WaveBindings, slots: usize, count: c_int, meta: Arr, q: Arr, qp: Arr, sinks: Arr, fresh: ?Planes, window: c_int, dst: Arr) !Arr {
        const kv8 = w.caches[0].scales != null;
        const ring = fresh != null;
        const shape = api.getShape(q);
        var ins: [30]Arr = undefined;
        ins[0] = q;
        ins[1] = meta;
        ins[2] = sinks;
        var at: usize = 3;
        if (fresh) |f| {
            ins[at] = qp;
            at += 1;
            ins[at] = f.c;
            at += 1;
            if (f.scales) |sc| {
                ins[at] = sc;
                at += 1;
            }
            ins[at] = f.pe;
            at += 1;
        } else {
            ins[3] = qp;
            ins[4] = switch (w.selected) {
                0 => try WaveBindings.empty(&bindings.picks, .uint32),
                1 => w.picks[0],
                else => try o.own(try api.concat(w.picks[0..w.selected], 0)),
            };
            ins[5] = switch (w.selected) {
                0 => try WaveBindings.empty(&bindings.keep, .bool_),
                1 => w.keep[0],
                else => try o.own(try api.concat(w.keep[0..w.selected], 0)),
            };
            at = 6;
        }
        for (0..if (ring and kv8) joined_msl.ring_wave else joined_msl.wave) |i| {
            const p = w.caches[@min(i, slots - 1)];
            ins[at] = p.c;
            ins[at + 1] = p.pe;
            at += 2;
            if (p.scales) |sc| {
                ins[at] = sc;
                at += 1;
            }
        }
        var cfg: api.KernelConfig = .{ .grid = .{ shape[1] * 256, count, 1 }, .group = .{ 256, 1, 1 } };
        try cfg.addOutput(&.{ shape[1], shape[0], 512 }, .float32);
        try cfg.addTemplate("H", .{ .int = shape[1] });
        if (ring) try cfg.addTemplate("W", .{ .int = window });
        const kernel = if (ring)
            (if (kv8) try joinedKernel(true, true) else try joinedKernel(true, false))
        else
            (if (kv8) try joinedKernel(false, true) else try joinedKernel(false, false));
        return api.launchInto(kernel, ins[0..at], &cfg, dst);
    }
};

var joined_kernel: [2][2]?api.Kernel = @splat(@splat(null));

fn joinedKernel(comptime ring: bool, comptime kv8: bool) !api.Kernel {
    const slot = &joined_kernel[@intFromBool(ring)][@intFromBool(kv8)];
    const names = comptime joined_msl.inputs(ring, kv8);
    if (slot.* == null) slot.* = try api.createKernel(joined_msl.name(ring, kv8), names, &.{"out"}, comptime joined_msl.source(ring, kv8), "", true, false);
    return slot.*.?;
}

fn fusedFits(self: *Model, l: usize, n: usize, total: usize, same_kv: bool, kv: @import("../kv_quant.zig").KVQuantConfig) bool {
    const g = self.layers[l].geometry;
    const sinks = self.layers[l].attn.sinks;
    const kv_ok = kv.scheme == .off or (kv.bits == 8 and kv.group_size == 16);
    // The vector tile owns 16 latent and two RoPE elements per lane.
    // The unabsorbed QK width fixes the score multiplier at 1/sqrt(256).
    return n >= 2 and n <= 16 and total <= 64 and same_kv and kv_ok and api.isStream(self.s) and api.streamIsGpu(self.s) and
        g.latent == 512 and g.rope == 64 and g.nope == 192 and self.config.window > 0 and
        (api.dtype(sinks) == .float32 or api.dtype(sinks) == .bfloat16) and std.mem.eql(c_int, api.getShape(sinks), &.{g.heads});
}

noinline fn fusedAttention(self: *Model, o: *Ops, bindings: *WaveBindings, l: usize, batch: anytype, p0: []const c_int, proj: fwd.ProjectedJoined, ql: Arr, keys: ?Arr, iq: ?Arr, hw: ?Arr) !Arr {
    var work: Ops = .{ .s = self.s };
    defer work.deinit();
    const kv = batch[0].request.kv;
    const window: c_int = @intCast(self.config.window);
    const qp = proj.q_pe_rows.?;
    // A one-token write only evicts a key outside its own window. It can
    // read the committed cache through the same bindings as a dense prefix.
    const committed = batch.len < joined_msl.ring_wave and keys == null and api.getShape(ql)[0] == batch.len and kv.scheme != .off and
        hy4_latent.appendFits(self.s, 1, 512, 64, kv.group_size, kv.bits, window);
    const ring = keys == null and !committed;
    const wave_size = if (ring and kv.scheme != .off) joined_msl.ring_wave else joined_msl.wave;
    const fresh = if (ring) try hy4_kv.freshRows(kv, &work, &work, proj.c, proj.k_pe) else null;
    var slots: [16]JoinedSlot = undefined;
    var total: c_int = 0;
    for (batch, 0..) |b, i| {
        const t: c_int = if (@TypeOf(b) == Seg) 1 else @intCast(b.ids.len);
        slots[i] = .{ .req = b.request, .p0 = p0[i], .start = total, .t = t };
        total += t;
    }
    var dst: Arr = none;
    errdefer api.free(dst);
    var base: usize = 0;
    while (base < batch.len) : (base += wave_size) {
        var hold: Ops = .{ .s = self.s };
        defer hold.deinit();
        const run = slots[base..@min(batch.len, base + wave_size)];
        var wave: Wave = .{ .meta = .{ .offset = run[0].start, .total = total } };
        var count: usize = 0;
        for (run, 0..) |slot, i| {
            const lent = self.lend(slot.req);
            defer lent.end();
            slot.req.version += 1;
            const rows = wave.meta.rows[count..][0..@intCast(slot.t)];
            if (fresh) |*f| {
                const st = &slot.req.state[l];
                wave.caches[i] = if (slot.p0 == 0) Planes.from(f) else Planes.from(&st.sliding);
                for (rows, 0..) |*r, j| r.* = joined_msl.Row.window(@intCast(i), slot.start, slot.p0, @intCast(j), window);
            } else if (committed) {
                const st = &slot.req.state[l];
                const end = slot.start + 1;
                try hy4_kv.writeRingLatent(self.s, self.config.window, kv, st, try hold.slice(proj.c, 0, slot.start, end), try hold.slice(proj.k_pe, 0, slot.start, end), slot.p0, 1);
                wave.caches[i] = Planes.from(&st.sliding);
                rows[0] = joined_msl.Row.committed(@intCast(i), slot.p0, window);
            } else try wave.prepareSparse(self, &hold, l, slot, i, rows, proj, keys.?, iq.?, hw.?);
            count += rows.len;
        }
        const shape = [_]c_int{joined_msl.Meta.words(@intCast(count))};
        const meta = if (keys == null) blk: {
            const cached = &bindings.sliding[base / wave_size];
            if (cached.ctx == null) cached.* = try api.newData(&wave.meta, &shape, .int32);
            break :blk cached.*;
        } else try hold.own(try api.newData(&wave.meta, &shape, .int32));
        const out = try wave.launch(&hold, bindings, run.len, @intCast(count), meta, ql, qp, self.layers[l].attn.sinks, if (fresh) |*f| Planes.from(f) else null, window, dst);
        api.free(dst);
        dst = out;
        // A later verify row can evict a key still visible to an earlier one.
        if (fresh) |f| try storeWave(self, l, run, f, meta, @intCast(count), window);
    }
    const result = dst;
    dst = none;
    // The joined value projection accepts a row-major view and consumes its transpose.
    return o.transpose(try o.own(result), &.{ 1, 0, 2 });
}

var copy_ring_kernel: ?api.Kernel = null;

fn storeWave(self: *Model, l: usize, run: []const JoinedSlot, f: hy4_kv.SlidingRing, meta: Arr, count: c_int, window: c_int) !void {
    if (f.c_scales != null and for (run) |slot| {
        const sl = slot.req.state[l].asSlidingConst() orelse break false;
        if (slot.t > window or sl.c == null) break false;
    } else true) {
        if (copy_ring_kernel == null) copy_ring_kernel = try api.createKernel(joined_msl.copy_name, joined_msl.copy_inputs, joined_msl.copy_outputs, joined_msl.copy_source, "", true, false);
        var cfg: api.KernelConfig = .{ .grid = .{ 128, count, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addTemplate("W", .{ .int = window });
        var dsts: [joined_msl.copy_outputs.len]Arr = undefined;
        for (0..joined_msl.ring_wave) |i| {
            const sl = &run[@min(i, run.len - 1)].req.state[l].sliding;
            dsts[3 * i ..][0..3].* = .{ sl.c.?, sl.c_scales.?, sl.k_pe.? };
        }
        for (dsts) |dst| try cfg.addOutput(api.getShape(dst), api.dtype(dst));
        try api.launchInPlace(copy_ring_kernel.?, &.{ f.c.?, f.c_scales.?, f.k_pe.?, meta }, &cfg, &dsts);
        for (run) |slot| slot.req.state[l].sliding.ring = slot.p0 + slot.t;
        return;
    }
    for (run) |slot| {
        var row: Ops = .{ .s = self.s };
        defer row.deinit();
        const end = slot.start + slot.t;
        const st = &slot.req.state[l];
        const can_copy = f.c_scales != null and slot.t <= window and if (st.asSlidingConst()) |sl| sl.c != null else false;
        if (can_copy) {
            const sl = &st.sliding;
            try hy4_latent.copyRing(self.s, .{ f.c.?, f.c_scales.?, f.k_pe.? }, .{ sl.c.?, sl.c_scales.?, sl.k_pe.? }, slot.t, slot.start, slot.p0, 0, window);
            sl.ring = slot.p0 + slot.t;
        } else {
            var part: hy4_kv.SlidingRing = .{};
            inline for (.{ "c", "c_scales", "k_pe" }) |field| {
                if (@field(f, field)) |a| @field(part, field) = try row.slice(a, 0, slot.start, end);
            }
            try hy4_kv.writeRing(self.s, self.config.window, st, &part, slot.p0, slot.t);
        }
    }
}
