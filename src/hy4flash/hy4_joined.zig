//! Hy4-Flash joined-row and joined-group batched decode/verify forwards (`extendRows`, `extendGroups`,
//! `writeGroupBlock`).
//!
//! Tier-3 orchestrator of the `src/hy4flash/` model split: imports `hy4_model.zig` and lower leaves;
//! never imported by `hy4_weights`, `hy4_kv`, `hy4_moe`, or `hy4_model`.
const std = @import("std");
const builtin = @import("builtin");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = plan.fixed_ring;
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const fwd = @import("hy4_forward.zig");
const hy4_latent = @import("hy4_latent.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_moe = @import("hy4_moe.zig");
const hy4_model = @import("hy4_model.zig");
const exl3 = @import("sushi_exl3");

const Arr = mlx.mlx_array;
const none: Arr = .{ .ctx = null };
const Model = hy4_model.Model;
const Request = hy4_model.Request;
const EngramRows = Model.EngramRows;
const Front = Model.Front;
const FrontIn = Model.FrontIn;

pub const Seg = struct { request: *Request, id: u32 };
pub const Group = struct { request: *Request, ids: []const u32 };

/// The request's next logits block (`forwardServed`'s turn) takes rows `start..stop` of `joined`; `rows` is the load's
/// `logits_rows`, the one shape every path writes, as another is remade, an ask no plan recorded.
pub fn writeGroupBlock(req: *Request, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: mlx.mlx_stream) !Arr {
    return fixed_ring.writeGroupBlock(&req.logits_fixed, &req.logits_turn, joined, start, stop, rows, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Hy4LogitsBlocksHeld,
        else => e,
    };
}

fn engramRowsJoined(self: *Model, segs: []const Seg, pf_ids_out: *?[]u32) !?EngramRows {
    const hash = self.hash orelse return null;
    const env = self.kvEnv();
    const n = segs.len;
    const cols = hash.cols();
    const mods = hash.n_layers;
    const out = try self.gpa.alloc(u32, n * mods * cols);
    errdefer self.gpa.free(out);
    const live = try self.gpa.alloc(f32, n);
    errdefer self.gpa.free(live);
    const pf_ids = try self.gpa.alloc(u32, n * mods * cols);
    errdefer self.gpa.free(pf_ids);
    const row_mixed = try self.gpa.alloc(u32, mods * cols);
    defer self.gpa.free(row_mixed);
    for (segs, 0..) |sg, i| {
        const comp = [_]u32{env.historyId(sg.id)};
        hash.rows(sg.request.history.items, &comp, row_mixed);
        @memcpy(pf_ids[i * mods * cols ..][0 .. mods * cols], row_mixed);
        for (0..mods) |m| {
            @memcpy(out[(m * n + i) * cols ..][0..cols], row_mixed[m * cols ..][0..cols]);
        }
        live[i] = if (env.engramId(sg.id) == self.config.engram.pad_id) 0 else 1;
    }
    pf_ids_out.* = pf_ids;
    return .{ .ids = out, .live = live };
}

/// Runs one request's single-row attention core (sparse or non-joined sliding) over pre-absorbed `q_lat_rows`
/// `[N, H, latent]`, `q_pe_rows` `[N, H, rope]`, and hoisted sparse indexer projections, returning `[1, H, latent]`
/// owned by `o`.
fn attendLatentSingleRow(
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
        try hy4_kv.poolClosed(&row, st, keys_i, iw, ig);
        var keys = hy4_kv.sparseKeys(kv, st);
        const n_pos = p0_i + 1;
        const thr = ig.group_topk * ig.ratio;
        if (n_pos <= thr or st.pooled == null) {
            break :blk try fwd.causalLatent(&row, ql_i, qp_i, try hy4_kv.latentRange(kv, &row, &keys, 0, n_pos), try row.slice(keys.k_pe.?, 0, 0, n_pos), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
        }
        const all = try row.slice(st.pooled.?.buf(0), 0, 0, @intCast(st.pooled.?.used));
        const idx_q_i = try row.slice(idx_q_joined.?, 0, ri, ri + 1);
        const idx_hw_i = try row.slice(idx_hw_joined.?, 0, ri, ri + 1);
        const sel = try fwd.recalledFromProjected(&row, idx_q_i, idx_hw_i, all, ig, p0_i, n_pos);
        if (self.keep_hidden) try hy4_kv.keepPicks(self.s, req_.kvMut(), &row, l, sel.rows, sel.keep, 0, false);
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
        const n_pos = p0_i + 1;
        const k = @min(n_pos, w);
        const keys_c = try hy4_kv.latentRange(kv, &row, st, 0, k);
        const keys_pe = try row.slice(st.k_pe.?, 0, 0, k);
        break :blk try fwd.causalLatent(&row, ql_i, qp_i, keys_c, keys_pe, L.attn, L.geometry, .{ .causal = .{ .p0 = k - 1, .window = 0, .steel = n_pos > w } });
    };
    return o.own(try row.result(try row.reshape(try row.contiguous(u), &.{ 1, L.geometry.heads, L.geometry.latent })));
}

pub fn extendRows(self: *Model, segs: []const Seg) !Arr {
    const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    const n = segs.len;
    if (n == 0 or n > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Hy4RowsWidth;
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
    for (segs, 0..) |sg, i| {
        p0[i] = @intCast(sg.request.pos);
        ids_buf[i] = sg.id;
        sg.request.dropPicks();
    }
    var hs = try self.embedStreams(ids_buf[0..n]);
    defer _ = mlx.mlx_array_free(hs);
    var pf_ids: ?[]u32 = null;
    defer if (pf_ids) |b| self.gpa.free(b);
    const engram_joined = try engramRowsJoined(self, segs, &pf_ids);
    defer if (engram_joined) |r| r.deinit(self.gpa);
    const engram_pf = if (pf_ids) |ids| self.startEngramPrefetch(ids, n) else null;
    defer if (engram_pf) |pf| pf.finish();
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
        const exact = mlx.engine.exactF32();
        defer exact.end();
        const L = &self.layers[l];
        if (L.engram != null and engram_joined != null) {
            const d = try self.engramDeltaWith(l, hs, engram_joined, @intCast(n), engram_pf);
            _ = mlx.mlx_array_free(hs);
            hs = d;
        }
        // Phases 1-3 in a tight Ops scope so attention temporaries release before MoE runs.
        var mid: Arr = none;
        var post_f: Arr = none;
        var fx: Arr = none;
        defer {
            _ = mlx.mlx_array_free(mid);
            _ = mlx.mlx_array_free(post_f);
            _ = mlx.mlx_array_free(fx);
        }
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const mixed = ahead orelse try fwd.mixNorm(&o, hs, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
            const x_joined = mixed.x;
            const proj = try fwd.projectRowsJoined(&o, x_joined, L.attn, L.geometry, p0[0..n], .bfloat16, .float32);
            const gate_joined = try fwd.linearSpans(&o, x_joined, L.attn.gate, self.span_rows);
            const keys_joined: ?Arr = if (L.indexer) |iw| try fwd.tokenKeys(&o, x_joined, iw, self.indexerGeometry()) else null;
            const can_join = (!builtin.is_test or fwd.joined_attention_on) and n >= 2 and L.indexer == null and self.tap == null and same_kv and kv.scheme != .off and
                hy4_latent.appendFits(self.s, 1, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits, win_w);
            const all_past = all_past_pos or self.warm_grouped;
            const joined_attn = can_join and plan.choose(@src(), bool, all_past);
            var gated_joined: Arr = undefined;
            if (proj.q_pe_rows != null and self.tap == null) {
                const q_lat_rows = try fwd.absorbQueryRows(&o, proj.q_raw.?, L.attn, L.geometry);
                const idx_q_joined: ?Arr = if (L.indexer) |iw| try fwd.linearF32(&o, proj.q_resid, iw.query) else null;
                const idx_hw_joined: ?Arr = if (L.indexer) |iw| try o.cast(try fwd.linearF32(&o, x_joined, iw.head_weight), .float32) else null;
                var u_rows: [max_rows]Arr = @splat(none);
                var u_made: usize = 0;
                defer for (u_rows[0..u_made]) |u| {
                    _ = mlx.mlx_array_free(u);
                };
                if (joined_attn) {
                    var cs: [max_rows]Arr = @splat(none);
                    var pes: [max_rows]Arr = @splat(none);
                    defer for (cs[0..n], pes[0..n]) |a, b| {
                        _ = mlx.mlx_array_free(a);
                        _ = mlx.mlx_array_free(b);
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
                        cs[i] = try Ops.share(try hy4_kv.latentRange(sg.request.kv, &row, st, 0, win_w));
                        pes[i] = try Ops.share(try row.slice(st.k_pe.?, 0, 0, win_w));
                    }
                    const u_all = try fwd.attendJoinedLatent(self.gpa, &o, q_lat_rows, proj.q_pe_rows.?, cs[0..n], pes[0..n], L.attn, L.geometry);
                    for (0..n) |i| {
                        const ri: c_int = @intCast(i);
                        try mlx.check(mlx.mlx_array_set(&u_rows[i], try o.slice(u_all, 0, ri, ri + 1)));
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
                        try mlx.check(mlx.mlx_array_set(&u_rows[i], u_i));
                        u_made = i + 1;
                    }
                }
                const u_joined = try o.concat(u_rows[0..n], 0);
                gated_joined = try fwd.absorbValueGatedRows(&o, u_joined, gate_joined, L.attn, L.geometry);
            } else {
                var gated: [max_rows]Arr = undefined;
                var gated_made: usize = 0;
                defer for (gated[0..gated_made]) |g| {
                    _ = mlx.mlx_array_free(g);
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
                        _ = mlx.mlx_array_free(a);
                        _ = mlx.mlx_array_free(b);
                        _ = mlx.mlx_array_free(d);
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
                        qs[i] = try o.slice(q_full, 1, ri, ri + 1);
                        raws[i] = if (proj.q_raw) |qr| try o.slice(qr, 1, ri, ri + 1) else null;
                        gts[i] = try Ops.share(try row.slice(gate_joined, 0, ri, ri + 1));
                        cs[i] = try Ops.share(try hy4_kv.latentRange(sg.request.kv, &row, st, 0, win_w));
                        pes[i] = try Ops.share(try row.slice(st.k_pe.?, 0, 0, win_w));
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
            const offered = if (fwd.oPartsReady(&o, hs, L.mix_ffn, L.attn)) &o_left else null;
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
            defer _ = mlx.mlx_array_free(fy.y);
            var bo: Ops = .{ .s = self.s };
            defer bo.deinit();
            next_hs = try bo.result(try fwd.expand(&bo, mid, post_f, fy.y));
        }
        hy4_kv.freeMixed(ahead);
        ahead = next_ahead;
        _ = mlx.mlx_array_free(hs);
        hs = next_hs;
    }
    const logits = try self.readoutStreams(hs, .all);
    errdefer _ = mlx.mlx_array_free(logits);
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
    try submitStates(self, segs, logits);
    return logits;
}

fn submitStates(self: *Model, segs: []const Seg, logits: ?Arr) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    if (logits) |l| {
        try mlx.check(mlx.mlx_vector_array_append_value(vec, l));
        count += 1;
    }
    var arrays: [hy4_kv.max_state_arrays]Arr = undefined;
    for (segs) |sg| {
        for (sg.request.state[0..self.config.layers]) |*st| for (hy4_kv.stateArrays(st, &arrays)) |arr| {
            var ready = false;
            try mlx.check(mlx._mlx_array_is_available(&ready, arr));
            if (!ready) {
                try mlx.check(mlx.mlx_vector_array_append_value(vec, arr));
                count += 1;
            }
        };
    }
    if (count > 0) try mlx.check(mlx.mlx_async_eval(vec));
}

fn engramRowsJoinedGroups(self: *Model, groups: []const Group, total: usize, pf_ids_out: *?[]u32) !?EngramRows {
    const hash = self.hash orelse return null;
    const env = self.kvEnv();
    const cols = hash.cols();
    const mods = hash.n_layers;
    const out = try self.gpa.alloc(u32, total * mods * cols);
    errdefer self.gpa.free(out);
    const live = try self.gpa.alloc(f32, total);
    errdefer self.gpa.free(live);
    const pf_ids = try self.gpa.alloc(u32, total * mods * cols);
    errdefer self.gpa.free(pf_ids);
    const max_t: usize = @intCast(fwd.verify_rows_max);
    var comp_buf: [max_t]u32 = undefined;
    const row_mixed = try self.gpa.alloc(u32, max_t * mods * cols);
    defer self.gpa.free(row_mixed);
    var row_off: usize = 0;
    for (groups) |g| {
        const t = g.ids.len;
        for (g.ids, 0..) |id, k| {
            comp_buf[k] = env.historyId(id);
            live[row_off + k] = if (env.engramId(id) == self.config.engram.pad_id) 0 else 1;
        }
        const g_mixed = row_mixed[0 .. t * mods * cols];
        hash.rows(g.request.history.items, comp_buf[0..t], g_mixed);
        @memcpy(pf_ids[row_off * mods * cols ..][0 .. t * mods * cols], g_mixed);
        for (0..t) |k| {
            for (0..mods) |m| {
                @memcpy(out[(m * total + row_off + k) * cols ..][0..cols], g_mixed[(k * mods + m) * cols ..][0..cols]);
            }
        }
        row_off += t;
    }
    pf_ids_out.* = pf_ids;
    return .{ .ids = out, .live = live };
}

/// Runs one group's multi-row (1..`verify_rows_max`) attention core over pre-absorbed `q_lat_rows` `[total, H, latent]`,
/// `q_pe_rows` `[total, H, rope]`, and hoisted sparse indexer projections, journaling sparse keys/picks for `keepRows`
/// and returning `[t, H, latent]` owned by `o`.
fn attendLatentGroup(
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
        if (env.journals(t)) try fixed_ring.writeFixed(&req_.key_journal[l], keys_g, &.{ fwd.verify_rows_max, mlx.getShape(keys_g)[1] }, self.s);
        try hy4_kv.poolClosed(&row, st, keys_g, iw, ig);
        var keys = hy4_kv.sparseKeys(kv, st);
        const thr = ig.group_topk * ig.ratio;
        if (n_pos <= thr or st.pooled == null) {
            break :blk try fwd.causalLatent(&row, ql_g, qp_g, try hy4_kv.latentRange(kv, &row, &keys, 0, n_pos), try row.slice(keys.k_pe.?, 0, 0, n_pos), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
        }
        const all = try row.slice(st.pooled.?.buf(0), 0, 0, @intCast(st.pooled.?.used));
        if (p0_i < thr) {
            const cut = thr - p0_i;
            const idx_q_s = try row.slice(idx_q_joined.?, 0, r0 + cut, r1);
            const idx_hw_s = try row.slice(idx_hw_joined.?, 0, r0 + cut, r1);
            const sel = try fwd.recalledFromProjected(&row, idx_q_s, idx_hw_s, all, ig, thr, n_pos);
            if (self.keep_hidden) try hy4_kv.keepPicks(self.s, req_.kvMut(), &row, l, sel.rows, sel.keep, cut, env.journals(t));
            const flat = try row.reshape(sel.rows, &.{ (t - cut) * fwd.selectedWidth(sel.rows) });
            const u_dense = try fwd.causalLatent(&row, try row.slice(ql_g, 1, 0, cut), try row.slice(qp_g, 1, 0, cut), try hy4_kv.latentRange(kv, &row, &keys, 0, thr), try row.slice(keys.k_pe.?, 0, 0, thr), L.attn, L.geometry, .{ .causal = .{ .p0 = p0_i, .window = 0 } });
            const u_sparse = try fwd.rowsLatent(&row, try row.slice(ql_g, 1, cut, t), try row.slice(qp_g, 1, cut, t), try hy4_kv.latentAt(kv, &row, &keys, flat), try row.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry);
            break :blk try row.concat(&.{ u_dense, u_sparse }, 1);
        }
        const idx_q_g = try row.slice(idx_q_joined.?, 0, r0, r1);
        const idx_hw_g = try row.slice(idx_hw_joined.?, 0, r0, r1);
        const sel = try fwd.recalledFromProjected(&row, idx_q_g, idx_hw_g, all, ig, p0_i, n_pos);
        if (self.keep_hidden) try hy4_kv.keepPicks(self.s, req_.kvMut(), &row, l, sel.rows, sel.keep, 0, env.journals(t));
        const flat = try row.reshape(sel.rows, &.{ t * fwd.selectedWidth(sel.rows) });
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
    const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    const n = groups.len;
    var total: usize = 0;
    for (groups) |g| {
        const t = g.ids.len;
        if (t == 0 or t > @as(usize, @intCast(fwd.verify_rows_max))) return error.Hy4RowsWidth;
        total += t;
    }
    if (n == 0 or n > max_rows or total > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Hy4RowsWidth;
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
            flat_pos[at + k] = p0[i] + @as(c_int, @intCast(k));
        }
        at += g.ids.len;
        g.request.dropPicks();
    }
    start[n] = at;
    var hs = try self.embedStreams(ids_buf[0..total]);
    defer _ = mlx.mlx_array_free(hs);
    var pf_ids: ?[]u32 = null;
    defer if (pf_ids) |b| self.gpa.free(b);
    const engram_joined = try engramRowsJoinedGroups(self, groups, total, &pf_ids);
    defer if (engram_joined) |r| r.deinit(self.gpa);
    const engram_pf = if (pf_ids) |ids| self.startEngramPrefetch(ids, total) else null;
    defer if (engram_pf) |pf| pf.finish();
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
        const exact = mlx.engine.exactF32();
        defer exact.end();
        const L = &self.layers[l];
        if (L.engram != null and engram_joined != null) {
            const d = try self.engramDeltaWith(l, hs, engram_joined, @intCast(total), engram_pf);
            _ = mlx.mlx_array_free(hs);
            hs = d;
        }
        var mid: Arr = none;
        var post_f: Arr = none;
        var fx: Arr = none;
        defer {
            _ = mlx.mlx_array_free(mid);
            _ = mlx.mlx_array_free(post_f);
            _ = mlx.mlx_array_free(fx);
        }
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const mixed = ahead orelse try fwd.mixNorm(&o, hs, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
            const x_joined = mixed.x;
            const proj = try fwd.projectRowsJoined(&o, x_joined, L.attn, L.geometry, flat_pos[0..total], .bfloat16, .float32);
            const gate_joined = try fwd.linearSpans(&o, x_joined, L.attn.gate, self.span_rows);
            const keys_joined: ?Arr = if (L.indexer) |iw| try fwd.tokenKeys(&o, x_joined, iw, self.indexerGeometry()) else null;
            const can_join = (!builtin.is_test or fwd.joined_attention_on) and total >= 2 and L.indexer == null and self.tap == null and same_kv and kv.scheme != .off and
                hy4_latent.appendFits(self.s, max_t, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits, win_w) and
                hy4_latent.ringWindowsFits(self.s, @intCast(c.kv_lora), @intCast(c.rope_dim), kv.group_size, kv.bits);
            const all_past = all_past_pos or self.warm_grouped;
            const joined_attn = can_join and plan.choose(@src(), bool, all_past);
            var gated_joined: Arr = undefined;
            if (proj.q_pe_rows != null and self.tap == null) {
                const q_lat_rows = try fwd.absorbQueryRows(&o, proj.q_raw.?, L.attn, L.geometry);
                const idx_q_joined: ?Arr = if (L.indexer) |iw| try fwd.linearF32(&o, proj.q_resid, iw.query) else null;
                const idx_hw_joined: ?Arr = if (L.indexer) |iw| try o.cast(try fwd.linearF32(&o, x_joined, iw.head_weight), .float32) else null;
                const u_joined: Arr = blk_attn: {
                    if (joined_attn) {
                        var c_parts: [max_rows]Arr = @splat(none);
                        var pe_parts: [max_rows]Arr = @splat(none);
                        defer for (c_parts[0..n], pe_parts[0..n]) |a, b| {
                            _ = mlx.mlx_array_free(a);
                            _ = mlx.mlx_array_free(b);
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
                                c_parts[i] = try Ops.share(try row.reshape(try hy4_kv.latentRange(g.request.kv, &row, st, 0, win_w), &.{ 1, win_w, L.geometry.latent }));
                                pe_parts[i] = try Ops.share(try row.reshape(try row.slice(st.k_pe.?, 0, 0, win_w), &.{ 1, win_w, L.geometry.rope }));
                            } else {
                                var idx_vals: [fwd.verify_rows_max]u32 = undefined;
                                const n_save: usize = @intCast(t - 1);
                                for (0..n_save) |k| idx_vals[k] = @intCast(@mod(p0[i] + 1 + @as(c_int, @intCast(k)), win_w));
                                const idx_arr = try row.own(try mlx.newData(&idx_vals, &[_]c_int{@intCast(n_save)}, .uint32));
                                const saved_c = try hy4_kv.latentAt(g.request.kv, &row, st, idx_arr);
                                const saved_pe = try row.take(st.k_pe.?, idx_arr, 0);
                                try hy4_kv.writeRingLatent(self.s, c.window, g.request.kv, st, c_bf, pe_bf, p0[i], t);
                                const built = try hy4_latent.ringWindows(row.s, st.c.?, st.c_scales.?, st.c_biases.?, st.k_pe.?, saved_c, saved_pe, p0[i], t, win_w, kv.group_size);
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
                        _ = mlx.mlx_array_free(u);
                    };
                    var row_o: Ops = .{ .s = self.s };
                    defer row_o.deinit();
                    for (groups, 0..) |g, i| {
                        const r0: c_int = @intCast(start[i]);
                        const r1: c_int = @intCast(start[i + 1]);
                        const lent = self.lend(g.request);
                        defer lent.end();
                        const u_i = try attendLatentGroup(self, &row_o, l, q_lat_rows, proj.q_pe_rows.?, proj.c, proj.k_pe, keys_joined, idx_q_joined, idx_hw_joined, r0, r1, p0[i]);
                        try mlx.check(mlx.mlx_array_set(&u_rows[i], u_i));
                        u_made = i + 1;
                    }
                    break :blk_attn try o.concat(u_rows[0..n], 0);
                };
                gated_joined = try fwd.absorbValueGatedRows(&o, u_joined, gate_joined, L.attn, L.geometry);
            } else {
                var gated: [max_rows]Arr = undefined;
                var gated_made: usize = 0;
                defer for (gated[0..gated_made]) |g| {
                    _ = mlx.mlx_array_free(g);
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
            const offered = if (fwd.oPartsReady(&o, hs, L.mix_ffn, L.attn)) &o_left else null;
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
            defer _ = mlx.mlx_array_free(fy.y);
            var bo: Ops = .{ .s = self.s };
            defer bo.deinit();
            next_hs = try bo.result(try fwd.expand(&bo, mid, post_f, fy.y));
        }
        hy4_kv.freeMixed(ahead);
        ahead = next_ahead;
        _ = mlx.mlx_array_free(hs);
        hs = next_hs;
    }
    const logits = try self.readoutStreams(hs, .all);
    errdefer _ = mlx.mlx_array_free(logits);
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
    try submitGroupStates(self, groups, logits);
    return logits;
}

fn submitGroupStates(self: *Model, groups: []const Group, logits: ?Arr) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    if (logits) |l| {
        try mlx.check(mlx.mlx_vector_array_append_value(vec, l));
        count += 1;
    }
    var arrays: [hy4_kv.max_state_arrays]Arr = undefined;
    for (groups) |g| {
        for (g.request.state[0..self.config.layers]) |*st| for (hy4_kv.stateArrays(st, &arrays)) |arr| {
            var ready = false;
            try mlx.check(mlx._mlx_array_is_available(&ready, arr));
            if (!ready) {
                try mlx.check(mlx.mlx_vector_array_append_value(vec, arr));
                count += 1;
            }
        };
    }
    if (count > 0) try mlx.check(mlx.mlx_async_eval(vec));
}
