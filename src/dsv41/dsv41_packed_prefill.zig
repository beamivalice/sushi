//! Cold text spans on the resident Cooler trunk. PackedGroup calls once before
//! its checkpoint and again for the sampled suffix, possibly with fewer rows.
const mlx = @import("../tensor.zig");
const tp = @import("../tp_types.zig");
const trunk = @import("../trunk.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const job = @import("../prefill_job.zig");
const PrefilledRow = @import("../model_handle.zig").PrefilledRow;
const model = @import("dsv41_model.zig");
const types = @import("dsv41_types.zig");
const forward = @import("dsv41_forward.zig");
const weights = @import("dsv41_weights.zig");
const store = @import("dsv41_store.zig");
const kernels = @import("dsv41_kernels.zig");
const mla = @import("dsv41_mla.zig");
const moe = @import("dsv41_moe.zig");
const exl3 = @import("sushi_trellis");
const engram = @import("dsv41_engram.zig");
const sc_mod = @import("dsv41_scope.zig");
const A = sc_mod.A;
const ci = sc_mod.ci;
const max_rows = job.PACKED_GROUP_MAX_ROWS;
const max_tokens = @as(usize, @intCast(model.Model.ids_rows));

pub fn packedMaxTokens(xfm: *const trunk.Trunk) usize {
    const m = types.upper.modelOf(xfm) orelse return 0;
    const p = m.plans orelse return 0;
    return tokenLimit(p.region_rows, xfm.config.static_prefill_chunk, model.Model.ids_rows);
}

pub fn tokenLimit(region_rows: usize, static_chunk: usize, ids_rows: usize) usize {
    return @min(region_rows, static_chunk, ids_rows, max_tokens);
}

pub fn supported(xfm: *const trunk.Trunk) bool {
    const m = types.upper.modelOf(xfm) orelse return false;
    // Offloaded compressed rows need per-request append and resolve windows.
    if (m.kv_offload != null or tp.on() or tp.isLost() or !m.serves_rows or
        m.plans == null or m.vocabSharded() or m.tap != null or m.trace != null or m.profile != null or
        weights.shared().width_probe != null or moe.streamsExperts(&m.experts)) return false;
    // Convergence is a whole-batch decision and could change one prompt's depth.
    if (m.loop) |lp| if (lp.earlyExitActive()) return false;
    return true;
}

pub const Layout = struct {
    total: usize = 0,
    kept: usize = 0,
    last: [max_rows]i32 = undefined,

    pub fn append(self: *Layout, i: usize, len: usize, window: ?usize) void {
        self.total += len;
        self.kept += @min(len, window orelse len);
        self.last[i] = ci(self.kept - 1);
    }
};

pub fn packedMode(n: usize, narrow: usize, total: usize, cap: usize, skip_head: bool) ?model.Model.Forward {
    if (n <= 1) return null;
    if (narrow == 0) return .prefill;
    // Beyond PROJECT_ROWS_MAX a joined prefill can switch short solo projections to GEMM.
    if (narrow != n or total > @min(cap, exl3.project_rows.PROJECT_ROWS_MAX)) return null;
    if (skip_head) return .prefill;
    return if (total == n) .rows else .step;
}

pub fn forwardPrefillRows(
    xfm: *trunk.Trunk,
    token_rows: []const A,
    ctxs: []const *trunk.ForwardCtx,
    rows: []const *PrefilledRow,
) !void {
    const n = token_rows.len;
    if (n == 0 or n > max_rows or n != ctxs.len or n != rows.len or !supported(xfm)) return error.PackedPrefillUnsupported;
    const m = types.upper.modelOf(xfm).?;
    var buf: [max_rows]forward.Seg = undefined;
    const segs = buf[0..n];
    var layout: Layout = .{};
    var narrow: usize = 0;
    var restored = false;
    var host: [max_tokens]u32 = undefined;
    for (token_rows, ctxs, rows, segs, 0..) |tokens, ctx, row, *sg, i| {
        const shape = mlx.getShape(tokens);
        if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidDsv41Input;
        const len: usize = @intCast(shape[1]);
        if (layout.total + len > packedMaxTokens(xfm)) return error.Dsv41RowsWidth;
        if (ctx.vision_embeddings != null or ctx.skip_lm_head != ctxs[0].skip_lm_head or row.n_spans >= row.spans.len)
            return error.PackedPrefillUnsupported;
        // Prefix lookup may have completed after the scheduler opened this group.
        if (row.n_spans == 0 and ctx.cache.step != 0) restored = true;
        const req = types.upper.requestOf(ctx) orelse return error.Dsv41NoLiveState;
        if (req.ablation != null) return error.PackedPrefillUnsupported;
        for (segs[0..i]) |other| if (other.request == req) return error.Dsv41RowsSameRequest;
        const ids = host[layout.total..][0..len];
        try mlx.check(mlx.mlx_array_eval(tokens));
        switch (mlx.mlx_array_dtype(tokens)) {
            .uint32 => @memcpy(ids, (mlx.mlx_array_data_uint32(tokens) orelse return error.InvalidDsv41Input)[0..len]),
            .int32 => {
                const src = mlx.mlx_array_data_int32(tokens) orelse return error.InvalidDsv41Input;
                for (ids, src[0..len]) |*dst, id| {
                    if (id < 0) return error.InvalidDsv41Input;
                    dst.* = @intCast(id);
                }
            },
            else => return error.InvalidDsv41Input,
        }
        sg.* = .{ .request = req, .ids = ids, .loop_cd = types.upper.loopCdFor(ctx, req) };
        layout.append(i, len, if (m.ced_split != null) m.cfg.window else null);
        narrow += @intFromBool(len <= weights.NARROW_ROWS);
    }

    var prev_spans: [max_rows]usize = undefined;
    for (rows, 0..) |row, i| prev_spans[i] = row.n_spans;
    // No prefix can be published from a partially written ring or history.
    errdefer {
        for (rows, prev_spans[0..n]) |row, prev| {
            for (row.spans[prev..row.n_spans]) |*sp| sp.deinit();
            row.n_spans = prev;
        }
        for (segs, ctxs) |sg, ctx| {
            sg.request.dropState();
            ctx.cache.step = 0;
        }
    }

    // MLA's decode and wide kernels return different HC representations.
    // Never mix them in one layer or exceed the joined decode kernel limit.
    const mode = packedMode(n, narrow, layout.total, m.servedJoinedRows(), ctxs[0].skip_lm_head);
    if (restored or mode == null) {
        for (token_rows, ctxs, rows, segs) |tokens, ctx, row, sg| {
            const out = try types.upper.forwardDsv41With(xfm, ctx, tokens, m);
            row.spans[row.n_spans] = .{ .len = sg.ids.len, .logits = out };
            row.n_spans += 1;
        }
        return;
    }

    m.s = xfm.s;
    if (xfm.expert_stream) |engine| engine.beginForward();
    defer if (xfm.expert_stream) |engine| engine.finishForward(layout.total);
    for (segs, ctxs, rows) |sg, ctx, row| {
        const lent = try model.enterForward(m, sg.request);
        defer lent.endForward();
        if (ctx.cache.step == 0 and !model.takeBoundState(m)) model.resetState(m);
        const st = try model.ensureState(m);
        if (st.n != ctx.cache.step or st.verify != null or st.ablation != null) return error.Dsv41CachePositionMismatch;
        st.owner = @intFromPtr(ctx.cache);
        st.tp_sync_needed = false;
        const need = st.n +| sg.ids.len;
        const bound = if (ctx.cache.end_tokens != 0) ctx.cache.end_tokens else st.end_tokens;
        const prompt_goal = if (ctx.prefill_rest > 0 and bound != 0) @max(need, store.initialReach(bound, need +| ctx.prefill_rest)) else 0;
        const goal = @max(prompt_goal, st.forwardReach(ctx.cache.end_tokens, sg.ids.len));
        if (st.reach < goal or sg.request.logits_fixed[0] == null or st.needsReserve(&m.cfg, m.dspark != null, m.hasVerifySlack(), need)) {
            try model.reserveNew(m, @max(goal, st.reach));
        }
        row.spans[row.n_spans] = .{ .len = sg.ids.len };
        row.n_spans += 1;
    }
    const armed = m.arm(mode.?);
    defer armed.end();
    const was = model.ownBegin(m);
    defer model.ownEnd(m, was);
    const spec = m.route_spec;
    defer m.route_spec = spec;
    m.route_spec = false;
    var wide = try m.plans.?.host.beginWideBand(plan.region.wide_band_limit);
    defer wide.deinit();
    {
        const gemm = try exl3.linear.GemmScope.begin();
        defer gemm.end();
        try run(m, segs, host[0..layout.total], &layout, if (ctxs[0].skip_lm_head) null else rows);
    }
    try wide.finish();
    for (ctxs, segs) |ctx, sg| ctx.cache.step = sg.request.state.?.n;
}

// Only token history and attention state belong to a segment. Start the HC
// streams once over the flat ids, before any layer needs a request-local view.
fn begin(m: *model.Model, sg: forward.Seg, i: usize) !model.Pass {
    const st = &sg.request.state.?;
    const len = sg.ids.len;
    var sh = try weights.Shared.init(m.gpa, (len + weights.SPAN - 1) / weights.SPAN);
    errdefer sh.deinit(m.gpa);
    sh.slot = @intCast(i);
    var hashes: []u32 = &.{};
    errdefer m.gpa.free(hashes);
    if (m.hash) |*hs| {
        const compressed = try m.gpa.alloc(u32, len);
        defer m.gpa.free(compressed);
        for (sg.ids, compressed) |id, *out| out.* = m.compressedId(id);
        hashes = try m.gpa.alloc(u32, len * hs.n_layers * hs.cols());
        hs.rows(st.hist.items, compressed, hashes);
        try st.hist.appendSlice(m.gpa, compressed);
    }
    return .{
        .st = st,
        .ids = sg.ids,
        .p0 = st.n,
        .span = weights.SPAN,
        .rows = hashes,
        .x = sc_mod.none,
        .cpre = sc_mod.none,
        .sh = sh,
        .targets_fixed = false,
    };
}

fn prefetch(m: *model.Model, ps: []const model.Pass, total: usize) !?*engram.Prefetch {
    const hs = &(m.hash orelse return null);
    if (m.engrams.len == 0) return null;
    var tables: [@import("dsv41_config.zig").max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| {
        if (e.wkv.stq == null) return null;
        tables[i] = &e.table;
    }
    const hashes = try m.gpa.alloc(u32, total * hs.n_layers * hs.cols());
    defer m.gpa.free(hashes);
    var offset: usize = 0;
    for (ps) |*p| {
        @memcpy(hashes[offset..][0..p.rows.len], p.rows);
        offset += p.rows.len;
    }
    return try engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = total, .ids = hashes }}, hs.cols(), total);
}

fn run(m: *model.Model, segs: []forward.Seg, ids: []const u32, layout: *const Layout, outputs: ?[]const *PrefilledRow) !void {
    const ps = try m.gpa.alloc(model.Pass, segs.len);
    defer m.gpa.free(ps);
    var made: usize = 0;
    defer for (ps[0..made]) |*p| p.deinit(m.gpa);
    for (ps, segs, 0..) |*p, sg, i| {
        p.* = try begin(m, sg, i);
        made += 1;
    }
    var joined = try weights.Shared.init(m.gpa, 1);
    defer joined.deinit(m.gpa);
    var stream: forward.JoinedRows = .{ .engram_pf = try prefetch(m, ps, ids.len) };
    defer stream.deinit();
    if (m.act == .bfloat16 and m.fused and m.attn_epilogue and m.cfg.rope_dim > 0 and
        kernels.kvRowFits(m.cfg.head_dim) and kernels.attnEpilogueFits(m.cfg.heads, m.cfg.head_dim, m.cfg.o_groups))
    {
        stream.wide_block = wideBlock;
    }
    {
        var sc = m.scope();
        defer sc.deinit();
        try types.validateTokenIds(ids, m.cfg.vocab);
        const flat = try sc.ints(@ptrCast(ids), &.{ci(ids.len)});
        const emb = try m.embed.rows(&sc, flat, m.act);
        const x, const pre = try model.startStreams(&sc, m, emb, ids.len, null);
        stream.x = x;
        stream.pre = pre;
    }
    var first: usize = 0;
    if (layout.kept < layout.total) {
        try joined.setBos(m.gpa, m.s, &m.cfg, ids);
        first = m.ced_split.?;
        if (m.loop) |lp| model.restoreLoopStock(m, lp);
        for (0..first) |li| {
            try forward.passLayerRows(m, ps, &joined, li, &stream, ids.len);
            // Resident layers never replay. Release the wide table before the next layer.
            if (m.cfg.engram.layerAt(li)) |ei| weights.freeHandle(&stream.engram_rows[ei]);
        }
        try stream.split(m, ps);
        for (ps, segs, 0..) |*p, *sg, i| {
            if (p.ids.len <= m.cfg.window) continue;
            {
                var sc = m.scope();
                defer sc.deinit();
                try model.cedCompress(&sc, m, p, first);
            }
            // cedFork sets the attention floor and the absolute replay offset.
            // LoopCD must classify the retained rows, not the encoder widths.
            const tail = (try forward.cedFork(m, p, .last)).?;
            p.deinit(m.gpa);
            p.* = tail;
            p.sh.slot = @intCast(i);
            p.targets_fixed = false;
            sg.ids = p.ids;
        }
    }
    try forward.runLayersRows(m, ps, segs, &joined, &stream, layout.kept, first);
    for (ps) |*p| try model.advancePass(m, p);
    const rows = outputs orelse {
        try mlx.engine.submit();
        try moe.pipeDrain(m.pipeCtx());
        return;
    };
    var sc = m.scope();
    defer sc.deinit();
    // Solo projects a single vocabulary row even after a wide tail. Keep its SIMD sum order.
    sc.rows = m.rowsOf(.step);
    const last = try sc.ints(layout.last[0..ps.len], &.{ci(ps.len)});
    const logits = try model.projectHead(&sc, m, try sc.take(stream.x, last, 0), try sc.take(stream.pre, last, 0));
    for (rows, segs, 0..) |row, sg, i| {
        const req = sg.request;
        row.spans[row.n_spans - 1].logits = try store.writeGroupBlock(&req.logits_fixed, &req.logits_turn, logits, ci(i), ci(i + 1), m.logits_rows, m.s);
    }
    try model.waitHead(m, logits, ps.len);
}

const Scope = sc_mod.Scope;
const none = sc_mod.none;

// For cold wide spans every window starts inside the segment (also true at
// the CED replay floor). Other spans retain the standard joined MLA path.
fn wideBlock(sc: *Scope, m: *const model.Model, li: usize, x: A, pre: A, sh: *weights.Shared, segs: []const mla.AttnSeg) !model.Pair {
    const ly = &m.layers[li];
    const c = &m.cfg;
    var fuse = ly.wo_a.stq != null and ly.lora == null;
    for (segs) |sg| {
        if (sg.rows <= weights.NARROW_ROWS or sg.p0 != (sg.sh.floor orelse 0)) fuse = false;
    }
    if (!fuse) return model.block(sc, m, segs[0].st, li, x, pre, 0, sh, weights.SPAN, null, segs);

    const pa = try weights.hcPre(sc, c, m.fused, m.hc_mix_nax, x, null, pre, &ly.hc_attn, ly.attn_norm);
    const a = blk: {
        var asc = sc.child();
        defer asc.deinit();
        break :blk try sc.share(try wideAttention(&asc, m, li, pa.h, segs));
    };
    const ff = try weights.hcPre(sc, c, m.fused, m.hc_mix_nax, pa.x1, .{ .y = a, .prev = pa.mix }, none, &ly.hc_ffn, ly.ffn_norm);
    var mix = ff.mix;
    const ctx = m.moeCtx();
    const routes = try moe.router(sc, ctx, li, ff.h, none, sh.bos, &mix, false);
    const sf = try mix.splitOnce(sc, c);
    const expand: ?weights.Expand = if (moe.foldsExpand(ctx, sh, li, ff.x1)) .{ .x = ff.x1, .post = sf.post, .comb = sf.comb } else null;
    const y = blk: {
        var fsc = sc.child();
        defer fsc.deinit();
        break :blk try sc.share(try moe.moe(&fsc, ctx, li, ff.h, sh, routes, &.{ sf.pre, sf.post, sf.comb }, expand));
    };
    const out = if (expand != null) y else try weights.hcExpand(sc, m.fused, ff.x1, y, sf.post, sf.comb);
    return .{ .x = sc.out(out), .pre = sc.out(sf.pre) };
}

fn wideAttention(sc: *Scope, m: *const model.Model, li: usize, h: A, segs: []const mla.AttnSeg) !A {
    const c = &m.cfg;
    const ctx = m.attnCtx();
    const ly = &m.layers[li];
    const total = sc_mod.dim(h, 0);
    const rope = ctx.ropeFor(li).freqs;
    const positions = try sc.a.alloc(i32, total);
    defer sc.a.free(positions);
    for (segs) |sg| {
        for (positions[sg.row..][0..sg.rows], 0..) |*p, i| p.* = ci(sg.p0 + i);
    }
    const pos = try sc.ints(positions, &.{ci(total)});
    const in = try mla.attnQuery(sc, ctx, ly, h, @intCast(exl3.project_rows.rowsMax(sc.rows)));
    const flat = try ly.wq_b.apply(sc, in[0]);
    const rotated = try kernels.ropeTailInPlace(sc, flat, rope, pos, total, c.heads, c.head_dim, c.rope_dim);
    const q3 = try sc.reshape(flat, &.{ ci(total), ci(c.heads), ci(c.head_dim) });
    const q = if (rotated) q3 else try mla.ropeQ(sc, ctx, q3, rope, pos, false, .none, null);
    const kv = try kernels.kvRow(sc, in[1], ly.kv_norm, rope, pos, c.rope_dim, c.eps, ctx.qat_on);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const nax = ctx.attn_nax and kernels.attnNaxFits(c.heads, c.head_dim);
    var heads = none;
    for (segs) |sg| {
        var part = sc.child();
        defer part.deinit();
        const end = sg.row + sg.rows;
        const local_h = try part.slice(h, 0, sg.row, end);
        const qr = try part.slice(in[0], 0, sg.row, end);
        const keys = try part.slice(kv, 0, sg.row, end);
        if (ly.comp != null and sg.sh.floor == null) {
            const latent = if (in[2].ctx != null) try part.slice(in[2], 0, sg.row, end) else none;
            try mla.compress(&part, ctx, sg.st, li, local_h, sg.p0, latent, sg.sh, null);
        }
        const window = @import("dsv41_loop.zig").extraRingWindow(c.window, sg.sh.loop_window);
        const raw = ly.ratio > 0 and sg.st.layers[c.latest(li, @import("dsv41_config.zig").Config.isKvSource)].comp.?.dtype == .bfloat16;
        var a: usize = 0;
        while (a < sg.rows) : (a += sg.span) {
            var span = sc.child();
            defer span.deinit();
            const b = @min(a + sg.span, sg.rows);
            const lo = mla.windowLo(sg.p0 + a, window, sg.sh.floor) - sg.p0;
            const picks = try mla.compressedPicks(&span, ctx, sg.st, li, local_h, qr, sg.p0, a, b, sg.sh, a / sg.span, raw, null, false);
            // All epilogues write disjoint rows of one [groups, total, width]
            // tensor. Absolute RoPE positions remain local to this request.
            const head = try mla.fusedHeads(&span, ly.sink, try span.slice(q, 0, sg.row + a, sg.row + b), try span.slice(keys, 0, lo, b), a - lo, window, picks, scale, ctx.act, .{
                .freqs = rope,
                .rd = c.rope_dim,
                .pos0 = sg.p0 + a,
                .qat = ctx.qat_on,
                .og = c.o_groups,
                .span = .{ .into = heads, .first = sg.row + a, .rows = total },
            }, nax);
            if (heads.ctx == null) heads = try sc.share(head);
        }
        try sg.st.layers[li].win.write(keys, sg.p0, sc.s);
    }
    const oa = ly.wo_a.stq.?;
    const side = try exl3.linear.linearGroupedRows(sc.s, heads, oa.p, oa.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = @import("dsv41_config.zig").trunk_decoded_max_weights });
    const mid = if (side) |sd| try sc.keep(sd) else try sc.reshape(try sc.transpose(try oa.applyGrouped(sc, heads), &.{ 1, 0, 2 }), &.{ ci(total), -1 });
    return ly.wo_b.apply(sc, mid);
}
