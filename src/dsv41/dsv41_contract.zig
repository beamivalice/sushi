//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a DeepSeek load: its tiny fixtures
//! and the reads only this arch can make.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const Trunk = @import("../trunk.zig").Trunk;
const dsv41_model = @import("dsv41_model.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_model_test = @import("dsv41_model_test.zig");
const dsv41_state = @import("dsv41_state.zig");
const pool_class = @import("../tensor/pool_class.zig");
const prefill_job = @import("../prefill_job.zig");
const Tokenizer = @import("../text/tokenizer.zig").Tokenizer;

pub const fixtures = [_][:0]const u8{ "DSV41_STQ_TINY", "DSV41_STQ_TINY_PM", "DSV41_TINY" };

/// A drafting request on a resident load rides the joined plain rows once three requests decode (`dsv41_sched.tickClass`):
/// a cell that needs one drafting request in a unit of its own gives it a penalty.
pub const drafting_rides_rows = true;

/// A forward reads out its last row alone (`dsv41_model.Want.last`), however wide, under its own caps.
pub const reads_out_last_row_only = true;

/// Prompt lengths a request of the contract takes: one row, the decode widths' edge, a chunk past it.
pub const prompt_lengths = [_]usize{ 1, 2, 7, 16, 17, 40 };

/// What a test load sets on the parsed config: the experts stream, the DSpark stages stay resident. A tiny STQ fixture's
/// experts fit the cache, so its plan is resident and the load joins rows (the load refuses the claim over a streamed
/// plan); an MXFP4 store is never resident.
pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
    config.expert_streaming = true;
    config.stream_mtp_head = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_resident = if (config.dsv41) |c| c.expert_dec != null else false;
    config.expert_source_dir = try a.dupe(u8, dir);
}

/// While on, the load's expand probe serves the arm its parse did not guess (`dsv41_config.Config.wide_arms`), so a
/// config that kept the guess prices a wide forward the model does not run.
pub fn armsAgainstParse(on: bool) void {
    @import("dsv41_kernels.zig").hc_expand_probe_override = if (on) !@import("sushi_exl3").kernels.gemmNaxOn() else null;
}

/// What each layer's row stores of the state the model runs hold now: the rows of their buffers (0 where a layer keeps
/// none) and those buffers' bytes at their pool size classes. Read between forwards.
pub const RowStores = struct {
    /// The state's position.
    n: usize = 0,
    rows: [64]u32 = @splat(0),
    bytes: [64]u64 = @splat(0),

    pub fn total(self: *const RowStores) u64 {
        var sum: u64 = 0;
        for (self.bytes) |b| sum += b;
        return sum;
    }

    /// What a chunk made between `self` and `after`: the buffers of each layer whose store regrew, as they are in `after`
    /// (the old buffer is in use beside them already).
    pub fn madeBy(self: *const RowStores, after: *const RowStores) u64 {
        var sum: u64 = 0;
        for (self.rows, after.rows, after.bytes) |was, now, b| {
            if (now != was) sum += b;
        }
        return sum;
    }
};

pub fn rowStores(xfm: *Trunk) !RowStores {
    const m = dsv41_state.modelOf(xfm).?;
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();
    return rowStoresOf((try dsv41_model.currentState(m)) orelse return .{});
}

/// How many appends have had to grow a store, process-wide (`dsv41_store.store_grows`).
pub fn storeGrows() u64 {
    return @import("dsv41_store.zig").store_grows;
}

fn rowStoresOf(st: *const dsv41_store.State) RowStores {
    var out: RowStores = .{ .n = st.n };
    for (st.layers, 0..) |*ls, li| {
        if (ls.comp) |r| out.rows[li] = @intCast(r.cap);
        for ([_]?dsv41_store.Rows{ ls.comp, ls.idx_k }) |rows| if (rows) |r| {
            out.bytes[li] += pool_class.poolBytes(dsv41_store.arrayBytes(r.buf.array)) + pool_class.poolBytes(dsv41_store.arrayBytes(r.sbuf.array));
        };
    }
    return out;
}

/// A prefill of `ids` in forwards of `chunk` rows, run as the contract's other rows are (a decode state of the request's
/// own, no `Generator`, so no request has bound its stores to a last row): `at[k]` is the position before chunk `k` and
/// `stores[k]` what the stores hold there, with one more of each at the prompt's end.
pub const UnboundChunks = struct {
    at: std.ArrayList(usize) = .empty,
    stores: std.ArrayList(RowStores) = .empty,

    pub fn deinit(self: *UnboundChunks, a: std.mem.Allocator) void {
        self.at.deinit(a);
        self.stores.deinit(a);
    }
};

pub fn unboundChunks(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, chunk: usize, out: *UnboundChunks) !void {
    const trunk_mod = @import("../trunk.zig");
    const m = dsv41_state.modelOf(xfm).?;
    var req: dsv41_model.Request = .{};
    defer req.deinit();
    var cache = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
    defer cache.deinit();
    var offset: usize = 0;
    var ctx = xfm.defaultCtx();
    ctx.cache = &cache;
    ctx.moe_seq_offset = &offset;
    ctx.arch_ctx.dsv41.request = &req;
    var at: usize = 0;
    while (true) {
        {
            const lent = dsv41_model.lend(m, &req);
            defer lent.end();
            try out.at.append(a, at);
            try out.stores.append(a, if (try dsv41_model.currentState(m)) |st| rowStoresOf(st) else .{});
        }
        if (at == ids.len) break;
        const n = @min(chunk, ids.len - at);
        _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, ids[at..][0..n]));
        at += n;
    }
}

fn stateFixedRings(st: *const dsv41_store.State) u64 {
    var rings: u64 = 0;
    for (st.layers) |*ls| {
        rings += pool_class.poolBytes(dsv41_store.arrayBytes(ls.win.buf.array));
        if (ls.pend_kv_buf) |b| rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
        if (ls.pend_gate_buf) |b| rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
    }
    for (st.ds) |*r| rings += pool_class.poolBytes(dsv41_store.arrayBytes(r.buf.array));
    for (st.verify_pend_kv[0..st.layers.len]) |opt| if (opt) |b| {
        rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
    };
    for (st.verify_pend_gate[0..st.layers.len]) |opt| if (opt) |b| {
        rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
    };
    if (st.verify_mh) |b| rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
    if (st.spec_undo.win.cap > 0) {
        rings += pool_class.poolBytes(dsv41_store.arrayBytes(st.spec_undo.win.buf.array));
        for ([_]?mlx.mlx_array{ st.spec_undo.pend_kv_buf, st.spec_undo.pend_gate_buf, st.spec_undo.verify_kv_buf, st.spec_undo.verify_gate_buf }) |opt| if (opt) |b| {
            rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
        };
    }
    if (st.points) |pts| {
        for (pts.slots[0..pts.cap]) |*slot| {
            for (slot.layers[0..st.layers.len]) |row| for (row) |opt| if (opt) |b| {
                rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
            };
            for (slot.ds[0..st.ds.len]) |opt| if (opt) |b| {
                rings += pool_class.poolBytes(dsv41_store.arrayBytes(b));
            };
        }
    }
    return rings;
}

/// What a request's bind makes in the pool before its first forward: a fresh request is bound to its last row `end` as
/// `Generator` binds it, and the pool's in-use bytes it grew by are returned, with the bytes of the window rings the state
/// holds then (the stores are `Config.stateReservedBytes`).
pub fn bindMade(xfm: *Trunk, end: usize) !struct { made: u64, rings: u64 } {
    const trunk_mod = @import("../trunk.zig");
    const m = dsv41_state.modelOf(xfm).?;
    const a = std.testing.allocator;
    var cache = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
    defer cache.deinit();
    var offset: usize = 0;
    var ctx = xfm.defaultCtx();
    ctx.cache = &cache;
    ctx.moe_seq_offset = &offset;
    try xfm.resetCache();
    mlx.engine.close();
    const s0 = mlx.engine.stats();
    try @import("dsv41_prefix.zig").bindRows(xfm, &ctx, end);
    mlx.engine.close();
    const s1 = mlx.engine.stats();
    var rings: u64 = 0;
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();
    if (try dsv41_model.currentState(m)) |st| rings = stateFixedRings(st);
    return .{ .made = (s1.pool_bytes - s1.pool_free) - (s0.pool_bytes - s0.pool_free), .rings = rings };
}

/// What one forward of `ids` grows the pool by over a request bound to its last row `end`: the in-use bytes at their
/// fullest, and the bytes the pool held at their fullest, which count the buffers a pass frees and still pins.
pub fn forwardHeld(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, end: usize) !struct { in_use: u64, held: u64, footprint: u64 } {
    const trunk_mod = @import("../trunk.zig");
    const m = dsv41_state.modelOf(xfm).?;
    var cache = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
    defer cache.deinit();
    var offset: usize = 0;
    var ctx = xfm.defaultCtx();
    ctx.cache = &cache;
    ctx.moe_seq_offset = &offset;
    try xfm.resetCache();
    mlx.engine.close();
    const rest = mlx.engine.stats().pool_bytes;
    try @import("dsv41_prefix.zig").bindRows(xfm, &ctx, end);
    mlx.engine.close();
    const s0 = mlx.engine.stats();
    const in0 = s0.pool_bytes - s0.pool_free;
    const held0 = s0.pool_bytes;
    mlx.engine.resetPoolPeak(.process);
    const ids_bytes = pool_class.poolBytes(4 * ids.len);
    _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, ids));
    const peak = mlx.engine.poolHeldPeak(.process);
    const peak_in = mlx.engine.poolPeak(.process) -| in0;
    const in_use = if (m.plans != null) peak_in else peak_in -| ids_bytes;
    // `footprint` is the request's whole hold past the pool at rest: its stores and rings, then its forward.
    return .{ .in_use = in_use, .held = peak -| held0, .footprint = peak -| rest };
}

/// What a restored request makes in the pool: `ids[0..at]` are prefilled and captured as a restore point, the state is
/// dropped, and the point is restored and the request bound to its last row `end` as `Generator` does. The pool's in-use
/// bytes at their fullest over the restore and the bind, past those in use before them (the point's own arrays among
/// them), which are the request's stores' and nothing else.
pub fn restoredPeak(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, at: usize, end: usize) !struct { made: u64, rings: u64 } {
    const trunk_mod = @import("../trunk.zig");
    const prefix = @import("dsv41_prefix.zig");
    const m = dsv41_state.modelOf(xfm).?;
    var cache = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
    defer cache.deinit();
    var offset: usize = 0;
    var ctx = xfm.defaultCtx();
    ctx.cache = &cache;
    ctx.moe_seq_offset = &offset;
    try xfm.resetCache();
    _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, ids[0..at]));
    var cp = blk: {
        const lent = if (m.serves_rows) dsv41_model.lendOwn(m) else null;
        defer if (lent) |l| l.end();
        break :blk try prefix.capture(a, m, at);
    };
    defer cp.deinit(a);
    try xfm.resetCache();
    cache.step = at;
    mlx.engine.close();
    const s0 = mlx.engine.stats();
    const in0 = s0.pool_bytes - s0.pool_free;
    mlx.engine.resetPoolPeak(.process);
    {
        const lent = if (m.serves_rows) dsv41_model.lendOwn(m) else null;
        defer if (lent) |l| l.end();
        if (m.onEngine()) try dsv41_model.reserveNew(m, end);
        try prefix.restore(m, &cp, ids[0..at]);
    }
    try prefix.bindRows(xfm, &ctx, end);
    mlx.engine.close();
    var rings: u64 = 0;
    if (m.onEngine()) {
        const lent = if (m.serves_rows) dsv41_model.lendOwn(m) else null;
        defer if (lent) |l| l.end();
        if (try dsv41_model.currentState(m)) |st| rings = stateFixedRings(st);
    }
    return .{ .made = mlx.engine.poolPeak(.process) - in0, .rings = rings };
}

/// The served tiny ends a chat or Responses reply within a few tokens, and holds 128: a long reply is a completion
/// with `ignore_eos`.
pub const server_long_replies = false;

/// The SSD budget a server test's load names (`ssd_budget_gb` in its model-settings.json): a Mac under 96 GB has no
/// RAM-tier default and refuses the load by name (`expert_streaming_required`), and the tiny's experts fit 1 GB whole.
pub const server_ssd_budget_gb: u32 = 1;

/// What a server test serves (`src/server_test.zig`), in `dir`: the DSpark tiny's weights, and a byte-level tokenizer
/// of the release's specials and the tiny's 96 ids, which the fixture lacks.
pub fn serverDir(dir: std.Io.Dir) !void {
    const tiny = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    try @import("../test_support.zig").linkInto(dir, tiny, &.{});
    const io = std.Io.Threaded.global_single_threaded.io();
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = @embedFile("../fixtures/dsv41_tiny_tokenizer.json") });
    try dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = @embedFile("../fixtures/dsv41_tiny_tokenizer_config.json") });
}

/// Grouped DSpark ticks a planned load ran in the wide region, off its narrow plans (`dsv41_sched.groupForward`).
pub fn groupWideTicks() usize {
    return @import("dsv41_plan.zig").group_wide_ticks_for_test;
}

/// Grouped DSpark ticks a planned load ran on its narrow plans to the finish of their verify blocks.
pub fn groupPlanTicks() usize {
    return @import("dsv41_plan.zig").group_plan_ticks_for_test;
}

/// The fixture's prompt ids (allocated with `a`), read before any load.
pub fn prompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    var fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = @import("dsv41_scope.zig").Scope.plain(a, mlx.gpuStream());
    defer sc.deinit();
    return dsv41_model_test.tokens(&sc, &fx);
}

/// The weights of a Cooler load held outside an owned region: zero when every weight is mapped or built in one. The
/// rope tables and Engram's q.k products (MLX-made from a few KiB, the documented exception) are not counted.
pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const m = dsv41_state.modelOf(xfm).?;
    var outside: usize = 0;
    for (m.owned.items) |arr| {
        if (arr.ctx == null) continue;
        try mlx.check(mlx.mlx_array_eval(arr));
        if (model_weights.ownsPointer(mlx.engine.storePointer(arr))) continue;
        var exempt = arr.ctx == m.rope_plain.freqs.ctx or arr.ctx == m.rope_yarn.freqs.ctx;
        for (m.engrams) |e| exempt = exempt or arr.ctx == e.qk.ctx;
        if (!exempt) outside += 1;
    }
    return outside;
}

/// Whether the load holds the drafting stages the fixtures ship.
pub fn headLoaded(xfm: *Trunk) bool {
    return dsv41_state.modelOf(xfm).?.dspark != null;
}

/// `n` greedy tokens over `ids` in DSpark rounds, every round width swept: the spec path a request takes.
pub fn specTokens(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0.0 });
}

/// `specTokens` under `sampling`.
pub fn specTokensWith(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try xfm.resetCache();
    var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, xfm, &tok, ids, n, sampling, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    gen.drafter_diag = .sweep;
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    while (try @import("dsv41_dspark.zig").nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    return got;
}

/// `n` greedy tokens for each of `prompts`: each request prefills on a decode state of its own, then all of them decode
/// as rows of one forward a step (`dsv41_serving.forwardRows`), as a load that joins rows serves them.
pub fn greedyRows(a: std.mem.Allocator, xfm: *Trunk, prompts: []const []const u32, n: u32) ![]std.ArrayList(u32) {
    const trunk_mod = @import("../trunk.zig");
    const m = dsv41_state.modelOf(xfm).?;
    const k = prompts.len;
    const reqs = try a.alloc(dsv41_model.Request, k);
    @memset(reqs, .{});
    defer {
        for (reqs) |*r| r.deinit();
        a.free(reqs);
    }
    const caches = try a.alloc(trunk_mod.KVCache, k);
    var made: usize = 0;
    defer {
        for (caches[0..made]) |*c| c.deinit();
        a.free(caches);
    }
    const offsets = try a.alloc(usize, k);
    defer a.free(offsets);
    @memset(offsets, 0);
    const out = try a.alloc(std.ArrayList(u32), k);
    for (out) |*o| o.* = .empty;
    errdefer {
        for (out) |*o| o.deinit(a);
        a.free(out);
    }
    const next = try a.alloc(u32, k);
    defer a.free(next);
    for (prompts, 0..) |p, i| {
        caches[i] = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
        made += 1;
        var ctx = xfm.defaultCtx();
        ctx.cache = &caches[i];
        ctx.moe_seq_offset = &offsets[i];
        ctx.arch_ctx.dsv41.request = &reqs[i];
        // As a request prefills with no restore points: the prompt but its last token, then that token alone for the
        // logits (`Generator`'s final forward).
        if (p.len > 1) _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, p[0 .. p.len - 1]));
        const logits = try forwardIds(xfm, &ctx, p[p.len - 1 ..]);
        defer _ = mlx.mlx_array_free(logits);
        try argmaxRows(xfm, logits, next[i .. i + 1]);
        try out[i].append(a, next[i]);
    }
    const segs = try a.alloc(dsv41_forward.Seg, k);
    defer a.free(segs);
    const views = if (m.plans != null) try a.alloc(mlx.mlx_array, k) else null;
    defer if (views) |vs| a.free(vs);
    if (views) |vs| @memset(vs, .{ .ctx = null });
    if (m.plans != null and m.logits_fixed[0] != null) for (reqs) |*r| try m.makeRequestLogits(r);
    var step: u32 = 1;
    while (step < n) : (step += 1) {
        for (segs, reqs, next) |*sg, *r, *t| sg.* = .{ .request = r, .ids = @as(*const [1]u32, t) };
        if (views) |vs| {
            try @import("dsv41_serving.zig").forwardRowsViews(xfm, segs, false, vs);
            defer for (vs) |*v| if (v.ctx != null) {
                _ = mlx.mlx_array_free(v.*);
                v.* = .{ .ctx = null };
            };
            for (vs, 0..) |v, i| try argmaxRows(xfm, v, next[i .. i + 1]);
        } else {
            const rows = try @import("dsv41_serving.zig").forwardRows(xfm, segs);
            defer _ = mlx.mlx_array_free(rows);
            try argmaxRows(xfm, rows, next);
        }
        for (out, next) |*o, t| try o.append(a, t);
    }
    return out;
}

/// `n` greedy tokens over `ids` on the model's own decode state, no request and no `Generator`: its row stores grow by the
/// policy, as no request has bound them to a last row.
pub fn greedyUnbound(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    const trunk_mod = @import("../trunk.zig");
    const m = dsv41_state.modelOf(xfm).?;
    var cache = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
    defer cache.deinit();
    var offset: usize = 0;
    var ctx = xfm.defaultCtx();
    ctx.cache = &cache;
    ctx.moe_seq_offset = &offset;
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    if (ids.len > 1) _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, ids[0 .. ids.len - 1]));
    var next: [1]u32 = undefined;
    {
        const logits = try forwardIds(xfm, &ctx, ids[ids.len - 1 ..]);
        defer _ = mlx.mlx_array_free(logits);
        try argmaxRows(xfm, logits, &next);
    }
    try out.append(a, next[0]);
    while (out.items.len < n) {
        const logits = try forwardIds(xfm, &ctx, &next);
        defer _ = mlx.mlx_array_free(logits);
        try argmaxRows(xfm, logits, &next);
        try out.append(a, next[0]);
    }
    return out;
}

fn forwardIds(xfm: *Trunk, ctx: *@import("../trunk.zig").ForwardCtx, p: []const u32) !mlx.mlx_array {
    const ids = try std.heap.page_allocator.alloc(i32, p.len);
    defer std.heap.page_allocator.free(ids);
    for (p, ids) |t, *o| o.* = @intCast(t);
    if (dsv41_state.modelOf(xfm)) |m| if (m.plans != null) {
        const arr = try m.idsInput(ids);
        defer _ = mlx.mlx_array_free(arr);
        return xfm.forwardWith(ctx, arr);
    };
    const shape = [_]c_int{ 1, @intCast(p.len) };
    const host = mlx.engine.enter(xfm.outStream());
    const arr = mlx.newData(ids.ptr, &shape, .int32) catch |e| {
        host.end();
        return e;
    };
    host.end();
    defer _ = mlx.mlx_array_free(arr);
    return xfm.forwardWith(ctx, arr);
}

/// The greedy token of each of the last `into.len` rows of `logits` into `into`.
fn argmaxRows(xfm: *Trunk, logits: mlx.mlx_array, into: []u32) !void {
    const wide = if (dsv41_state.modelOf(xfm)) |m| (if (m.plans != null) @import("../tensor/core.zig").widePhase() else null) else null;
    defer if (wide) |w| w.end();
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, xfm.outStream()));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const shape = [_]c_int{-1};
    try mlx.check(mlx.mlx_reshape(&flat, am, &shape, 1, xfm.outStream()));
    var as32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as32);
    try mlx.check(mlx.mlx_astype(&as32, flat, .int32, xfm.outStream()));
    try mlx.check(mlx.mlx_array_eval(as32));
    // A prefill's logits may hold every position: its token is the last row's.
    const all = (mlx.mlx_array_data_int32(as32) orelse return error.InvalidDsv41Input)[0..mlx.mlx_array_size(as32)];
    for (all[all.len - into.len ..], into) |v, *o| o.* = @intCast(v);
}
