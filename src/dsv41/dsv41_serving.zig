const trunk_mod = @import("../trunk.zig");
const std = @import("std");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_weights = @import("dsv41_weights.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_warm = @import("dsv41_warm.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_stream = @import("dsv41_stream.zig");
const kernels = @import("dsv41_kernels.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const dsv41_lora = @import("dsv41_lora.zig");
const dsv41_flags = @import("dsv41_flags.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const expert_stream_mod = @import("../expert_stream.zig");
const expert_metrics = @import("../expert_stream/metrics.zig");
const sushi_exl3 = @import("sushi_exl3");
const expert_exl3_kernels = sushi_exl3.kernels;
const expert_quant_mod = @import("../expert_quant.zig");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const load_clock = @import("../load_clock.zig");
const sampler = @import("../sampler.zig");
const seen_penalty = @import("../seen_penalty.zig");
const spec_types = @import("../spec_types.zig");
const io_util_mod = @import("../io_util.zig");
const tp = @import("../tp.zig");
const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const diagEnvValueOn = io_util_mod.diagEnvValueOn;
const diagEnvOn = io_util_mod.diagEnvOn;
const ForwardCtx = trunk_mod.ForwardCtx;
const Trunk = trunk_mod.Trunk;

/// Layers ahead of a layer whose picks its router input predicts.
const prefetch_lead_rows: u8 = 3;

pub fn initDsv41(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, s: mlx.mlx_stream) !Trunk {
    const stq = config.dsv41.?.expert_dec != null;
    if (!config.expert_streaming or config.expert_layout != (if (stq) expert_quant_mod.Layout.exl3_k4 else .mxfp4_w123)) return error.ExpertStreamingRequired;
    // Decided before any kernel is made: the engine records each kernel as it is created.
    const own_decode = @import("../cooler_side.zig").onEngine(&config);
    const tp_plan_check = try config.tpSlicePlan();
    const adaptive_tp = config.adaptive_tp;
    if (adaptive_tp and (!stq or !own_decode or config.loop.spec.isRequested())) return error.Dsv41AdaptiveRequiresResidentStq;
    if (config.loop.spec.isRequested()) {
        if (!own_decode) {
            log.err("[dsv41] --loop requires Sushi Cooler (drop --ds41-mlx-engine / ds41_cooler: false)\n", .{});
            return error.LoopRequiresCooler;
        }
        if (tp_plan_check != null or tp.on()) {
            log.err("[dsv41] --loop is not supported with tensor parallelism\n", .{});
            return error.LoopUnsupportedTp;
        }
        if (dsv41_loop.refusal(config.loop.spec, null, config.dsv41.?.layers)) |why| {
            log.err("[dsv41] {s}\n", .{why});
            return error.LoopRefused;
        }
    }
    // A Cooler load's weights and expert slabs are the engine's own buffers, bound, sliced and cast by the engine: an op
    // on MLX's stream would take one as a second buffer over its pages. The engine's hold, budget and seal are the
    // shared load scope's (`arch_cooler.LoadScope`).
    const model_stream = if (own_decode) mlx.engine.stream() else s;
    const made_at_init = mlx.engine.pipelinesMade();
    const skip_warm = if (comptime @import("builtin").is_test) config.test_skip_warm else false;
    var shell = try Trunk.initHost(allocator, config, model_stream);
    errdefer shell.deinitTrunk();
    const ds = &shell.arch_state.dsv41;
    errdefer ds.deinit(allocator);
    // Join/stop any background expert engine thread (async resident load, warm cache, or prefetch) BEFORE tearing down
    // `ds.model` or the rest of `shell`, detaching/freeing `StqStream`/`Stream` first while `eng` is still alive.
    errdefer if (shell.expert_stream) |eng| {
        if (ds.stq_experts) |st| {
            if (ds.model) |m| m.experts = .{ .resident = &.{} };
            st.deinit();
            allocator.destroy(st);
            ds.stq_experts = null;
        }
        if (ds.experts) |st| {
            if (ds.model) |m| m.experts = .{ .resident = &.{} };
            allocator.destroy(st);
            ds.experts = null;
        }
        eng.deinit();
        allocator.destroy(eng);
        shell.expert_stream = null;
    };
    const engine = try Trunk.newExpertEngineWithOptions(allocator, &config, model_stream, .{ .defer_resident_load = true });
    shell.expert_stream = engine;
    if (dsv41_borrow.keepsScales(&config) and !engine.plan.resident) try engine.keepScales();
    // Overlap bulk expert SSD reads with `prepareGemmNax` and `dsv41_model.init()` (neither reads routed expert slabs).
    // When STQ expert prefetch is enabled (`ssdPrefetchPct() > 0`), defer cache warming until after `probeReadRate()`
    // so the read-rate probe runs on an empty layer-0 cache and leaves counters/cache state bit-identical.
    if (engine.plan.resident) {
        try engine.startAsyncResidentLoad();
    } else if (!skip_warm and (!stq or config.ssdPrefetchPct() == 0)) {
        try engine.startAsyncWarmCache();
    }
    if (own_decode) {
        const dsv41 = &config.dsv41.?;
        if (dsv41.expert_dec) |dec| {
            try expert_exl3_kernels.prepareGemmNax(dec, if (config.expert_tile_order == .pair_major) .tile_major else .pack, model_stream);
            try @import("sushi_exl3").rate_groups.prepareSharedCaches(model_stream);
        }
        if (dsv41.trunk_dec) |dec| try expert_exl3_kernels.prepareGemmNax(dec, .pack, model_stream);
    }
    // The pools a route makes follow the plan this load runs under, whatever the config said before it.
    var own_cfg = config.dsv41.?;
    own_cfg.spill_pools = !engine.plan.resident;
    const tp_plan = try config.tpSlicePlan();
    if (tp_plan) |pl| {
        const ar = try pl.attnRange();
        const mr = try pl.moeRange();
        const heads_per_group = own_cfg.heads / own_cfg.o_groups;
        own_cfg.o_groups = ar.hi - ar.lo;
        own_cfg.heads = own_cfg.o_groups * heads_per_group;
        own_cfg.moe_inter = (mr.hi - mr.lo) * 128;
        tp.setPlannedSize(pl.size);
        log.info("[dsv41] tensor parallel: planned rank {d}/{d} (heads={d}, o_groups={d}, moe_inter={d})\n", .{
            pl.rank, pl.size, own_cfg.heads, own_cfg.o_groups, own_cfg.moe_inter,
        });
    }
    const mdl = try dsv41_model.init(allocator, own_cfg, weights, config.expert_source_dir orelse return error.MissingExpertSourceDir, model_stream, .{
        .experts = false,
        .dspark = config.drafterOn(),
        .drop = engine.geometry.drop,
        .on_engine = own_decode,
        .tp_plan = tp_plan,
        .adaptive_tp = adaptive_tp,
        .engram_headroom_bytes = @import("dsv41_bill.zig").engramHeadroomBytes(&config),
    });
    const tp_resident_spec = engine.plan.resident and engine.plan.slots_per_layer >= own_cfg.experts;
    if (tp_plan != null and !tp_resident_spec) mdl.route_spec = false;
    ds.model = mdl;
    ds.loader_weights = weights;
    dsv41_model.logMemory(mdl);
    var line_buf: [256]u8 = undefined;
    log.info("{s}\n", .{@import("../cooler_side.zig").line(&line_buf, "[dsv41] decode forwards (one row, DSpark draft and verify rows)", &config)});
    if (own_decode) log.info("{s}\n", .{dsv41_borrow.prefill_line});
    dsv41_model.setFused(mdl, diagEnvOn("SUSHI_DSV41_COMPOSED"));
    if (config.loop.spec.isRequested()) {
        const io = std.Io.Threaded.global_single_threaded.io();
        const model_dir = config.expert_source_dir orelse "";
        const loop_dir = (dsv41_loop.resolveDir(allocator, io, model_dir, config.loop.spec.dir) catch |e| {
            log.err("[dsv41] --loop: {s}\n", .{dsv41_loop.describe(e)});
            return e;
        }) orelse {
            log.err("[dsv41] --loop requested but no loop export found under {s}/{s}\n", .{ model_dir, dsv41_loop.baked_subdir });
            return error.LoopMissing;
        };
        defer allocator.free(loop_dir);
        var ex = dsv41_loop.load(allocator, io, loop_dir, dsv41_lora.Geometry.of(&mdl.cfg)) catch |e| {
            log.err("[dsv41] --loop ({s}): {s}\n", .{ loop_dir, dsv41_loop.describe(e) });
            return e;
        };
        defer ex.deinit();
        if (dsv41_loop.refusal(config.loop.spec, ex.meta, mdl.cfg.layers)) |why| {
            log.err("[dsv41] {s}\n", .{why});
            return error.LoopRefused;
        }
        const eff_depth = config.loop.spec.effectiveDepth(ex.meta.passes, ex.meta.control);
        try dsv41_model.attachLoopWithFolded(mdl, &ex, eff_depth, loop_dir, model_dir, config.loop.spec);
        mdl.loop.?.cd_omega = config.loop.spec.cd_omega;
        mdl.loop.?.cd_ref = config.loop.spec.cd_ref;
        shell.config.loop.active = true;
        shell.config.loop.planned_active = true;
        shell.config.loop.probed = true;
        shell.config.loop.depth = @intCast(eff_depth);
        shell.config.loop.trained_passes = ex.meta.passes;
        shell.config.loop.core_start = ex.meta.core_start;
        shell.config.loop.core_end = ex.meta.core_end;
        shell.config.loop.resident_bytes = mdl.cfg.loopResidentBytes();
        shell.config.loop.digest = mdl.loop.?.digest;
        shell.config.loop.folded_rate_n = mdl.loop.?.folded_rate_n;
        shell.config.loop.folded_dspark_rate_n = mdl.loop.?.folded_dspark_rate_n;
        shell.config.loop.folded_dspark_has_extras = mdl.loop.?.folded_dspark_has_extras;
        shell.config.loop.folded_dspark_block_size = mdl.loop.?.folded_dspark_block_size;
        shell.config.dsv41.?.dspark.block = mdl.cfg.dspark.block;
        shell.config.loop.delta_rms_match = ex.meta.delta_rms_match;
        shell.config.loop.cd_omega = config.loop.spec.cd_omega;
        shell.config.loop.cd_ref = config.loop.spec.cd_ref;
        shell.config.loop.exit_cos = if (mdl.loop.?.earlyExitActive()) mdl.loop.?.early_exit_cos else @import("../loop_spec.zig").default_exit_cos;
        shell.config.dsv41.?.setLoopStats(mdl.cfg.loopExtraLayers(), mdl.cfg.loopResidentBytes());
        var loop_line_buf: [256]u8 = undefined;
        if (dsv41_flags.loopBootLine(&shell.config, .{ .loop = config.loop.spec }, ex.meta, &loop_line_buf)) |ln| {
            log.info("{s}\n", .{ln});
        }
        if (eff_depth > 1) {
            const n_visits = dsv41_loop.visits(ex.meta, mdl.cfg.layers, eff_depth);
            const sched = try allocator.alloc(u16, n_visits);
            defer allocator.free(sched);
            for (sched, 0..) |*dst, v| dst.* = @intCast(dsv41_loop.visitLayer(ex.meta, eff_depth, v));
            try engine.setVisitSchedule(sched);
        }
    } else {
        shell.config.loop.active = false;
        shell.config.loop.depth = 1;
        shell.config.loop.folded_rate_n = 0;
        shell.config.loop.folded_dspark_rate_n = 0;
        shell.config.loop.folded_dspark_has_extras = false;
        shell.config.loop.folded_dspark_block_size = 0;
        shell.config.loop.delta_rms_match = false;
        shell.config.loop.exit_cos = @import("../loop_spec.zig").default_exit_cos;
    }
    if (diagEnvOn("SUSHI_DSV41_NO_DECODE_ENGRAM_AHEAD")) mdl.decode_engram_ahead = false;
    dsv41_model.setDsparkExact(mdl, if (std.c.getenv("SUSHI_DSV41_DSPARK_EXACT")) |v| diagEnvValueOn(v) else true);
    try dsv41_model.setAttnNax(mdl, kernels.attn_nax_bar);
    try dsv41_model.setIndexNax(mdl);
    try dsv41_model.setHcMixNax(mdl, kernels.hc_mix_nax_bar);
    dsv41_weights.setReadDiag(diagEnvOn("SUSHI_DSV41_READ_DIAG"));
    try applyRowsWithSlots(mdl, if ((!engine.plan.resident or tp_plan != null) and config.max_concurrent <= 1) 1 else @import("dsv41_sched.zig").coolerRows(&config).rows, engine.plan.resident, engine.plan.slots_per_layer);
    // With joined rows a conversation's state stays live between its turns, one seat for each request run at once.
    if (mdl.serves_rows) try dsv41_model.setSeats(mdl, config.max_concurrent);
    if (mdl.ced_split) |split|
        log.info("[dsv41] CED: layers {d}..{d} run the last {d} rows of a prefill chunk\n", .{ split, mdl.cfg.layers - 1, mdl.cfg.window });
    log.info("[dsv41] prefill pipeline: {d} layers in flight\n", .{mdl.pipe_depth});
    const verify_profile = diagEnvOn("SUSHI_DSV41_VERIFY_PROFILE");
    if (verify_profile or diagEnvOn("SUSHI_DSV41_PREFILL_PROFILE")) {
        mdl.profile = try allocator.create(dsv41_weights.Profile);
        mdl.profile.?.* = .init(verify_profile);
    }
    // The trunk's bills price the arms this load serves; `arch_config.adoptLoaded` hands them to the caller's config.
    shell.config.dsv41.?.wide_arms = mdl.cfg.wide_arms;
    shell.config.dsv41.?.spill_pools = mdl.cfg.spill_pools;
    // Join any background expert SSD read strictly before setting `borrow_from`, probing/starting prefetch, or routing.
    try engine.awaitAsyncResidentLoad();
    try engine.awaitAsyncWarmCache();
    if (stq) {
        // CED runs the decoder over a chunk's last rows, so a prefill can take the decoder's pools for its working set.
        if (mdl.ced_split) |split| engine.borrow_from = @intCast(split);
        const experts = try allocator.create(dsv41_stream.StqStream);
        experts.* = .{ .engine = engine, .cfg = &mdl.cfg };
        ds.stq_experts = experts;
        mdl.experts = .{ .hook = experts.hook() };
        if (adaptive_tp) try @import("dsv41_mode.zig").prewarmAdaptivePsos(mdl);
        try startExpertPrefetch(engine, mdl, config.ssdPrefetchPct());
    } else {
        const experts = try allocator.create(dsv41_stream.Stream);
        experts.* = .{ .engine = engine, .cfg = &mdl.cfg, .act = mdl.act };
        ds.experts = experts;
        mdl.experts = .{ .hook = experts.hook() };
        if (prefetchIgnoredLine(&config)) |line| log.info("{s}\n", .{line});
    }
    if (own_decode) {
        // Commit and synchronously wire Metal residency sets for weights + resident/warmed expert slabs before returning.
        mlx.engine.touchSync();
        const made = mlx.engine.pipelinesMade();
        if (made.count > made_at_init.count) {
            load_clock.pipelinesDone(made.ns -| made_at_init.ns, made.count -| made_at_init.count);
        }
        if (skip_warm) mlx.engine.trim();
        return shell;
    }
    if (skip_warm) {
        _ = mlx.mlx_clear_cache();
        return shell;
    }
    var clock = expert_metrics.Clock.init();
    const had_error = mlx.errorPending();
    const made_before = mlx.engine.pipelinesMade();
    if (made_before.count > made_at_init.count) {
        load_clock.pipelinesDone(made_before.ns -| made_at_init.ns, made_before.count -| made_at_init.count);
    }
    const warm_t0 = load_clock.now();
    if (warmAll(&shell, mdl, ds.stq_experts, .all)) {
        log.info("[dsv41] kernels warmed for 1..{d} rows{s} in {d} ms\n", .{ expert_exl3_kernels.DECODE_ROWS_MAX, if (mdl.dspark != null) " and the DSpark rounds" else "", clock.lap() / std.time.ns_per_ms });
    } else |e| {
        mlx.dropLatchedErrorUnless(had_error);
        // A forward the bill does not cover would be a Metal OOM in a request. On MLX a failed warm costs requests their compiles.
        if (e == error.PoolOverBudget) return e;
        log.warn("[dsv41] kernel warm failed ({s}); requests compile their own\n", .{@errorName(e)});
    }
    const made = mlx.engine.pipelinesMade();
    load_clock.warmDone(warm_t0, made.ns -| made_before.ns, made.count -| made_before.count);
    _ = mlx.mlx_clear_cache();
    return shell;
}

/// PURE: what a load's warm runs after the model's own forwards. The sampled verdict and the wide chunks are the
/// engine's, so a manifest stands in for them; the spilled route's prefill chain is MLX's, which no manifest covers.
pub fn warmAfter(scope: dsv41_warm.WarmScope, engine_prefill: bool) struct { sampled_verdict: bool, split: bool, wide: bool } {
    // The spilled route's chain on MLX is a prefill chunk's on MLX: a load that prefills on the engine never runs it.
    return .{ .sampled_verdict = scope == .all, .split = !engine_prefill, .wide = scope == .all and engine_prefill };
}

/// The warm of a load: with `.mlx` only the forwards on MLX, the engine's pipelines having come from a manifest. Every
/// forward of the engine runs under the budget a request's forward has (`dsv41_borrow.enterWarm`), and one the bill does
/// not cover fails the load.
pub fn warmAll(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStream, scope: dsv41_warm.WarmScope) !void {
    return warmAllAt(self, mdl, stq, scope, dsv41_config.warm_width);
}

/// `warmAll` with the widest wide chunk it runs.
pub fn warmAllAt(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStream, scope: dsv41_warm.WarmScope, width: usize) !void {
    if (@import("builtin").is_test) @import("../cooler_warm.zig").arch_warm_runs_for_test += 1;
    const on_ledger = mdl.plans != null or self.config.static_ledger != null;
    if (!on_ledger) dsv41_borrow.warm_budget = true;
    defer if (!on_ledger) dsv41_borrow.endWarmMlx();
    warmForwards(self, mdl, stq, scope, width) catch |e| {
        if (e == error.PoolOverBudget or mlx.takeErrorIf("PoolOverBudget")) {
            const r = mlx.engine.refusedBudget();
            log.err("[dsv41] a warm forward holds more than the bill it will have in a request: a buffer of {d} KB with {d} MB held for the pool, {d} MB of it asked by tensors in use, under a limit of {d} MB\n", .{ r.wanted >> 10, r.held >> 20, r.asked >> 20, r.limit >> 20 });
            return error.PoolOverBudget;
        }
        return e;
    };
}

fn warmForwards(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStream, scope: dsv41_warm.WarmScope, width: usize) !void {
    // A warm runs throwaway forwards on the model's own state, whichever request is lent around it.
    const own = dsv41_model.lendOwn(mdl);
    defer own.end();
    const on_ledger = mdl.plans != null or self.config.static_ledger != null;
    if (mdl.loop != null and mdl.onEngine()) try loop_ops.warmLoopPipelines(dsv41_model.stateStream(mdl), mdl.act);
    try dsv41_warm.warmKernelsFor(mdl, scope);
    const after = warmAfter(scope, mdl.onEngine());
    if (after.sampled_verdict) {
        if (!on_ledger) try dsv41_warm.warmBudget(mdl, dsv41_config.verify_rows);
        try warmSampledVerdict(mdl);
        try warmSerialSampler(mdl);
    }
    if (after.split) if (stq) |st| try st.warmSplit(mdl, dsv41_config.warm_width, false);
    if (scope == .all and mdl.onEngine()) if (stq) |st| {
        const warm_rows: usize = if (mdl.servedJoinedRows() > expert_exl3_kernels.DECODE_ROWS_MAX)
            expert_exl3_kernels.DECODE_ROWS_MAX + 1
        else
            expert_exl3_kernels.DECODE_ROWS_MAX;
        if (!on_ledger) dsv41_borrow.enterWarmMlx(warm_rows, warm_rows, &mdl.cfg, true);
        try st.warmDecodeFallback(mdl);
    };
    if (after.wide) {
        var clock = expert_metrics.Clock.init();
        try warmWide(self, mdl, stq, width);
        log.info("[dsv41] wide kernels warmed in {d} ms\n", .{clock.lap() / std.time.ns_per_ms});
        // A prefill that lends decoder pools takes a route no forward over resident pools does (`warmLentRoutes`).
        if (stq) |st| if (st.engine.borrow_from < st.engine.layers.len) {
            try dsv41_warm.warmLentRoutes(mdl);
            log.info("[dsv41] lent-route kernels made in {d} ms\n", .{clock.lap() / std.time.ns_per_ms});
        };
    }
}

/// The warm a load runs after its manifest: the forwards on MLX only when the manifest made every engine pipeline.
pub fn warmScopeOf(made_all: bool) dsv41_warm.WarmScope {
    return if (made_all) .mlx else .all;
}

/// The wide forwards a prompt reaches, run once on the engine at the load so their kernels compile here: a full-width
/// state-only chunk and a head chunk (CED), head chunks whose rows fill the GEMM tiles whole, in part and not at all, the
/// held-back tail, and one chunk per pick-sort plan (`sort.planOf`: its block size follows the picks, a row's `top_k` of
/// them). Chunks wider than `width` are left out. Leaves no state.
/// The chunks `warmWide` runs, each `{rows, tail}` (a tail of 0 is one chunk): every wide-chunk kernel a request can
/// take, so none compiles inside one. As many as the ratios ask for.
pub fn widePlans(gpa: std.mem.Allocator, width: usize, k: usize, ratios: []const u8) ![][2]usize {
    const tail = @import("../prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1;
    var plans: std.ArrayList([2]usize) = .empty;
    errdefer plans.deinit(gpa);
    try plans.append(gpa, .{ width, width });
    for ([_]usize{ width * 17 / 32, width * 1100 / 2048 }) |w| try plans.append(gpa, .{ w, tail });
    // Rows that fill the narrow GEMM tiles whole.
    for ([_]usize{ 64, 128 }) |rows| try plans.append(gpa, .{ rows, 0 });
    // A compressing layer's projection takes the chunk's compressed rows (`rows / ratio`), and a kernel of under 17 rows has
    // that count in its name: one chunk per count.
    var seen: [17]bool = @splat(false);
    for (ratios) |ratio| {
        if (ratio < 2 or ratio > 16 or seen[ratio]) continue;
        seen[ratio] = true;
        for (1..17) |c| {
            const rows = @max(c * ratio, dsv41_borrow.verify_rows + 1);
            if (rows >= (c + 1) * ratio or rows > width) continue;
            try plans.append(gpa, .{ rows, 0 });
        }
    }
    // The widest chunk of each single-block sort size, and one past them all.
    for ([_]usize{ 128, 256, 512, 1024, 2048 }) |picks| try plans.append(gpa, .{ picks / k, 0 });
    try plans.append(gpa, .{ width, 0 });
    return plans.toOwnedSlice(gpa);
}

pub fn warmWide(self: *Trunk, m: *dsv41_model.Model, stq: ?*dsv41_stream.StqStream, width: usize) !void {
    // The split chain is a wide chunk's work but no forward: it takes the budget such a chunk has, not the one the
    // decode-width forward before it left.
    const on_ledger = m.plans != null or self.config.static_ledger != null;
    const raw_eff_width = if (m.plans) |p| @min(width, p.reach) else width;
    const eff_width = try tp.minUsize(raw_eff_width);
    if (!on_ledger) dsv41_borrow.enterWarmMlx(eff_width, eff_width, &m.cfg, m.onEngine());
    if (stq) |st| try st.warmSplit(m, eff_width, true);
    const plans = try widePlans(m.gpa, eff_width, m.layers[0].top_k, m.cfg.ratios[0..m.cfg.layers]);
    defer m.gpa.free(plans);
    const ids = try m.gpa.alloc(i32, eff_width);
    defer m.gpa.free(ids);
    for (ids, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    for (plans) |plan| {
        const chunks = if (plan[1] == 0) plan[0..1] else plan[0..2];
        if (!planFits(chunks, eff_width)) continue;
        var plan_clock = expert_metrics.Clock.init();
        try self.resetCache();
        const reset_ms = plan_clock.lap() / std.time.ns_per_ms;
        defer log.debug("[dsv41] wide warm {any}: reset {d} ms, forwards {d} ms\n", .{ chunks, reset_ms, plan_clock.lap() / std.time.ns_per_ms });
        var ctx = self.defaultCtx();
        var total_rows: usize = 0;
        for (chunks) |w| total_rows += w;
        ctx.cache.end_tokens = total_rows;
        for (chunks, 0..) |w, i| {
            ctx.ahead_min_rows = if (i + 1 < chunks.len) chunks[i + 1] else 0;
            // The chunk's token ids, on the side the forward runs on as a request's are.
            const arr = if (m.plans != null) try m.idsInput(ids[0..w]) else blk: {
                const host = mlx.engine.enter(self.outStream());
                defer host.end();
                break :blk try mlx.newData(ids.ptr, &[_]c_int{ 1, @intCast(w) }, .int32);
            };
            defer _ = mlx.mlx_array_free(arr);
            const out = try forwardDsv41With(self, &ctx, arr, m);
            defer _ = mlx.mlx_array_free(out);
            if (out.ctx != null) try mlx.check(mlx.mlx_array_eval(out));
        }
    }
    try self.resetCache();
}

fn planFits(plan: []const usize, width: usize) bool {
    for (plan) |w| if (w > width or w <= dsv41_borrow.verify_rows) return false;
    return true;
}

/// The draws of a sampled round: `rows` verify rows of `logits` (`[1, >= rows, vocab]`) filtered by `sampling` and
/// drawn one per row, row j for the generated position `sampling.draw + j`, as one `[rows]` array not yet evaluated.
/// The engine draws every row in one kernel under `random.drawKey(sampling.draw_root, position)`, the request's seed
/// or its OS-given root, and MLX is not asked for a key or bits. On MLX's stream the sampler keys by `sampling.seed`.
pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    if (rows == 0 or rows > dsv41_config.ring_slack) return error.SpecDecodeUnsupported;
    if (host.own) {
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        if (sampling.suppress_mask) |m| try sampler.applySuppressMask(&masked, logits, m, s);
        const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
        defer _ = mlx.mlx_array_free(rows2d);
        return sampler.engineDraws(rows2d, sampling, s);
    }
    var draws: [dsv41_config.ring_slack]mlx.mlx_array = undefined;
    const probs = try sampler.probsAllPositions(logits, sampling, s);
    defer _ = mlx.mlx_array_free(probs);
    const rows2d = try spec_types.verifyRows2d(probs, @intCast(rows - 1), s);
    defer _ = mlx.mlx_array_free(rows2d);
    const vocab = mlx.getShape(rows2d)[1];
    var built: usize = 0;
    defer for (draws[0..built]) |d| {
        _ = mlx.mlx_array_free(d);
    };
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (0..rows) |j| {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        const at: c_int = @intCast(j);
        try mlx.check(mlx.mlx_slice(&row, rows2d, &.{ at, 0 }, 2, &.{ at + 1, vocab }, 2, &.{ 1, 1 }, 2, s));
        var keyed = sampling;
        keyed.draw +%= j;
        draws[built] = try sampler.sampleFromProbsLazy(row, keyed, s);
        built += 1;
        _ = mlx.mlx_vector_array_append_value(vec, draws[j]);
    }
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_concatenate_axis(&flat, vec, 0, s));
    return flat;
}

const warm_root: u64 = 1;

/// The sampled verdict on the engine at every verify width, with a suppress mask: the mask's pipeline and the draw
/// kernel's compile here, not inside a request. A seeded and an unseeded request differ in the root only, and the
/// filters are the kernel's inputs, so one setting warms them all.
pub fn warmSampledVerdict(mdl: *dsv41_model.Model) !void {
    if (!mdl.onEngine() or mdl.dspark == null) return;
    const s = mlx.engine.stream();
    const vocab: c_int = @intCast(mdl.cfg.vocab);
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_zeros(&mask, &[_]c_int{vocab}, 1, .bool_, s));
    for (1..dsv41_config.ring_slack + 1) |rows| {
        var logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_zeros(&logits, &[_]c_int{ 1, @intCast(rows), vocab }, 3, .float32, s));
        const draws = try sampledDraws(.{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .suppress_mask = mask, .draw_root = warm_root }, logits, rows, s);
        defer _ = mlx.mlx_array_free(draws);
        try mlx.check(mlx.mlx_array_eval(draws));
    }
}

/// The serial sampler's chains on the engine over a forward's `[1, 1, vocab]` logits, and the penalty shifts of a verify
/// block at every width: each pipeline a request's first token, a serial step or a round with penalties launches
/// compiles here. The chains are the shared sampler's own functions, so what a request runs is what is warmed.
pub fn warmSerialSampler(mdl: *dsv41_model.Model) !void {
    if (!mdl.onEngine()) return;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const a = std.heap.page_allocator;
    const vocab: c_int = @intCast(mdl.cfg.vocab);
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_zeros(&mask, &[_]c_int{vocab}, 1, .bool_, s));
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_zeros(&logits, &[_]c_int{ 1, 1, vocab }, 3, .float32, s));
    const seen = [_]u32{ 1, 2, 2, 7 };
    const penalties = [_]sampler.SamplingParams{
        .{ .temperature = 0.8, .repeat_penalty = 1.1 },
        .{ .temperature = 0.8, .presence_penalty = 0.5, .frequency_penalty = 0.5 },
        .{ .temperature = 0.8, .repeat_penalty = 1.1, .presence_penalty = 0.5, .frequency_penalty = 0.5 },
    };
    for ([_]bool{ false, true }) |masked| {
        var sampling: sampler.SamplingParams = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .draw_root = warm_root, .suppress_mask = if (masked) mask else null };
        for ([_]f32{ sampling.temperature, 0 }) |temperature| {
            var drawn_at = sampling;
            drawn_at.temperature = temperature;
            const drawn = try sampler.sampleTokenLazy(logits, drawn_at, s);
            defer _ = mlx.mlx_array_free(drawn);
            try mlx.check(mlx.mlx_array_eval(drawn));
        }
        for (penalties) |p| {
            sampling.repeat_penalty = p.repeat_penalty;
            sampling.presence_penalty = p.presence_penalty;
            sampling.frequency_penalty = p.frequency_penalty;
            const drawn = try sampler.penalizedSampleLazy(a, logits, sampling, &seen, s);
            defer _ = mlx.mlx_array_free(drawn);
            try mlx.check(mlx.mlx_array_eval(drawn));
            _ = try sampler.sampleToken(logits, sampling, &seen, s);
        }
    }
    const grammar = try a.alloc(bool, mdl.cfg.vocab);
    defer a.free(grammar);
    @memset(grammar, true);
    grammar[0] = false;
    var masked_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked_logits);
    try sampler.applyGrammarMask(a, &masked_logits, logits, grammar, s);
    try mlx.check(mlx.mlx_array_eval(masked_logits));
    for (1..dsv41_config.ring_slack + 1) |rows| try warmShiftRows(mdl, rows);
}

/// A verify block of `rows` rows under the penalties and a row mask.
fn warmShiftRows(mdl: *dsv41_model.Model, rows: usize) !void {
    const s = mlx.engine.stream();
    const a = std.heap.page_allocator;
    const vocab: c_int = @intCast(mdl.cfg.vocab);
    var block = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block);
    try mlx.check(mlx.mlx_zeros(&block, &[_]c_int{ 1, @intCast(rows), vocab }, 3, .float32, s));
    var ids_host: [dsv41_config.ring_slack]i32 = undefined;
    for (ids_host[0..rows], 0..) |*id, i| id.* = @intCast(i + 1);
    const ids = try mlx.newData(&ids_host, &[_]c_int{ 1, @intCast(rows) }, .int32);
    defer _ = mlx.mlx_array_free(ids);
    const committed = try seen_penalty.buildCounts(a, &.{ 1, 2, 2 }, mdl.cfg.vocab);
    defer _ = mlx.mlx_array_free(committed);
    const pens = [_]seen_penalty.Penalties{ .{ .repeat = 1.1 }, .{ .presence = 0.5, .frequency = 0.5 }, .{ .repeat = 1.1, .presence = 0.5, .frequency = 0.5 } };
    for (pens) |pen| {
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try seen_penalty.shiftRows(&out, block, ids, committed, pen, s);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    const rows_mask = try a.alloc(bool, rows * mdl.cfg.vocab);
    defer a.free(rows_mask);
    @memset(rows_mask, true);
    rows_mask[0] = false;
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try sampler.applyRowMasks(&masked, block, rows_mask, rows, mdl.cfg.vocab, s);
    try mlx.check(mlx.mlx_array_eval(masked));
}

/// A pack without the STQ stream has no expert prefetcher: `--ssd-prefetch` or the file's `ssd_prefetch` does nothing there.
fn prefetchIgnoredLine(config: *const ModelConfig) ?[]const u8 {
    if (config.ssd_prefetch != null) return "[dsv41] --ssd-prefetch is ignored: this pack has no STQ experts, so there is no expert prefetcher";
    if (config.overrides.ssd_prefetch != null) return "[dsv41] model-settings.json ssd_prefetch is ignored: this pack has no STQ experts, so there is no expert prefetcher";
    return null;
}

/// Starts the expert prefetch at `pct` percent of the read rate the serving pool measures now, or none at 0 or on a
/// resident load. A failure to start leaves the load without a prefetch.
fn startExpertPrefetch(engine: *expert_stream_mod.Engine, mdl: *dsv41_model.Model, pct: u8) !void {
    if (engine.startPrefetchWithProbe("[dsv41]", pct, prefetch_lead_rows, false)) |probe| {
        mdl.prefetch_lead_rows = prefetch_lead_rows;
        expert_stream_mod.Engine.logPrefetchOn("[dsv41]", pct, probe, null);
    }
}

/// Whether the chunk's CED decoder tail is read by nothing (`dsv41_forward.extendState`): no restore point at its end,
/// and the next chunk of the loop replays a full window, whose rows overwrite every ring slot a query reads. A next
/// chunk of `window` rows or fewer is a full pass that reads the rings this chunk's tail would have filled.
pub fn tailUnread(window: usize, rows: usize, ahead_min_rows: usize, holds_point: bool) bool {
    return window > 0 and !holds_point and rows > window and ahead_min_rows > window;
}

fn loopCdFor(ctx: *const ForwardCtx, req: ?*dsv41_model.Request) bool {
    if (ctx.enable_thinking) |et| {
        if (req) |r| r.thinking = et;
        return dsv41_loop.cdApplies(et, true);
    }
    return dsv41_loop.cdApplies(if (req) |r| r.thinking else false, req != null);
}

// Plain plans have a resident arena. An ablated pass uses an eager pool
// alongside it, including on followers and on loads without an expert stream.
pub var projection_for_test: struct { cap: u64 = 0, inter: u32 = 0 } = .{};

const ProjectionBudget = struct {
    const core = @import("../tensor/core.zig");
    const bill = @import("dsv41_bill.zig");
    var pending_trim: std.atomic.Value(bool) = .init(false);
    previous: ?core.Uncapped = null,

    fn trimIfPending(m: *const dsv41_model.Model) void {
        if (m.onEngine() and pending_trim.swap(false, .acq_rel)) core.trim();
    }

    fn wasUncapped(self: ProjectionBudget) bool {
        return if (self.previous) |was| was.limit == null else false;
    }

    fn begin(bytes: u64, inter: u32) !ProjectionBudget {
        const guard: ProjectionBudget = .{ .previous = core.uncapped() };
        errdefer guard.end();
        try core.budget(bytes);
        if (@import("builtin").is_test) projection_for_test = .{ .cap = bytes, .inter = inter };
        return guard;
    }

    fn end(self: ProjectionBudget) void {
        if (self.previous) |was| {
            if (was.limit == null) {
                core.trim();
                _ = core.uncapped();
                pending_trim.store(true, .release);
            } else core.capped(was);
        }
    }

    fn one(m: *const dsv41_model.Model, req: ?*dsv41_model.Request, width: usize) !ProjectionBudget {
        const r = req orelse return .{};
        if (r.ablation == null) return .{};
        if (m.loop != null) return error.Dsv41AblationUnsupportedLoop;
        if (!m.onEngine()) return .{};
        const n = if (r.state) |*st| st.n else 0;
        return begin(bill.forwardCapOnWith(&m.cfg, true, @max(width, dsv41_borrow.verify_rows), n +| width, true), m.cfg.moe_inter);
    }

    fn group(m: *const dsv41_model.Model, reqs: []const *dsv41_model.Request, widths: []const u32) !ProjectionBudget {
        var rows: [16]u64 = undefined;
        var ends: [16]u64 = undefined;
        if (reqs.len > rows.len or reqs.len != widths.len) return error.Dsv41RowsWidth;
        var active = false;
        for (reqs, widths, 0..) |r, w, i| {
            if (r.ablation != null) {
                if (m.loop != null) return error.Dsv41AblationUnsupportedLoop;
                active = true;
            }
            rows[i] = w;
            ends[i] = (if (r.state) |*st| st.n else @as(usize, 0)) +| w;
        }
        if (!active or !m.onEngine()) return .{};
        return begin(bill.joinedGroupsCapOnWith(&m.cfg, true, rows[0..reqs.len], ends[0..reqs.len], true), m.cfg.moe_inter);
    }

    fn segments(m: *const dsv41_model.Model, segs: []const dsv41_forward.Seg) !ProjectionBudget {
        var reqs: [16]*dsv41_model.Request = undefined;
        var widths: [16]u32 = undefined;
        if (segs.len > reqs.len) return error.Dsv41RowsWidth;
        for (segs, 0..) |seg, i| {
            reqs[i] = seg.request;
            widths[i] = @intCast(seg.ids.len);
        }
        return group(m, reqs[0..segs.len], widths[0..segs.len]);
    }
};

/// A forward over one request's state, which `cache.step` mirrors. Logits are the last row. A slot's forward runs its
/// request's state; a context without one (a load's warm, the CLI) runs the state lent around it, else the model's own.
pub fn forwardDsv41With(self: *Trunk, ctx: *ForwardCtx, ids: mlx.mlx_array, m: *dsv41_model.Model) !mlx.mlx_array {
    const req_opt = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req_opt);
    defer scope.endForward();
    if (m.loop) |lp| lp.cd_on = loopCdFor(ctx, req_opt);
    const is_fresh = ctx.cache.step == 0;
    const reset_needed = is_fresh and !dsv41_model.takeBoundState(m);
    if (reset_needed) dsv41_model.resetState(m);
    const st = try dsv41_model.ensureState(m);
    if (st.n != ctx.cache.step) return error.Dsv41CachePositionMismatch;
    if (is_fresh) st.tp_sync_needed = false;
    st.owner = @intFromPtr(ctx.cache);
    m.s = self.s;
    const rows = mlx.getShape(ids);
    if (rows.len != 2 or rows[0] != 1) return error.InvalidDsv41Input;
    const n: usize = @intCast(rows[1]);
    if (m.plans != null) {
        try mlx.check(mlx.mlx_array_eval(ids));
        var stack_ids: [256]u32 = undefined;
        var heap_ids: ?[]u32 = null;
        defer if (heap_ids) |h| m.gpa.free(h);
        const host: []const u32 = switch (mlx.mlx_array_dtype(ids)) {
            .uint32 => (mlx.mlx_array_data_uint32(ids) orelse return error.InvalidDsv41Input)[0..n],
            .int32 => blk: {
                const src = (mlx.mlx_array_data_int32(ids) orelse return error.InvalidDsv41Input)[0..n];
                const dst = if (n <= stack_ids.len) stack_ids[0..n] else blk_alloc: {
                    const h = try m.gpa.alloc(u32, n);
                    heap_ids = h;
                    break :blk_alloc h;
                };
                for (src, dst) |v, *d| {
                    if (v < 0) return error.InvalidDsv41Input;
                    d.* = @intCast(v);
                }
                break :blk dst;
            },
            else => return error.InvalidDsv41Input,
        };
        return forwardDsv41Host(self, ctx, m, host, is_fresh);
    }
    ProjectionBudget.trimIfPending(m);
    const prev_want_lp = m.want_logprobs;
    const prev_greedy = m.greedy_head;
    const prev_use_sup = m.use_suppress;
    m.want_logprobs = ctx.want_logprobs;
    m.greedy_head = ctx.argmax_only and !ctx.want_logprobs and m.vocabSharded() and m.tap == null and m.trace == null and !m.skip_head;
    m.use_suppress = if (m.greedy_head and ctx.allow_suppress) blk_sup: {
        if (self.suppress_mask) |sm| break :blk_sup try m.prepareSuppressSlice(sm);
        break :blk_sup false;
    } else false;
    defer {
        m.want_logprobs = prev_want_lp;
        m.greedy_head = prev_greedy;
        m.use_suppress = prev_use_sup;
    }
    const budget: ProjectionBudget = if (self.config.static_ledger == null and self.expert_stream != null) .{} else try ProjectionBudget.one(m, req_opt, n);
    defer budget.end();
    const armed = m.arm(if (n == 1) .step else .prefill);
    defer armed.end();
    // Where decode runs on the engine every forward does, at a decode width or a prefill's, with image rows or without.
    // On MLX a one-row greedy decode reads its token while layer 0 runs (`extendLazy`).
    const decode_width = m.onEngine();
    const lazy = !(decode_width and ctx.vision_embeddings == null) and n == 1 and ctx.lazy_logits and ctx.vision_embeddings == null and ctx.ahead_ids.len == 0 and st.verify == null and dsv41_forward.lazyStartOk(m);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, if (decode_width) mlx.engine.stream() else self.s));
    // Queued before any host work, so the token is ready as soon as the head is.
    if (lazy) try dsv41_weights.submit(flat) else try mlx.check(mlx.mlx_array_eval(flat));
    var one: [1]u32 = undefined;
    const host: []const u32 = if (lazy) &one else (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidDsv41Input)[0..n];
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        if (!is_fresh and st.tp_sync_needed) {
            try leadRestoreState(m, dsv41_state.requestOf(ctx), st, ctx.cache.end_tokens);
            st.tp_sync_needed = false;
        }
        if (lazy) try mlx.check(mlx.mlx_array_eval(flat));
        const host_live = if (lazy) (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidDsv41Input)[0..n] else host;
        const ahead_u32 = try m.gpa.alloc(u32, ctx.ahead_ids.len);
        defer m.gpa.free(ahead_u32);
        for (ctx.ahead_ids, ahead_u32) |t, *o| o.* = @intCast(t);
        try leadForward(m.gpa, dsv41_state.requestOf(ctx), is_fresh, ctx.cache.end_tokens, ctx.lazy_logits, ctx.ahead_min_rows, ctx.holds_point, ctx.want_logprobs, m.greedy_head, m.use_suppress, host_live, ahead_u32, ctx.vision_embeddings, ctx.vision_splice_offset);
    }
    if (self.expert_stream) |engine| {
        if (self.config.static_ledger == null)
            try dsv41_borrow.beforeForward(engine, &self.config, &m.cfg, n, st.n + n, ctx.prefill_rest, .{ .model = m, .request = dsv41_state.requestOf(ctx) });
        engine.beginForward();
    }
    defer if (self.expert_stream) |engine| engine.finishForward(n);
    // The model splices the image rows itself: the span's embedding never leaves it.
    const vision: ?dsv41_model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const ahead = try m.gpa.alloc(u32, ctx.ahead_ids.len);
    defer m.gpa.free(ahead);
    for (ctx.ahead_ids, ahead) |t, *o| o.* = @intCast(t);
    const own = decode_width;
    if (m.ced_split != null and tailUnread(m.cfg.window, n, ctx.ahead_min_rows, ctx.holds_point) and st.verify == null) {
        if (own) _ = dsv41_model.ownBegin(m);
        const state_only = dsv41_forward.extendState(m, host, dsv41_weights.SPAN, vision, ahead);
        if (own) dsv41_model.ownEnd(m, self.s);
        try state_only;
        ctx.cache.step = st.n;
        return mlx.mlx_array_new();
    }
    armed.lazyHead(ctx.lazy_logits and n == 1 and !budget.wasUncapped());
    if (own) _ = dsv41_model.ownBegin(m);
    if (own) mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    const forwarded = if (lazy) dsv41_forward.extendLazy(m, flat, &one) else dsv41_model.extendAhead(m, host, .last, dsv41_weights.SPAN, vision, ahead);
    if (own) dsv41_model.ownEnd(m, self.s);
    const last = try forwarded;
    defer _ = mlx.mlx_array_free(last);
    ctx.cache.step = st.n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const is_picked = m.vocabSharded() and mlx.mlx_array_dtype(last) == .uint32 and mlx.mlx_array_size(last) == 1;
    const out_shape = if (is_picked) [_]c_int{ 1, 1, 1 } else [_]c_int{ 1, 1, @intCast(m.cfg.vocab) };
    try mlx.check(mlx.mlx_reshape(&out, last, &out_shape, 3, if (own) mlx.engine.stream() else self.s));
    return out;
}

fn forwardDsv41Host(self: *Trunk, ctx: *ForwardCtx, m: *dsv41_model.Model, host: []const u32, reset_needed: bool) !mlx.mlx_array {
    ProjectionBudget.trimIfPending(m);
    const st = try dsv41_model.ensureState(m);
    const n = host.len;
    if (ctx.cache.end_tokens > 0) {
        const goal = @max(ctx.cache.end_tokens, st.n + n);
        if (st.reach < goal) try dsv41_model.reserveNew(m, goal);
    } else {
        try dsv41_model.prepareUnboundForward(m, n);
    }
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    const ahead = try m.gpa.alloc(u32, ctx.ahead_ids.len);
    defer m.gpa.free(ahead);
    for (ctx.ahead_ids, ahead) |t, *o| o.* = @intCast(t);
    const prev_want_lp = m.want_logprobs;
    const prev_greedy = m.greedy_head;
    const prev_use_sup = m.use_suppress;
    m.want_logprobs = ctx.want_logprobs;
    m.greedy_head = ctx.argmax_only and !ctx.want_logprobs and m.vocabSharded() and m.tap == null and m.trace == null and !m.skip_head;
    m.use_suppress = if (m.greedy_head and ctx.allow_suppress) blk_sup: {
        if (self.suppress_mask) |sm| break :blk_sup try m.prepareSuppressSlice(sm);
        break :blk_sup false;
    } else false;
    defer {
        m.want_logprobs = prev_want_lp;
        m.greedy_head = prev_greedy;
        m.use_suppress = prev_use_sup;
    }
    const budget = try ProjectionBudget.one(m, m.bound, n);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        if (!reset_needed and st.tp_sync_needed) {
            try leadRestoreState(m, dsv41_state.requestOf(ctx), st, ctx.cache.end_tokens);
            st.tp_sync_needed = false;
        }
        try leadForward(m.gpa, dsv41_state.requestOf(ctx), reset_needed, ctx.cache.end_tokens, ctx.lazy_logits, ctx.ahead_min_rows, ctx.holds_point, ctx.want_logprobs, m.greedy_head, m.use_suppress, host, ahead, ctx.vision_embeddings, ctx.vision_splice_offset);
    }
    if (self.expert_stream) |engine| engine.beginForward();
    defer if (self.expert_stream) |engine| engine.finishForward(n);
    const vision: ?dsv41_model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const armed = m.arm(if (n == 1) .step else .prefill);
    defer armed.end();
    if (m.ced_split != null and tailUnread(m.cfg.window, n, ctx.ahead_min_rows, ctx.holds_point) and st.verify == null) {
        _ = dsv41_model.ownBegin(m);
        const state_only = dsv41_plan.wideState(m, host, vision, ahead);
        dsv41_model.ownEnd(m, self.s);
        try state_only;
        ctx.cache.step = st.n;
        return mlx.mlx_array_new();
    }
    armed.lazyHead(ctx.lazy_logits and n == 1 and !budget.wasUncapped());
    _ = dsv41_model.ownBegin(m);
    const forwarded = if (host.len > expert_exl3_kernels.DECODE_ROWS_MAX or ahead.len > 0)
        dsv41_plan.wideAhead(m, host, .last, vision, ahead)
    else
        dsv41_plan.run(m, host, .last, vision);
    dsv41_model.ownEnd(m, self.s);
    const last = try forwarded;
    defer _ = mlx.mlx_array_free(last);
    ctx.cache.step = st.n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const is_picked = m.vocabSharded() and mlx.mlx_array_dtype(last) == .uint32 and mlx.mlx_array_size(last) == 1;
    const out_shape = if (is_picked) [_]c_int{ 1, 1, 1 } else [_]c_int{ 1, 1, @intCast(m.cfg.vocab) };
    try mlx.check(mlx.mlx_reshape(&out, last, &out_shape, 3, mlx.engine.stream()));
    return out;
}

/// Requests joined as rows of one decode forward: each steps by its one id over its own state (`dsv41_forward.extendRows`).
/// The logits f32 `[rows, vocab]` in `segs` order. A load whose experts all stay resident only: a streamed load's
/// expert cache is one request's working set.
/// The rows the scheduler joins (`dsv41_sched.coolerRows`): a load whose config says every expert is resident serves
/// them (`serves_rows`); a config that says so over a streamed plan, or more rows than a joined forward carries, is
/// refused by name.
pub fn applyRows(mdl: *dsv41_model.Model, rows: usize, plan_resident: bool) !void {
    return applyRowsWithSlots(mdl, rows, plan_resident, 0);
}

pub fn applyRowsWithSlots(mdl: *dsv41_model.Model, rows: usize, plan_resident: bool, slots_per_layer: usize) !void {
    if (rows <= 1) return;
    const hw_max = mdl.maxJoinedRows();
    if (!plan_resident) {
        const allowed = @import("../arch/sched.zig").streamedRowsCap(mdl.cfg.experts, mdl.cfg.top_k, slots_per_layer, hw_max);
        if (allowed <= 1 or rows > allowed) {
            log.err("[cooler] the DeepSeek config claims {d} joined rows over a streamed plan ({d}/{d} slots/layer, allows {d})\n", .{ rows, slots_per_layer, mdl.cfg.experts, allowed });
            return error.Dsv41ResidencyMismatch;
        }
    }
    if (rows > hw_max) {
        log.err("[cooler] {d} DeepSeek rows: a joined forward carries at most {d} on this GPU\n", .{ rows, hw_max });
        return error.Dsv41RowsPastJoinCap;
    }
    if (!mdl.widthExactLinears()) {
        log.err("[cooler] DeepSeek rows: a linear of this pack takes a product plan by row count, so a joined row is not its request's step\n", .{});
        return error.Dsv41RowsNotWidthExact;
    }
    mdl.joined_rows_cap = if (rows < hw_max) rows else 0;
    mdl.serves_rows = true;
}

pub fn forwardRows(self: *Trunk, segs: []const dsv41_forward.Seg) !mlx.mlx_array {
    return forwardRowsWith(self, segs, false);
}

/// `forwardRows` deferring the head eval (`lazy_head`) so `sampler.sampleRows` chains directly onto the logits with
/// one GPU wait per tick.
pub fn forwardRowsDeferred(self: *Trunk, segs: []const dsv41_forward.Seg) !mlx.mlx_array {
    return forwardRowsWith(self, segs, true);
}

/// `forwardRows` into caller-provided per-request `[1, vocab]` views on the static arena (zero pool asks).
pub fn forwardRowsViews(self: *Trunk, segs: []const dsv41_forward.Seg, lazy_head: bool, out_views: []mlx.mlx_array) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoModel;
    ProjectionBudget.trimIfPending(m);
    const budget = try ProjectionBudget.segments(m, segs);
    defer budget.end();
    const eff_lazy = lazy_head and !budget.wasUncapped();
    if (!m.serves_rows) return error.Dsv41RowsStreamed;
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        for (segs) |sg| {
            const cur_n: usize = if (sg.request.state) |st| st.n else 0;
            try syncReqStateIfNeeded(m, sg.request, cur_n + sg.ids.len + 64);
        }
        try leadForwardRows(m.gpa, segs, eff_lazy, true);
    }
    m.s = self.s;
    var total_rows: usize = 0;
    for (segs) |sg| total_rows += sg.ids.len;
    if (self.expert_stream) |engine| engine.beginForward();
    defer if (self.expert_stream) |engine| engine.finishForward(total_rows);
    const own = m.onEngine();
    if (own) _ = dsv41_model.ownBegin(m);
    defer if (own) dsv41_model.ownEnd(m, self.s);
    if (own) mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    try @import("dsv41_plan.zig").runJoined(m, segs, eff_lazy, out_views);
}

fn forwardRowsWith(self: *Trunk, segs: []const dsv41_forward.Seg, lazy_head: bool) !mlx.mlx_array {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoModel;
    ProjectionBudget.trimIfPending(m);
    if (m.loop != null) for (segs) |sg| if (sg.request.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    const budget: ProjectionBudget = if (self.config.static_ledger == null and self.expert_stream != null and m.plans == null) .{} else try ProjectionBudget.segments(m, segs);
    defer budget.end();
    const eff_lazy = lazy_head and !budget.wasUncapped();
    if (!m.serves_rows) return error.Dsv41RowsStreamed;
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        for (segs) |sg| {
            const cur_n: usize = if (sg.request.state) |st| st.n else 0;
            try syncReqStateIfNeeded(m, sg.request, cur_n + sg.ids.len + 64);
        }
        try leadForwardRows(m.gpa, segs, eff_lazy, false);
    }
    m.s = self.s;
    // The ledger bills each request's own terms at its position (`Config.joinedCap` / `joinedGroupsCap`).
    var seqs: [16]u64 = undefined;
    var row_counts: [16]u64 = undefined;
    var total_rows: usize = 0;
    var multi_row = false;
    if (segs.len > seqs.len) return error.Dsv41RowsWidth;
    for (segs, seqs[0..segs.len], row_counts[0..segs.len]) |sg, *seq, *rc| {
        seq.* = (sg.request.state orelse return error.Dsv41NoLiveState).n + sg.ids.len;
        rc.* = sg.ids.len;
        total_rows += sg.ids.len;
        if (sg.ids.len > 1) multi_row = true;
    }
    const armed = m.arm(.rows);
    defer armed.end();
    armed.lazyHead(eff_lazy);
    if (self.expert_stream) |engine| {
        if (m.plans == null and self.config.static_ledger == null) {
            if (multi_row)
                try dsv41_borrow.beforeGroupRowsForward(engine, &self.config, &m.cfg, row_counts[0..segs.len], seqs[0..segs.len], .{ .model = m, .rows = segs })
            else
                try dsv41_borrow.beforeRowsForward(engine, &self.config, &m.cfg, seqs[0..segs.len], .{ .model = m, .rows = segs });
        }
        engine.beginForward();
    }
    defer if (self.expert_stream) |engine| engine.finishForward(total_rows);
    const own = m.onEngine();
    if (own) _ = dsv41_model.ownBegin(m);
    if (own) mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    const joined = dsv41_forward.extendRows(m, segs);
    if (own) dsv41_model.ownEnd(m, self.s);
    return try joined;
}

/// Batched DSpark draft across `reqs` in ONE stage pass and ONE shared LM head projection (`dsv41_forward.draftBatch`).
/// `planned`: on the load's narrow plans (`dsv41_plan.groupPlanned`), else in the caller's wide phase.
pub fn dsv41DraftBatch(self: *Trunk, reqs: []const *dsv41_model.Request, t1s: []const u32, widths: []const u32, out_drafts: []dsv41_forward.Draft, planned: bool) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending(m);
    if (tp.isLost()) return error.TpLost;
    const local = if (m.adaptive_tp and tp.isLead() and tp.size > 1) try @import("dsv41_mode.zig").pushLocalFullWidth(m) else null;
    defer if (local) |scope_local| scope_local.end();
    const budget = try ProjectionBudget.group(m, reqs, widths);
    defer budget.end();
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        for (reqs, widths) |r, w| {
            const cur_n: usize = if (r.state) |st| st.n else 0;
            try syncReqStateIfNeeded(m, r, cur_n + w + 64);
        }
        try leadDraftBatch(m.gpa, reqs, t1s, widths, planned);
    }
    m.s = self.s;
    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
    defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(2);
    defer mlx.engine.phase(0);
    if (planned) return @import("dsv41_plan.zig").runDraftBatch(m, reqs, t1s, widths, out_drafts);
    try dsv41_forward.draftBatch(m, reqs, t1s, widths, .conf, out_drafts);
}

/// Opens a verify snapshot on `ctx`'s request before a grouped multi-row `forwardRowsDeferred`.
pub fn dsv41BeginGroupVerify(self: *Trunk, ctx: *ForwardCtx, rows: usize) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    const req = dsv41_state.requestOf(ctx) orelse return error.Dsv41NoRequest;
    const st = req.state orelse return error.Dsv41NoLiveState;
    if (st.n != ctx.cache.step) return error.Dsv41CachePositionMismatch;
    const VerifyCtx = struct {
        m: *dsv41_model.Model,
        req: *dsv41_model.Request,
        goal: usize,
        pub fn beginLocal(c: *@This(), r: usize) !void {
            try dsv41_forward.beginVerifyReq(c.m, c.req, r);
        }
        pub fn dropLocal(c: *@This()) void {
            dsv41_forward.dropVerifyReq(c.req);
        }
        pub fn leadBeginGroup(c: *@This(), r: usize) !void {
            if (tp.isLost()) return error.TpLost;
            if (!tp.on() or !tp.isLead() or tp.leadSuppressed()) return;
            try syncReqStateIfNeeded(c.m, c.req, c.goal);
            c.req.tp_led = true;
            const rid: u64 = @intFromPtr(c.req);
            try tp.lead(.begin_group, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32), .rows = @intCast(r) }, &.{});
        }
    };
    var vctx = VerifyCtx{ .m = m, .req = req, .goal = st.n + rows + 64 };
    try tp.rpc.beginGroupVerify(tp.rpc.GroupVerifyHooks.from(VerifyCtx, &vctx), rows);
}

/// Aborts an open group verify snapshot on `ctx`'s request, rolling back any mutations from a failed verify pass.
pub fn dsv41DropGroupVerify(self: *Trunk, ctx: *ForwardCtx) void {
    const req = dsv41_state.requestOf(ctx) orelse return;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        const rid: u64 = @intFromPtr(req);
        tp.lead(.drop_group, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32) }, &.{}) catch {};
    }
    const m = dsv41_state.modelOf(self) orelse {
        dsv41_forward.dropVerifyReq(req);
        return;
    };
    m.s = self.s;
    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
    defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
    dsv41_forward.abortVerifyReq(m, req);
    if (req.state == null) ctx.cache.step = 0;
}

/// Cuts back all grouped verify requests to `accepteds[i] + 1` rows and commits their kept main rows in ONE joined pass.
pub fn dsv41FinishGroupVerify(self: *Trunk, reqs: []const *dsv41_model.Request, accepteds: []const usize, planned: bool) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending(m);
    var widths: [16]u32 = undefined;
    if (accepteds.len > widths.len) return error.Dsv41RowsWidth;
    for (accepteds, 0..) |accepted, i| widths[i] = std.math.cast(u32, accepted +| 1) orelse return error.Dsv41RowsWidth;
    const budget = try ProjectionBudget.group(m, reqs, widths[0..accepteds.len]);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try leadFinishGroup(m.gpa, reqs, accepteds, planned);
    }
    m.s = self.s;
    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
    defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(4);
    defer mlx.engine.phase(0);
    if (planned) return @import("dsv41_plan.zig").runFinishVerifyJoined(m, reqs, accepteds);
    try dsv41_forward.finishVerifyJoined(m, reqs, accepteds);
}

/// DeepSeek-V4.1's DSpark round on the request's state (`ctx.cache.step` mirrors it): the drafter's block from `t1`.
pub fn dsv41DraftImpl(self: *Trunk, ctx: *ForwardCtx, t1: u32) !dsv41_forward.Draft {
    return dsv41DraftMeasured(self, ctx, t1, null, null);
}

pub fn dsv41DraftMeasured(self: *Trunk, ctx: *ForwardCtx, t1: u32, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter) !dsv41_forward.Draft {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending(m);
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (tp.isLost()) return error.TpLost;
    const local = if (m.adaptive_tp and tp.isLead() and tp.size > 1) try @import("dsv41_mode.zig").pushLocalFullWidth(m) else null;
    defer if (local) |scope_local| scope_local.end();
    const budget = try ProjectionBudget.one(m, req, limit orelse m.cfg.dspark.block);
    defer budget.end();
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try syncReqStateIfNeeded(m, req, 0);
        if (req) |r| r.tp_led = true;
        const rid: u64 = if (req) |r| @intFromPtr(r) else 0;
        try tp.lead(.draft, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32), .rows = limit orelse 0, .flags = @intFromBool(limit != null) }, &.{t1});
    }
    m.s = self.s;
    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
    defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(2);
    defer mlx.engine.phase(0);
    if (m.plans != null) return @import("dsv41_plan.zig").runDraft(m, t1, .conf, limit, meter);
    return dsv41_forward.draftMeasured(m, t1, .conf, limit, meter);
}

/// Advances the request by `ids` (`[t1, drafts...]`) as a chunk `dsv41Finish` trims; the logits of every row,
/// f32 `[1, L, vocab]`.
pub fn dsv41VerifyImpl(self: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending(m);
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (m.loop) |lp| lp.cd_on = loopCdFor(ctx, req);
    m.s = self.s;
    const st = try dsv41_model.ensureState(m);
    if (st.n != ctx.cache.step) return error.Dsv41CachePositionMismatch;
    if (st.reach < st.n + ids.len) try dsv41_model.reserveNew(m, st.n + ids.len);
    const budget: ProjectionBudget = if (self.config.static_ledger == null and self.expert_stream != null and m.plans == null) .{} else try ProjectionBudget.one(m, req, ids.len);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try syncReqStateIfNeeded(m, req, st.n + ids.len + 64);
        if (req) |r| r.tp_led = true;
        const rid: u64 = if (req) |r| @intFromPtr(r) else 0;
        try tp.lead(.verify, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32), .rows = @intCast(ids.len) }, ids);
    }
    if (self.expert_stream) |engine| {
        if (m.plans == null and self.config.static_ledger == null)
            try dsv41_borrow.beforeForward(engine, &self.config, &m.cfg, ids.len, st.n + ids.len, 0, .{ .model = m, .request = dsv41_state.requestOf(ctx) });
        engine.beginForward();
    }
    defer if (self.expert_stream) |engine| engine.finishForward(ids.len);
    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
    mlx.engine.phase(3);
    defer mlx.engine.phase(0);
    const verified = if (m.plans != null) @import("dsv41_plan.zig").runVerify(m, ids) else dsv41_forward.verify(m, ids);
    if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
    const all = try verified;
    defer _ = mlx.mlx_array_free(all);
    if (budget.wasUncapped()) try mlx.check(mlx.mlx_array_eval(all));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    // On the stream that made the logits: MLX's would wait for the head here, ahead of the verdict built on them.
    try mlx.check(mlx.mlx_reshape(&out, all, &[_]c_int{ 1, @intCast(ids.len), @intCast(m.cfg.vocab) }, 3, verdictStream(self, self.s)));
    return out;
}

/// The stream a round's verdict is taken on: the engine's while decode runs there, so the masked argmax rides the
/// verify's own passes and its read is the round's one wait.
pub fn verdictStream(self: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
    const m = dsv41_state.modelOf(self) orelse return s;
    return if (m.onEngine()) mlx.engine.stream() else s;
}

/// Keeps the first `accepted + 1` rows of the open verify chunk.
pub fn dsv41FinishImpl(self: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending(m);
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        if (req) |r| r.tp_led = true;
        const rid: u64 = if (req) |r| @intFromPtr(r) else 0;
        try tp.lead(.end, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32), .prev_accepted = @intCast(accepted) }, &.{});
    }
    m.s = self.s;
    {
        const budget = try ProjectionBudget.one(m, req, accepted +| 1);
        defer budget.end();
        if (m.onEngine()) _ = dsv41_model.ownBegin(m);
        defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
        mlx.engine.phase(4);
        defer mlx.engine.phase(0);
        if (m.plans != null)
            try @import("dsv41_plan.zig").runFinishVerify(m, accepted)
        else
            try dsv41_forward.finishVerify(m, accepted);
    }
    ctx.cache.step = (try dsv41_model.ensureState(m)).n;
}

const dsv41_plan = @import("dsv41_plan.zig");

fn reqIdOf(req: ?*dsv41_model.Request) u64 {
    return if (req) |r| @intFromPtr(r) else 0;
}

fn syncReqStateIfNeeded(m: *dsv41_model.Model, req: ?*dsv41_model.Request, goal: usize) !void {
    const r = req orelse return;
    const st = &(r.state orelse return);
    if (!st.tp_sync_needed or st.n == 0) return;
    try leadRestoreState(m, r, st, @max(goal, st.reach));
    st.tp_sync_needed = false;
}

fn leadRestoreState(m: *dsv41_model.Model, req: ?*dsv41_model.Request, st: *const dsv41_store.State, goal: usize) !void {
    if (req) |r| r.tp_led = true;
    const rid = reqIdOf(req);
    const bytes = try dsv41_snapshot.packRestoredState(m.gpa, m, st);
    defer m.gpa.free(bytes);
    const total_u64: u64 = bytes.len;
    const hist = st.hist.items;
    const body = try m.gpa.alloc(u32, 4 + hist.len);
    defer m.gpa.free(body);
    body[0] = @truncate(rid);
    body[1] = @truncate(rid >> 32);
    body[2] = @truncate(total_u64);
    body[3] = @truncate(total_u64 >> 32);
    @memcpy(body[4..], hist);
    try tp.lead(.restore_state, .{
        .pos = @intCast(st.n),
        .rows = @intCast(hist.len),
        .arg = @intCast(@min(goal, std.math.maxInt(u32))),
    }, body);
    try tp.bcastBytes(bytes);
}

const ablation = @import("../ablation.zig");

fn activeFromStep(m: *const dsv41_model.Model, flags: u32, bits: u32, idx: u32) !?ablation.Active {
    if (flags & @import("../tp/rpc.zig").Header.flag_ablate == 0) return null;
    return ablation.tpStepActive(m.profile_registry orelse return error.AblationProfileUnknown, flags, bits, idx);
}

fn leadForward(
    gpa: std.mem.Allocator,
    req: ?*dsv41_model.Request,
    reset_needed: bool,
    goal: usize,
    lazy_logits: bool,
    ahead_min_rows: usize,
    holds_point: bool,
    want_logprobs: bool,
    greedy_head: bool,
    use_suppress: bool,
    ids: []const u32,
    ahead: []const u32,
    vis_opt: ?mlx.mlx_array,
    vis_offset: usize,
) !void {
    if (req) |r| r.tp_led = true;
    const rid = reqIdOf(req);
    var vis_words: usize = 0;
    var vis_bytes: []const u8 = &.{};
    var vis_ndim: u32 = 0;
    var vis_shape: [3]u32 = .{ 0, 0, 0 };
    var vis_dtype: u32 = 0;
    if (vis_opt) |ve| {
        try mlx.check(mlx.mlx_array_eval(ve));
        vis_ndim = @intCast(mlx.mlx_array_ndim(ve));
        const sh = mlx.mlx_array_shape(ve);
        for (0..@min(vis_ndim, 3)) |i| vis_shape[i] = @intCast(sh[i]);
        const dt = mlx.mlx_array_dtype(ve);
        vis_dtype = @intCast(@backingInt(dt));
        const n_bytes = mlx.mlx_array_size(ve) * @as(usize, mlx.dtypeBytes(dt) orelse 0);
        if (n_bytes > 0) {
            if (mlx.mlx_array_data_uint8(ve)) |p| vis_bytes = p[0..n_bytes];
            vis_words = (n_bytes + 3) / 4;
        }
    }
    const step = ablation.tpStepPayload(if (req) |r| r.ablation else null);
    const meta_words: usize = if (step.flags == 0) 7 else 8;
    const total = meta_words + ids.len + ahead.len + vis_words;
    var stack_buf: [64]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| gpa.free(h);
    const body = if (total <= stack_buf.len) stack_buf[0..total] else blk: {
        const h = try gpa.alloc(u32, total);
        heap_buf = h;
        break :blk h;
    };
    body[0] = @truncate(rid);
    body[1] = @truncate(rid >> 32);
    body[2] = @intCast(goal);
    body[3] = @intCast(ahead_min_rows);
    body[4] = @intCast(ids.len);
    body[5] = @intCast(ahead.len);
    body[6] = (@as(u32, @intFromBool(reset_needed)) << 0) | (@as(u32, @intFromBool(lazy_logits)) << 1) | (@as(u32, @intFromBool(holds_point)) << 2) | (@as(u32, @intFromBool(want_logprobs)) << 3) | (@as(u32, @intFromBool(greedy_head)) << 4) | (@as(u32, @intFromBool(use_suppress)) << 5);
    if (step.flags != 0) body[7] = step.profile_idx;
    @memcpy(body[meta_words..][0..ids.len], ids);
    @memcpy(body[meta_words + ids.len ..][0..ahead.len], ahead);
    if (vis_words > 0) {
        const dst_b = std.mem.sliceAsBytes(body[meta_words + ids.len + ahead.len ..]);
        @memset(dst_b, 0);
        @memcpy(dst_b[0..vis_bytes.len], vis_bytes);
    }
    try tp.lead(.prefill, .{
        .flags = step.flags,
        .strength_bits = step.strength_bits,
        .rows = @intCast(ids.len),
        .media_ndim = vis_ndim,
        .media_shape = vis_shape,
        .media_dtype = vis_dtype,
        .media_offset = @intCast(vis_offset),
    }, body);
}

const Row = @import("dsv41_tp_row.zig");

fn leadForwardRows(gpa: std.mem.Allocator, segs: []const dsv41_forward.Seg, lazy_head: bool, views_mode: bool) !void {
    var total_words: usize = 3;
    for (segs) |sg| total_words += Row.header_words + sg.ids.len;
    const body = try gpa.alloc(u32, total_words);
    defer gpa.free(body);
    body[0] = @intCast(segs.len);
    body[1] = @intFromBool(lazy_head);
    body[2] = @intFromBool(views_mode);
    var at: usize = 3;
    for (segs) |sg| {
        sg.request.tp_led = true;
        const rid: u64 = @intFromPtr(sg.request);
        at += Row.encode(body[at..], rid, sg.ids, sg.request.ablation);
    }
    try tp.lead(.forward_rows, .{ .rows = @intCast(segs.len) }, body);
}

fn leadDraftBatch(gpa: std.mem.Allocator, reqs: []const *dsv41_model.Request, t1s: []const u32, widths: []const u32, planned: bool) !void {
    const body = try gpa.alloc(u32, 1 + reqs.len * 4);
    defer gpa.free(body);
    body[0] = @intCast(reqs.len);
    var at: usize = 1;
    for (reqs, t1s, widths) |r, t1, w| {
        r.tp_led = true;
        const rid: u64 = @intFromPtr(r);
        body[at] = @truncate(rid);
        body[at + 1] = @truncate(rid >> 32);
        body[at + 2] = t1;
        body[at + 3] = w;
        at += 4;
    }
    try tp.lead(.draft_batch, .{ .rows = @intCast(reqs.len), .flags = @intFromBool(planned) }, body);
}

fn leadFinishGroup(gpa: std.mem.Allocator, reqs: []const *dsv41_model.Request, accepteds: []const usize, planned: bool) !void {
    const body = try gpa.alloc(u32, 1 + reqs.len * 3);
    defer gpa.free(body);
    body[0] = @intCast(reqs.len);
    var at: usize = 1;
    for (reqs, accepteds) |r, acc| {
        r.tp_led = true;
        const rid: u64 = @intFromPtr(r);
        body[at] = @truncate(rid);
        body[at + 1] = @truncate(rid >> 32);
        body[at + 2] = @intCast(acc);
        at += 3;
    }
    try tp.lead(.finish_group, .{ .rows = @intCast(reqs.len), .flags = @intFromBool(planned) }, body);
}

fn followerMedia(m: *dsv41_model.Model, bytes: []const u8, rows: usize, dt: mlx.mlx_dtype) !mlx.mlx_array {
    const shape = [_]c_int{ @intCast(rows), @intCast(m.cfg.dim) };
    if (m.plans) |p| {
        const block = p.follower_media orelse return error.Dsv41InvalidTpPayload;
        const dst = try mlx.engine.hostWritable(block);
        if (bytes.len > dst.len) return error.Dsv41InvalidTpPayload;
        @memcpy(dst[0..bytes.len], bytes);
        var sc = @import("dsv41_scope.zig").Scope.plain(m.gpa, dsv41_model.stateStream(m));
        defer sc.deinit();
        const used = try sc.slice(block, 0, 0, bytes.len);
        return sc.out(try sc.reshape(try sc.view(used, dt), &shape));
    }
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const tensor = try mlx.newData(bytes.ptr, &shape, dt);
    errdefer _ = mlx.mlx_array_free(tensor);
    try mlx.check(mlx.mlx_array_eval(tensor));
    return tensor;
}

fn resolveFollowerReq(
    gpa: std.mem.Allocator,
    m: *dsv41_model.Model,
    map: *std.AutoHashMapUnmanaged(u64, *dsv41_model.Request),
    rid: u64,
) !?*dsv41_model.Request {
    if (rid == 0) return null;
    if (map.get(rid)) |r| {
        if (m.logits_fixed[0] != null and r.logits_fixed[0] == null) try m.makeRequestLogits(r);
        return r;
    }
    const r = try gpa.create(dsv41_model.Request);
    r.* = .{};
    errdefer {
        r.deinit();
        gpa.destroy(r);
    }
    if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    try map.put(gpa, rid, r);
    return r;
}

pub fn followUntilWarmDone(self: *Trunk) !void {
    return followInternal(self, true);
}

pub fn followLoop(self: *Trunk) !void {
    return followInternal(self, false);
}

fn decodeMediaDtype(raw: u32) error{Dsv41InvalidTpPayload}!struct { dt: mlx.mlx_dtype, elem_bytes: usize } {
    const raw_ci = std.math.cast(c_int, raw) orelse return error.Dsv41InvalidTpPayload;
    const dt = std.enums.fromInt(mlx.mlx_dtype, raw_ci) orelse return error.Dsv41InvalidTpPayload;
    const elem_bytes = mlx.dtypeBytes(dt) orelse return error.Dsv41InvalidTpPayload;
    return .{ .dt = dt, .elem_bytes = elem_bytes };
}

fn followInternal(self: *Trunk, stop_on_warm: bool) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoModel;
    const gpa = m.gpa;
    var req_map: std.AutoHashMapUnmanaged(u64, *dsv41_model.Request) = .empty;
    defer {
        var it = req_map.valueIterator();
        while (it.next()) |rp| {
            rp.*.deinit();
            gpa.destroy(rp.*);
        }
        req_map.deinit(gpa);
    }
    var body: std.ArrayList(u32) = .empty;
    defer body.deinit(gpa);

    while (true) {
        const hdr = try tp.follow(gpa, &body);
        if (hdr.book_words > body.items.len) return error.Dsv41InvalidTpPayload;
        const payload = body.items[@intCast(hdr.book_words)..];
        const op = try hdr.decodeOp();
        switch (op) {
            .shutdown => return,
            .warm => if (stop_on_warm) return,
            .reset_cache => {
                var it = req_map.valueIterator();
                while (it.next()) |rp| {
                    rp.*.deinit();
                    gpa.destroy(rp.*);
                }
                req_map.clearRetainingCapacity();
                dsv41_state.stateOf(self).?.reset();
                try self.resetTrunk();
            },
            .prefill => {
                const meta_words: usize = if (hdr.hasAblate()) 8 else 7;
                if (payload.len < meta_words) return error.Dsv41InvalidTpPayload;
                const rid: u64 = @as(u64, payload[0]) | (@as(u64, payload[1]) << 32);
                const goal: usize = payload[2];
                const ahead_min_rows: usize = payload[3];
                const n_ids: usize = payload[4];
                const n_ahead: usize = payload[5];
                const flags = payload[6];
                if (payload.len - meta_words < n_ids or payload.len - meta_words - n_ids < n_ahead) return error.Dsv41InvalidTpPayload;
                const reset_needed = (flags & 1) != 0;
                const lazy_logits = (flags & 2) != 0;
                const holds_point = (flags & 4) != 0;
                const want_logprobs = (flags & 8) != 0;
                const greedy_head = (flags & 16) != 0;
                const use_suppress = (flags & 32) != 0;
                const ids = payload[meta_words..][0..n_ids];
                const ahead_u32 = payload[meta_words + n_ids ..][0..n_ahead];
                const ahead_i32 = try gpa.alloc(i32, n_ahead);
                defer gpa.free(ahead_i32);
                for (ahead_u32, ahead_i32) |v, *d| d.* = std.math.cast(i32, v) orelse return error.Dsv41InvalidTpPayload;

                var vis_arr = mlx.mlx_array_new();
                defer if (vis_arr.ctx != null) {
                    _ = mlx.mlx_array_free(vis_arr);
                };
                var splice_offset: usize = 0;
                if (hdr.media_ndim > 0) {
                    if (hdr.media_ndim > 3) return error.Dsv41InvalidTpPayload;
                    const vis_bytes = std.mem.sliceAsBytes(payload[meta_words + n_ids + n_ahead ..]);
                    const decoded_dt = try decodeMediaDtype(hdr.media_dtype);
                    const dt = decoded_dt.dt;
                    const dt_bytes = decoded_dt.elem_bytes;
                    var elems: usize = 1;
                    for (0..hdr.media_ndim) |i| {
                        if (hdr.media_shape[i] == 0) return error.Dsv41InvalidTpPayload;
                        elems = std.math.mul(usize, elems, @intCast(hdr.media_shape[i])) catch return error.Dsv41InvalidTpPayload;
                    }
                    const span = try Row.mediaSpan(vis_bytes, elems, m.cfg.dim, dt_bytes, hdr.media_offset, dsv41_model.imageRows(m, ids));
                    splice_offset = span.offset;
                    vis_arr = try followerMedia(m, span.bytes, span.rows, dt);
                }

                const req = try resolveFollowerReq(gpa, m, &req_map, rid);
                const active = try activeFromStep(m, hdr.flags, hdr.strength_bits, if (hdr.hasAblate()) payload[7] else 0);
                if (req) |r| r.ablation = active else if (active != null) return error.Dsv41InvalidTpPayload;
                const scope = try dsv41_model.enterForward(m, req);
                defer scope.endForward();
                if (reset_needed) dsv41_model.resetState(m);
                const st = try dsv41_model.ensureState(m);
                var fake_cache = self.cache;
                fake_cache.step = if (reset_needed) 0 else st.n;
                fake_cache.end_tokens = goal;
                var ctx = self.defaultCtx();
                ctx.cache = &fake_cache;
                ctx.arch_ctx.dsv41.request = req;
                ctx.lazy_logits = lazy_logits;
                ctx.want_logprobs = want_logprobs;
                ctx.argmax_only = greedy_head;
                ctx.allow_suppress = use_suppress;
                ctx.ahead_ids = ahead_i32;
                ctx.ahead_min_rows = ahead_min_rows;
                ctx.holds_point = holds_point;
                ctx.vision_embeddings = if (hdr.media_ndim > 0) vis_arr else null;
                ctx.vision_splice_offset = splice_offset;

                m.s = self.s;
                const out = if (m.plans != null)
                    try forwardDsv41Host(self, &ctx, m, ids, reset_needed)
                else blk: {
                    const ids_ci = try gpa.alloc(i32, n_ids);
                    defer gpa.free(ids_ci);
                    for (ids, ids_ci) |v, *d| d.* = std.math.cast(i32, v) orelse return error.Dsv41InvalidTpPayload;
                    const ids_mlx = try mlx.newData(ids_ci.ptr, &[_]c_int{ 1, @intCast(n_ids) }, .int32);
                    defer _ = mlx.mlx_array_free(ids_mlx);
                    break :blk try forwardDsv41With(self, &ctx, ids_mlx, m);
                };
                if (out.ctx != null) {
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_array_eval(out));
                }
                if (active != null and m.onEngine()) mlx.engine.trim();
            },
            .draft => {
                if (payload.len < 1) return error.Dsv41InvalidTpPayload;
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const limit: ?u32 = if (hdr.flags != 0) hdr.rows else null;
                const t1 = payload[0];
                const req = try resolveFollowerReq(gpa, m, &req_map, rid);
                var fake_cache = self.cache;
                var ctx = self.defaultCtx();
                ctx.cache = &fake_cache;
                ctx.arch_ctx.dsv41.request = req;
                var dr = try dsv41DraftMeasured(self, &ctx, t1, limit, null);
                dr.deinit();
                if (req != null and req.?.ablation != null and m.onEngine()) mlx.engine.trim();
            },
            .verify => {
                if (payload.len < hdr.rows) return error.Dsv41InvalidTpPayload;
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const req = try resolveFollowerReq(gpa, m, &req_map, rid);
                const scope = try dsv41_model.enterForward(m, req);
                defer scope.endForward();
                const st = try dsv41_model.ensureState(m);
                var fake_cache = self.cache;
                fake_cache.step = st.n;
                var ctx = self.defaultCtx();
                ctx.cache = &fake_cache;
                ctx.arch_ctx.dsv41.request = req;
                {
                    const out = try dsv41VerifyImpl(self, &ctx, payload[0..hdr.rows]);
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_array_eval(out));
                }
                if (req != null and req.?.ablation != null and m.onEngine()) mlx.engine.trim();
            },
            .end => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const req = try resolveFollowerReq(gpa, m, &req_map, rid);
                const scope = try dsv41_model.enterForward(m, req);
                defer scope.endForward();
                const st = try dsv41_model.ensureState(m);
                var fake_cache = self.cache;
                fake_cache.step = st.n;
                var ctx = self.defaultCtx();
                ctx.cache = &fake_cache;
                ctx.arch_ctx.dsv41.request = req;
                try dsv41FinishImpl(self, &ctx, hdr.prev_accepted);
                if (req != null and req.?.ablation != null and m.onEngine()) mlx.engine.trim();
            },
            .begin_group => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const req = (try resolveFollowerReq(gpa, m, &req_map, rid)) orelse return error.Dsv41NoRequest;
                try dsv41_forward.beginVerifyReq(m, req, hdr.rows);
            },
            .drop_group => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                if (req_map.get(rid)) |req| {
                    m.s = self.s;
                    if (m.onEngine()) _ = dsv41_model.ownBegin(m);
                    defer if (m.onEngine()) dsv41_model.ownEnd(m, self.s);
                    dsv41_forward.abortVerifyReq(m, req);
                }
            },
            .finish_group => {
                if (payload.len < 1) return error.Dsv41InvalidTpPayload;
                const count: usize = payload[0];
                if (count > 16) return error.Dsv41RowsWidth;
                if (payload.len < 1 + count * 3) return error.Dsv41InvalidTpPayload;
                var reqs_buf: [16]*dsv41_model.Request = undefined;
                var acc_buf: [16]usize = undefined;
                var at: usize = 1;
                for (0..count) |i| {
                    const rid: u64 = @as(u64, payload[at]) | (@as(u64, payload[at + 1]) << 32);
                    reqs_buf[i] = (try resolveFollowerReq(gpa, m, &req_map, rid)) orelse return error.Dsv41NoRequest;
                    acc_buf[i] = payload[at + 2];
                    at += 3;
                }
                try dsv41FinishGroupVerify(self, reqs_buf[0..count], acc_buf[0..count], hdr.flags != 0);
                if (m.onEngine()) for (reqs_buf[0..count]) |r| if (r.ablation != null) {
                    mlx.engine.trim();
                    break;
                };
            },
            .forward_rows => {
                if (payload.len < 3) return error.Dsv41InvalidTpPayload;
                const count: usize = payload[0];
                if (count > 16) return error.Dsv41RowsWidth;
                const lazy_head = payload[1] != 0;
                const views_mode = payload[2] != 0;
                var segs_buf: [16]dsv41_forward.Seg = undefined;
                var has_ablation = false;
                var at: usize = 3;
                for (0..count) |i| {
                    const row = try Row.decode(payload[at..]);
                    const req = (try resolveFollowerReq(gpa, m, &req_map, row.rid)) orelse return error.Dsv41NoRequest;
                    req.ablation = try activeFromStep(m, row.step.flags, row.step.strength_bits, row.step.profile_idx);
                    if (req.ablation != null) has_ablation = true;
                    segs_buf[i] = .{ .request = req, .ids = row.ids };
                    at += Row.header_words + row.ids.len;
                }
                if (at != payload.len) return error.Dsv41InvalidTpPayload;
                if (views_mode) {
                    var views: [16]mlx.mlx_array = undefined;
                    try forwardRowsViews(self, segs_buf[0..count], lazy_head, views[0..count]);
                    defer for (views[0..count]) |v| {
                        _ = mlx.mlx_array_free(v);
                    };
                    for (views[0..count]) |v| try mlx.check(mlx.mlx_array_eval(v));
                } else {
                    const out = try forwardRowsWith(self, segs_buf[0..count], lazy_head);
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_array_eval(out));
                }
                if (has_ablation and m.onEngine()) mlx.engine.trim();
            },
            .draft_batch => {
                if (payload.len < 1) return error.Dsv41InvalidTpPayload;
                const count: usize = payload[0];
                if (count > 16) return error.Dsv41RowsWidth;
                if (payload.len - 1 < count * 4) return error.Dsv41InvalidTpPayload;
                var reqs_buf: [16]*dsv41_model.Request = undefined;
                var t1s_buf: [16]u32 = undefined;
                var widths_buf: [16]u32 = undefined;
                var drafts_buf: [16]dsv41_forward.Draft = undefined;
                var at: usize = 1;
                for (0..count) |i| {
                    const rid: u64 = @as(u64, payload[at]) | (@as(u64, payload[at + 1]) << 32);
                    reqs_buf[i] = (try resolveFollowerReq(gpa, m, &req_map, rid)) orelse return error.Dsv41NoRequest;
                    t1s_buf[i] = payload[at + 2];
                    widths_buf[i] = payload[at + 3];
                    at += 4;
                }
                try dsv41DraftBatch(self, reqs_buf[0..count], t1s_buf[0..count], widths_buf[0..count], drafts_buf[0..count], hdr.flags != 0);
                for (drafts_buf[0..count]) |*d| d.deinit();
                if (m.onEngine()) for (reqs_buf[0..count]) |r| if (r.ablation != null) {
                    mlx.engine.trim();
                    break;
                };
            },
            .drop_req => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                if (req_map.fetchRemove(rid)) |kv| {
                    kv.value.deinit();
                    gpa.destroy(kv.value);
                }
            },
            .reserve_req => {},
            .restore_state => {
                if (payload.len < 4) return error.Dsv41InvalidTpPayload;
                const rid: u64 = @as(u64, payload[0]) | (@as(u64, payload[1]) << 32);
                const total_u64: u64 = @as(u64, payload[2]) | (@as(u64, payload[3]) << 32);
                const total_bytes: usize = @intCast(total_u64);
                const hist_len: usize = hdr.rows;
                if (payload.len - 4 < hist_len) return error.Dsv41InvalidTpPayload;
                const hist = payload[4..][0..hist_len];
                const buf = try gpa.alloc(u8, total_bytes);
                defer gpa.free(buf);
                try tp.bcastBytes(buf);
                const req = try resolveFollowerReq(gpa, m, &req_map, rid);
                const scope = try dsv41_model.enterForward(m, req);
                defer scope.endForward();
                try dsv41_snapshot.unpackRestoredState(m, hdr.pos, hdr.arg, hist, buf);
            },
        }
    }
}

test "a TP follower adopts media and provisions existing and fresh request blocks with the pool sealed" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();
    var m: dsv41_model.Model = undefined;
    m.on_engine = true;
    m.cfg = .{ .vocab = 128, .dim = 2, .image_token_id = 3 };
    m.gpa = t.allocator;
    m.adaptive_tp = true;
    var mounted: @import("dsv41_plan.zig").Plans = .{ .gpa = t.allocator, .reach = 20 };
    m.plans = &mounted;
    defer mounted.deinit();
    var layers: [1]dsv41_weights.Layer = undefined;
    layers[0].gate_bias_vl = .{ .ctx = null };
    m.layers = &layers;
    try t.expectEqual(@as(usize, 0), @import("dsv41_plan.zig").followerMediaCapacity(&m, &mounted, 20));
    layers[0].gate_bias_vl = try mlx.newData(&[_]f32{0}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(layers[0].gate_bias_vl);
    const capacity = @import("dsv41_plan.zig").followerMediaCapacity(&m, &mounted, 20);
    try t.expectEqual(@as(usize, 20 * 2 * 8), capacity);
    try mounted.wide_cache.put(t.allocator, 20, .{});
    var shell: Trunk = undefined;
    shell.arch_state = .{};
    shell.arch_state.dsv41.model = &m;
    m.recorded = null;
    const priced = (try @import("arch.zig").planArena(&shell, 20)).?;
    try t.expectEqual(mounted.billedArenaBytesWith(.{}) + @import("../tensor/pool_class.zig").poolBytes(capacity), priced);
    mounted.follower_media = (try @import("../mlx_pages.zig").ringBuffer(&.{@intCast(capacity)}, .uint8, mlx.engine.stream())).array;
    m.logits_rows = 2;
    m.logits_fixed = .{ null, null };
    m.pick_fixed = .{ null, null };
    var map: std.AutoHashMapUnmanaged(u64, *dsv41_model.Request) = .empty;
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            p.*.deinit();
            t.allocator.destroy(p.*);
        }
        map.deinit(t.allocator);
    }
    const early = (try resolveFollowerReq(t.allocator, &m, &map, 1)).?;
    try t.expect(early.logits_fixed[0] == null);
    try m.makeLogitsBlocks();
    defer m.freeLogitsBlocks();
    const gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(gate) catch {};
    for ([_]u64{ 1, 2 }) |rid| {
        const r = (try resolveFollowerReq(t.allocator, &m, &map, rid)).?;
        for (r.logits_fixed) |v| try t.expect(v != null);
        for (r.pick_fixed) |v| try t.expect(v != null);
        if (rid == 1) try t.expect(r == early);
    }
    const prior = core.uncapped();
    defer {
        _ = core.uncapped();
        core.capped(prior);
    }
    try core.budget(0);
    const expected = [_]f32{ 9, 12 };
    const tensor = try followerMedia(&m, std.mem.asBytes(&expected), 1, .float32);
    defer _ = mlx.mlx_array_free(tensor);
    const values = mlx.mlx_array_data_float32(tensor) orelse return error.Unreadable;
    try t.expectEqualSlices(f32, &expected, values[0..2]);
    try t.expectEqualSlices(c_int, &.{ 1, 2 }, mlx.getShape(tensor));
    try t.expectEqual(@as(core.PoolGate, .refuse), core.poolGate());
}

test "a non-STQ DeepSeek pack names an ssd_prefetch it ignores, from the flag or the file" {
    var config = ModelConfig{};
    try std.testing.expect(prefetchIgnoredLine(&config) == null);
    config.overrides.ssd_prefetch = 30;
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "model-settings.json ssd_prefetch is ignored") != null);
    config.ssd_prefetch = 50;
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "--ssd-prefetch is ignored") != null);
}

test "dsv41 warm: a manifest stands in for the engine's sampled verdict and wide chunks; MLX's spilled-route prefill chain is warmed only where prefill is MLX's" {
    const full = warmAfter(.all, true);
    try std.testing.expect(full.sampled_verdict and full.wide and !full.split);
    const from_manifest = warmAfter(.mlx, true);
    try std.testing.expect(!from_manifest.sampled_verdict and !from_manifest.wide and !from_manifest.split);
    // Prefill on MLX (the opt-out) leaves the engine no wide chunk to warm, and MLX its chain, manifest or not.
    const prefill_on_mlx = warmAfter(.all, false);
    try std.testing.expect(prefill_on_mlx.sampled_verdict and prefill_on_mlx.split);
    try std.testing.expect(!prefill_on_mlx.wide);
    try std.testing.expect(warmAfter(.mlx, false).split);
}

test "tailUnread: a chunk is state only when no point is taken and the next chunk replays a full window" {
    const t = std.testing;
    try t.expect(tailUnread(128, 2048, 2048, false));
    try t.expect(!tailUnread(128, 2048, 2048, true));
    try t.expect(!tailUnread(128, 2048, 0, false));
    try t.expect(!tailUnread(128, 2048, 128, false));
    try t.expect(tailUnread(128, 2048, 129, false));
    try t.expect(!tailUnread(128, 128, 2048, false));
    try t.expect(!tailUnread(0, 2048, 2048, false));
}

test "dsv41 warm: the wide warm plans every compressed-row count of every ratio, however many ratios a model has" {
    var ratios: [15]u8 = undefined;
    for (&ratios, 2..) |*r, v| r.* = @intCast(v);
    const width = 2048;
    const plans = try widePlans(std.testing.allocator, width, 6, &ratios);
    defer std.testing.allocator.free(plans);
    for (ratios) |ratio| for (1..17) |c| {
        const rows = @max(c * ratio, dsv41_borrow.verify_rows + 1);
        if (rows >= (c + 1) * ratio) continue;
        var found = false;
        for (plans) |p| found = found or (p[0] == rows and p[1] == 0);
        try std.testing.expect(found);
    };
    try std.testing.expect(plans.len > 64);
    try std.testing.expectEqual([2]usize{ width, 0 }, plans[plans.len - 1]);
}

test "dsv41BeginGroupVerify: validates and opens local verify before broadcasting begin_group" {
    const t = std.testing;
    const saved_size = tp.size;
    const saved_rank = tp.rank;
    const saved_sup = tp.suppress_lead;
    defer {
        tp.size = saved_size;
        tp.rank = saved_rank;
        tp.suppress_lead = saved_sup;
    }
    tp.size = 2;
    tp.rank = 0;
    tp.suppress_lead = false;

    var model: dsv41_model.Model = undefined;
    model.gpa = t.allocator;
    model.cfg = std.mem.zeroes(dsv41_config.Config);

    var req: dsv41_model.Request = .{};
    req.state = .{ .gpa = t.allocator, .layers = &.{} };
    defer if (req.state) |*st| st.dropVerify();

    var kv_cache: trunk_mod.KVCache = undefined;
    kv_cache.step = 0;
    var moe_off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &kv_cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    ctx.arch_ctx.dsv41.request = &req;

    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.dsv41.model = &model;

    // 1. beginVerifyReq fails (too wide) BEFORE leadBeginGroup: must return Dsv41VerifyTooWide
    //    and must not mark req.tp_led or open a verify snapshot.
    try t.expectError(error.Dsv41VerifyTooWide, dsv41BeginGroupVerify(&xfm, &ctx, dsv41_config.ring_slack + 1));
    try t.expect(!req.tp_led);
    try t.expect(req.state.?.verify == null);

    // 2. When a verify snapshot is already open, Dsv41VerifyOpen returns BEFORE leadBeginGroup
    //    and preserves the existing snapshot (lead-failure rollback is covered deterministically
    //    by src/tp/rpc.zig's Wire test without relying on global tp dry-plan state).
    req.tp_led = false;
    try dsv41_forward.beginVerifyReq(&model, &req, 2);
    try t.expectError(error.Dsv41VerifyOpen, dsv41BeginGroupVerify(&xfm, &ctx, 2));
    try t.expect(!req.tp_led);
    try t.expect(req.state.?.verify != null);
}

test "dsv41 follow wire decode: M-30 rejects corrupt op and media_dtype without @enumFromInt UB" {
    const t = std.testing;
    // Unknown or out-of-range media_dtype values fail with structured Dsv41InvalidTpPayload.
    for ([_]u32{ 0, 1, 7, 99, 0x8000_0000, std.math.maxInt(u32) }) |bad| {
        try t.expectError(error.Dsv41InvalidTpPayload, decodeMediaDtype(bad));
    }
    const bf = try decodeMediaDtype(@intCast(@backingInt(mlx.mlx_dtype.bfloat16)));
    try t.expectEqual(mlx.mlx_dtype.bfloat16, bf.dt);
    try t.expectEqual(@as(usize, 2), bf.elem_bytes);
    const f32_dt = try decodeMediaDtype(@intCast(@backingInt(mlx.mlx_dtype.float32)));
    try t.expectEqual(mlx.mlx_dtype.float32, f32_dt.dt);
    try t.expectEqual(@as(usize, 4), f32_dt.elem_bytes);

    // Unknown op tags fail with SushiTpInvalidOp.
    const bad_hdr: tp.Header = .{ .op = 0xDEAD_BEEF };
    try t.expectError(error.SushiTpInvalidOp, bad_hdr.decodeOp());
}

test "dsv41 loop mode refuses directional ablation while allowing plain requests" {
    const t = std.testing;
    var lp: dsv41_model.Loop = undefined;
    var m: dsv41_model.Model = undefined;
    m.on_engine = false;
    m.serves_rows = false;
    m.bound = null;
    m.own_lent = false;
    m.dec_state = null;
    m.pipe = .{};
    m.pipe_depth = 0;
    m.drain_fault = null;
    m.loop = &lp;
    const dir = [_]f32{ 1, 0, 0, 0 };
    var plain: dsv41_model.Request = .{};
    var ablated: dsv41_model.Request = .{ .ablation = .{ .direction = &dir, .strength = 0.5, .profile_idx = 0, .hash = 1 } };

    // Plain requests enter and pass ProjectionBudget cleanly with loop active.
    {
        const scope = try dsv41_model.enterForward(&m, &plain);
        defer scope.endForward();
        const b = try ProjectionBudget.one(&m, &plain, 1);
        defer b.end();
        const g = try ProjectionBudget.group(&m, &.{&plain}, &.{1});
        defer g.end();
    }

    // Ablated requests are refused at enterForward and ProjectionBudget.one / group.
    try t.expectError(error.Dsv41AblationUnsupportedLoop, dsv41_model.enterForward(&m, &ablated));
    try t.expectError(error.Dsv41AblationUnsupportedLoop, ProjectionBudget.one(&m, &ablated, 1));
    try t.expectError(error.Dsv41AblationUnsupportedLoop, ProjectionBudget.group(&m, &.{ &plain, &ablated }, &.{ 1, 1 }));
}

test "dsv41 widthExact and copyArm gate early_exit_cos, streamed bias/tolerance, and TP earlyExitActive" {
    const t = std.testing;
    const dsv41_dspark = @import("dsv41_dspark.zig");
    const dsv41_scope = @import("dsv41_scope.zig");
    const expert_plan = @import("../expert_plan.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");

    const prev_tol = expert_plan.pick_tolerance;
    defer expert_plan.pick_tolerance = prev_tol;
    expert_plan.pick_tolerance = 0;

    const prev_mode = plan_api.session.mode;
    const prev_planned = tp.planned_size;
    defer {
        plan_api.session.mode = prev_mode;
        tp.planned_size = prev_planned;
    }

    var m: dsv41_model.Model = undefined;
    m.cfg = .{
        .expert_dec = .{ .codebook = .mcg, .window = .w16, .table = null },
        .dspark = .{ .block = 4 },
    };
    m.head = .{ .w = .{ .ctx = null }, .s = .{ .ctx = null }, .stq = null };
    m.layers = &.{};
    m.engrams = &.{};
    m.dspark = null;
    m.loop = null;
    m.experts = .{ .resident = &.{} };
    m.dspark_exact = true;

    var xfm = @import("../test_support.zig").testTrunk("deepseek_v41");
    xfm.arch_state.dsv41.model = &m;

    // 1. Baseline STQ model with no loop early exit is widthExact and allows copyArm.
    try t.expect(m.widthExactLinears());
    try t.expect(m.widthExact());
    try t.expect(dsv41_dspark.Hooks.widthExact(&xfm));
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) != null);

    // 2. Active loop early exit (depth >= 3, early_exit_cos > 0) disables widthExact and copyArm,
    //    while widthExactLinears stays true so joined-row load setup still succeeds.
    var lp: dsv41_model.Loop = .{
        .meta = undefined,
        .depth = 3,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 0,
        .early_exit_cos = 0.0,
    };
    m.loop = &lp;
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) != null);

    lp.early_exit_cos = 0.99;
    try t.expect(lp.earlyExitActive());
    try t.expect(m.widthExactLinears());
    try t.expect(!m.widthExact());
    try t.expect(!dsv41_dspark.Hooks.widthExact(&xfm));
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) == null);

    // Depth 2: early exit is inactive so widthExact stays true.
    lp.depth = 2;
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());

    // 3. Under TP (`tp.on()`), earlyExitActive is false so early exit is inert across widthExact/props/cache.
    lp.depth = 3;
    plan_api.session.mode = .dry;
    tp.planned_size = 2;
    try t.expect(tp.on());
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) != null);

    // Restore non-TP state and turn off early exit.
    plan_api.session.mode = prev_mode;
    tp.planned_size = prev_planned;
    lp.early_exit_cos = 0.0;

    // 4. Streamed hook with pick_tolerance > 0 or has_penalty disables widthExact & copyArm.
    const MockHook = struct {
        resident: bool = false,
        penalty: bool = false,

        fn apply(_: *anyopaque, _: *dsv41_scope.Scope, _: usize, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: ?dsv41_weights.SharedOp) anyerror!mlx.mlx_array {
            unreachable;
        }
        fn lease(_: *anyopaque, _: *dsv41_scope.Scope, _: usize, _: mlx.mlx_array) anyerror!dsv41_weights.Experts.Lease {
            unreachable;
        }
        fn release(_: *anyopaque) void {}
        fn allResident(ctx: *anyopaque) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).resident;
        }
        fn hasPenalty(ctx: *anyopaque, _: usize) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).penalty;
        }
    };
    var mock: MockHook = .{};
    var dummy_layer: [1]dsv41_weights.Layer = undefined;
    dummy_layer[0] = std.mem.zeroes(dsv41_weights.Layer);
    m.layers = &dummy_layer;
    m.experts = .{ .hook = .{
        .ctx = &mock,
        .apply = MockHook.apply,
        .lease = MockHook.lease,
        .release = MockHook.release,
        .all_resident = MockHook.allResident,
        .has_penalty = MockHook.hasPenalty,
    } };
    try t.expect(m.widthExact());

    expert_plan.pick_tolerance = 0.3;
    try t.expect(!m.widthExact());
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) == null);
    // Resident hook ignores pick_tolerance.
    mock.resident = true;
    try t.expect(m.widthExact());
    mock.resident = false;
    expert_plan.pick_tolerance = 0;

    // Streamed cache_bias penalty disables widthExact & copyArm.
    mock.penalty = true;
    try t.expect(!m.widthExact());
    try t.expect(dsv41_dspark.Hooks.copyArm(&xfm) == null);
    mock.penalty = false;
    try t.expect(m.widthExact());
}
