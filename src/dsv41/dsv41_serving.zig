const trunk_mod = @import("../trunk.zig");
const std = @import("std");
const dsv41_model = @import("dsv41_forward_call.zig");
const dsv41_weights = @import("dsv41_types.zig");
const dsv41_forward = @import("dsv41_forward_call.zig");
const dsv41_snapshot = @import("dsv41_forward_call.zig");
const dsv41_warm = @import("dsv41_warm.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_stream = @import("dsv41_forward_call.zig");
const kernels = @import("dsv41_types.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const dsv41_bill = @import("dsv41_bill.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const dsv41_engram = @import("dsv41_engram.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const dsv41_lora = @import("dsv41_lora.zig");
const dsv41_flags = @import("dsv41_flags.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const expert_stream_mod = @import("../expert_stream_types.zig");
const expert_metrics = @import("../expert_stream_types.zig");
const sushi_trellis = @import("sushi_trellis");
const expert_trellis_kernels = sushi_trellis.kernels;
const expert_quant_mod = @import("../expert_quant.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const load_clock = @import("../load_clock.zig");
const sampler = @import("../sampler.zig");
const sampler_draw = @import("../sampler_draw.zig");
const seen_penalty = @import("../seen_penalty.zig");
const spec_types = @import("../spec_types.zig");
const io_util_mod = @import("../io_util.zig");
const tp = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const diagEnvValueOn = io_util_mod.diagEnvValueOn;
const diagEnvOn = io_util_mod.diagEnvOn;
const ForwardCtx = trunk_mod.ForwardCtx;
const Trunk = trunk_mod.Trunk;

/// Layers ahead of a layer whose picks its router input predicts.
const prefetch_lead_rows: u8 = 3;

/// Builds the `--loop` visit-to-physical-layer schedule ahead of expert engine initialization so streamed loads can
/// weight per-layer expert cache allotment by visit count (`depth >= 2` promotes core layers toward 100% residency).
/// Returns `null` when `--loop` is inactive or `effectiveDepth <= 1`.
fn initLoopVisitSchedule(allocator: std.mem.Allocator, config: *const ModelConfig) !?[]u16 {
    if (!config.loop.spec.isRequested()) return null;
    const layers = dsv41_config.ofPtr(config).?.layers;
    var core_start: usize = config.loop.core_start;
    var core_end: usize = config.loop.core_end;
    var eff_depth: usize = config.loop.depth;
    if (!config.loop.probed) {
        const io = std.Io.Threaded.global_single_threaded.io();
        const model_dir = config.expert_source_dir orelse return null;
        const loop_dir = (dsv41_loop.resolveDir(allocator, io, model_dir, config.loop.spec.dir) catch return null) orelse return null;
        defer allocator.free(loop_dir);
        const mt = dsv41_loop.readMetaFromDir(allocator, io, loop_dir) catch return null;
        eff_depth = mt.effectiveDepth(config.loop.spec);
        core_start = mt.core_start;
        core_end = mt.core_end;
    }
    if (eff_depth <= 1 or core_end <= core_start or core_end > layers) return null;
    const core_len = core_end - core_start;
    const n_visits = layers + (eff_depth - 1) * core_len;
    const sched = try allocator.alloc(u16, n_visits);
    var v: usize = 0;
    for (0..core_start) |li| {
        sched[v] = @intCast(li);
        v += 1;
    }
    for (0..eff_depth) |_| {
        for (core_start..core_end) |li| {
            sched[v] = @intCast(li);
            v += 1;
        }
    }
    for (core_end..layers) |li| {
        sched[v] = @intCast(li);
        v += 1;
    }
    return sched;
}

fn newDsv41ExpertEngine(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream, visit_layers: ?[]const u16) !*expert_stream_mod.Engine {
    if (visit_layers == null) {
        return Trunk.newExpertEngineWithOptions(allocator, config, s, .{ .defer_resident_load = true });
    }
    const engine = try allocator.create(expert_stream_mod.Engine);
    errdefer allocator.destroy(engine);
    const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
    const catalog_mod = @import("../checkpoint_catalog.zig");
    const cat = catalog_mod.CheckpointCatalog.currentFor(dir);
    const traits = @import("../arch/config.zig").expertStream(config);
    const expert_usage = @import("../expert_usage.zig");
    const drop: ?*expert_usage.Drop = if (config.drop_expert == 0) null else blk: {
        if (!traits.drop_expert) return error.LaunchFlagUnsupported;
        const d = try allocator.create(expert_usage.Drop);
        errdefer allocator.destroy(d);
        d.* = if (cat) |c|
            try @import("../expert_store_types.zig").loadDropFromCatalog(allocator, c, config.expertGeometry(), config.expert_layout, config.expertDropRequest())
        else
            try expert_stream_mod.quant.loadDrop(allocator, dir, config.expertGeometry(), config.expert_layout, config.expertDropRequest());
        break :blk d;
    };
    errdefer if (drop) |d| {
        d.deinit();
        allocator.destroy(d);
    };
    var geometry = config.expertGeometry();
    geometry.drop = drop;
    engine.* = try expert_stream_mod.Engine.initWithOptions(allocator, dir, geometry, config.expert_cache_bytes, s, .{
        .layout = config.expert_layout,
        .drop_owned = drop,
        .tile_major = traits.tile_major,
        .cache_bias = config.effectiveExpertCacheBias(),
        .cache_bias_label = if (traits.cache_bias) config.expertCacheBiasSetting().presetName() else null,
        .cache_bias_auto = if (traits.cache_bias_auto) config.expertCacheBiasAuto() else false,
        .cache_bias_adaptive = if (traits.cache_bias_auto) config.expertCacheBiasAdaptive() else false,
        .defer_resident_load = true,
        .catalog = cat,
        .visit_layers = visit_layers,
    });
    return engine;
}

fn offloadSlots(cfg: *const dsv41_config.Config, bytes: u64, requested: u32) !u8 {
    const n = @max(requested, 1);
    if (n > dsv41_offload.max_slots_cap or dsv41_bill.offloadAdmittedConcurrency(cfg, bytes, n, 4) < n) return error.KvOffloadSlabTooSmall;
    return @intCast(n);
}

pub fn initDsv41(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, _: mlx.mlx_stream) !Trunk {
    const stq = dsv41_config.ofPtr(&config).?.expert_dec != null;
    if (!config.expert_streaming or config.expert_layout != (if (stq) expert_quant_mod.Layout.trellis_k4 else .mxfp4_w123)) return error.ExpertStreamingRequired;
    const tp_plan_check = try config.tpSlicePlan();
    const adaptive_tp = config.adaptive_tp;
    if (adaptive_tp and (!stq or config.loop.spec.isRequested())) return error.Dsv41AdaptiveRequiresResidentStq;
    if (config.loop.spec.isRequested()) {
        if (tp_plan_check != null or tp.on()) {
            log.err("[dsv41] --loop is not supported with tensor parallelism\n", .{});
            return error.LoopUnsupportedTp;
        }
        if (dsv41_loop.refusal(config.loop.spec, null, dsv41_config.ofPtr(&config).?.layers)) |why| {
            log.err("[dsv41] {s}\n", .{why});
            return error.LoopRefused;
        }
    }
    const model_stream = mlx.engine.stream();
    const made_at_init = mlx.engine.pipelinesMade();
    const skip_warm = if (comptime @import("build_options").test_seams) config.test_skip_warm else false;
    var shell = try Trunk.initHost(allocator, config, model_stream);
    errdefer shell.deinitTrunk();
    const ds = dsv41_state.of(&shell);
    errdefer ds.deinit(allocator);
    // Join/stop any background expert engine thread (async resident load, warm cache, or prefetch) BEFORE tearing down
    // `ds.model` or the rest of `shell`, detaching/freeing `StqStream`/`Stream` first while `eng` is still alive.
    errdefer if (shell.expert_stream) |eng| {
        if (ds.stq_experts) |st| {
            if (ds.model) |m| m.experts = .{ .resident = &.{} };
            dsv41_stream.stqStreamDestroy(allocator, st);
            ds.stq_experts = null;
        }
        if (ds.experts) |st| {
            if (ds.model) |m| m.experts = .{ .resident = &.{} };
            dsv41_stream.streamDestroy(allocator, st);
            ds.experts = null;
        }
        eng.deinit();
        allocator.destroy(eng);
        shell.expert_stream = null;
    };
    const init_visits = try initLoopVisitSchedule(allocator, &config);
    defer if (init_visits) |vs| allocator.free(vs);
    const engine = try newDsv41ExpertEngine(allocator, &config, model_stream, init_visits);
    shell.expert_stream = engine;
    if (dsv41_borrow.keepsScales(&config) and !engine.plan.resident) try engine.keepScales();
    // Overlap bulk expert SSD reads with `prepareGemmNax` and `dsv41_model.init()` (neither reads routed expert slabs).
    // `probeReadRate()` safely probes layer 0 even after async cache warming (`warm_done_async` is cleared so
    // `warmCache()` repairs only layer 0's displaced slots while layers 1..N-1 stay 100% hit).
    if (engine.plan.resident) {
        try engine.startAsyncResidentLoad();
    } else if (!skip_warm) {
        try engine.startAsyncWarmCache();
    }
    {
        const dsv41 = dsv41_config.ofPtr(&config).?;
        if (dsv41.expert_dec) |dec| {
            try expert_trellis_kernels.prepareGemmNax(dec, if (config.expert_tile_order == .pair_major) .tile_major else .pack, model_stream);
            try @import("sushi_trellis").rate_groups.prepareSharedCaches(model_stream);
        }
        if (dsv41.trunk_dec) |dec| try expert_trellis_kernels.prepareGemmNax(dec, .pack, model_stream);
    }
    // The pools a route makes follow the plan this load runs under, whatever the config said before it.
    var own_cfg = dsv41_config.of(&config).?;
    own_cfg.spill_pools = !engine.plan.resident;
    if (own_cfg.comp_i8 and config.kv_offload_active) return error.LaunchFlagUnsupported;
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
        .lookup_spec = own_cfg.lookupSpecOn(config.drafterOn()),
        .drop = engine.geometry.drop,
        .tp_plan = tp_plan,
        .adaptive_tp = adaptive_tp,
        .engram_policy = @import("dsv41_bill.zig").engramPolicy(&config),
    });
    const tp_resident_spec = engine.plan.resident and engine.plan.slots_per_layer >= own_cfg.experts;
    if (tp_plan != null and !tp_resident_spec) mdl.route_spec = false;
    ds.model = mdl;
    ds.loader_weights = weights;
    shell.config.engram_host_bytes = mdl.engram_host_bytes;
    dsv41_model.logMemory(mdl);
    log.info("[dsv41] decode forwards (one row, DSpark draft and verify rows): on Sushi Cooler, the engine of our own\n", .{});
    log.info("{s}\n", .{dsv41_borrow.prefill_line});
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
        if (dsv41_loop.isIncompatible1017AdapterForModel(allocator, io, model_dir, loop_dir)) {
            log.err("[dsv41] --loop ({s}): official DeepSeek-V4.1-Flash 1017 loop adapter is incompatible with this checkpoint (layers.0.hc_attn_fn does not match 1017; e.g. 1214)\n", .{loop_dir});
            return error.LoopCheckpointMismatch;
        }
        var ex = dsv41_loop.load(allocator, io, loop_dir, dsv41_lora.Geometry.of(&mdl.cfg)) catch |e| {
            log.err("[dsv41] --loop ({s}): {s}\n", .{ loop_dir, dsv41_loop.describe(e) });
            return e;
        };
        defer ex.deinit();
        if (dsv41_loop.refusal(config.loop.spec, ex.meta, mdl.cfg.layers)) |why| {
            log.err("[dsv41] {s}\n", .{why});
            return error.LoopRefused;
        }
        const eff_depth = ex.meta.effectiveDepth(config.loop.spec);
        const eff_omega = ex.meta.effectiveCdOmega(config.loop.spec, eff_depth);
        const eff_ref = ex.meta.effectiveCdRef(config.loop.spec);
        try dsv41_model.attachLoopWithFolded(mdl, &ex, eff_depth, loop_dir, model_dir, config.loop.spec);
        mdl.loop.?.cd_omega = eff_omega;
        mdl.loop.?.cd_ref = eff_ref;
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
        dsv41_config.ofMut(&shell.config).?.dspark.block = mdl.cfg.dspark.block;
        shell.config.loop.delta_rms_match = ex.meta.delta_rms_match;
        shell.config.loop.cd_omega = eff_omega;
        shell.config.loop.cd_ref = eff_ref;
        shell.config.loop.exit_cos = if (mdl.loop.?.earlyExitActive()) mdl.loop.?.early_exit_cos else @import("../loop_spec.zig").default_exit_cos;
        dsv41_config.ofMut(&shell.config).?.setLoopStats(mdl.cfg.loopExtraLayers(), mdl.cfg.loopResidentBytes());
        var loop_line_buf: [256]u8 = undefined;
        if (dsv41_flags.loopBootLine(&shell.config, .{ .loop = config.loop.spec }, ex.meta, &loop_line_buf)) |ln| {
            log.info("{s}\n", .{ln});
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
    const burst_cfg = dsv41_config.burstEditConfig();
    if (burst_cfg.enabled and mdl.hasVerifySlack()) {
        mdl.logits_rows = @intCast(burst_cfg.max_rows);
        log.info("[dsv41] burst-edit enabled (SUSHI_DSV41_BURST_EDIT): max_verify_rows={d}, exact_t0={}\n", .{
            burst_cfg.max_rows,
            burst_cfg.exact_t0,
        });
    }
    if (mdl.lookup_spec and mdl.dspark == null) {
        const lp = @import("../lookup_spec.zig").params();
        const extra_kb = (mdl.cfg.stateFixedBytesWith(false, true) -| mdl.cfg.stateFixedBytesWith(false, false)) >> 10;
        log.info("[dsv41] lookup speculation on, no DSpark head (SUSHI_LOOKUP_SPEC): rounds of up to {d} rows, {d} drafts at most, a match of {d}+ tokens; request state +{d} KB (ring slack and fixed verify buffers), past-output index up to {d} tokens{s}\n", .{
            lp.width_cap,
            lp.max_draft,
            lp.min_match,
            extra_kb,
            lp.global_tokens,
            if (mdl.widthExact()) "" else "; this layout is not width-exact, so every round stays one row",
        });
    }
    try dsv41_model.setAttnNax(mdl, kernels.attn_nax_bar);
    try dsv41_model.setIndexNax(mdl);
    try dsv41_model.setHcMixNax(mdl, kernels.hc_mix_nax_bar);
    dsv41_weights.setReadDiag(diagEnvOn("SUSHI_DSV41_READ_DIAG"));
    try applyRowsWithSlots(mdl, if ((!engine.plan.resident or tp_plan != null) and config.max_concurrent <= 1) 1 else dsv41_bill.coolerRows(&config).rows, engine.plan.resident, engine.plan.slots_per_layer);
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
    const shell_own = dsv41_config.ofMut(&shell.config).?;
    shell_own.wide_arms = mdl.cfg.wide_arms;
    shell_own.spill_pools = mdl.cfg.spill_pools;
    shell_own.non_bos_mask = mdl.cfg.non_bos_mask;
    // Join any background expert SSD read strictly before setting visit schedule, `borrow_from`, probing/starting prefetch, or routing.
    try engine.awaitAsyncResidentLoad();
    try engine.awaitAsyncWarmCache();
    if (mdl.loop) |lp| if (lp.depth > 1) {
        const n_visits = dsv41_loop.visits(lp.meta, mdl.cfg.layers, lp.depth);
        const sched = try allocator.alloc(u16, n_visits);
        defer allocator.free(sched);
        for (sched, 0..) |*dst, v| dst.* = @intCast(dsv41_loop.visitLayer(lp.meta, lp.depth, v));
        try engine.setVisitSchedule(sched);
    };
    if (stq) {
        // CED runs the decoder over a chunk's last rows, so a prefill can take the decoder's pools for its working set.
        if (mdl.ced_split) |split| engine.borrow_from = @intCast(split);
        const experts = try dsv41_stream.stqStreamCreate(allocator, engine, &mdl.cfg);
        ds.stq_experts = experts;
        mdl.experts = .{ .hook = dsv41_stream.stqStreamHook(experts) };
        if (adaptive_tp) try dsv41_model.prewarmAdaptivePsos(mdl);
        try startExpertPrefetch(engine, mdl, config.ssdPrefetchPct(), config.ssdPrefetchAuto());
    } else {
        const experts = try dsv41_stream.streamCreate(allocator, engine, &mdl.cfg, mdl.act);
        ds.experts = experts;
        mdl.experts = .{ .hook = dsv41_stream.streamHook(experts) };
        if (prefetchIgnoredLine(&config)) |line| log.info("{s}\n", .{line});
    }
    if (config.kv_offload_active) {
        const geom = dsv41_bill.pageGeometryFor(&mdl.cfg);
        if (geom.offloaded_layers > 0 and geom.page_bytes > 0) {
            const n_slabs: u32 = @intCast(config.kv_offload_slab_bytes / @as(u64, geom.page_bytes));
            const admitted_c = try offloadSlots(&mdl.cfg, config.kv_offload_slab_bytes, config.max_concurrent);
            if (n_slabs > 0) {
                const max_ctx: u64 = @max(@as(u64, config.contextCap()), @as(u64, mdl.cfg.max_pos));
                const max_pages: u32 = @intCast(@max(@as(u64, 32768), (max_ctx + @as(u64, geom.page_tokens) - 1) / @as(u64, geom.page_tokens) + 64));
                const io_ = std.Io.Threaded.global_single_threaded.io();
                var override_buf: [std.fs.max_path_bytes]u8 = undefined;
                var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
                const dir: []const u8 = @import("../disk_placement_client.zig").kvOffloadDir(@import("../runtime_state.zig").activeKvOffloadDir(io_, &override_buf), &dir_buf);
                @import("../io_util.zig").makeDirPath(io_, dir) catch {};
                const rt = dsv41_offload.Runtime.create(allocator, .{
                    .cfg = mdl.cfg,
                    .geometry = geom,
                    .n_slabs = n_slabs,
                    .max_slots = admitted_c,
                    .max_pages = max_pages,
                    .dir = dir,
                    .max_window_rows = @intCast(@max(mdl.servedJoinedRows(), @as(usize, dsv41_config.verifySlack()))),
                    .gov = governor_mod.global(),
                }) catch |err| return @import("../disk_placement_client.zig").kvOffloadInitError(dir, err);
                mdl.kv_offload = rt;
                shell.config.kv_offload_active = true;
                shell.config.kv_offload_slab_bytes = @as(u64, n_slabs) * @as(u64, geom.page_bytes);
                var wsc = mdl.scope();
                defer wsc.deinit();
                try rt.warmKernels(&wsc, mdl.act);
                log.info("[dsv41] kv_offload: {d} slabs ({d} MiB, {d} KV sources, {d} rows/slab, admitted_c={d}, max_pages={d})\n", .{
                    n_slabs, shell.config.kv_offload_slab_bytes >> 20, geom.offloaded_layers, geom.page_tokens, admitted_c, max_pages,
                });
            }
        }
    }
    // Commit and synchronously wire Metal residency sets for weights + resident/warmed expert slabs before returning.
    mlx.engine.touchSync();
    const made = mlx.engine.pipelinesMade();
    if (made.count > made_at_init.count) {
        load_clock.pipelinesDone(made.ns -| made_at_init.ns, made.count -| made_at_init.count);
    }
    if (skip_warm) mlx.engine.trim();
    return shell;
}

/// PURE: what a load's warm runs after the model's own forwards.
pub fn warmAfter(scope: dsv41_warm.WarmScope) struct { sampled_verdict: bool, wide: bool } {
    return .{ .sampled_verdict = scope == .all, .wide = scope == .all };
}

/// The warm of a load: with `.mlx` only the forwards on MLX, the engine's pipelines having come from a manifest. Every
/// forward of the engine runs under the budget a request's forward has (`dsv41_borrow.enterWarm`), and one the bill does
/// not cover fails the load.
pub fn warmAll(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStreamOpaque, scope: dsv41_warm.WarmScope) !void {
    return warmAllAt(self, mdl, stq, scope, dsv41_config.warm_width);
}

/// `warmAll` with the widest wide chunk it runs.
pub fn warmAllAt(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStreamOpaque, scope: dsv41_warm.WarmScope, width: usize) !void {
    if (comptime @import("build_options").test_seams) @import("../test_seam_cells.zig").state().cooler_warm_arch_runs += 1;
    const on_ledger = mdl.plans != null or self.config.static_ledger != null;
    if (!on_ledger) dsv41_borrow.warm_budget = true;
    defer if (!on_ledger) dsv41_borrow.endWarm();
    warmForwards(self, mdl, stq, scope, width) catch |e| {
        if (e == error.PoolOverBudget or mlx.takeErrorIf("PoolOverBudget")) {
            const r = mlx.engine.refusedBudget();
            log.err("[dsv41] a warm forward holds more than the bill it will have in a request: a buffer of {d} KB with {d} MB held for the pool, {d} MB of it asked by tensors in use, under a limit of {d} MB\n", .{ r.wanted >> 10, r.held >> 20, r.asked >> 20, r.limit >> 20 });
            return error.PoolOverBudget;
        }
        return e;
    };
}

fn warmForwards(self: *Trunk, mdl: *dsv41_model.Model, stq: ?*dsv41_stream.StqStreamOpaque, scope: dsv41_warm.WarmScope, width: usize) !void {
    // A warm runs throwaway forwards on the model's own state, whichever request is lent around it.
    const own = dsv41_model.lendOwn(mdl);
    defer own.end();
    const on_ledger = mdl.plans != null or self.config.static_ledger != null;
    if (mdl.loop != null) try loop_ops.warmLoopPipelines(dsv41_model.stateStream(mdl), mdl.act);
    try dsv41_warm.warmKernelsFor(mdl, scope);
    const after = warmAfter(scope);
    if (after.sampled_verdict) {
        if (!on_ledger) try dsv41_warm.warmBudget(mdl, dsv41_config.verify_rows);
        try warmSampledVerdict(mdl);
        try warmSerialSampler(mdl);
    }
    if (scope == .all) if (stq) |st| {
        const warm_rows: usize = if (mdl.servedJoinedRows() > expert_trellis_kernels.DECODE_ROWS_MAX)
            expert_trellis_kernels.DECODE_ROWS_MAX + 1
        else
            expert_trellis_kernels.DECODE_ROWS_MAX;
        if (!on_ledger) dsv41_borrow.enterWarm(warm_rows, warm_rows, &mdl.cfg);
        try dsv41_stream.stqStreamWarmDecodeFallback(st, mdl);
    };
    if (after.wide) {
        var clock = expert_metrics.Clock.init();
        try warmWide(self, mdl, stq, width);
        log.info("[dsv41] wide kernels warmed in {d} ms\n", .{clock.lap() / std.time.ns_per_ms});
        // A prefill that lends decoder pools takes a route no forward over resident pools does (`warmLentRoutes`).
        if (stq) |st| if (dsv41_stream.stqStreamHasBorrow(st)) {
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

pub fn warmWide(self: *Trunk, m: *dsv41_model.Model, stq: ?*dsv41_stream.StqStreamOpaque, width: usize) !void {
    // The split chain is a wide chunk's work but no forward: it takes the budget such a chunk has, not the one the
    // decode-width forward before it left.
    const on_ledger = m.plans != null or self.config.static_ledger != null;
    const raw_eff_width = if (m.plans) |p| @min(width, p.reach) else width;
    const eff_width = try tp.minUsize(raw_eff_width);
    if (!on_ledger) dsv41_borrow.enterWarm(eff_width, eff_width, &m.cfg);
    if (stq) |st| try dsv41_stream.stqStreamWarmSplit(st, m, eff_width);
    const base_plans = try widePlans(m.gpa, eff_width, m.layers[0].top_k, m.cfg.ratios[0..m.cfg.layers]);
    defer m.gpa.free(base_plans);
    var plan_list: std.ArrayList([2]usize) = .empty;
    defer plan_list.deinit(m.gpa);
    try plan_list.appendSlice(m.gpa, base_plans);
    const moe_cut = sushi_trellis.policy.moeI8CutoverWarmRowsFor(eff_width, m.cfg.experts, @intCast(m.cfg.top_k), sushi_trellis.device.current().class);
    for (moe_cut) |cw| if (cw > 0) try plan_list.append(m.gpa, .{ cw, 0 });
    if (expert_trellis_kernels.gemmNaxOn()) {
        const moe_bm32 = dsv41_plan.moeI8Bm32WarmEdges(eff_width, m.cfg.experts, @intCast(m.cfg.top_k), sushi_trellis.device.current().class);
        const gate_cut: [2]usize = if (m.cfg.expert_dec != null)
            sushi_trellis.policy.routedInt8GateWarmRowsFor(eff_width, m.cfg.experts, @intCast(m.cfg.top_k), sushi_trellis.device.current().class, m.cfg.expert_tile_order == .pair_major, expert_trellis_kernels.int8MoeOverride())
        else
            .{ 0, 0 };
        for ([_]usize{ moe_bm32[0], moe_bm32[1], gate_cut[0], gate_cut[1] }) |bw| {
            if (bw == 0) continue;
            var dup = false;
            for (plan_list.items) |prev| {
                if (prev[0] == bw and prev[1] == 0) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try plan_list.append(m.gpa, .{ bw, 0 });
        }
    }
    const plans = plan_list.items;
    const plan_api = @import("../tensor/plan/plan_api.zig");
    if (plan_api.dryWarmEligibleNow(true, m.plans != null, tp.on())) {
        try dsv41_plan.dryWarmWidePlans(m, m.plans.?, plans, eff_width);
        try self.resetCache();
        return;
    }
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
    if (rows == 0 or rows > dsv41_config.verifySlack()) return error.SpecDecodeUnsupported;
    if (host.own) {
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        if (sampling.suppress_mask) |m| try sampler.applySuppressMask(&masked, logits, m, s);
        const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
        defer _ = mlx.mlx_array_free(rows2d);
        return sampler.engineDraws(rows2d, sampling, s);
    }
    var draws: [dsv41_config.max_verify_slack]mlx.mlx_array = undefined;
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
    if (!mdl.hasVerifySlack()) return;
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
        if (rows == 1) {
            var as_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(as_i32);
            try mlx.check(mlx.mlx_astype(&as_i32, draws, .int32, s));
            try mlx.check(mlx.mlx_array_eval(as_i32));
        }
        if (rows >= 1 and rows <= sampler_draw.max_rows) {
            const host = mlx.engine.enter(s);
            defer host.end();
            const rows2d = try spec_types.verifyRows2d(logits, @intCast(rows - 1), s);
            defer _ = mlx.mlx_array_free(rows2d);
            var d_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_logits);
            try mlx.check(mlx.mlx_zeros(&d_logits, &[_]c_int{ @intCast(@max(@as(usize, 1), rows - 1)), vocab }, 2, .float32, s));
            const draft_ids: [sampler_draw.max_rows]u32 = @splat(0);
            const keys: [sampler_draw.max_rows][6]u32 = @splat(.{ 1, 2, 3, 4, 5, 6 });
            const rej = try sampler_draw.rejectionVerdict(rows2d, d_logits, draft_ids[0..rows], @intCast(rows - 1), 0.8, 0.95, 40, 0, keys[0..rows], s);
            defer _ = mlx.mlx_array_free(rej);
            try mlx.check(mlx.mlx_array_eval(rej));
        }
    }
    if (dsv41_config.burstEditConfig().enabled and dsv41_config.verifySlack() > dsv41_config.ring_slack) {
        const rows: usize = dsv41_config.verifySlack();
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
    if (dsv41_config.burstEditConfig().enabled and dsv41_config.verifySlack() > dsv41_config.ring_slack) {
        try warmShiftRows(mdl, dsv41_config.verifySlack());
    }
}

/// A verify block of `rows` rows under the penalties and a row mask.
fn warmShiftRows(mdl: *dsv41_model.Model, rows: usize) !void {
    const s = mlx.engine.stream();
    const a = std.heap.page_allocator;
    const vocab: c_int = @intCast(mdl.cfg.vocab);
    var block = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block);
    try mlx.check(mlx.mlx_zeros(&block, &[_]c_int{ 1, @intCast(rows), vocab }, 3, .float32, s));
    var ids_host: [dsv41_config.max_verify_slack]i32 = undefined;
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
    if (config.ssd_prefetch != null) return "[dsv41] --ssd-prefetch (percent or auto) is ignored: this pack has no STQ experts, so there is no expert prefetcher";
    if (config.overrides.ssd_prefetch != null) return "[dsv41] model-settings.json ssd_prefetch is ignored: this pack has no STQ experts, so there is no expert prefetcher";
    return null;
}

/// Starts the expert prefetch at `pct` percent of the read rate the serving pool measures now, or none at 0 or on a
/// resident load. A failure to start leaves the load without a prefetch.
fn startExpertPrefetch(engine: *expert_stream_mod.Engine, mdl: *dsv41_model.Model, pct: u8, auto: bool) !void {
    if (engine.startPrefetchWithProbe("[dsv41]", pct, auto, prefetch_lead_rows, false)) |probe| {
        mdl.prefetch_lead_rows = prefetch_lead_rows;
        expert_stream_mod.Engine.logPrefetchOn("[dsv41]", pct, auto, probe, null);
    }
}

/// Whether the chunk's CED decoder tail is read by nothing (`dsv41_forward.extendState`): no restore point at its end,
/// and the next chunk of the loop replays a full window, whose rows overwrite every ring slot a query reads. A next
/// chunk of `window` rows or fewer is a full pass that reads the rings this chunk's tail would have filled.
pub fn tailUnread(window: usize, rows: usize, ahead_min_rows: usize, holds_point: bool) bool {
    return window > 0 and !holds_point and rows > window and ahead_min_rows > window;
}

pub fn loopCdFor(ctx: *const ForwardCtx, req: ?*dsv41_model.Request) bool {
    if (ctx.enable_thinking) |et| {
        if (req) |r| r.thinking = et;
        return dsv41_loop.cdApplies(et, true);
    }
    return dsv41_loop.cdApplies(if (req) |r| r.thinking else false, req != null);
}

// Plain plans have a resident arena. An ablated pass uses an eager pool
// alongside it, including on followers and on loads without an expert stream.
pub inline fn projectionForTestPtr() *@import("dsv41_types.zig").ProjectionForTest {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &@import("dsv41_types.zig").weightsShared().projection_for_test;
}

const ProjectionBudget = struct {
    const core = @import("../tensor/core.zig");
    const bill = @import("dsv41_bill.zig");
    var pending_trim: std.atomic.Value(bool) = .init(false);
    previous: ?core.Uncapped = null,

    fn trimIfPending() void {
        if (pending_trim.swap(false, .acq_rel)) core.trim();
    }

    fn wasUncapped(self: ProjectionBudget) bool {
        return if (self.previous) |was| was.limit == null else false;
    }

    fn begin(bytes: u64, inter: u32) !ProjectionBudget {
        const guard: ProjectionBudget = .{ .previous = core.uncapped() };
        errdefer guard.end();
        try core.budget(bytes);
        if (comptime @import("build_options").test_seams) @import("dsv41_types.zig").weightsShared().projection_for_test = .{ .cap = bytes, .inter = inter };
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
        const n = if (r.state) |*st| st.n else 0;
        return begin(bill.forwardCapWith(&m.cfg, @max(width, dsv41_borrow.verify_rows), n +| width, true), m.cfg.moe_inter);
    }

    fn group(m: *const dsv41_model.Model, reqs: []const *dsv41_model.Request, widths: []const u32) !ProjectionBudget {
        var rows: [dsv41_store.max_joined_slots]u64 = undefined;
        var ends: [dsv41_store.max_joined_slots]u64 = undefined;
        if (reqs.len > rows.len or reqs.len > dsv41_store.joinedSlotsCap() or reqs.len != widths.len) return error.Dsv41RowsWidth;
        var active = false;
        for (reqs, widths, 0..) |r, w, i| {
            if (r.ablation != null) {
                if (m.loop != null) return error.Dsv41AblationUnsupportedLoop;
                active = true;
            }
            rows[i] = w;
            ends[i] = (if (r.state) |*st| st.n else @as(usize, 0)) +| w;
        }
        if (!active) return .{};
        return begin(bill.joinedGroupsCapWith(&m.cfg, rows[0..reqs.len], ends[0..reqs.len], true), m.cfg.moe_inter);
    }

    fn segments(m: *const dsv41_model.Model, segs: []const dsv41_forward.Seg) !ProjectionBudget {
        var reqs: [dsv41_store.max_joined_slots]*dsv41_model.Request = undefined;
        var widths: [dsv41_store.max_joined_slots]u32 = undefined;
        if (segs.len > reqs.len or segs.len > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
        for (segs, 0..) |seg, i| {
            reqs[i] = seg.request;
            widths[i] = @intCast(seg.ids.len);
        }
        return group(m, reqs[0..segs.len], widths[0..segs.len]);
    }
};

/// A forward over one request's state, which `cache.step` mirrors. Logits are the last row. A slot's forward runs its
/// request's state; a context without one (a load's warm, the CLI) runs the state lent around it, else the model's own.
/// Resolves sharded greedy-head and suppress-mask state in lockstep across TP ranks:
/// - On a leader / single rank, if suppression was requested (`ctx.allow_suppress` and `self.suppress_mask != null`)
///   yet `prepareSuppressSlice` fails, falls back to `greedy_head = false` before broadcasting flags so all ranks
///   stay on `allGatherVocab` instead of silently bypassing suppression.
/// - On a TP follower, if the leader requested greedy head (`argmax_only`) and the follower cannot honor it
///   (`!greedy_head`, e.g. `skip_head`/`tap`/`trace`/`want_logprobs`/unsharded) or cannot prepare its local
///   suppress slice when `allow_suppress` is set, fails loudly with `Dsv41InvalidTpPayload` instead of
///   silently falling through to `allGatherVocab` and deadlocking on mismatched collectives.
pub fn resolveGreedyHead(self: *Trunk, m: *dsv41_model.Model, ctx: *const ForwardCtx) !struct { greedy_head: bool, use_suppress: bool } {
    var greedy_head = ctx.argmax_only and !ctx.want_logprobs and m.vocabSharded() and m.tap == null and m.trace == null and !m.skip_head;
    const use_suppress = if (greedy_head and ctx.allow_suppress) blk_sup: {
        if (self.suppress_mask) |sm| break :blk_sup try m.prepareSuppressSlice(sm);
        break :blk_sup false;
    } else false;
    if ((tp.on() and !tp.isLead()) or (tp.isFollower() and m.vocabSharded())) {
        if (ctx.argmax_only and (!greedy_head or (ctx.allow_suppress and !use_suppress))) return error.Dsv41InvalidTpPayload;
    } else if (greedy_head and ctx.allow_suppress and self.suppress_mask != null and !use_suppress) {
        greedy_head = false;
    }
    return .{ .greedy_head = greedy_head, .use_suppress = use_suppress };
}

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
    ProjectionBudget.trimIfPending();
    const prev_want_lp = m.want_logprobs;
    const prev_greedy = m.greedy_head;
    const prev_use_sup = m.use_suppress;
    const gh = try resolveGreedyHead(self, m, ctx);
    m.want_logprobs = ctx.want_logprobs;
    m.greedy_head = gh.greedy_head;
    m.use_suppress = gh.use_suppress;
    defer {
        m.want_logprobs = prev_want_lp;
        m.greedy_head = prev_greedy;
        m.use_suppress = prev_use_sup;
    }
    const budget: ProjectionBudget = if (self.config.static_ledger == null and self.expert_stream != null) .{} else try ProjectionBudget.one(m, req_opt, n);
    defer budget.end();
    const armed = m.arm(if (n == 1) .step else .prefill);
    defer armed.end();
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, mlx.engine.stream()));
    try mlx.check(mlx.mlx_array_eval(flat));
    const host: []const u32 = (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidDsv41Input)[0..n];
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        if (!is_fresh and st.tp_sync_needed) {
            try leadRestoreState(m, dsv41_state.requestOf(ctx), st, ctx.cache.end_tokens);
            st.tp_sync_needed = false;
        }
        const ahead_u32 = try m.gpa.alloc(u32, ctx.ahead_ids.len);
        defer m.gpa.free(ahead_u32);
        for (ctx.ahead_ids, ahead_u32) |t, *o| o.* = @intCast(t);
        try leadForward(m.gpa, dsv41_state.requestOf(ctx), is_fresh, ctx.cache.end_tokens, ctx.lazy_logits, ctx.ahead_min_rows, ctx.holds_point, ctx.want_logprobs, m.greedy_head, m.use_suppress, host, ahead_u32, ctx.vision_embeddings, ctx.vision_splice_offset);
    }
    const prev_borrowable = m.borrowable_pools;
    defer m.borrowable_pools = prev_borrowable;
    if (self.expert_stream) |engine| {
        m.borrowable_pools = (self.config.static_ledger == null);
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
    if (m.ced_split != null and tailUnread(m.cfg.window, n, ctx.ahead_min_rows, ctx.holds_point) and st.verify == null) {
        _ = dsv41_model.ownBegin(m);
        const state_only = dsv41_forward.extendState(m, host, dsv41_weights.SPAN, vision, ahead);
        dsv41_model.ownEnd(m, self.s);
        try state_only;
        ctx.cache.step = st.n;
        return mlx.mlx_array_new();
    }
    armed.lazyHead(ctx.lazy_logits and n == 1 and !budget.wasUncapped());
    _ = dsv41_model.ownBegin(m);
    mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    const forwarded = dsv41_model.extendAhead(m, host, .last, dsv41_weights.SPAN, vision, ahead);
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

/// Direct host-slice prefill entry for macro chunks (`ids_i32.len > Model.ids_rows`) without copying into `ids_fixed`.
pub fn forwardDsv41HostIds(self: *Trunk, ctx: *ForwardCtx, ids_i32: []const i32) !mlx.mlx_array {
    const m = dsv41_state.modelOf(self) orelse return error.InvalidDsv41Input;
    if (m.plans == null) return error.InvalidDsv41Input;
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
    const host = try m.gpa.alloc(u32, ids_i32.len);
    defer m.gpa.free(host);
    for (ids_i32, host) |v, *d| {
        if (v < 0) return error.InvalidDsv41Input;
        d.* = @intCast(v);
    }
    const vision: ?dsv41_model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    if (m.plans) |p| {
        if (p.region_rows > 0 and host.len > p.region_rows and !dsv41_macro.canRun(m, host.len, vision, self.expert_stream)) {
            // Each piece takes the image rows after those the pieces before it consumed.
            const splice_base = ctx.vision_splice_offset;
            defer ctx.vision_splice_offset = splice_base;
            var off: usize = 0;
            var consumed: usize = 0;
            while (off + p.region_rows < host.len) {
                const sub_end = off + p.region_rows;
                var sub_ctx = ctx.*;
                sub_ctx.vision_splice_offset = splice_base + consumed;
                sub_ctx.ahead_ids = ids_i32[sub_end..@min(host.len, sub_end + p.region_rows)];
                sub_ctx.ahead_min_rows = if (ctx.ahead_min_rows > 0) @min(host.len - sub_end, p.region_rows) else 0;
                sub_ctx.holds_point = false;
                const part = try forwardDsv41Host(self, &sub_ctx, m, host[off..sub_end], off == 0 and is_fresh);
                if (part.ctx != null) _ = mlx.mlx_array_free(part);
                ctx.cache.step = sub_ctx.cache.step;
                consumed += dsv41_model.imageRows(m, host[off..sub_end]);
                off = sub_end;
            }
            ctx.vision_splice_offset = splice_base + consumed;
            return forwardDsv41Host(self, ctx, m, host[off..], off == 0 and is_fresh);
        }
    }
    return forwardDsv41Host(self, ctx, m, host, is_fresh);
}

/// Runs a host-id forward slice on Rank 0 (which already executed any needed local `resetState` above).
/// `tp_reset` is the request-level `is_fresh` flag forwarded to TP followers so followers reset even when
/// Rank 0's `bindRows` already consumed `bound_fresh` locally.
fn forwardDsv41Host(self: *Trunk, ctx: *ForwardCtx, m: *dsv41_model.Model, host: []const u32, tp_reset: bool) !mlx.mlx_array {
    ProjectionBudget.trimIfPending();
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
    const gh = try resolveGreedyHead(self, m, ctx);
    m.want_logprobs = ctx.want_logprobs;
    m.greedy_head = gh.greedy_head;
    m.use_suppress = gh.use_suppress;
    defer {
        m.want_logprobs = prev_want_lp;
        m.greedy_head = prev_greedy;
        m.use_suppress = prev_use_sup;
    }
    const budget = try ProjectionBudget.one(m, m.bound, n);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        if (!tp_reset and st.tp_sync_needed) {
            try leadRestoreState(m, dsv41_state.requestOf(ctx), st, ctx.cache.end_tokens);
            st.tp_sync_needed = false;
        }
        try leadForward(m.gpa, dsv41_state.requestOf(ctx), tp_reset, ctx.cache.end_tokens, ctx.lazy_logits, ctx.ahead_min_rows, ctx.holds_point, ctx.want_logprobs, m.greedy_head, m.use_suppress, host, ahead, ctx.vision_embeddings, ctx.vision_splice_offset);
    }
    if (self.expert_stream) |engine| engine.beginForward();
    defer if (self.expert_stream) |engine| engine.finishForward(n);
    const vision: ?dsv41_model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const armed = m.arm(if (n == 1) .step else .prefill);
    defer armed.end();
    const is_state_only = m.ced_split != null and tailUnread(m.cfg.window, n, ctx.ahead_min_rows, ctx.holds_point) and st.verify == null;
    if (dsv41_macro.canRun(m, n, vision, self.expert_stream)) {
        _ = dsv41_model.ownBegin(m);
        const mac = dsv41_macro.runWithAhead(m, host, vision, if (is_state_only) null else .last, self.expert_stream.?, ahead);
        dsv41_model.ownEnd(m, self.s);
        if (is_state_only) {
            _ = try mac;
            ctx.cache.step = st.n;
            return mlx.mlx_array_new();
        }
        const last = try mac;
        defer _ = mlx.mlx_array_free(last);
        ctx.cache.step = st.n;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        const is_picked = m.vocabSharded() and mlx.mlx_array_dtype(last) == .uint32 and mlx.mlx_array_size(last) == 1;
        const out_shape = if (is_picked) [_]c_int{ 1, 1, 1 } else [_]c_int{ 1, 1, @intCast(m.cfg.vocab) };
        try mlx.check(mlx.mlx_reshape(&out, last, &out_shape, 3, mlx.engine.stream()));
        return out;
    }
    if (is_state_only) {
        _ = dsv41_model.ownBegin(m);
        const state_only = dsv41_plan.wideState(m, host, vision, ahead);
        dsv41_model.ownEnd(m, self.s);
        try state_only;
        ctx.cache.step = st.n;
        return mlx.mlx_array_new();
    }
    armed.lazyHead(ctx.lazy_logits and n == 1 and !budget.wasUncapped());
    _ = dsv41_model.ownBegin(m);
    const forwarded = if (host.len > expert_trellis_kernels.DECODE_ROWS_MAX or ahead.len > 0)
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
        const allowed = @import("../arch/sched_types.zig").streamedRowsCap(mdl.cfg.experts, mdl.cfg.top_k, slots_per_layer, hw_max);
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
    ProjectionBudget.trimIfPending();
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
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    try dsv41_plan.runJoined(m, segs, eff_lazy, out_views);
}

fn forwardRowsWith(self: *Trunk, segs: []const dsv41_forward.Seg, lazy_head: bool) !mlx.mlx_array {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoModel;
    ProjectionBudget.trimIfPending();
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
    var seqs: [dsv41_store.max_joined_slots]u64 = undefined;
    var row_counts: [dsv41_store.max_joined_slots]u64 = undefined;
    var total_rows: usize = 0;
    var multi_row = false;
    if (segs.len > seqs.len or segs.len > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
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
    _ = dsv41_model.ownBegin(m);
    mlx.engine.phase(1);
    defer mlx.engine.phase(0);
    const joined = dsv41_forward.extendRows(m, segs);
    dsv41_model.ownEnd(m, self.s);
    return try joined;
}

/// Batched DSpark draft across `reqs` in ONE stage pass and ONE shared LM head projection (`dsv41_forward.draftBatch`).
/// `planned`: on the load's narrow plans (`dsv41_plan.groupPlanned`), else in the caller's wide phase.
pub fn dsv41DraftBatch(self: *Trunk, reqs: []const *dsv41_model.Request, t1s: []const u32, widths: []const u32, out_drafts: []dsv41_forward.Draft, planned: bool) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
    if (tp.isLost()) return error.TpLost;
    const local = if (m.adaptive_tp and tp.isLead() and tp.shared().size > 1 and !@import("dsv41_forward_call.zig").dsparkSharded(m)) try @import("dsv41_forward_call.zig").pushLocalFullWidth(m) else null;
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
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(2);
    defer mlx.engine.phase(0);
    if (dsv41_forward.needsFullMarkovHead(m, false)) try dsv41_forward.ensureFullMarkovHead(m);
    if (planned) return dsv41_plan.runDraftBatch(m, reqs, t1s, widths, out_drafts);
    try dsv41_forward.draftBatch(m, reqs, t1s, widths, .conf, out_drafts);
}

/// Non-blocking early Engram Table 0 warm-up before grouped DSpark:
/// hashes the known rows (copy spans or next tokens) for every slot in the joined tick against each request's committed `st.hist`
/// and launches an async `engram.Prefetch` on `m.engram_pool` to warm `engrams[0].table.cache` (`RowCache`)
/// while DSpark, `fillSlotBounds`, `finalizeWidths`, `beginGroupVerify`, `beginPassWith`, and Layer 0 run.
///
/// Prefetches ONLY Table 0 (Layer 1) so Table 1 (Layer 14) never head-of-line blocks Layer 1's `rows.engram_pf`
/// on `m.engram_pool`'s FIFO prefetch thread. Strictly gated: returns `null` with zero I/O when `m.engram_pool == null`,
/// in dry recording, when Table 0 lacks a `RowCache`, or when all rows are already cached (`cache.hasAll`).
/// Verify gathers its exact rows independently, including newly predicted tokens and any cache misses.
pub fn warmJoinedEngramEarly(
    m: *dsv41_model.Model,
    reqs: []const *const dsv41_model.Request,
    token_slices: []const []const u32,
) ?*dsv41_engram.Prefetch {
    const plan_api = @import("../tensor/plan/plan_api.zig");
    if (plan_api.current().mode == .dry) return null;
    const pool = m.engram_pool orelse return null;
    if (m.engrams.len == 0 or !m.decode_engram_ahead or m.tap != null or m.profile != null) return null;
    if (reqs.len == 0 or reqs.len != token_slices.len) return null;
    const hs = &(m.hash orelse return null);
    const e0 = &m.engrams[0];
    const cache = e0.table.cache orelse return null;
    if (e0.wkv.stq == null) return null;
    const cols: usize = hs.cols();
    const n_layers: usize = hs.n_layers;
    if (n_layers == 0 or n_layers != m.engrams.len or cols == 0 or cols > dsv41_engram.MAX_COLS) return null;

    const max_warm_rows = dsv41_weights.JOINED_NARROW_ROWS;
    var cap_rows: usize = 0;
    var max_take: usize = 0;
    for (reqs, token_slices) |req, toks| {
        if (toks.len == 0 or cap_rows >= max_warm_rows) continue;
        if (req.state == null) continue;
        const take = @min(toks.len, max_warm_rows - cap_rows);
        cap_rows += take;
        if (take > max_take) max_take = take;
    }
    if (cap_rows == 0) return null;

    const mine_len = cap_rows * cols;
    const row_len = max_take * n_layers * cols;
    const scratch = m.ensureEngramPrefetchIds(mine_len + row_len) orelse return null;
    const mine_buf = scratch[0..mine_len];
    const row_buf = scratch[mine_len..][0..row_len];
    var comp_buf: [max_warm_rows]u32 = undefined;
    var total_rows: usize = 0;

    for (reqs, token_slices) |req, toks| {
        if (toks.len == 0 or total_rows >= max_warm_rows) continue;
        const st = &(req.state orelse continue);
        const take = @min(toks.len, max_warm_rows - total_rows);
        for (toks[0..take], comp_buf[0..take]) |t, *dst| dst.* = m.compressedId(t);
        const out_rows = row_buf[0 .. take * n_layers * cols];
        hs.rows(st.hist.items, comp_buf[0..take], out_rows);
        for (0..take) |t| {
            @memcpy(mine_buf[(total_rows + t) * cols ..][0..cols], out_rows[(t * n_layers) * cols ..][0..cols]);
        }
        total_rows += take;
    }
    if (total_rows == 0) return null;
    const mine = mine_buf[0 .. total_rows * cols];
    if (cache.hasAll(mine)) return null;
    const tables = [_]*const dsv41_engram.Table{&e0.table};
    return dsv41_engram.Prefetch.startWithPool(
        pool,
        m.gpa,
        &tables,
        &.{.{ .at = 0, .len = total_rows, .ids = mine }},
        cols,
        total_rows,
    ) catch null;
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
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    dsv41_forward.abortVerifyReq(m, req);
    if (req.state == null) ctx.cache.step = 0;
}

/// Cuts back all grouped verify requests to `accepteds[i] + 1` rows and commits their kept main rows in ONE joined pass.
pub fn dsv41FinishGroupVerify(self: *Trunk, reqs: []const *dsv41_model.Request, accepteds: []const usize, planned: bool) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
    var widths: [dsv41_store.max_joined_slots]u32 = undefined;
    if (accepteds.len > widths.len or accepteds.len > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
    for (accepteds, 0..) |accepted, i| widths[i] = std.math.cast(u32, accepted +| 1) orelse return error.Dsv41RowsWidth;
    const budget = try ProjectionBudget.group(m, reqs, widths[0..accepteds.len]);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try leadFinishGroup(m.gpa, reqs, accepteds, planned);
    }
    m.s = self.s;
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(4);
    defer mlx.engine.phase(0);
    if (planned) return dsv41_plan.runFinishVerifyJoined(m, reqs, accepteds);
    try dsv41_forward.finishVerifyJoined(m, reqs, accepteds);
}

/// True unless `SUSHI_DSV41_STOCHASTIC_DRAFT=0` explicitly disables stochastic DSpark drafting.
pub const stochasticDraftEnabled = dsv41_config.stochasticDraftEnabled;

/// DeepSeek-V4.1's DSpark round on the request's state (`ctx.cache.step` mirrors it): the drafter's block from `t1`.
pub fn dsv41DraftImpl(self: *Trunk, ctx: *ForwardCtx, t1: u32) !dsv41_forward.Draft {
    return dsv41DraftMeasured(self, ctx, t1, null, null);
}

pub fn dsv41DraftMeasured(self: *Trunk, ctx: *ForwardCtx, t1: u32, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter) !dsv41_forward.Draft {
    return dsv41DraftMeasuredHeads(self, ctx, t1, .conf, limit, meter);
}

fn dsv41DraftMeasuredHeads(
    self: *Trunk,
    ctx: *ForwardCtx,
    t1: u32,
    heads_wanted: dsv41_forward.Heads,
    limit: ?u32,
    meter: ?*@import("../round_meter.zig").RoundMeter,
) !dsv41_forward.Draft {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (tp.isLost()) return error.TpLost;
    const local = if (m.adaptive_tp and tp.isLead() and tp.shared().size > 1 and !@import("dsv41_forward_call.zig").dsparkSharded(m)) try @import("dsv41_forward_call.zig").pushLocalFullWidth(m) else null;
    defer if (local) |scope_local| scope_local.end();
    const budget = try ProjectionBudget.one(m, req, limit orelse m.cfg.dspark.block);
    defer budget.end();
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try syncReqStateIfNeeded(m, req, 0);
        if (req) |r| r.tp_led = true;
        const w = encodeDraftWire(req, t1, limit, heads_wanted == .full);
        try tp.lead(.draft, w.hdr, w.body[0..w.len]);
    }
    m.s = self.s;
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(2);
    defer mlx.engine.phase(0);
    if (dsv41_forward.needsFullMarkovHead(m, heads_wanted == .full)) try dsv41_forward.ensureFullMarkovHead(m);
    if (m.plans != null) return dsv41_plan.runDraft(m, t1, heads_wanted, limit, meter);
    return dsv41_forward.draftMeasured(m, t1, heads_wanted, limit, meter);
}

pub fn dsv41DraftMeasuredSampled(
    self: *Trunk,
    ctx: *ForwardCtx,
    t1: u32,
    limit: ?u32,
    sampling: sampler.SamplingParams,
    draw_root: u64,
    draw_base: u64,
    meter: ?*@import("../round_meter.zig").RoundMeter,
) !dsv41_forward.Draft {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (tp.isLost()) return error.TpLost;
    const local = if (m.adaptive_tp and tp.isLead() and tp.shared().size > 1 and !@import("dsv41_forward_call.zig").dsparkSharded(m)) try @import("dsv41_forward_call.zig").pushLocalFullWidth(m) else null;
    defer if (local) |scope_local| scope_local.end();
    const budget = try ProjectionBudget.one(m, req, limit orelse m.cfg.dspark.block);
    defer budget.end();
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try syncReqStateIfNeeded(m, req, 0);
        if (req) |r| r.tp_led = true;
        const w = encodeDraftWire(req, t1, limit, true);
        try tp.lead(.draft, w.hdr, w.body[0..w.len]);
    }
    m.s = self.s;
    if (m.bound) |r| if (m.logits_fixed[0] != null and r.logits_fixed[0] == null) try m.makeRequestLogits(r);
    _ = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, self.s);
    mlx.engine.phase(2);
    defer mlx.engine.phase(0);
    if (dsv41_forward.needsFullMarkovHead(m, true)) try dsv41_forward.ensureFullMarkovHead(m);
    const dsamp: dsv41_forward.DraftSample = .{ .sampling = sampling, .draw_root = draw_root, .draw_base = draw_base };
    if (m.plans != null) return dsv41_plan.runDraftSampled(m, t1, limit, dsamp, meter);
    return dsv41_forward.draftMeasuredSampled(m, t1, limit, dsamp, meter);
}

/// Advances the request by `ids` (`[t1, drafts...]`) as a chunk `dsv41Finish` trims; returns f32 `[1, L, vocab]`
/// logits, or `[L]` uint32 global argmax token ids when sharded greedy verify applies (`ctx.argmax_only`).
pub fn dsv41VerifyImpl(self: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
    const req = dsv41_state.requestOf(ctx);
    const scope = try dsv41_model.enterForward(m, req);
    defer scope.endForward();
    if (m.loop) |lp| lp.cd_on = loopCdFor(ctx, req);
    m.s = self.s;
    const st = try dsv41_model.ensureState(m);
    if (st.n != ctx.cache.step) return error.Dsv41CachePositionMismatch;
    if (st.reach < st.n + ids.len) try dsv41_model.reserveNew(m, st.n + ids.len);
    const prev_want_lp = m.want_logprobs;
    const prev_greedy = m.greedy_head;
    const prev_use_sup = m.use_suppress;
    const gh = try resolveGreedyHead(self, m, ctx);
    m.want_logprobs = ctx.want_logprobs;
    m.greedy_head = gh.greedy_head;
    m.use_suppress = gh.use_suppress;
    defer {
        m.want_logprobs = prev_want_lp;
        m.greedy_head = prev_greedy;
        m.use_suppress = prev_use_sup;
    }
    const budget: ProjectionBudget = if (self.config.static_ledger == null and self.expert_stream != null and m.plans == null) .{} else try ProjectionBudget.one(m, req, ids.len);
    defer budget.end();
    if (tp.isLost()) return error.TpLost;
    const active_mask = normalizeVerifyMask(ids.len, m.verify_mask_exact_rows);
    const prev_verify_mask = m.verify_mask_exact_rows;
    m.verify_mask_exact_rows = active_mask;
    defer m.verify_mask_exact_rows = prev_verify_mask;
    if (tp.on() and tp.isLead() and !tp.leadSuppressed()) {
        try syncReqStateIfNeeded(m, req, st.n + ids.len + 64);
        if (req) |r| r.tp_led = true;
        const rid: u64 = if (req) |r| @intFromPtr(r) else 0;
        const vflags = encodeVerifyFlags(m.greedy_head, m.use_suppress, active_mask);
        try tp.lead(.verify, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32), .rows = @intCast(ids.len), .flags = vflags }, ids);
    }
    const prev_borrowable = m.borrowable_pools;
    defer m.borrowable_pools = prev_borrowable;
    if (self.expert_stream) |engine| {
        m.borrowable_pools = (m.plans == null and self.config.static_ledger == null);
        if (m.plans == null and self.config.static_ledger == null)
            try dsv41_borrow.beforeForward(engine, &self.config, &m.cfg, ids.len, st.n + ids.len, 0, .{ .model = m, .request = dsv41_state.requestOf(ctx) });
        engine.beginForward();
    }
    defer if (self.expert_stream) |engine| engine.finishForward(ids.len);
    _ = dsv41_model.ownBegin(m);
    mlx.engine.phase(3);
    defer mlx.engine.phase(0);
    const verified = if (m.plans != null) dsv41_plan.runVerify(m, ids) else dsv41_forward.verify(m, ids);
    dsv41_model.ownEnd(m, self.s);
    const all = try verified;
    defer _ = mlx.mlx_array_free(all);
    if (budget.wasUncapped()) try mlx.check(mlx.mlx_array_eval(all));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    // Sharded greedy verify already reduced `[L]` global argmax token ids across ranks (`uint32`); pass through.
    if (m.vocabSharded() and mlx.mlx_array_dtype(all) == .uint32 and mlx.mlx_array_ndim(all) == 1) {
        try mlx.check(mlx.mlx_reshape(&out, all, &[_]c_int{@intCast(ids.len)}, 1, verdictStream(self, self.s)));
        return out;
    }
    // On the stream that made the logits: MLX's would wait for the head here, ahead of the verdict built on them.
    try mlx.check(mlx.mlx_reshape(&out, all, &[_]c_int{ 1, @intCast(ids.len), @intCast(m.cfg.vocab) }, 3, verdictStream(self, self.s)));
    return out;
}

/// The stream a round's verdict is taken on: the engine's while decode runs there, so the masked argmax rides the
/// verify's own passes and its read is the round's one wait.
pub fn verdictStream(self: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
    _ = dsv41_state.modelOf(self) orelse return s;
    return mlx.engine.stream();
}

/// Keeps the first `accepted + 1` rows of the open verify chunk.
pub fn dsv41FinishImpl(self: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
    const m = dsv41_state.modelOf(self) orelse return error.Dsv41NoDspark;
    ProjectionBudget.trimIfPending();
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
        _ = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, self.s);
        mlx.engine.phase(4);
        defer mlx.engine.phase(0);
        if (m.plans != null)
            try dsv41_plan.runFinishVerify(m, accepted)
        else
            try dsv41_forward.finishVerify(m, accepted);
    }
    ctx.cache.step = (try dsv41_model.ensureState(m)).n;
}

const dsv41_plan = @import("dsv41_kld_aux_call.zig");
const dsv41_macro = @import("dsv41_forward_call.zig");

fn reqIdOf(req: ?*dsv41_model.Request) u64 {
    return if (req) |r| @intFromPtr(r) else 0;
}

fn syncReqStateIfNeeded(m: *dsv41_model.Model, req: ?*dsv41_model.Request, goal: usize) !void {
    const st = if (req) |r| &(r.state orelse return) else &(m.dec_state orelse return);
    if (!st.tp_sync_needed or st.n == 0) return;
    try leadRestoreState(m, req, st, @max(goal, st.reach));
    st.tp_sync_needed = false;
}

fn wireWordCount(comptime T: type) comptime_int {
    comptime {
        std.debug.assert(@sizeOf(T) % @sizeOf(u32) == 0);
        std.debug.assert(@alignOf(T) <= @alignOf(u32));
    }
    return @divExact(@sizeOf(T), @sizeOf(u32));
}

fn writeWireFrame(comptime T: type, dst: []u32, frame: T) void {
    const words = wireWordCount(T);
    const bytes = std.mem.asBytes(&frame);
    @memcpy(std.mem.sliceAsBytes(dst[0..words]), bytes);
}

fn readWireFrame(comptime T: type, src: []const u32) !T {
    const words = wireWordCount(T);
    if (src.len < words) return error.Dsv41InvalidTpPayload;
    return std.mem.bytesToValue(T, std.mem.sliceAsBytes(src[0..words])[0..@sizeOf(T)]);
}

const RestoreStateFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    total_lo: u32,
    total_hi: u32,

    const words = wireWordCount(@This());

    fn init(req_id: u64, total_bytes: u64) RestoreStateFrame {
        return .{
            .rid_lo = @truncate(req_id),
            .rid_hi = @truncate(req_id >> 32),
            .total_lo = @truncate(total_bytes),
            .total_hi = @truncate(total_bytes >> 32),
        };
    }

    fn rid(self: RestoreStateFrame) u64 {
        return @as(u64, self.rid_lo) | (@as(u64, self.rid_hi) << 32);
    }

    fn totalBytes(self: RestoreStateFrame) u64 {
        return @as(u64, self.total_lo) | (@as(u64, self.total_hi) << 32);
    }
};

const ForwardFlags = packed struct(u32) {
    reset_needed: bool = false,
    lazy_logits: bool = false,
    holds_point: bool = false,
    want_logprobs: bool = false,
    greedy_head: bool = false,
    use_suppress: bool = false,
    _pad: u26 = 0,
};

const ForwardFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    goal: u32,
    ahead_min_rows: u32,
    n_ids: u32,
    n_ahead: u32,
    flags: ForwardFlags,

    const words = wireWordCount(@This());

    fn init(req_id: u64, goal: usize, ahead_min_rows: usize, n_ids: usize, n_ahead: usize, flags: ForwardFlags) ForwardFrame {
        return .{
            .rid_lo = @truncate(req_id),
            .rid_hi = @truncate(req_id >> 32),
            .goal = @intCast(goal),
            .ahead_min_rows = @intCast(ahead_min_rows),
            .n_ids = @intCast(n_ids),
            .n_ahead = @intCast(n_ahead),
            .flags = flags,
        };
    }

    fn rid(self: ForwardFrame) u64 {
        return @as(u64, self.rid_lo) | (@as(u64, self.rid_hi) << 32);
    }
};

const ForwardRowsHeader = extern struct {
    count: u32,
    lazy_head: u32,
    views_mode: u32,

    const words = wireWordCount(@This());

    fn init(count: usize, lazy_head: bool, views_mode: bool) ForwardRowsHeader {
        return .{
            .count = @intCast(count),
            .lazy_head = @intFromBool(lazy_head),
            .views_mode = @intFromBool(views_mode),
        };
    }
};

const DraftBatchEntryFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    t1: u32,
    width: u32,
    flags: u32,
    strength_bits: u32,
    profile_idx: u32,

    const words = wireWordCount(@This());

    fn rid(self: DraftBatchEntryFrame) u64 {
        return @as(u64, self.rid_lo) | (@as(u64, self.rid_hi) << 32);
    }
};

const FinishGroupEntryFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    accepted: u32,

    const words = wireWordCount(@This());

    fn init(req_id: u64, accepted: usize) FinishGroupEntryFrame {
        return .{
            .rid_lo = @truncate(req_id),
            .rid_hi = @truncate(req_id >> 32),
            .accepted = @intCast(accepted),
        };
    }

    fn rid(self: FinishGroupEntryFrame) u64 {
        return @as(u64, self.rid_lo) | (@as(u64, self.rid_hi) << 32);
    }
};

comptime {
    std.debug.assert(@sizeOf(RestoreStateFrame) == 4 * @sizeOf(u32));
    std.debug.assert(@sizeOf(ForwardFlags) == @sizeOf(u32));
    std.debug.assert(@sizeOf(ForwardFrame) == 7 * @sizeOf(u32));
    std.debug.assert(@sizeOf(ForwardRowsHeader) == 3 * @sizeOf(u32));
    std.debug.assert(@sizeOf(DraftBatchEntryFrame) == 7 * @sizeOf(u32));
    std.debug.assert(@sizeOf(FinishGroupEntryFrame) == 3 * @sizeOf(u32));
}

fn leadRestoreState(m: *dsv41_model.Model, req: ?*dsv41_model.Request, st: *const dsv41_store.State, goal: usize) !void {
    if (req) |r| r.tp_led = true;
    const rid = reqIdOf(req);
    const bytes = try dsv41_snapshot.packRestoredState(m.gpa, m, st);
    defer m.gpa.free(bytes);
    const total_u64: u64 = bytes.len;
    const hist = st.hist.items;
    const step = ablation.tpStepPayload(if (req) |r| r.ablation else null);
    const meta_words: usize = RestoreStateFrame.words + @as(usize, @intFromBool(step.flags != 0));
    const body = try m.gpa.alloc(u32, meta_words + hist.len);
    defer m.gpa.free(body);
    writeWireFrame(RestoreStateFrame, body, RestoreStateFrame.init(rid, total_u64));
    if (step.flags != 0) body[RestoreStateFrame.words] = step.profile_idx;
    @memcpy(body[meta_words..], hist);
    try tp.lead(.restore_state, .{
        .pos = @intCast(st.n),
        .rows = @intCast(hist.len),
        .arg = @intCast(@min(goal, std.math.maxInt(u32))),
        .flags = step.flags,
        .strength_bits = step.strength_bits,
    }, body);
    try tp.bcastBytes(bytes);
}

const ablation = @import("../ablation.zig");

fn activeFromStep(m: *const dsv41_model.Model, flags: u32, bits: u32, idx: u32) !?ablation.Active {
    if (flags & @import("../tp/rpc_types.zig").Header.flag_ablate == 0) return null;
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
    const meta_words: usize = ForwardFrame.words + @as(usize, @intFromBool(step.flags != 0));
    const total = meta_words + ids.len + ahead.len + vis_words;
    var stack_buf: [64]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| gpa.free(h);
    const body = if (total <= stack_buf.len) stack_buf[0..total] else blk: {
        const h = try gpa.alloc(u32, total);
        heap_buf = h;
        break :blk h;
    };
    writeWireFrame(ForwardFrame, body, ForwardFrame.init(rid, goal, ahead_min_rows, ids.len, ahead.len, .{
        .reset_needed = reset_needed,
        .lazy_logits = lazy_logits,
        .holds_point = holds_point,
        .want_logprobs = want_logprobs,
        .greedy_head = greedy_head,
        .use_suppress = use_suppress,
    }));
    if (step.flags != 0) body[ForwardFrame.words] = step.profile_idx;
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
    var total_words: usize = ForwardRowsHeader.words;
    for (segs) |sg| total_words += Row.header_words + sg.ids.len;
    const body = try gpa.alloc(u32, total_words);
    defer gpa.free(body);
    writeWireFrame(ForwardRowsHeader, body, ForwardRowsHeader.init(segs.len, lazy_head, views_mode));
    var at: usize = ForwardRowsHeader.words;
    for (segs) |sg| {
        sg.request.tp_led = true;
        const rid: u64 = @intFromPtr(sg.request);
        at += Row.encode(body[at..], rid, sg.ids, sg.request.ablation);
    }
    try tp.lead(.forward_rows, .{ .rows = @intCast(segs.len) }, body);
}

const draft_batch_entry_words: usize = DraftBatchEntryFrame.words;
/// `.verify` header flags: bit 0 = `greedy_head`, bit 1 = `use_suppress`, bits 8..15 = `verify_mask_exact_rows` (0 = off).
const VerifyFlagsPacked = packed struct(u32) {
    greedy_head: bool = false,
    use_suppress: bool = false,
    _reserved: u6 = 0,
    verify_mask_exact_rows: u8 = 0,
    _pad: u16 = 0,
};

comptime {
    std.debug.assert(@sizeOf(VerifyFlagsPacked) == @sizeOf(u32));
}

pub const VerifyWireFlags = struct {
    greedy_head: bool = false,
    use_suppress: bool = false,
    verify_mask_exact_rows: usize = 0,
};

pub fn normalizeVerifyMask(rows: usize, exact_rows: usize) usize {
    return if (exact_rows >= 1 and exact_rows < rows and rows <= dsv41_config.ring_slack) exact_rows else 0;
}

pub fn encodeVerifyFlags(greedy_head: bool, use_suppress: bool, verify_mask_exact_rows: usize) u32 {
    const mask_byte: u8 = if (verify_mask_exact_rows <= dsv41_config.ring_slack and verify_mask_exact_rows <= std.math.maxInt(u8))
        @intCast(verify_mask_exact_rows)
    else
        0;
    return @bitCast(VerifyFlagsPacked{
        .greedy_head = greedy_head,
        .use_suppress = use_suppress,
        .verify_mask_exact_rows = mask_byte,
    });
}

pub fn decodeVerifyFlags(flags: u32) VerifyWireFlags {
    const packed_flags: VerifyFlagsPacked = @bitCast(flags);
    return .{
        .greedy_head = packed_flags.greedy_head,
        .use_suppress = packed_flags.use_suppress,
        .verify_mask_exact_rows = packed_flags.verify_mask_exact_rows,
    };
}

/// `.draft` header bit (above `tp.Header.flag_*` bits 0..3): full-vocab Markov heads (allGatherVocab, no packed argmax).
const draft_flag_full_heads: u32 = 1 << 4;

fn encodeDraftWire(req: ?*dsv41_model.Request, t1: u32, limit: ?u32, full_heads: bool) struct { hdr: tp.Header, body: [2]u32, len: usize } {
    const rid = reqIdOf(req);
    const step = ablation.tpStepPayload(if (req) |r| r.ablation else null);
    const full_flag: u32 = if (full_heads) draft_flag_full_heads else 0;
    return .{
        .hdr = .{
            .pos = @truncate(rid),
            .arg = @truncate(rid >> 32),
            .rows = limit orelse 0,
            .flags = @as(u32, @intFromBool(limit != null)) | step.flags | full_flag,
            .strength_bits = step.strength_bits,
        },
        .body = .{ t1, step.profile_idx },
        .len = if (step.flags != 0) 2 else 1,
    };
}

fn decodeDraftWire(m: *const dsv41_model.Model, hdr: tp.Header, payload: []const u32) !struct { rid: u64, limit: ?u32, full_heads: bool, t1: u32, active: ?ablation.Active } {
    const min_words: usize = if (hdr.hasAblate()) 2 else 1;
    if (payload.len < min_words) return error.Dsv41InvalidTpPayload;
    const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
    const active = try activeFromStep(m, hdr.flags, hdr.strength_bits, if (hdr.hasAblate()) payload[1] else 0);
    if (rid == 0 and active != null) return error.Dsv41InvalidTpPayload;
    return .{
        .rid = rid,
        .limit = if ((hdr.flags & 1) != 0) hdr.rows else null,
        .full_heads = (hdr.flags & draft_flag_full_heads) != 0,
        .t1 = payload[0],
        .active = active,
    };
}

fn encodeDraftBatchEntry(dst: []u32, rid: u64, t1: u32, width: u32, active: ?ablation.Active) void {
    const step = ablation.tpStepPayload(active);
    writeWireFrame(DraftBatchEntryFrame, dst, .{
        .rid_lo = @truncate(rid),
        .rid_hi = @truncate(rid >> 32),
        .t1 = t1,
        .width = width,
        .flags = step.flags,
        .strength_bits = step.strength_bits,
        .profile_idx = step.profile_idx,
    });
}

fn decodeDraftBatchEntry(m: *const dsv41_model.Model, src: []const u32) !struct { rid: u64, t1: u32, width: u32, active: ?ablation.Active } {
    const frame = try readWireFrame(DraftBatchEntryFrame, src);
    return .{
        .rid = frame.rid(),
        .t1 = frame.t1,
        .width = frame.width,
        .active = try activeFromStep(m, frame.flags, frame.strength_bits, frame.profile_idx),
    };
}

fn decodeRestoreStateWire(m: *const dsv41_model.Model, hdr: tp.Header, payload: []const u32) !struct { rid: u64, total_bytes: usize, hist: []const u32, active: ?ablation.Active } {
    const meta_words: usize = RestoreStateFrame.words + @as(usize, @intFromBool(hdr.hasAblate()));
    if (payload.len < meta_words) return error.Dsv41InvalidTpPayload;
    const frame = try readWireFrame(RestoreStateFrame, payload);
    const rid = frame.rid();
    const total_u64 = frame.totalBytes();
    const hist_len: usize = hdr.rows;
    if (payload.len - meta_words < hist_len) return error.Dsv41InvalidTpPayload;
    const active = try activeFromStep(m, hdr.flags, hdr.strength_bits, if (hdr.hasAblate()) payload[RestoreStateFrame.words] else 0);
    if (rid == 0 and active != null) return error.Dsv41InvalidTpPayload;
    return .{
        .rid = rid,
        .total_bytes = @intCast(total_u64),
        .hist = payload[meta_words..][0..hist_len],
        .active = active,
    };
}

fn leadDraftBatch(gpa: std.mem.Allocator, reqs: []const *dsv41_model.Request, t1s: []const u32, widths: []const u32, planned: bool) !void {
    const body = try gpa.alloc(u32, 1 + reqs.len * draft_batch_entry_words);
    defer gpa.free(body);
    body[0] = @intCast(reqs.len);
    var at: usize = 1;
    for (reqs, t1s, widths) |r, t1, w| {
        r.tp_led = true;
        encodeDraftBatchEntry(body[at..], @intFromPtr(r), t1, w, r.ablation);
        at += draft_batch_entry_words;
    }
    try tp.lead(.draft_batch, .{ .rows = @intCast(reqs.len), .flags = @intFromBool(planned) }, body);
}

fn leadFinishGroup(gpa: std.mem.Allocator, reqs: []const *dsv41_model.Request, accepteds: []const usize, planned: bool) !void {
    const body = try gpa.alloc(u32, 1 + reqs.len * FinishGroupEntryFrame.words);
    defer gpa.free(body);
    body[0] = @intCast(reqs.len);
    var at: usize = 1;
    for (reqs, accepteds) |r, acc| {
        r.tp_led = true;
        writeWireFrame(FinishGroupEntryFrame, body[at..], FinishGroupEntryFrame.init(@intFromPtr(r), acc));
        at += FinishGroupEntryFrame.words;
    }
    try tp.lead(.finish_group, .{ .rows = @intCast(reqs.len), .flags = @intFromBool(planned) }, body);
}

pub fn followerMedia(m: *dsv41_model.Model, bytes: []const u8, rows: usize, dt: mlx.mlx_dtype) !mlx.mlx_array {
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

pub fn resolveFollowerReq(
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
    const was_suppressed = tp.leadSuppressed();
    tp.setSuppressLead(true);
    defer tp.setSuppressLead(was_suppressed);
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
                if (m.kv_offload) |rt| rt.resetAllSlots();
                dsv41_state.stateOf(self).?.reset();
                try self.resetTrunk();
            },
            .prefill => {
                const meta_words: usize = ForwardFrame.words + @as(usize, @intFromBool(hdr.hasAblate()));
                if (payload.len < meta_words) return error.Dsv41InvalidTpPayload;
                const frame = try readWireFrame(ForwardFrame, payload);
                const rid = frame.rid();
                const goal: usize = frame.goal;
                const ahead_min_rows: usize = frame.ahead_min_rows;
                const n_ids: usize = frame.n_ids;
                const n_ahead: usize = frame.n_ahead;
                if (payload.len - meta_words < n_ids or payload.len - meta_words - n_ids < n_ahead) return error.Dsv41InvalidTpPayload;
                const reset_needed = frame.flags.reset_needed;
                const lazy_logits = frame.flags.lazy_logits;
                const holds_point = frame.flags.holds_point;
                const want_logprobs = frame.flags.want_logprobs;
                const greedy_head = frame.flags.greedy_head;
                const use_suppress = frame.flags.use_suppress;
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
                const active = try activeFromStep(m, hdr.flags, hdr.strength_bits, if (hdr.hasAblate()) payload[ForwardFrame.words] else 0);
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
                dsv41_state.ctxOf(&ctx).request = req;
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
                if (active != null) mlx.engine.trim();
            },
            .draft => {
                const dw = try decodeDraftWire(m, hdr, payload);
                const req = try resolveFollowerReq(gpa, m, &req_map, dw.rid);
                if (req) |r| r.ablation = dw.active;
                var fake_cache = self.cache;
                var ctx = self.defaultCtx();
                ctx.cache = &fake_cache;
                dsv41_state.ctxOf(&ctx).request = req;
                var dr = try dsv41DraftMeasuredHeads(self, &ctx, dw.t1, if (dw.full_heads) .full else .conf, dw.limit, null);
                dr.deinit();
                if (dw.active != null) mlx.engine.trim();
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
                dsv41_state.ctxOf(&ctx).request = req;
                const vf = decodeVerifyFlags(hdr.flags);
                ctx.argmax_only = vf.greedy_head;
                ctx.allow_suppress = vf.use_suppress;
                const prev_verify_mask = m.verify_mask_exact_rows;
                m.verify_mask_exact_rows = normalizeVerifyMask(hdr.rows, vf.verify_mask_exact_rows);
                defer m.verify_mask_exact_rows = prev_verify_mask;
                {
                    const out = try dsv41VerifyImpl(self, &ctx, payload[0..hdr.rows]);
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_array_eval(out));
                }
                if (req != null and req.?.ablation != null) mlx.engine.trim();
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
                dsv41_state.ctxOf(&ctx).request = req;
                try dsv41FinishImpl(self, &ctx, hdr.prev_accepted);
                if (req != null and req.?.ablation != null) mlx.engine.trim();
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
                    _ = dsv41_model.ownBegin(m);
                    defer dsv41_model.ownEnd(m, self.s);
                    dsv41_forward.abortVerifyReq(m, req);
                }
            },
            .finish_group => {
                if (payload.len < 1) return error.Dsv41InvalidTpPayload;
                const count: usize = payload[0];
                if (count > dsv41_store.max_joined_slots or count > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
                if (payload.len < 1 + count * FinishGroupEntryFrame.words) return error.Dsv41InvalidTpPayload;
                var reqs_buf: [dsv41_store.max_joined_slots]*dsv41_model.Request = undefined;
                var acc_buf: [dsv41_store.max_joined_slots]usize = undefined;
                var at: usize = 1;
                for (0..count) |i| {
                    const entry = try readWireFrame(FinishGroupEntryFrame, payload[at..]);
                    reqs_buf[i] = (try resolveFollowerReq(gpa, m, &req_map, entry.rid())) orelse return error.Dsv41NoRequest;
                    acc_buf[i] = entry.accepted;
                    at += FinishGroupEntryFrame.words;
                }
                try dsv41FinishGroupVerify(self, reqs_buf[0..count], acc_buf[0..count], hdr.flags != 0);
                for (reqs_buf[0..count]) |r| if (r.ablation != null) {
                    mlx.engine.trim();
                    break;
                };
            },
            .forward_rows => {
                const fr = try readWireFrame(ForwardRowsHeader, payload);
                const count: usize = fr.count;
                if (count > dsv41_store.max_joined_slots or count > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
                const lazy_head = fr.lazy_head != 0;
                const views_mode = fr.views_mode != 0;
                var segs_buf: [dsv41_store.max_joined_slots]dsv41_forward.Seg = undefined;
                var has_ablation = false;
                var at: usize = ForwardRowsHeader.words;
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
                    var views: [dsv41_store.max_joined_slots]mlx.mlx_array = undefined;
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
                if (has_ablation) mlx.engine.trim();
            },
            .draft_batch => {
                if (payload.len < 1) return error.Dsv41InvalidTpPayload;
                const count: usize = payload[0];
                if (count > dsv41_store.max_joined_slots or count > dsv41_store.joinedSlotsCap()) return error.Dsv41RowsWidth;
                if (payload.len - 1 != count * draft_batch_entry_words) return error.Dsv41InvalidTpPayload;
                var reqs_buf: [dsv41_store.max_joined_slots]*dsv41_model.Request = undefined;
                var t1s_buf: [dsv41_store.max_joined_slots]u32 = undefined;
                var widths_buf: [dsv41_store.max_joined_slots]u32 = undefined;
                var drafts_buf: [dsv41_store.max_joined_slots]dsv41_forward.Draft = undefined;
                var has_ablation = false;
                var at: usize = 1;
                for (0..count) |i| {
                    const entry = try decodeDraftBatchEntry(m, payload[at..]);
                    const req = (try resolveFollowerReq(gpa, m, &req_map, entry.rid)) orelse return error.Dsv41NoRequest;
                    req.ablation = entry.active;
                    if (entry.active != null) has_ablation = true;
                    reqs_buf[i] = req;
                    t1s_buf[i] = entry.t1;
                    widths_buf[i] = entry.width;
                    at += draft_batch_entry_words;
                }
                try dsv41DraftBatch(self, reqs_buf[0..count], t1s_buf[0..count], widths_buf[0..count], drafts_buf[0..count], hdr.flags != 0);
                for (drafts_buf[0..count]) |*d| d.deinit();
                if (has_ablation) mlx.engine.trim();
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
                const rw = try decodeRestoreStateWire(m, hdr, payload);
                const buf = try gpa.alloc(u8, rw.total_bytes);
                defer gpa.free(buf);
                try tp.bcastBytes(buf);
                const req = try resolveFollowerReq(gpa, m, &req_map, rw.rid);
                if (req) |r| r.ablation = rw.active;
                const scope = try dsv41_model.enterForward(m, req);
                defer scope.endForward();
                try dsv41_snapshot.unpackRestoredState(m, hdr.pos, hdr.arg, rw.hist, buf);
            },
        }
    }
}

test "a non-STQ DeepSeek pack names an ssd_prefetch it ignores, from the flag or the file" {
    var config = ModelConfig{};
    try std.testing.expect(prefetchIgnoredLine(&config) == null);
    config.overrides.ssd_prefetch = .{ .pct = 30 };
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "model-settings.json ssd_prefetch is ignored") != null);
    config.overrides.ssd_prefetch = .auto;
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "model-settings.json ssd_prefetch is ignored") != null);
    config.ssd_prefetch = .{ .pct = 50 };
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "--ssd-prefetch (percent or auto) is ignored") != null);
    config.ssd_prefetch = .auto;
    try std.testing.expect(std.mem.indexOf(u8, prefetchIgnoredLine(&config).?, "--ssd-prefetch (percent or auto) is ignored") != null);
}

test "dsv41 warm: a manifest stands in for the engine's sampled verdict and wide chunks" {
    const full = warmAfter(.all);
    try std.testing.expect(full.sampled_verdict and full.wide);
    const from_manifest = warmAfter(.mlx);
    try std.testing.expect(!from_manifest.sampled_verdict and !from_manifest.wide);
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
    const saved_size = tp.shared().size;
    const saved_rank = tp.shared().rank;
    const saved_sup = tp.shared().suppress_lead;
    defer {
        tp.shared().size = saved_size;
        tp.shared().rank = saved_rank;
        tp.shared().suppress_lead = saved_sup;
    }
    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.shared().suppress_lead = false;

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
    dsv41_state.ctxOf(&ctx).request = &req;

    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    dsv41_state.of(&xfm).model = &model;

    // 1. beginVerifyReq fails (too wide) BEFORE leadBeginGroup: must return Dsv41VerifyTooWide
    //    and must not mark req.tp_led or open a verify snapshot.
    try expectError(error.Dsv41VerifyTooWide, dsv41BeginGroupVerify(&xfm, &ctx, dsv41_config.ring_slack + 1));
    try t.expect(!req.tp_led);
    try t.expect(req.state.?.verify == null);

    // 2. When a verify snapshot is already open, Dsv41VerifyOpen returns BEFORE leadBeginGroup
    //    and preserves the existing snapshot (lead-failure rollback is covered deterministically
    //    by src/tp/rpc.zig's Wire test without relying on global tp dry-plan state).
    req.tp_led = false;
    try dsv41_forward.beginVerifyReq(&model, &req, 2);
    try expectError(error.Dsv41VerifyOpen, dsv41BeginGroupVerify(&xfm, &ctx, 2));
    try t.expect(!req.tp_led);
    try t.expect(req.state.?.verify != null);
}

test "dsv41 follow wire decode: M-30 rejects corrupt op and media_dtype without @enumFromInt UB" {
    const t = std.testing;
    // Unknown or out-of-range media_dtype values fail with structured Dsv41InvalidTpPayload.
    for ([_]u32{ 0, 1, 7, 99, 0x8000_0000, std.math.maxInt(u32) }) |bad| {
        try expectError(error.Dsv41InvalidTpPayload, decodeMediaDtype(bad));
    }
    const bf = try decodeMediaDtype(@intCast(@backingInt(mlx.mlx_dtype.bfloat16)));
    try t.expectEqual(mlx.mlx_dtype.bfloat16, bf.dt);
    try t.expectEqual(@as(usize, 2), bf.elem_bytes);
    const f32_dt = try decodeMediaDtype(@intCast(@backingInt(mlx.mlx_dtype.float32)));
    try t.expectEqual(mlx.mlx_dtype.float32, f32_dt.dt);
    try t.expectEqual(@as(usize, 4), f32_dt.elem_bytes);

    // Unknown op tags fail with SushiTpInvalidOp.
    const bad_hdr: tp.Header = .{ .op = 0xDEAD_BEEF };
    try expectError(error.SushiTpInvalidOp, bad_hdr.decodeOp());
}

test "dsv41 loop mode refuses directional ablation while allowing plain requests" {
    var lp: dsv41_model.Loop = undefined;
    var m: dsv41_model.Model = undefined;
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
    try expectError(error.Dsv41AblationUnsupportedLoop, dsv41_model.enterForward(&m, &ablated));
    try expectError(error.Dsv41AblationUnsupportedLoop, ProjectionBudget.one(&m, &ablated, 1));
    try expectError(error.Dsv41AblationUnsupportedLoop, ProjectionBudget.group(&m, &.{ &plain, &ablated }, &.{ 1, 1 }));
}

test "dsv41_serving sampledDraws refuses zero rows" {
    try expectError(error.SpecDecodeUnsupported, sampledDraws(.{}, .{ .ctx = null }, 0, .{ .ctx = null }));
}

test "dsv41_bill: Cooler static-bill defaults to 8192 chunk, steps down 8192->4096->2048->1024->512, and honors explicit max" {
    const t = std.testing;
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const bills_policy = @import("../billing/policy.zig");
    const bills_server_state = @import("../runtime_state.zig");
    const settings_resolve = @import("../settings_resolve.zig");
    const saved_launch = settings_resolve.shared().launch;
    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    defer {
        settings_resolve.shared().launch = saved_launch;
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
    }
    settings_resolve.shared().launch = .{};
    bills_server_state.shared().server_config.max_context_size = 0;

    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_resident = true };
    cfg.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    cfg.max_position_embeddings = 1_048_576;
    cfg.overrides.ctx = 16_384;

    var buf: [256]u8 = undefined;
    const bounds = switch (bills_ledger.prefillChunkBounds(&buf, &cfg)) {
        .bounds => |b| b,
        .refused => return error.TestUnexpectedResult,
    };
    try t.expectEqual(@as(u32, 512), bounds.min);
    try t.expectEqual(@as(u32, 8192), bounds.max);
    try t.expect(!bounds.max_given);

    // Explicit --prefill-chunk-max caps prefillChunkBounds without widening past the user's bound.
    settings_resolve.shared().launch.prefill_chunk_max = 2048;
    const capped = switch (bills_ledger.prefillChunkBounds(&buf, &cfg)) {
        .bounds => |b| b,
        .refused => return error.TestUnexpectedResult,
    };
    try t.expectEqual(@as(u32, 2048), capped.max);
    try t.expect(capped.max_given);
    settings_resolve.shared().launch.prefill_chunk_max = null;

    // Monotonic step-down 8192 -> 4096 -> 2048 -> 1024 -> 512 -> refused as room tightens.
    const MockArena = struct {
        pub fn of(_: @This(), chunk: u32) !u64 {
            return (256 << 20) + @as(u64, chunk) * (1 << 20);
        }
    };
    const kv = bills_policy.defaultKvBits(&cfg);
    const ctx: u64 = 16_384;
    for ([_]u32{ 8192, 4096, 2048, 1024, 512 }) |rung| {
        const room = (try (MockArena{}).of(rung)) + dsv41_bill.ledgerTerms(&cfg, kv, rung).?.at(ctx);
        const pick = try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room, .arena = MockArena{} });
        try t.expectEqual(rung, pick.chunk);
    }
    const min_room = (try (MockArena{}).of(512)) + dsv41_bill.ledgerTerms(&cfg, kv, 512).?.at(ctx);
    const refused = try bills_ledger.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = min_room - 1, .arena = MockArena{} });
    try t.expect(refused == .refused);

    // recordReach / planReach cover two 8192-row chunks even when manual ctx is narrow.
    cfg.overrides.ctx = 1024;
    try t.expect(bills_ledger.planReach(&cfg) >= 2 * 8192 + 128);
    try t.expect(bills_ledger.recordReach(&cfg) >= 2 * 8192 + 128);

    // CED interior checkpoint stride hook activates encoder-only tailUnread on interior 8192-row chunks.
    try t.expectEqual(@as(?usize, 32768), dsv41_bill.cedCaptureStride(&cfg));
    try t.expect(tailUnread(dsv41_config.ofPtr(&cfg).?.window, 8192, 8192, false));
    try t.expect(!tailUnread(dsv41_config.ofPtr(&cfg).?.window, 8192, 8192, true));
}

test "dsv41 microbatch: tpMicrobatchEnabledWith and microbatchSplit alignment" {
    const t = std.testing;
    try t.expect(dsv41_model.tpMicrobatchEnabledWith(null));
    try t.expect(dsv41_model.tpMicrobatchEnabledWith(""));
    try t.expect(dsv41_model.tpMicrobatchEnabledWith("1"));
    try t.expect(dsv41_model.tpMicrobatchEnabledWith("true"));
    try t.expect(!dsv41_model.tpMicrobatchEnabledWith("0"));
    try t.expect(!dsv41_model.tpMicrobatchEnabledWith("off"));
    try t.expect(!dsv41_model.tpMicrobatchEnabledWith("FALSE"));

    const saved_force = dsv41_model.forceTpMicrobatchForTestPtr().*;
    const saved_min = dsv41_model.tpMicrobatchMinRowsForTestPtr().*;
    const saved_sp = dsv41_model.tpSpSimForTestPtr().*;
    defer {
        dsv41_model.forceTpMicrobatchForTestPtr().* = saved_force;
        dsv41_model.tpMicrobatchMinRowsForTestPtr().* = saved_min;
        dsv41_model.tpSpSimForTestPtr().* = saved_sp;
    }

    var m: dsv41_model.Model = undefined;
    m.cfg = try dsv41_config.parseText(dsv41_config.release_config);
    m.ced_split = m.cfg.cedSplit();
    m.loop = null;
    m.tap = null;
    m.trace = null;
    m.profile = null;
    m.experts = .{ .resident = &.{} };
    m.borrowable_pools = false;

    // TP1 without test force returns null.
    dsv41_model.forceTpMicrobatchForTestPtr().* = false;
    dsv41_model.tpMicrobatchMinRowsForTestPtr().* = null;
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));

    // TP active (via test seam): aligns to 16, ratio=2, and SPAN=256 when L >= 512.
    dsv41_model.forceTpMicrobatchForTestPtr().* = true;
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 1, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 16, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 1024, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, 1024), dsv41_model.microbatchSplit(&m, 2048, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, 2048), dsv41_model.microbatchSplit(&m, 4096, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, 4096), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, 1280), dsv41_model.microbatchSplit(&m, 3000, dsv41_weights.SPAN, 20));
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 19));

    // Non-power-of-2 TP shard sizes also align `half` so sharded Engram/indexer splits stay exact.
    {
        const prev_sim = dsv41_model.tpSpSimForTestPtr().*;
        defer dsv41_model.tpSpSimForTestPtr().* = prev_sim;
        dsv41_model.tpSpSimForTestPtr().* = 3;
        const h3 = dsv41_model.microbatchSplit(&m, 2064, dsv41_weights.SPAN, 20) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 0), h3 % 3);
        try t.expectEqual(@as(usize, 0), h3 % 16);
        try t.expectEqual(@as(usize, 0), (2064 - h3) % 3);
    }

    // Off-ledger backend (`static_ledger == null`, e.g. --ds41-mlx-engine): even when both ranks
    // start with equal resident plans, one rank may borrow a decoder layer (`all_resident = false`)
    // under local headroom pressure while its peer stays resident (`all_resident = true`).
    // `borrowable_pools` forces whole chunks on BOTH ranks so collectives never diverge.
    {
        const sc_mod = @import("dsv41_scope.zig");
        const MockBorrow = struct {
            resident: bool,
            fn apply(_: *anyopaque, _: *sc_mod.Scope, _: usize, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: ?dsv41_weights.SharedOp) anyerror!mlx.mlx_array {
                unreachable;
            }
            fn lease(_: *anyopaque, _: *sc_mod.Scope, _: usize, _: mlx.mlx_array) anyerror!dsv41_weights.Experts.Lease {
                unreachable;
            }
            fn release(_: *anyopaque) void {}
            fn allResident(ctx: *anyopaque) callconv(.c) bool {
                return @as(*const @This(), @ptrCast(@alignCast(ctx))).resident;
            }
        };
        var rank0_state: MockBorrow = .{ .resident = true };
        var rank1_state: MockBorrow = .{ .resident = false };

        // Scope mirrors `forwardDsv41With`'s `defer` restore: an off-ledger pre-ledger forward
        // (e.g. `SUSHI_DECODE_FWD_UBENCH=1`) restores `borrowable_pools` on exit so subsequent
        // ledger planning and planned 2,048+ row forwards still take the split schedule.
        {
            const prev_bp = m.borrowable_pools;
            defer m.borrowable_pools = prev_bp;
            m.borrowable_pools = true;
            m.experts = .{ .hook = .{
                .ctx = &rank0_state,
                .apply = MockBorrow.apply,
                .lease = MockBorrow.lease,
                .release = MockBorrow.release,
                .all_resident = MockBorrow.allResident,
            } };
            try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));
            m.experts = .{ .hook = .{
                .ctx = &rank1_state,
                .apply = MockBorrow.apply,
                .lease = MockBorrow.lease,
                .release = MockBorrow.release,
                .all_resident = MockBorrow.allResident,
            } };
            try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));
        }
        try t.expect(!m.borrowable_pools);
        m.experts = .{ .hook = .{
            .ctx = &rank0_state,
            .apply = MockBorrow.apply,
            .lease = MockBorrow.lease,
            .release = MockBorrow.release,
            .all_resident = MockBorrow.allResident,
        } };
        try t.expectEqual(@as(?usize, 1024), dsv41_model.microbatchSplit(&m, 2048, dsv41_weights.SPAN, 20));
        try t.expectEqual(@as(?usize, 4096), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));
        m.experts = .{ .resident = &.{} };
    }

    // Loop mode gates off microbatching.
    var lp: dsv41_model.Loop = undefined;
    m.loop = &lp;
    try t.expectEqual(@as(?usize, null), dsv41_model.microbatchSplit(&m, 8192, dsv41_weights.SPAN, 20));
}

test "dsv41 microbatch: 2-microbatch encoder pass matches unsplit output and KV state (win, comp, idx_k)" {
    const t = std.testing;
    const sc_mod = @import("dsv41_scope.zig");
    try mlx.requireGpu();

    const s = mlx.gpuStream();
    const gpa = t.allocator;
    const ci = sc_mod.ci;

    var cfg: dsv41_config.Config = .{
        .vocab = 64,
        .dim = 64,
        .layers = 4,
        .heads = 4,
        .head_dim = 64,
        .rope_dim = 16,
        .q_lora = 32,
        .o_lora = 32,
        .o_groups = 2,
        .window = 16,
        .eps = 1e-6,
        .max_pos = 512,
        .experts = 4,
        .top_k = 2,
        .moe_inter = 32,
        .swiglu_limit = 7.0,
        .route_scale = 1.0,
        .norm_topk = true,
        .index_heads = 2,
        .index_head_dim = 32,
        .index_topk = 8,
        .hc_mult = 2,
        .hc_iters = 2,
        .hc_eps = 1e-6,
    };
    cfg.ratios[0] = 2;
    cfg.ratios[1] = 2;
    cfg.ratios[2] = 1;
    cfg.ratios[3] = 1;
    cfg.kv_sources = (@as(u64, 1) << 0) | (@as(u64, 1) << 2);
    cfg.index_sources = (@as(u64, 1) << 0) | (@as(u64, 1) << 2);
    try t.expectEqual(@as(?usize, 2), cfg.cedSplit());

    const Fill = struct {
        prng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0x5eed_d541),

        fn putF32(self: *@This(), map: *Weights, name: []const u8, shape: []const c_int, scale: f32, bias: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try map.allocator.alloc(f32, n);
            defer map.allocator.free(buf);
            const rand = self.prng.random();
            for (buf) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale + bias;
            const arr = try mlx.newData(buf.ptr, shape, .float32);
            errdefer _ = mlx.mlx_array_free(arr);
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }

        fn putFp4Bank(self: *@This(), map: *Weights, wname: []const u8, sname: []const u8, rows: usize, cols: usize) !void {
            const wbuf = try map.allocator.alloc(i8, rows * (cols / 2));
            defer map.allocator.free(wbuf);
            const sbuf = try map.allocator.alloc(u8, rows * (cols / 32));
            defer map.allocator.free(sbuf);
            const rand = self.prng.random();
            for (wbuf) |*v| v.* = @bitCast(rand.int(u8));
            @memset(sbuf, 123);
            const warr = try mlx.newData(wbuf.ptr, &.{ ci(rows), ci(cols / 2) }, .int8);
            errdefer _ = mlx.mlx_array_free(warr);
            try map.map.put(try map.allocator.dupe(u8, wname), warr);
            const sarr = try mlx.newData(sbuf.ptr, &.{ ci(rows), ci(cols / 32) }, .uint8);
            errdefer _ = mlx.mlx_array_free(sarr);
            try map.map.put(try map.allocator.dupe(u8, sname), sarr);
        }

        fn buildWeights(a: std.mem.Allocator, c: *const dsv41_config.Config) !Weights {
            var weights = Weights.init(a);
            errdefer weights.deinit();
            var fill: @This() = .{};
            try fill.putF32(&weights, "embed.weight", &.{ ci(c.vocab), ci(c.dim) }, 0.2, 0.0);
            try fill.putF32(&weights, "head.weight", &.{ ci(c.vocab), ci(c.dim) }, 0.1, 0.0);
            try fill.putF32(&weights, "norm.weight", &.{ci(c.dim)}, 0.1, 1.0);

            const mix: usize = (2 + c.hc_mult) * c.hc_mult;
            var name_buf: dsv41_weights.NameBuf = undefined;
            var name_buf2: dsv41_weights.NameBuf = undefined;
            for (0..c.layers) |li| {
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn_norm.weight", .{li}), &.{ci(c.dim)}, 0.1, 1.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn_norm.weight", .{li}), &.{ci(c.dim)}, 0.1, 1.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.q_norm.weight", .{li}), &.{ci(c.q_lora)}, 0.1, 1.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.kv_norm.weight", .{li}), &.{ci(c.head_dim)}, 0.1, 1.0);
                for ([_][]const u8{ "attn", "ffn" }) |which| {
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.hc_{s}_fn", .{ li, which }), &.{ ci(mix), ci(c.hc_mult * c.dim) }, 0.05, 0.0);
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.hc_{s}_scale", .{ li, which }), &.{3}, 0.05, 0.1);
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.hc_{s}_base", .{ li, which }), &.{ci(mix)}, 0.05, 0.0);
                }
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.wq_a.weight", .{li}), &.{ ci(c.q_lora), ci(c.dim) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.wq_b.weight", .{li}), &.{ ci(c.heads * c.head_dim), ci(c.q_lora) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.wkv.weight", .{li}), &.{ ci(c.head_dim), ci(c.dim) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.wo_a.weight", .{li}), &.{ ci(c.o_groups * c.o_lora), ci((c.heads / c.o_groups) * c.head_dim) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.wo_b.weight", .{li}), &.{ ci(c.dim), ci(c.o_groups * c.o_lora) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.attn_sink", .{li}), &.{ci(c.heads)}, 0.2, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.gate.weight", .{li}), &.{ ci(c.experts), ci(c.dim) }, 0.1, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.gate.bias", .{li}), &.{ci(c.experts)}, 0.05, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.shared_experts.w1.weight", .{li}), &.{ ci(c.moe_inter), ci(c.dim) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.shared_experts.w3.weight", .{li}), &.{ ci(c.moe_inter), ci(c.dim) }, 0.08, 0.0);
                try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.shared_experts.w2.weight", .{li}), &.{ ci(c.dim), ci(c.moe_inter) }, 0.08, 0.0);
                for (0..c.experts) |e| {
                    try fill.putFp4Bank(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.experts.{d}.w1.weight", .{ li, e }), try dsv41_weights.key(&name_buf2, "layers.{d}.ffn.experts.{d}.w1.scale", .{ li, e }), c.moe_inter, c.dim);
                    try fill.putFp4Bank(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.experts.{d}.w3.weight", .{ li, e }), try dsv41_weights.key(&name_buf2, "layers.{d}.ffn.experts.{d}.w3.scale", .{ li, e }), c.moe_inter, c.dim);
                    try fill.putFp4Bank(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.ffn.experts.{d}.w2.weight", .{ li, e }), try dsv41_weights.key(&name_buf2, "layers.{d}.ffn.experts.{d}.w2.scale", .{ li, e }), c.dim, c.moe_inter);
                }
                if (c.isKvSource(li)) {
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.compressor.wkv.weight", .{li}), &.{ ci(c.head_dim), ci(c.dim) }, 0.08, 0.0);
                    if (c.ratios[li] > 1) {
                        try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.compressor.wgate.weight", .{li}), &.{ ci(c.head_dim), ci(c.dim) }, 0.08, 0.0);
                    }
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.compressor.norm.weight", .{li}), &.{ci(c.head_dim)}, 0.1, 1.0);
                }
                if (c.isIndexSource(li)) {
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.indexer.wq_b.weight", .{li}), &.{ ci(c.index_heads * c.index_head_dim), ci(c.q_lora) }, 0.08, 0.0);
                    try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.indexer.weights_proj.weight", .{li}), &.{ ci(c.index_heads), ci(c.dim) }, 0.08, 0.0);
                    if (c.isKvSource(li)) {
                        try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.indexer.wk.weight", .{li}), &.{ ci(c.index_head_dim), ci(c.head_dim) }, 0.08, 0.0);
                        try fill.putF32(&weights, try dsv41_weights.key(&name_buf, "layers.{d}.attn.indexer.k_norm.weight", .{li}), &.{ci(c.index_head_dim)}, 0.1, 1.0);
                    }
                }
            }
            return weights;
        }
    };

    const saved_force = dsv41_model.forceTpMicrobatchForTestPtr().*;
    const saved_min = dsv41_model.tpMicrobatchMinRowsForTestPtr().*;
    const saved_sp = dsv41_model.tpSpSimForTestPtr().*;
    defer {
        dsv41_model.forceTpMicrobatchForTestPtr().* = saved_force;
        dsv41_model.tpMicrobatchMinRowsForTestPtr().* = saved_min;
        dsv41_model.tpSpSimForTestPtr().* = saved_sp;
    }

    // Chunk 1 runs encoder-only `extendState` (48 tokens), chunk 2 runs full `extendSpan` (64 tokens)
    // so both `extendState` and `runLayers` microbatch paths are verified against unsplit execution
    // on both MLX (f32) and Cooler engine (bf16, exercising cross-layer PendB carry-over).
    var ids1: [48]u32 = undefined;
    for (&ids1, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % cfg.vocab);
    var ids2: [64]u32 = undefined;
    for (&ids2, 0..) |*v, i| v.* = @intCast((i * 11 + 5) % cfg.vocab);

    const Snapshot = struct {
        logits: []f32,
        win0: []f32,
        win1: []f32,
        comp0: []f32,
        idx0: []f32,
        comp2: []f32,
        idx2: []f32,

        fn deinit(self: @This(), a: std.mem.Allocator) void {
            a.free(self.logits);
            a.free(self.win0);
            a.free(self.win1);
            a.free(self.comp0);
            a.free(self.idx0);
            a.free(self.comp2);
            a.free(self.idx2);
        }
    };

    // `sp`: simulate row-sharded index picks across that many ranks in one process.
    const Arm = struct { mb: bool, span: usize = 16, sp: ?usize = null, ablation: ?@import("../ablation.zig").Active = null };
    const runTwoChunks = struct {
        fn run(mod: *dsv41_model.Model, a: std.mem.Allocator, c1: []const u32, c2: []const u32, arm: Arm) !Snapshot {
            dsv41_model.forceTpMicrobatchForTestPtr().* = arm.mb;
            dsv41_model.tpMicrobatchMinRowsForTestPtr().* = if (arm.mb) 48 else null;
            dsv41_model.tpSpSimForTestPtr().* = arm.sp;
            dsv41_model.resetState(mod);
            (try dsv41_model.ensureState(mod)).ablation = arm.ablation;
            try dsv41_forward.extendState(mod, c1, arm.span, null, &.{});
            const l2 = try dsv41_model.extendSpan(mod, c2, .last, arm.span);
            defer _ = mlx.mlx_array_free(l2);

            const st = &mod.dec_state.?;
            var sc = mod.scope();
            defer sc.deinit();
            const logits = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(l2, .float32)));
            errdefer a.free(logits);
            const win0 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[0].win.read(&sc, st.n - mod.cfg.window, st.n), .float32)));
            errdefer a.free(win0);
            const win1 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[1].win.read(&sc, st.n - mod.cfg.window, st.n), .float32)));
            errdefer a.free(win1);
            const comp0 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[0].comp.?.rows(&sc, st.layers[0].comp.?.used), .float32)));
            errdefer a.free(comp0);
            const idx0 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[0].idx_k.?.rows(&sc, st.layers[0].idx_k.?.used), .float32)));
            errdefer a.free(idx0);
            const comp2 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[2].comp.?.rows(&sc, st.layers[2].comp.?.used), .float32)));
            errdefer a.free(comp2);
            const idx2 = try a.dupe(f32, try sc_mod.hostF32(try sc.astype(try st.layers[2].idx_k.?.rows(&sc, st.layers[2].idx_k.?.used), .float32)));
            return .{ .logits = logits, .win0 = win0, .win1 = win1, .comp0 = comp0, .idx0 = idx0, .comp2 = comp2, .idx2 = idx2 };
        }
    }.run;

    const expectClose = struct {
        fn check(a_slice: []const f32, b_slice: []const f32, tol: f32) !void {
            try t.expectEqual(a_slice.len, b_slice.len);
            var worst: f32 = 0;
            for (a_slice, b_slice) |av, bv| {
                worst = @max(worst, @abs(av - bv));
            }
            try t.expect(worst <= tol);
        }
    }.check;

    const expectSame = struct {
        fn check(ref: Snapshot, got: Snapshot, tol: f32) !void {
            try expectClose(ref.logits, got.logits, tol);
            try expectClose(ref.win0, got.win0, tol);
            try expectClose(ref.win1, got.win1, tol);
            try expectClose(ref.comp0, got.comp0, tol);
            try expectClose(ref.idx0, got.idx0, tol);
            try expectClose(ref.comp2, got.comp2, tol);
            try expectClose(ref.idx2, got.idx2, tol);
        }
    }.check;

    var ids1_sp: [192]u32 = undefined;
    for (&ids1_sp, 0..) |*v, i| v.* = @intCast((i * 13 + 1) % cfg.vocab);
    var ids2_sp: [256]u32 = undefined;
    for (&ids2_sp, 0..) |*v, i| v.* = @intCast((i * 5 + 9) % cfg.vocab);
    var ids1_sp4: [128]u32 = undefined;
    for (&ids1_sp4, 0..) |*v, i| v.* = @intCast((i * 3 + 7) % cfg.vocab);
    var ids2_sp4: [384]u32 = undefined;
    for (&ids2_sp4, 0..) |*v, i| v.* = @intCast((i * 17 + 2) % cfg.vocab);

    const Mode = struct { sync_layers: bool, act: mlx.mlx_dtype, tol: f32 };
    for ([_]Mode{
        .{ .sync_layers = true, .act = .float32, .tol = 1e-5 },
        .{ .sync_layers = false, .act = .bfloat16, .tol = 5e-3 },
    }) |mode| {
        var weights = try Fill.buildWeights(gpa, &cfg);
        defer weights.deinit();
        const m = try dsv41_model.init(gpa, cfg, &weights, "", s, .{ .act = mode.act, .qat = false, .experts = true, .dspark = false });
        defer m.deinit();
        m.sync_layers = mode.sync_layers;

        const ref = try runTwoChunks(m, gpa, &ids1, &ids2, .{ .mb = false });
        defer ref.deinit(gpa);
        const got = try runTwoChunks(m, gpa, &ids1, &ids2, .{ .mb = true });
        defer got.deinit(gpa);
        try expectSame(ref, got, mode.tol);

        // Row-sharded indexer over 2 ranks on 64-row index spans, under a scalar ablation.
        var dir: [64]f32 = undefined;
        for (&dir, 0..) |*v, i| v.* = if (i == 3) 0.6 else if (i == 17) 0.8 else 0;
        const ablate: @import("../ablation.zig").Active = .{ .direction = &dir, .strength = 0.5, .profile_idx = 0, .hash = 1 };
        const sp_ref = try runTwoChunks(m, gpa, &ids1_sp, &ids2_sp, .{ .mb = false, .span = 64, .ablation = ablate });
        defer sp_ref.deinit(gpa);
        const sp_got = try runTwoChunks(m, gpa, &ids1_sp, &ids2_sp, .{ .mb = true, .span = 64, .sp = 2, .ablation = ablate });
        defer sp_got.deinit(gpa);
        try expectSame(sp_ref, sp_got, mode.tol);

        // Four ranks: 16-row shards of each 64-row index span.
        const sp4_ref = try runTwoChunks(m, gpa, &ids1_sp4, &ids2_sp4, .{ .mb = false, .span = 64, .ablation = ablate });
        defer sp4_ref.deinit(gpa);
        const sp4_got = try runTwoChunks(m, gpa, &ids1_sp4, &ids2_sp4, .{ .mb = true, .span = 64, .sp = 4, .ablation = ablate });
        defer sp4_got.deinit(gpa);
        try expectSame(sp4_ref, sp4_got, mode.tol);
    }

    // Exercise Cooler engine (`defer_expand = true`, cross-layer `microAttnWithPend`) with poison,
    // odd/unaligned `L - half` (`L = 50`, `L = 65` where `half = 32` and `L - half = 18 / 33`!), and fault-injection unwinds.
    {
        const was_poison = mlx.engine.poison.bytePtr().*;
        mlx.engine.poison.bytePtr().* = 0xFF;
        defer mlx.engine.poison.bytePtr().* = was_poison;
        const es = mlx.engine.stream();
        const host = mlx.engine.enter(es);
        defer host.end();

        var weights = try Fill.buildWeights(gpa, &cfg);
        defer weights.deinit();
        const m = try dsv41_model.init(gpa, cfg, &weights, "", es, .{ .act = .bfloat16, .qat = false, .experts = true, .dspark = false });
        defer m.deinit();
        m.sync_layers = false; // enables `defer_expand = true` -> `microAttnWithPend`

        // Odd/unaligned L - half: L1=50 (half=16? no, half=16 fails <=16, wait: L1=50 with min_rows=50 -> step=16, half=16 fails! L1=66 -> half=32, L-half=34; L2=65 -> half=32, L-half=33!)
        var ids_odd1: [66]u32 = undefined;
        for (&ids_odd1, 0..) |*v, i| v.* = @intCast((i * 7 + 1) % cfg.vocab);
        var ids_odd2: [65]u32 = undefined;
        for (&ids_odd2, 0..) |*v, i| v.* = @intCast((i * 11 + 3) % cfg.vocab);
        try t.expectEqual(@as(?usize, 32), blk: {
            dsv41_model.forceTpMicrobatchForTestPtr().* = true;
            dsv41_model.tpMicrobatchMinRowsForTestPtr().* = 48;
            dsv41_model.tpSpSimForTestPtr().* = null;
            break :blk dsv41_model.microbatchSplit(m, ids_odd2.len, 16, 2);
        });

        const ref_eng = try runTwoChunks(m, gpa, &ids_odd1, &ids_odd2, .{ .mb = false, .span = 16 });
        defer ref_eng.deinit(gpa);
        const got_eng = try runTwoChunks(m, gpa, &ids_odd1, &ids_odd2, .{ .mb = true, .span = 16 });
        defer got_eng.deinit(gpa);
        try expectSame(ref_eng, got_eng, 5e-3);

        // Fault injection mid-encoder during `runEncoderMicrobatch` with `defer_expand = true` (unwinding live pend_a/pend_b/fa/fb).
        dsv41_model.forceTpMicrobatchForTestPtr().* = true;
        dsv41_model.tpMicrobatchMinRowsForTestPtr().* = 48;
        dsv41_model.tpSpSimForTestPtr().* = null;
        var faults_hit: usize = 0;
        for ([_]u64{ 1, 5, 15, 30, 60, 100, 150 }) |k| {
            dsv41_model.resetState(m);
            const live_before = mlx.engine.stats().pool_asked;
            mlx.fault.arm(k);
            const res = dsv41_forward.extendState(m, &ids_odd1, 16, null, &.{});
            const fired = mlx.fault.didFire();
            mlx.fault.disarm();
            var ebuf: [256]u8 = undefined;
            _ = mlx.takeError(&ebuf);
            if (res) |_| {
                try t.expect(!fired);
            } else |_| {
                try t.expect(fired);
                faults_hit += 1;
            }
            dsv41_model.resetState(m);
            try t.expectEqual(live_before, mlx.engine.stats().pool_asked);
        }
        try t.expect(faults_hit > 0);
    }
}

test "dsv41 serving: warmJoinedEngramEarly gates on pool/cache and warms RowCache for full and trimmed draft rows" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // Build a tiny 2-module Engram hash + Table 0 safetensors file (FP8 codes + e8m0 scales) on disk.
    const head_dim: u32 = 64;
    const sdim: u32 = head_dim / 32;
    const n_rows: u64 = 16;
    const e_cfg: dsv41_config.Engram = .{
        .n = 1,
        .layers = .{ 1, 0, 0, 0 },
        .hash_ids = .{ 1, 0, 0, 0 },
        .rows = .{ 11, 0, 0, 0 },
        .max_ngram = 2,
        .vocab_size = 5,
        .heads = 1,
        .head_dim = head_dim,
        .pad_id = 0,
        .compressed_vocab = 16,
    };
    // Find exact prime bucket sum for vocab_size = 5, max_ngram = 2, heads = 1 -> first prime >= 5 is 5.
    var geom = e_cfg;
    geom.rows[0] = 5;
    const hash = try dsv41_engram.Hash.init(geom, 0);
    _ = n_rows;

    const w_bytes: usize = @intCast(geom.rows[0] * head_dim);
    const s_bytes: usize = @intCast(geom.rows[0] * sdim);
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{
        geom.rows[0], head_dim, w_bytes, geom.rows[0], sdim, w_bytes, w_bytes + s_bytes,
    });
    const raw_file = try t.allocator.alloc(u8, 8 + hdr.len + w_bytes + s_bytes);
    defer t.allocator.free(raw_file);
    std.mem.writeInt(u64, raw_file[0..8], hdr.len, .little);
    @memcpy(raw_file[8 .. 8 + hdr.len], hdr);
    @memset(raw_file[8 + hdr.len ..][0..w_bytes], 0x38);
    @memset(raw_file[8 + hdr.len + w_bytes ..][0..s_bytes], 127);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw_file });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var table = try dsv41_engram.openTable(t.allocator, dir, 1, geom.rows[0], head_dim);
    defer table.close();
    var row_cache = try dsv41_engram.RowCache.init(t.allocator, 64, head_dim, sdim);
    defer row_cache.deinit();
    table.cache = &row_cache;

    var pool = try dsv41_engram.ReadPool.create(t.allocator);
    defer pool.destroy();

    var token_map = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const dummy_stq: dsv41_weights.Stq = undefined;
    var engram_layers = [_]dsv41_weights.EngramLayer{.{
        .layer = 1,
        .wkv = .{ .w = .{ .ctx = null }, .stq = dummy_stq },
        .qk = .{ .ctx = null },
        .table = table,
    }};

    var m: dsv41_model.Model = undefined;
    m.gpa = t.allocator;
    m.cfg = .{
        .layers = 2,
        .dim = 64,
        .vocab = 8,
        .engram = geom,
    };
    m.engrams = &engram_layers;
    m.hash = hash;
    m.token_map = &token_map;
    m.engram_pool = null;
    m.engram_prefetch_ids = &.{};
    defer t.allocator.free(m.engram_prefetch_ids);
    m.decode_engram_ahead = true;
    m.tap = null;
    m.profile = null;

    var st0: dsv41_store.State = undefined;
    st0.hist = .empty;
    defer st0.hist.deinit(t.allocator);
    try st0.hist.append(t.allocator, 1);
    var req0: dsv41_model.Request = .{ .state = st0 };

    var st1: dsv41_store.State = undefined;
    st1.hist = .empty;
    defer st1.hist.deinit(t.allocator);
    try st1.hist.append(t.allocator, 2);
    var req1: dsv41_model.Request = .{ .state = st1 };

    const reqs = [_]*const dsv41_model.Request{ &req0, &req1 };
    const t0 = [_]u32{ 3, 4, 5 };
    const t1 = [_]u32{ 6, 7 };
    const slices = [_][]const u32{ &t0, &t1 };

    // 1. Gated off when engram_pool == null.
    try t.expect(warmJoinedEngramEarly(&m, &reqs, &slices) == null);

    // 2. Launches async prefetch when engram_pool != null and RowCache misses; populates cache for full & trimmed widths.
    m.engram_pool = pool;
    const pf = warmJoinedEngramEarly(&m, &reqs, &slices).?;
    {
        const raw = try pf.take(0, 0, 0);
        raw.deinit(t.allocator);
    }
    pf.finish();

    // Expected hashed rows for both full drafted slices and a trimmed prefix must now hit RowCache.
    var want_rows: [5]u32 = undefined;
    hash.rows(req0.state.?.hist.items, &t0, want_rows[0..3]);
    hash.rows(req1.state.?.hist.items, &t1, want_rows[3..5]);
    try t.expect(row_cache.hasAll(&want_rows));
    try t.expect(row_cache.hasAll(want_rows[0..2])); // trimmed prefix of req0

    // 3. All rows already cached -> returns null immediately (zero redundant I/O).
    try t.expect(warmJoinedEngramEarly(&m, &reqs, &slices) == null);
}

test "dsv41VerifyImpl: multi-row sharded greedy verify respects suppress_mask, warms 0 late PSOs, and enforces leader/follower lockstep" {
    const t = std.testing;
    const core = @import("../tensor/core.zig");
    try mlx.requireGpu();

    const saved_size = tp.shared().size;
    const saved_rank = tp.shared().rank;
    const saved_sup = tp.shared().suppress_lead;
    defer {
        tp.shared().size = saved_size;
        tp.shared().rank = saved_rank;
        tp.shared().suppress_lead = saved_sup;
    }
    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.shared().suppress_lead = true;

    const es = mlx.engine.stream();
    const V: usize = 256;
    const loc_v: usize = 128;
    const D: usize = 16;

    var emb_arr: mlx.mlx_array = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb_arr);
    var head_arr: mlx.mlx_array = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head_arr);
    var norm_arr: mlx.mlx_array = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm_arr);
    {
        const h = mlx.engine.enter(es);
        defer h.end();
        // Distinct row embeddings for tokens 0, 1, 2 so each verify row picks a distinct, deterministic argmax.
        var emb_data = try t.allocator.alloc(f32, V * D);
        defer t.allocator.free(emb_data);
        @memset(emb_data, 0);
        emb_data[0 * D + 0] = 1.0; // token 0 -> dim 0
        emb_data[1 * D + 1] = 1.0; // token 1 -> dim 1
        emb_data[2 * D + 2] = 1.0; // token 2 -> dim 2
        emb_arr = try mlx.newData(emb_data.ptr, &[_]c_int{ @intCast(V), @intCast(D) }, .float32);

        // Local head shard [loc_v=128, D=16]:
        // - dim 0: token 17 highest (5.0), token 23 second (3.0)
        // - dim 1: token 41 highest (6.0), token 42 second (4.0)
        // - dim 2: token 99 highest (7.0), token 100 second (4.5)
        var head_data = try t.allocator.alloc(f32, loc_v * D);
        defer t.allocator.free(head_data);
        @memset(head_data, 0);
        head_data[17 * D + 0] = 5.0;
        head_data[23 * D + 0] = 3.0;
        head_data[41 * D + 1] = 6.0;
        head_data[42 * D + 1] = 4.0;
        head_data[99 * D + 2] = 7.0;
        head_data[100 * D + 2] = 4.5;
        head_arr = try mlx.newData(head_data.ptr, &[_]c_int{ @intCast(loc_v), @intCast(D) }, .float32);

        const norm_data: [D]f32 = @splat(1.0);
        norm_arr = try mlx.newData(&norm_data, &[_]c_int{@intCast(D)}, .float32);
    }

    const model = try t.allocator.create(dsv41_model.Model);
    model.* = .{
        .gpa = t.allocator,
        .s = es,
        .cfg = .{
            .layers = 0,
            .window = 8,
            .n_mtp = 0,
            .dim = D,
            .hc_mult = 4,
            .vocab = V,
            .max_pos = 64,
            .eps = 1e-6,
        },
        .serves_rows = false,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = emb_arr },
        .head = .{ .w = head_arr },
        .norm = norm_arr,
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
        .head_plan = try tp.SlicePlan.initWithVocab(0, 2, 2, 256, V),
        .vocab_lo = 0,
        .vocab_hi = loc_v,
        .logits_rows = 8,
    };
    defer model.deinit();

    // 1. warmOwnGreedyHead (also invoked by warmKernelsFor) precompiles all three greedy-head PSOs
    //    (dsv41_local_argmax_fast, dsv41_local_argmax_masked, dsv41_global_pick_u32) before seal.
    //    First warm the 0-layer trunk/head PSOs with a non-greedy verify, then verify warmOwnGreedyHead
    //    eliminates all late PSO compiles on both unmasked and masked sharded greedy verify.
    try dsv41_warm.warmOwnGreedyHead(model);

    var xfm = @import("../test_support.zig").testTrunk("");
    xfm.s = es;
    xfm.expert_stream = null;
    xfm.suppress_mask = null;
    dsv41_state.of(&xfm).model = model;

    var kv_cache = try trunk_mod.KVCache.init(t.allocator, 0);
    defer kv_cache.deinit();
    var moe_off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &kv_cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
        .argmax_only = true,
        .allow_suppress = true,
    };

    const verify_ids = [_]u32{ 0, 1, 2 };

    // 2. Unmasked multi-row sharded greedy verify returns [3] uint32 = {17, 41, 99}.
    {
        xfm.suppress_mask = null;
        const picks = try dsv41VerifyImpl(&xfm, &ctx, &verify_ids);
        defer _ = mlx.mlx_array_free(picks);
        try mlx.check(mlx.mlx_array_eval(picks));
        try t.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(picks));
        try t.expectEqual(@as(usize, 1), mlx.mlx_array_ndim(picks));
        try t.expectEqual(@as(usize, 3), mlx.mlx_array_size(picks));
        const got = mlx.mlx_array_data_uint32(picks) orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(u32, &.{ 17, 41, 99 }, got[0..3]);
        try dsv41FinishImpl(&xfm, &ctx, 0);
        kv_cache.step = model.dec_state.?.n;
    }

    // Seal after trunk/embed/head warmed: masked greedy verify (which has NOT run yet) must compile 0
    // new PSOs because warmOwnGreedyHead already warmed dsv41_local_argmax_masked!
    const pso_before_masked = core.testPtrs().pipelines.*;
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);

    // 3. Masked multi-row sharded greedy verify suppressing {17, 99} returns {23, 41, 100} with 0 late PSOs.
    {
        var mask_buf: [V]bool = @splat(false);
        mask_buf[17] = true;
        mask_buf[99] = true;
        const mask_sh = [_]c_int{@intCast(V)};
        const full_mask = mlx.mlx_array_new_data(&mask_buf, &mask_sh, 1, .bool_);
        defer _ = mlx.mlx_array_free(full_mask);
        xfm.suppress_mask = full_mask;

        const picks = try dsv41VerifyImpl(&xfm, &ctx, &verify_ids);
        defer _ = mlx.mlx_array_free(picks);
        try mlx.check(mlx.mlx_array_eval(picks));
        try t.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(picks));
        try t.expectEqual(@as(usize, 3), mlx.mlx_array_size(picks));
        try t.expectEqual(pso_before_masked, core.testPtrs().pipelines.*);
        const got = mlx.mlx_array_data_uint32(picks) orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(u32, &.{ 23, 41, 100 }, got[0..3]);
        try dsv41FinishImpl(&xfm, &ctx, 0);
        kv_cache.step = model.dec_state.?.n;
    }

    // 4. Undersized suppress_mask on leader: resolveGreedyHead falls back to greedy_head=false
    //    (preventing silent unmasked bypass and keeping leader/follower lockstep on allGatherVocab).
    const tiny_data = [_]bool{true};
    const tiny_sh = [_]c_int{1};
    const tiny_mask = mlx.mlx_array_new_data(&tiny_data, &tiny_sh, 1, .bool_);
    defer _ = mlx.mlx_array_free(tiny_mask);
    {
        xfm.suppress_mask = tiny_mask;
        const gh = try resolveGreedyHead(&xfm, model, &ctx);
        try t.expect(!gh.greedy_head);
        try t.expect(!gh.use_suppress);
    }

    // 5. TP follower (rank=1, size=2) with argmax_only=true & allow_suppress=true fails loudly with
    //    Dsv41InvalidTpPayload when suppress_mask is missing or undersized instead of running unmasked.
    {
        tp.shared().rank = 1;
        defer tp.shared().rank = 0;
        xfm.suppress_mask = null;
        try expectError(error.Dsv41InvalidTpPayload, dsv41VerifyImpl(&xfm, &ctx, &verify_ids));
        xfm.suppress_mask = tiny_mask;
        try expectError(error.Dsv41InvalidTpPayload, dsv41VerifyImpl(&xfm, &ctx, &verify_ids));
    }
}

test "dsv41 model: warmDraftEngram uses draft_engram_warm, enforces guards, skips draftBatch n_reqs == 1, and cleans up on error" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const head_dim: u32 = 64;
    const sdim: u32 = head_dim / 32;
    const geom: dsv41_config.Engram = .{
        .n = 1,
        .layers = .{ 1, 0, 0, 0 },
        .hash_ids = .{ 1, 0, 0, 0 },
        .rows = .{ 17, 0, 0, 0 },
        .max_ngram = 2,
        .vocab_size = 16,
        .heads = 1,
        .head_dim = head_dim,
        .pad_id = 0,
        .compressed_vocab = 16,
    };
    const hash = try dsv41_engram.Hash.init(geom, 0);

    const w_bytes: usize = @intCast(geom.rows[0] * head_dim);
    const s_bytes: usize = @intCast(geom.rows[0] * sdim);
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{
        geom.rows[0], head_dim, w_bytes, geom.rows[0], sdim, w_bytes, w_bytes + s_bytes,
    });
    const raw_file = try t.allocator.alloc(u8, 8 + hdr.len + w_bytes + s_bytes);
    defer t.allocator.free(raw_file);
    std.mem.writeInt(u64, raw_file[0..8], hdr.len, .little);
    @memcpy(raw_file[8 .. 8 + hdr.len], hdr);
    @memset(raw_file[8 + hdr.len ..][0..w_bytes], 0x38);
    @memset(raw_file[8 + hdr.len + w_bytes ..][0..s_bytes], 127);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw_file });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var table = try dsv41_engram.openTable(t.allocator, dir, 1, geom.rows[0], head_dim);
    defer table.close();
    var row_cache = try dsv41_engram.RowCache.init(t.allocator, 64, head_dim, sdim);
    defer row_cache.deinit();
    table.cache = &row_cache;

    var pool = try dsv41_engram.ReadPool.create(t.allocator);
    defer pool.destroy();

    var token_map: [16]u32 = undefined;
    for (&token_map, 0..) |*v, i| v.* = @intCast(i);
    const dummy_stq: dsv41_weights.Stq = undefined;
    var engram_layers = [_]dsv41_weights.EngramLayer{.{
        .layer = 1,
        .wkv = .{ .w = .{ .ctx = null }, .stq = dummy_stq },
        .qk = .{ .ctx = null },
        .table = table,
    }};

    const none: mlx.mlx_array = .{ .ctx = null };
    const emb_vals: [16 * 64]f32 = @splat(0);
    const emb_w = try mlx.newData(&emb_vals, &.{ 16, 64 }, .float32);
    defer _ = mlx.mlx_array_free(emb_w);
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = mlx.engine.stream(),
        .cfg = .{
            .layers = 2,
            .dim = 64,
            .vocab = 16,
            .hc_mult = 4,
            .engram = geom,
            .dspark = .{ .block = 2, .noise_id = 0 },
        },
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = none },
        .layers = &.{},
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .engrams = &engram_layers,
        .hash = hash,
        .token_map = &token_map,
        .engram_pool = null,
        .decode_engram_ahead = true,
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = none,
            .markov_embed = none,
            .markov_head = none,
            .conf = none,
            .banks = &.{},
            .stq = &.{},
        },
    };
    defer {
        m.dropAhead();
        _ = mlx.mlx_stream_free(m.s);
    }

    var st0: dsv41_store.State = .{ .gpa = t.allocator, .layers = &.{}, .n = 1 };
    defer st0.deinit();
    try st0.hist.append(t.allocator, 1);

    // 1. Guards: engram_pool == null, decode_engram_ahead == false, wkv.stq == null, hs.n_layers == 0 / mismatch, tap/profile != null.
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null and m.engram_ahead == null);

    m.engram_pool = pool;
    m.decode_engram_ahead = false;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    m.decode_engram_ahead = true;

    engram_layers[0].wkv.stq = null;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    engram_layers[0].wkv.stq = dummy_stq;

    m.hash.?.n_layers = 0;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    m.hash.?.n_layers = 2;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    m.hash.?.n_layers = 1;

    var dummy_profile: dsv41_weights.Profile = undefined;
    m.profile = &dummy_profile;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    m.profile = null;

    const dummy_tap: dsv41_model.Tap = undefined;
    m.tap = dummy_tap;
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);
    m.tap = null;

    // 2. Cache miss: stores prefetch in `m.draft_engram_warm` (NOT `m.engram_ahead`), and `prefetchEngram`
    //    for a multi-token verify pass does NOT cancel or clear `m.draft_engram_warm` before Layer 0.
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm != null);
    try t.expect(m.engram_ahead == null);
    {
        var pass_rows: [2]u32 = undefined;
        hash.rows(st0.hist.items, &.{ 3, 4 }, &pass_rows);
        var pass: dsv41_model.Pass = .{
            .st = &st0,
            .ids = &.{ 3, 4 },
            .p0 = st0.n,
            .span = dsv41_weights.SPAN,
            .rows = &pass_rows,
            .x = none,
            .cpre = none,
            .sh = try dsv41_weights.Shared.init(t.allocator, 1),
        };
        defer pass.sh.deinit(t.allocator);
        try dsv41_model.prefetchEngram(&m, &pass);
        defer if (pass.engram_pf) |pf| pf.finish();
        try t.expect(m.draft_engram_warm != null);
        if (pass.engram_pf) |pf| {
            const raw = try pf.take(st0.n, 0, 0);
            raw.deinit(t.allocator);
        }
    }
    m.dropDraftEngramWarm();
    try t.expect(m.draft_engram_warm == null);

    var tok3_row: [1]u32 = undefined;
    hash.rows(st0.hist.items, &.{3}, &tok3_row);
    try t.expect(row_cache.hasAll(&tok3_row));

    // 3. Cache hit: already cached in RowCache -> zero redundant prefetch.
    dsv41_model.warmDraftEngram(&m, &st0, 3);
    try t.expect(m.draft_engram_warm == null);

    // 4. `draftPass` error unwind: bad ablation direction fails in `draftStart` AFTER `warmDraftEngram`,
    //    and `errdefer m.dropDraftEngramWarm()` cleans up `m.draft_engram_warm`.
    var req0: dsv41_model.Request = .{ .ablation = .{ .direction = &.{1}, .strength = 0.5, .profile_idx = 0, .hash = 1 } };
    defer req0.deinit();
    req0.state = .{ .gpa = t.allocator, .layers = &.{}, .n = 1 };
    try req0.state.?.hist.append(t.allocator, 1);
    {
        const scope = try dsv41_model.enterForward(&m, &req0);
        defer scope.endForward();
        try expectError(error.Dsv41ProjectionShape, dsv41_forward.draftMeasured(&m, 9, .none, 1, null));
    }
    try t.expect(m.draft_engram_warm == null);
    try t.expect(m.engram_ahead == null);

    // 5. `draftBatch` (`n_reqs == 1`): skips `warmDraftEngram` (leaves uncached token un-warmed and clears any prior warm).
    var fresh_cache = try dsv41_engram.RowCache.init(t.allocator, 64, head_dim, sdim);
    defer fresh_cache.deinit();
    engram_layers[0].table.cache = &fresh_cache;
    dsv41_model.warmDraftEngram(&m, &req0.state.?, 5);
    try t.expect(m.draft_engram_warm != null);
    var drafts: [1]dsv41_forward.Draft = undefined;
    try expectError(error.Dsv41ProjectionShape, dsv41_forward.draftBatch(&m, &.{&req0}, &.{11}, &.{1}, .none, &drafts));
    try t.expect(m.draft_engram_warm == null);
    try t.expect(m.engram_ahead == null);
    var tok11_row: [1]u32 = undefined;
    hash.rows(req0.state.?.hist.items, &.{11}, &tok11_row);
    try t.expect(!fresh_cache.hasAll(&tok11_row));
}

test "dsv41 serving: syncReqStateIfNeeded handles unbound dec_state and draft/draft_batch/restore_state propagate ablation" {
    const t = std.testing;
    try mlx.requireGpu();
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();

    const dir = [_]f32{ 0.6, 0.8, 0, 0 };
    var profiles = [_]ablation.Profile{.{
        .name = "p0",
        .direction = &dir,
        .hash = 0x1234_5678,
    }};
    var reg: ablation.Registry = .{
        .arena = .init(t.allocator),
        .profiles = &profiles,
        .key_digest = @splat(0),
    };
    defer reg.deinit();

    const none: mlx.mlx_array = .{ .ctx = null };
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = mlx.engine.stream(),
        .cfg = .{ .layers = 0, .dim = 4, .vocab = 16 },
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .layers = &.{},
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .profile_registry = &reg,
    };

    // 1. Unbound `m.dec_state` (`req == null`): `n == 0` stays untouched; `n > 0` syncs and clears `tp_sync_needed`.
    m.dec_state = .{ .gpa = t.allocator, .layers = &.{}, .n = 0, .tp_sync_needed = true };
    defer if (m.dec_state) |*st| st.deinit();
    try syncReqStateIfNeeded(&m, null, 0);
    try t.expect(m.dec_state.?.tp_sync_needed);

    m.dec_state.?.n = 3;
    try m.dec_state.?.hist.appendSlice(t.allocator, &.{ 1, 2, 3 });
    try syncReqStateIfNeeded(&m, null, 0);
    try t.expect(!m.dec_state.?.tp_sync_needed);

    // Bound `req` also syncs and marks `tp_led = true`.
    const active: ablation.Active = .{ .direction = &dir, .strength = 0.75, .profile_idx = 0, .hash = 0x1234_5678 };
    var req_a: dsv41_model.Request = .{ .ablation = active };
    defer req_a.deinit();
    req_a.state = .{ .gpa = t.allocator, .layers = &.{}, .n = 2, .tp_sync_needed = true };
    try syncReqStateIfNeeded(&m, &req_a, 0);
    try t.expect(!req_a.state.?.tp_sync_needed);
    try t.expect(req_a.tp_led);

    // 2. `.draft` wire encode/decode preserves `limit`, `full_heads`, and `flag_ablate` independently.
    var req_plain: dsv41_model.Request = .{};
    const w_plain = encodeDraftWire(&req_plain, 42, null, false);
    try t.expectEqual(@as(usize, 1), w_plain.len);
    const d_plain = try decodeDraftWire(&m, w_plain.hdr, w_plain.body[0..w_plain.len]);
    try t.expectEqual(@intFromPtr(&req_plain), d_plain.rid);
    try t.expectEqual(@as(?u32, null), d_plain.limit);
    try t.expect(!d_plain.full_heads);
    try t.expectEqual(@as(u32, 42), d_plain.t1);
    try t.expect(d_plain.active == null);

    const w_full_plain = encodeDraftWire(&req_plain, 43, 4, true);
    try t.expectEqual(@as(usize, 1), w_full_plain.len);
    try t.expect(!w_full_plain.hdr.hasAblate());
    const d_full_plain = try decodeDraftWire(&m, w_full_plain.hdr, w_full_plain.body[0..w_full_plain.len]);
    try t.expectEqual(@as(?u32, 4), d_full_plain.limit);
    try t.expect(d_full_plain.full_heads);
    try t.expectEqual(@as(u32, 43), d_full_plain.t1);
    try t.expect(d_full_plain.active == null);

    const w_abl_nolim = encodeDraftWire(&req_a, 77, null, false);
    try t.expectEqual(@as(usize, 2), w_abl_nolim.len);
    try t.expect(w_abl_nolim.hdr.hasAblate());
    try t.expectEqual(@as(u32, 0), w_abl_nolim.hdr.flags & 1);
    const d_abl_nolim = try decodeDraftWire(&m, w_abl_nolim.hdr, w_abl_nolim.body[0..w_abl_nolim.len]);
    try t.expectEqual(@as(?u32, null), d_abl_nolim.limit);
    try t.expect(!d_abl_nolim.full_heads);
    try t.expectEqual(@as(u32, 77), d_abl_nolim.t1);
    try t.expectApproxEqAbs(@as(f32, 0.75), d_abl_nolim.active.?.strength, 1e-6);
    try t.expectEqual(@as(u32, 0), d_abl_nolim.active.?.profile_idx);

    const w_abl_lim = encodeDraftWire(&req_a, 88, 5, true);
    const d_abl_lim = try decodeDraftWire(&m, w_abl_lim.hdr, w_abl_lim.body[0..w_abl_lim.len]);
    try t.expectEqual(@as(?u32, 5), d_abl_lim.limit);
    try t.expect(d_abl_lim.full_heads);
    try t.expectEqual(@as(u32, 88), d_abl_lim.t1);
    try t.expectEqual(@as(u32, 0), d_abl_lim.active.?.profile_idx);

    // Truncated ablated `.draft` and unbound ablated `.draft` are rejected.
    try expectError(error.Dsv41InvalidTpPayload, decodeDraftWire(&m, w_abl_nolim.hdr, w_abl_nolim.body[0..1]));
    var unbound_abl_hdr = w_abl_nolim.hdr;
    unbound_abl_hdr.pos = 0;
    unbound_abl_hdr.arg = 0;
    try expectError(error.Dsv41InvalidTpPayload, decodeDraftWire(&m, unbound_abl_hdr, w_abl_nolim.body[0..2]));

    // 3. `.draft_batch` entries preserve mixed plain/ablated requests and reject unknown profile indices.
    var batch_buf: [draft_batch_entry_words * 2]u32 = undefined;
    encodeDraftBatchEntry(batch_buf[0..draft_batch_entry_words], @intFromPtr(&req_plain), 10, 3, null);
    encodeDraftBatchEntry(batch_buf[draft_batch_entry_words..], @intFromPtr(&req_a), 20, 5, active);
    const e0 = try decodeDraftBatchEntry(&m, batch_buf[0..draft_batch_entry_words]);
    const e1 = try decodeDraftBatchEntry(&m, batch_buf[draft_batch_entry_words..]);
    try t.expectEqual(@as(u32, 10), e0.t1);
    try t.expectEqual(@as(u32, 3), e0.width);
    try t.expect(e0.active == null);
    try t.expectEqual(@as(u32, 20), e1.t1);
    try t.expectEqual(@as(u32, 5), e1.width);
    try t.expectApproxEqAbs(@as(f32, 0.75), e1.active.?.strength, 1e-6);
    var bad_entry = batch_buf[draft_batch_entry_words..].*;
    bad_entry[6] = 9;
    try expectError(error.AblationProfileUnknown, decodeDraftBatchEntry(&m, &bad_entry));

    // 4. `.restore_state` wire decode handles both plain (`meta=4`) and ablated (`meta=5`) payloads.
    const step = ablation.tpStepPayload(active);
    const rid_a: u64 = @intFromPtr(&req_a);
    const r_body = [_]u32{ @truncate(rid_a), @truncate(rid_a >> 32), 16, 0, step.profile_idx, 7, 8 };
    const r_hdr: tp.Header = .{ .pos = 2, .rows = 2, .arg = 64, .flags = step.flags, .strength_bits = step.strength_bits };
    const rw = try decodeRestoreStateWire(&m, r_hdr, &r_body);
    try t.expectEqual(rid_a, rw.rid);
    try t.expectEqual(@as(usize, 16), rw.total_bytes);
    try t.expectEqualSlices(u32, &.{ 7, 8 }, rw.hist);
    try t.expectApproxEqAbs(@as(f32, 0.75), rw.active.?.strength, 1e-6);
}

test "dsv41 TP wire frames preserve exact little-endian u32 word layout and reject truncation" {
    const t = std.testing;
    const rid: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const total: u64 = 0x0123_4567_89AB_CDEF;

    // RestoreStateFrame (4 words)
    var r_words: [RestoreStateFrame.words]u32 = undefined;
    writeWireFrame(RestoreStateFrame, &r_words, RestoreStateFrame.init(rid, total));
    try t.expectEqualSlices(u32, &.{
        @truncate(rid),
        @truncate(rid >> 32),
        @truncate(total),
        @truncate(total >> 32),
    }, &r_words);
    const r_dec = try readWireFrame(RestoreStateFrame, &r_words);
    try t.expectEqual(rid, r_dec.rid());
    try t.expectEqual(total, r_dec.totalBytes());
    try expectError(error.Dsv41InvalidTpPayload, readWireFrame(RestoreStateFrame, r_words[0 .. RestoreStateFrame.words - 1]));

    // ForwardFrame (7 words) + ForwardFlags bit positions (0..5)
    const flags: ForwardFlags = .{
        .reset_needed = true,
        .lazy_logits = false,
        .holds_point = true,
        .want_logprobs = false,
        .greedy_head = true,
        .use_suppress = true,
    };
    const expected_flags: u32 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5);
    try t.expectEqual(expected_flags, @as(u32, @bitCast(flags)));
    var f_words: [ForwardFrame.words]u32 = undefined;
    writeWireFrame(ForwardFrame, &f_words, ForwardFrame.init(rid, 4096, 8, 128, 16, flags));
    try t.expectEqualSlices(u32, &.{
        @truncate(rid),
        @truncate(rid >> 32),
        4096,
        8,
        128,
        16,
        expected_flags,
    }, &f_words);
    const f_dec = try readWireFrame(ForwardFrame, &f_words);
    try t.expectEqual(rid, f_dec.rid());
    try t.expectEqual(@as(u32, 4096), f_dec.goal);
    try t.expectEqual(@as(u32, 8), f_dec.ahead_min_rows);
    try t.expectEqual(@as(u32, 128), f_dec.n_ids);
    try t.expectEqual(@as(u32, 16), f_dec.n_ahead);
    try t.expect(f_dec.flags.reset_needed and !f_dec.flags.lazy_logits and f_dec.flags.holds_point and !f_dec.flags.want_logprobs and f_dec.flags.greedy_head and f_dec.flags.use_suppress);
    try expectError(error.Dsv41InvalidTpPayload, readWireFrame(ForwardFrame, f_words[0 .. ForwardFrame.words - 1]));

    // ForwardRowsHeader (3 words)
    var fr_words: [ForwardRowsHeader.words]u32 = undefined;
    writeWireFrame(ForwardRowsHeader, &fr_words, ForwardRowsHeader.init(4, true, false));
    try t.expectEqualSlices(u32, &.{ 4, 1, 0 }, &fr_words);
    const fr_dec = try readWireFrame(ForwardRowsHeader, &fr_words);
    try t.expectEqual(@as(u32, 4), fr_dec.count);
    try t.expectEqual(@as(u32, 1), fr_dec.lazy_head);
    try t.expectEqual(@as(u32, 0), fr_dec.views_mode);
    try expectError(error.Dsv41InvalidTpPayload, readWireFrame(ForwardRowsHeader, fr_words[0 .. ForwardRowsHeader.words - 1]));

    // FinishGroupEntryFrame (3 words)
    var fg_words: [FinishGroupEntryFrame.words]u32 = undefined;
    writeWireFrame(FinishGroupEntryFrame, &fg_words, FinishGroupEntryFrame.init(rid, 3));
    try t.expectEqualSlices(u32, &.{ @truncate(rid), @truncate(rid >> 32), 3 }, &fg_words);
    const fg_dec = try readWireFrame(FinishGroupEntryFrame, &fg_words);
    try t.expectEqual(rid, fg_dec.rid());
    try t.expectEqual(@as(u32, 3), fg_dec.accepted);
    try expectError(error.Dsv41InvalidTpPayload, readWireFrame(FinishGroupEntryFrame, fg_words[0 .. FinishGroupEntryFrame.words - 1]));

    // VerifyFlagsPacked exact bit layout (bit 0 = greedy_head, bit 1 = use_suppress, bits 8..15 = mask)
    const vf_bits = encodeVerifyFlags(true, true, 5);
    try t.expectEqual(@as(u32, 1 | 2 | (5 << 8)), vf_bits);
    const vf = decodeVerifyFlags(vf_bits);
    try t.expect(vf.greedy_head and vf.use_suppress);
    try t.expectEqual(@as(usize, 5), vf.verify_mask_exact_rows);
}

test "dsv41 boot refuses more seats than the offload slab pool admits" {
    var cfg: dsv41_config.Config = .{};
    cfg.layers = 4;
    cfg.kv_sources = 0b1111;
    cfg.index_topk = 64;
    cfg.head_dim = 512;
    const bytes = dsv41_bill.offloadRequiredPoolBytes(&cfg, 1, 4);
    try std.testing.expectEqual(@as(u8, 1), try offloadSlots(&cfg, bytes, 1));
    try expectError(error.KvOffloadSlabTooSmall, offloadSlots(&cfg, bytes, 2));
}

// Regression witness for `CollectiveSymmetry.lean`: `ce_resolveGreedyHead_follower_silent_fallthrough`.
test "dsv41 resolveGreedyHead: TP follower rejects argmax_only whenever !greedy_head" {
    const t = std.testing;
    const saved_rank = tp.shared().rank;
    const saved_size = tp.shared().size;
    defer {
        tp.shared().rank = saved_rank;
        tp.shared().size = saved_size;
    }

    const head_plan = try tp.SlicePlan.initWithVocab(1, 2, 2, 256, 256);
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = undefined,
        .cfg = .{ .vocab = 256 },
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = .{ .ctx = null } },
        .head = .{ .w = .{ .ctx = null } },
        .norm = .{ .ctx = null },
        .layers = &.{},
        .rope_plain = .{ .freqs = .{ .ctx = null } },
        .rope_yarn = .{ .freqs = .{ .ctx = null } },
        .head_plan = head_plan,
        .vocab_lo = 128,
        .vocab_hi = 256,
    };
    var xfm = @import("../test_support.zig").testTrunk("");
    var kv_cache = try trunk_mod.KVCache.init(t.allocator, 0);
    defer kv_cache.deinit();
    var moe_off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &kv_cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
        .argmax_only = true,
        .allow_suppress = false,
    };

    tp.shared().size = 2;
    tp.shared().rank = 1;

    // Matching follower with no disqualifier honors argmax_only cleanly.
    const ok = try resolveGreedyHead(&xfm, &m, &ctx);
    try t.expect(ok.greedy_head);
    try t.expect(!ok.use_suppress);

    // Follower with skip_head=true must fail loudly instead of falling through to allGatherVocab.
    m.skip_head = true;
    try expectError(error.Dsv41InvalidTpPayload, resolveGreedyHead(&xfm, &m, &ctx));
    m.skip_head = false;

    // Follower with trace!=null or want_logprobs=true must also fail loudly when argmax_only=true.
    var trace: dsv41_weights.Trace = .{ .gpa = t.allocator };
    defer trace.deinit();
    m.trace = &trace;
    try expectError(error.Dsv41InvalidTpPayload, resolveGreedyHead(&xfm, &m, &ctx));
    m.trace = null;

    ctx.want_logprobs = true;
    try expectError(error.Dsv41InvalidTpPayload, resolveGreedyHead(&xfm, &m, &ctx));
}

// Witness for `CollectiveSymmetry.lean`: `opt_cache_full_markov_head_preserves_symmetry_and_saves_collective`.
test "dsv41 static TP caches full_markov_head once in bf16 with bit-identical drafts and zero leaks" {
    const t = std.testing;
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    try mlx.requireGpu();

    const saved_rank = tp.shared().rank;
    const saved_size = tp.shared().size;
    const saved_planned = tp.shared().planned_size;
    const saved_loopback = tp.shared().loopback_all_gather_for_test;
    defer {
        tp.shared().rank = saved_rank;
        tp.shared().size = saved_size;
        tp.setPlannedSize(saved_planned);
        tp.shared().loopback_all_gather_for_test = saved_loopback;
    }

    const s = mlx.engine.stream();
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();
    const vocab: usize = 256;
    const local_vocab: usize = 128;
    const dim_sz: usize = 4;
    const rank_sz: usize = 4;
    const head_plan = try tp.SlicePlan.initWithVocab(0, 2, 2, 256, @intCast(vocab));
    const none: mlx.mlx_array = .{ .ctx = null };

    var emb_vals: [vocab * dim_sz]f32 = undefined;
    for (&emb_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(i, 17))) * 0.05 - 0.4;
    const emb_f32 = try mlx.newData(&emb_vals, &[_]c_int{ @intCast(vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(emb_f32);
    var emb_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&emb_w, emb_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(emb_w);

    var head_vals: [local_vocab * dim_sz]f32 = undefined;
    for (&head_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(i, 13))) * 0.06 - 0.3;
    const head_w = try mlx.newData(&head_vals, &[_]c_int{ @intCast(local_vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(head_w);

    const norm_vals: [dim_sz]f32 = @splat(1);
    const norm_f32 = try mlx.newData(&norm_vals, &[_]c_int{@intCast(dim_sz)}, .float32);
    defer _ = mlx.mlx_array_free(norm_f32);
    var norm_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&norm_w, norm_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(norm_w);

    var mhead_vals: [local_vocab * rank_sz]f32 = undefined;
    for (&mhead_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(i, 19))) * 0.04 - 0.35;
    const mhead_f32 = try mlx.newData(&mhead_vals, &[_]c_int{ @intCast(local_vocab), @intCast(rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(mhead_f32);
    var mhead_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&mhead_w, mhead_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(mhead_w);

    var membed_vals: [vocab * rank_sz]f32 = undefined;
    for (&membed_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(i, 11))) * 0.05 - 0.25;
    const membed_f32 = try mlx.newData(&membed_vals, &[_]c_int{ @intCast(vocab), @intCast(rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(membed_f32);
    var membed_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&membed_w, membed_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(membed_w);

    const conf_vals: [dim_sz + rank_sz]f32 = @splat(0.1);
    const conf_w = try mlx.newData(&conf_vals, &[_]c_int{ 1, @intCast(dim_sz + rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(conf_w);
    try mlx.check(mlx.mlx_array_eval(emb_w));
    try mlx.check(mlx.mlx_array_eval(norm_w));
    try mlx.check(mlx.mlx_array_eval(mhead_w));
    try mlx.check(mlx.mlx_array_eval(membed_w));

    const m = try t.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = t.allocator,
        .s = s,
        .cfg = .{
            .layers = 0,
            .window = 4,
            .n_mtp = 0,
            .dim = @intCast(dim_sz),
            .hc_mult = 2,
            .vocab = @intCast(vocab),
            .eps = 1e-6,
            .dspark = .{ .block = 4, .noise_id = 1, .rank = @intCast(rank_sz) },
        },
        .fused = true,
        .serves_rows = true,
        .skip_head = false,
        .head_plan = head_plan,
        .vocab_lo = 0,
        .vocab_hi = local_vocab,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = head_w },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = norm_w,
            .markov_embed = membed_w,
            .markov_head = mhead_w,
            .conf = conf_w,
            .banks = &.{},
        },
    };
    defer m.deinit();

    var req0: dsv41_model.Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = t.allocator, .n = 2, .layers = try t.allocator.alloc(dsv41_store.LState, 0) };
    var req1: dsv41_model.Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = t.allocator, .n = 3, .layers = try t.allocator.alloc(dsv41_store.LState, 0) };

    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.setPlannedSize(2);
    tp.shared().loopback_all_gather_for_test = true;
    dsv41_forward.markovHeadGathersForTestPtr().* = 0;

    // 1. Leader first draft gathers and caches full_markov_head once in bf16; 2nd draft + draftBatch reuse cache.
    var d1: dsv41_forward.Draft = undefined;
    var d2: dsv41_forward.Draft = undefined;
    {
        const scope = try dsv41_model.enterForward(m, &req0);
        defer scope.endForward();
        d1 = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        try t.expectEqual(@as(usize, 1), dsv41_forward.markovHeadGathersForTestPtr().*);
        try t.expect(m.full_markov_head_cached);
        const cached = m.full_markov_head orelse return error.TestUnexpectedResult;
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(cached));
        try t.expectEqual(@as(c_int, @intCast(vocab)), mlx.getShape(cached)[0]);
        try t.expectEqual(@as(c_int, @intCast(rank_sz)), mlx.getShape(cached)[1]);
        // Verify cached BF16 values match concatenated shards bit-for-bit.
        var cached_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&cached_f32, cached, .float32, s));
        defer _ = mlx.mlx_array_free(cached_f32);
        try mlx.check(mlx.mlx_array_eval(cached_f32));
        var shard_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&shard_f32, mhead_w, .float32, s));
        defer _ = mlx.mlx_array_free(shard_f32);
        try mlx.check(mlx.mlx_array_eval(shard_f32));
        const got_mh = (mlx.mlx_array_data_float32(cached_f32) orelse return error.TestUnexpectedResult)[0 .. vocab * rank_sz];
        const want_half = (mlx.mlx_array_data_float32(shard_f32) orelse return error.TestUnexpectedResult)[0 .. local_vocab * rank_sz];
        try t.expectEqualSlices(f32, want_half, got_mh[0 .. local_vocab * rank_sz]);
        try t.expectEqualSlices(f32, want_half, got_mh[local_vocab * rank_sz .. vocab * rank_sz]);

        d2 = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        try t.expectEqual(@as(usize, 1), dsv41_forward.markovHeadGathersForTestPtr().*);
    }
    defer d1.deinit();
    defer d2.deinit();
    try t.expectEqualSlices(u32, d1.ids, d2.ids);
    try t.expectEqualSlices(f32, d1.logits, d2.logits);
    try t.expectEqualSlices(f32, d1.conf, d2.conf);

    var drafts: [2]dsv41_forward.Draft = undefined;
    try dsv41_forward.draftBatch(m, &.{ &req0, &req1 }, &.{ 0, 2 }, &.{ 2, 2 }, .full, &drafts);
    for (&drafts) |*d| d.deinit();
    try t.expectEqual(@as(usize, 1), dsv41_forward.markovHeadGathersForTestPtr().*);

    // 2. Follower gathers once, latches full_markov_head_cached without retaining tensor, and skips subsequent gathers.
    m.freeFullMarkovHead();
    try t.expect(m.full_markov_head == null and !m.full_markov_head_cached);
    tp.shared().rank = 1;
    {
        const scope = try dsv41_model.enterForward(m, &req0);
        defer scope.endForward();
        var f1 = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        defer f1.deinit();
        try t.expectEqual(@as(usize, 2), dsv41_forward.markovHeadGathersForTestPtr().*);
        try t.expect(m.full_markov_head_cached);
        try t.expect(m.full_markov_head == null);

        var f2 = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        defer f2.deinit();
        try t.expectEqual(@as(usize, 2), dsv41_forward.markovHeadGathersForTestPtr().*);
    }

    // 3. Dry-plan recording never captures a transient dry buffer into full_markov_head.
    m.freeFullMarkovHead();
    tp.shared().rank = 0;
    const prev_dry_makes = core.testPtrs().dry_makes.*;
    core.testPtrs().dry_makes.* = true;
    defer core.testPtrs().dry_makes.* = prev_dry_makes;
    var driver: plan.Driver = .{ .gpa = t.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(t.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
    defer core.endRecording() catch {};
    {
        const scope = try dsv41_model.enterForward(m, &req0);
        defer scope.endForward();
        var dd = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        defer dd.deinit();
        try t.expect(!m.full_markov_head_cached);
        try t.expect(m.full_markov_head == null);
    }
}

test "dsv41 TP2 verify wire flags encode and decode verify_mask_exact_rows in lockstep" {
    const t = std.testing;
    const masks = [_]usize{ 0, 1, 2, 3, 5, 15, dsv41_config.ring_slack };
    for ([_]bool{ false, true }) |greedy| {
        for ([_]bool{ false, true }) |sup| {
            for (masks) |mask| {
                const encoded = encodeVerifyFlags(greedy, sup, mask);
                // Must never touch tp.Header bits 2..7.
                try t.expectEqual(@as(u32, 0), encoded & 0xFC);
                const decoded = decodeVerifyFlags(encoded);
                try t.expectEqual(greedy, decoded.greedy_head);
                try t.expectEqual(sup, decoded.use_suppress);
                try t.expectEqual(mask, decoded.verify_mask_exact_rows);
            }
            // Out-of-range mask (> ring_slack) must encode as 0 rather than saturating.
            const oob = encodeVerifyFlags(greedy, sup, dsv41_config.ring_slack + 1);
            try t.expectEqual(@as(usize, 0), decodeVerifyFlags(oob).verify_mask_exact_rows);
            const oob_big = encodeVerifyFlags(greedy, sup, 300);
            try t.expectEqual(@as(usize, 0), decodeVerifyFlags(oob_big).verify_mask_exact_rows);
        }
    }
    // Bounds normalization lockstep for leader and follower.
    try t.expectEqual(@as(usize, 0), normalizeVerifyMask(6, 0));
    try t.expectEqual(@as(usize, 1), normalizeVerifyMask(6, 1));
    try t.expectEqual(@as(usize, 5), normalizeVerifyMask(6, 5));
    try t.expectEqual(@as(usize, 0), normalizeVerifyMask(6, 6));
    try t.expectEqual(@as(usize, 0), normalizeVerifyMask(6, 7));
    try t.expectEqual(@as(usize, 0), normalizeVerifyMask(dsv41_config.ring_slack + 1, 2));
}
