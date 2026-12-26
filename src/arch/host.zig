//! Typed host shell for modern Cooler architectures that own their own weights,
//! state, and forward kernels instead of instantiating legacy `Trunk` layers.
//!
//! `ModelHost` holds only the serving-host fields shared with the scheduler,
//! prefix cache, expert stream, and Cooler budget lifecycle. `intoTrunk` lowers
//! it into the `Trunk` carrier expected by `RuntimeTraits.init` with all legacy
//! trunk fields left empty; `deinitHost`, `resetHost`, and `warmupHost` drive
//! host-only lifecycle without touching legacy `Trunk` tables or MLX JIT warmup.
const std = @import("std");
const build_options = @import("build_options");
const mlx = @import("../tensor.zig");
const kv_cache = @import("../kv_cache.zig");
const model_mod = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const forward_diag = @import("../forward_diag.zig");
const expert_stream_mod = @import("../expert_stream_types.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const expert_bias_preset = @import("../expert_bias/preset.zig");
const expert_usage = @import("../expert_usage.zig");
const expert_store = @import("../expert_store_types.zig");
const imatrix_capture = @import("../imatrix.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const meta = @import("meta.zig");
const arch_state_mod = @import("handle.zig");
const arch_admission = @import("config.zig");
const arch_vtable = @import("vtable.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("../test_expect.zig").expectError;

const KVCache = kv_cache.KVCache;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk_mod.Trunk;

pub const ExpertStreamParts = struct {
    engine: *expert_stream_mod.Engine,
    imatrix: ?*imatrix_capture.Collector,
};

pub const ExpertEngineOpts = struct {
    defer_resident_load: bool = false,
    catalog: ?*const catalog_mod.CheckpointCatalog = null,
    score_kind: ?expert_bias_math.RouterScoreKind = null,
};

/// Resolves the arch's `RouterScoreKind` from `ExpertEngineOpts` override or `ArchVTable.config.router_score_kind`.
pub fn resolveRouterScoreKind(
    config: *const ModelConfig,
    override: ?expert_bias_math.RouterScoreKind,
) expert_bias_math.RouterScoreKind {
    if (override) |kind| return kind;
    if (arch_admission.tagOf(config)) |tag| {
        if (arch_vtable.get(tag).config.router_score_kind) |f| {
            if (f(config)) |kind| return kind;
        }
    }
    return .pre_softmax_logit;
}

/// Opaque typed lifecycle slot for a model's `KvOffload` manager (symmetrical with `expert_stream`
/// on `ModelHost`, zero arch imports, MLX-free).
pub const KvOffloadHandle = struct {
    ptr: *anyopaque,
    deinit_fn: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) void,

    pub fn from(comptime T: type, value: *T) KvOffloadHandle {
        const Adapter = struct {
            fn destroy(raw: *anyopaque, allocator: std.mem.Allocator) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.deinit();
                allocator.destroy(typed);
            }
        };
        return .{ .ptr = value, .deinit_fn = &Adapter.destroy };
    }

    pub fn as(self: KvOffloadHandle, comptime T: type) *T {
        return @ptrCast(@alignCast(self.ptr));
    }
};

/// Minimal typed host shell for arch-owned models: zero legacy trunk weights,
/// scalar constants, RoPE tables, JIT closures, or `TrunkCells`.
pub const ModelHost = struct {
    arch: meta.Tag,
    arch_state: arch_state_mod.State = .{},
    warm_seal: ?mlx.engine.Seal = null,
    warm_skipped: bool = false,
    config: ModelConfig = .{},
    cache: KVCache,
    s: mlx.mlx_stream = .{ .ctx = null },
    cooler_budget: mlx.engine.BudgetSlot = .{},
    allocator: std.mem.Allocator,
    suppress_mask: ?mlx.mlx_array = null,
    expert_stream: ?*expert_stream_mod.Engine = null,
    kv_offload: ?KvOffloadHandle = null,
    imatrix: ?*imatrix_capture.Collector = null,
    spec: trunk_mod.SpecState = .{},

    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, s: mlx.mlx_stream) !ModelHost {
        const arch = arch_admission.servedTagOfType(config.model_type) orelse return error.ArchitectureUnsupported;
        const cache = try KVCache.init(allocator, 0);
        return .{
            .arch = arch,
            .config = config,
            .cache = cache,
            .s = s,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ModelHost) void {
        mlx.engine.forgetSlot(&self.cooler_budget);
        if (self.imatrix) |c| {
            self.imatrix = null;
            _ = c.flush() catch {};
            c.deinit();
        }
        if (self.spec.verify_joined_logits.ctx != null) {
            _ = mlx.mlx_array_free(self.spec.verify_joined_logits);
            self.spec.verify_joined_logits = .{ .ctx = null };
        }
        if (self.suppress_mask) |m| {
            _ = mlx.mlx_array_free(m);
            self.suppress_mask = null;
        }
        self.cache.deinit();
        destroyKvOffload(self.allocator, &self.kv_offload);
        destroyExpertEngine(self.allocator, &self.expert_stream);
        _ = mlx.mlx_stream_free(self.s);
    }

    /// Lowers this typed host shell into the `Trunk` carrier returned by `RuntimeTraits.init`.
    /// All legacy trunk fields remain default-empty (null/zero, zero GPU allocations).
    pub fn intoTrunk(self: ModelHost) Trunk {
        return .{
            .arch = self.arch,
            .arch_state = self.arch_state,
            .warm_seal = self.warm_seal,
            .warm_skipped = self.warm_skipped,
            .config = self.config,
            .cache = self.cache,
            .s = self.s,
            .cooler_budget = self.cooler_budget,
            .allocator = self.allocator,
            .suppress_mask = self.suppress_mask,
            .expert_stream = self.expert_stream,
            .imatrix = self.imatrix,
            .spec = self.spec,
        };
    }
};

/// Constructs a host-only `Trunk` carrier backed by `ModelHost.init` (zero legacy trunk allocations).
pub fn initHost(allocator: std.mem.Allocator, config: ModelConfig, s: mlx.mlx_stream) !Trunk {
    return (try ModelHost.init(allocator, config, s)).intoTrunk();
}

/// Tears down only the host-shell fields of an arch-owned model (no legacy trunk weights,
/// `TrunkCells`, `YarnTables`, `ScalarConsts`, `ssm_entries`, or `moe_layers`).
pub fn deinitHost(xfm: *Trunk) void {
    mlx.engine.forgetSlot(&xfm.cooler_budget);
    xfm.flushImatrix();
    xfm.releaseJoinedVerifyLogits();
    if (xfm.suppress_mask) |m| {
        _ = mlx.mlx_array_free(m);
        xfm.suppress_mask = null;
    }
    xfm.cache.deinit();
    destroyExpertEngine(xfm.allocator, &xfm.expert_stream);
    _ = mlx.mlx_stream_free(xfm.s);
}

/// Resets only the host shell's KV step/cache metadata without allocating legacy per-layer KV entries.
pub fn resetHost(xfm: *Trunk) !void {
    const prev_config = xfm.cache.config;
    try xfm.cache.reinit(@intCast(xfm.cache.entries.len), prev_config);
    xfm.moe_seq_offset = 0;
}

/// Host-only 1-token decode + 8-token prefill warmup without legacy trunk `cache.entries`,
/// `moe_layers`, FP8-block, or MLX affine-INT8 JIT warmup paths.
pub fn warmupHost(xfm: *Trunk) !void {
    forward_diag.shared().moe_dump_warmup_depth += 1;
    defer forward_diag.shared().moe_dump_warmup_depth -= 1;

    const dummy_id: i32 = 0;
    const decode_shape = [_]c_int{ 1, 1 };
    const decode_input = try mlx.newData(&dummy_id, &decode_shape, .int32);
    defer _ = mlx.mlx_array_free(decode_input);
    xfm.bindOwnRows(1);
    const decode_logits = try xfm.forward(decode_input);
    _ = mlx.mlx_array_free(decode_logits);
    if (mlx.engine.isStream(xfm.s)) mlx.engine.trim() else _ = mlx.mlx_clear_cache();

    try xfm.resetCache();

    const ids_8 = [_]i32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const prefill_shape = [_]c_int{ 1, 8 };
    const prefill_input = try mlx.newData(&ids_8, &prefill_shape, .int32);
    defer _ = mlx.mlx_array_free(prefill_input);
    xfm.bindOwnRows(ids_8.len);
    const prefill_logits = try xfm.forward(prefill_input);
    _ = mlx.mlx_array_free(prefill_logits);

    try xfm.resetCache();
    if (mlx.engine.isStream(xfm.s)) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
}

/// Destroys a `KvOffloadHandle` lifecycle slot, nulling the pointer.
pub fn destroyKvOffload(allocator: std.mem.Allocator, slot: *?KvOffloadHandle) void {
    if (slot.*) |handle| {
        slot.* = null;
        handle.deinit_fn(handle.ptr, allocator);
    }
}

/// Joins and destroys a streamed expert engine slot, nulling the pointer.
pub fn destroyExpertEngine(allocator: std.mem.Allocator, slot: *?*expert_stream_mod.Engine) void {
    if (slot.*) |engine| {
        engine.deinit();
        allocator.destroy(engine);
        slot.* = null;
    }
}

/// The ONE streamed expert engine of a load, keyed by the config's layout.
pub fn newExpertEngine(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream) !*expert_stream_mod.Engine {
    return newExpertEngineWithOptions(allocator, config, s, .{});
}

pub fn newExpertEngineWithOptions(
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    s: mlx.mlx_stream,
    engine_opts: ExpertEngineOpts,
) !*expert_stream_mod.Engine {
    const engine = try allocator.create(expert_stream_mod.Engine);
    errdefer allocator.destroy(engine);
    const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
    const cat = engine_opts.catalog orelse catalog_mod.CheckpointCatalog.currentFor(dir);
    const stream_traits = arch_admission.expertStream(config);
    const drop: ?*expert_usage.Drop = if (config.drop_expert == 0) null else blk: {
        if (!stream_traits.drop_expert) return error.LaunchFlagUnsupported;
        const d = try allocator.create(expert_usage.Drop);
        errdefer allocator.destroy(d);
        d.* = if (cat) |c|
            try expert_store.loadDropFromCatalog(allocator, c, config.expertGeometry(), config.expert_layout, config.expertDropRequest())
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
        .tile_major = stream_traits.tile_major,
        .cache_bias = config.effectiveExpertCacheBias(),
        .cache_bias_label = if (stream_traits.cache_bias) config.expertCacheBiasSetting().presetName() else null,
        .cache_bias_auto = if (stream_traits.cache_bias) config.expertCacheBiasAuto() else false,
        .cache_bias_adaptive = if (stream_traits.cache_bias) config.expertCacheBiasAdaptive() else false,
        .defer_resident_load = engine_opts.defer_resident_load,
        .catalog = cat,
        .score_kind = resolveRouterScoreKind(config, engine_opts.score_kind),
        .bias_scale = arch_admission.cacheBiasScale(config) orelse expert_bias_preset.CacheBiasScale.unified,
    });
    return engine;
}

/// The streamed expert engine and the imatrix collector that rides it. Once built, the engine
/// is deinit'd on failure: its I/O workers run until `deinit` joins them.
pub fn initExpertStream(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream) !ExpertStreamParts {
    return initExpertStreamWithOptions(allocator, config, s, .{});
}

pub fn initExpertStreamWithOptions(
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    s: mlx.mlx_stream,
    engine_opts: ExpertEngineOpts,
) !ExpertStreamParts {
    const engine = try newExpertEngineWithOptions(allocator, config, s, engine_opts);
    errdefer {
        engine.deinit();
        allocator.destroy(engine);
    }
    const im = try imatrix_capture.Collector.forModel(allocator, s, config.model_type, config.num_hidden_layers, @intCast(config.num_experts));
    return .{ .engine = engine, .imatrix = im };
}

/// Starts the background streamed expert engine load/warm overlapped with trunk & drafter init.
/// `probeReadRate()` safely probes layer 0 even after async cache warming (`warm_done_async` is cleared so
/// the subsequent `warmCache()` repairs only layer 0's displaced slots while layers 1..N-1 stay 100% hit).
pub fn startStreamedExperts(
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    s: mlx.mlx_stream,
    prefetch_lead_rows: u8,
) !?*expert_stream_mod.Engine {
    if (!config.expert_streaming) return null;
    _ = prefetch_lead_rows;
    const skip_warm = if (comptime build_options.test_seams) config.test_skip_warm else false;
    var eng: ?*expert_stream_mod.Engine = try newExpertEngineWithOptions(allocator, config, s, .{ .defer_resident_load = true });
    errdefer destroyExpertEngine(allocator, &eng);
    const e = eng.?;
    if (e.plan.resident) {
        try e.startAsyncResidentLoad();
    } else if (!skip_warm) {
        try e.startAsyncWarmCache();
    }
    return eng;
}

/// Awaits background resident-load and warm-cache tasks on `eng`.
pub fn awaitStreamedExperts(eng: *expert_stream_mod.Engine) !void {
    try eng.awaitAsyncResidentLoad();
    try eng.awaitAsyncWarmCache();
}

/// Probes SSD read rate and arms rate-grouped expert prefetch on `mdl` when enabled.
pub fn startExpertPrefetch(
    comptime log_tag: []const u8,
    engine: *expert_stream_mod.Engine,
    mdl: anytype,
    pct: u8,
    auto: bool,
    lead_rows: u8,
) !void {
    if (engine.startPrefetchWithProbe(log_tag, pct, auto, lead_rows, true)) |probe| {
        try mdl.initPrefetchBias();
        mdl.prefetch_lead_rows = lead_rows;
        expert_stream_mod.Engine.logPrefetchOn(log_tag, pct, auto, probe, lead_rows);
    }
}

/// Prepares NAX GEMM pipelines on Cooler before any dry recording runs.
pub fn prepareStqNax(
    _: *const ModelConfig,
    expert_dec: ?exl3.format.Decode,
    expert_order: exl3.kernels.TileOrder,
    trunk_dec: ?exl3.format.Decode,
    s: mlx.mlx_stream,
) !void {
    if (expert_dec) |dec| try exl3.kernels.prepareGemmNax(dec, expert_order, s);
    if (trunk_dec) |dec| try exl3.kernels.prepareGemmNax(dec, .pack, s);
}

/// Commits and synchronously wires Metal residency sets once a Cooler arch finishes booting.
pub fn finishCoolerBoot(_: *const ModelConfig) void {
    mlx.engine.touchSync();
}

test "ModelHost: init and intoTrunk leave all legacy trunk fields empty and resetHost keeps 0-layer cache" {
    const first_tag: meta.Tag = @fromBackingInt(@intCast(0));
    const model_type: []const u8 = meta.modelTypesOfTag(first_tag)[0];
    const s = mlx.engine.stream();
    var host = try ModelHost.init(std.testing.allocator, .{ .model_type = model_type, .num_hidden_layers = 64 }, s);
    try std.testing.expectEqual(first_tag, host.arch);
    try std.testing.expectEqual(@as(usize, 0), host.cache.entries.len);

    var shell = host.intoTrunk();
    defer deinitHost(&shell);
    try std.testing.expectEqual(first_tag, shell.arch);
    try std.testing.expect(shell.scalars.one.ctx == null);
    try std.testing.expect(shell.scalars.rms_eps_arr.ctx == null);
    try std.testing.expect(shell.cells.bits_cache == null);
    try std.testing.expect(shell.moe_layers == null);
    try std.testing.expect(shell.ssm_entries == null);

    shell.cache.step = 42;
    shell.moe_seq_offset = 42;
    try resetHost(&shell);
    try std.testing.expectEqual(@as(usize, 0), shell.cache.step);
    try std.testing.expectEqual(@as(usize, 0), shell.cache.entries.len);
    try std.testing.expectEqual(@as(usize, 0), shell.moe_seq_offset);
}

test "ModelHost: rejects unsupported model_type cleanly and deinit frees standalone host" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    try expectError(error.ArchitectureUnsupported, ModelHost.init(std.testing.allocator, .{ .model_type = "nonexistent_arch_xyz" }, s));

    const first_tag: meta.Tag = @fromBackingInt(@intCast(0));
    const model_type: []const u8 = meta.modelTypesOfTag(first_tag)[0];
    const s2 = mlx.engine.stream();
    var host = try ModelHost.init(std.testing.allocator, .{ .model_type = model_type }, s2);
    const MockOffload = struct {
        destroyed: *bool,
        pub fn deinit(self: *@This()) void {
            self.destroyed.* = true;
        }
    };
    var destroyed = false;
    const mock = try std.testing.allocator.create(MockOffload);
    mock.* = .{ .destroyed = &destroyed };
    host.kv_offload = KvOffloadHandle.from(MockOffload, mock);
    try std.testing.expectEqual(mock, host.kv_offload.?.as(MockOffload));
    host.deinit();
    try std.testing.expect(destroyed);
    try std.testing.expect(host.kv_offload == null);
}

test "resolveRouterScoreKind resolves from vtable and honors explicit override" {
    const t = std.testing;
    const hy4_stq = ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4 };
    if (arch_admission.tagOf(&hy4_stq) != null) {
        try t.expectEqual(expert_bias_math.RouterScoreKind.positive_score_with_bias, resolveRouterScoreKind(&hy4_stq, null));
        try t.expectEqual(expert_bias_math.RouterScoreKind.signed_logit_with_bias, resolveRouterScoreKind(&hy4_stq, .signed_logit_with_bias));
        const hy4_bf16 = ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
        try t.expectEqual(expert_bias_math.RouterScoreKind.pre_softmax_logit, resolveRouterScoreKind(&hy4_bf16, null));
    }
    const ds_stq = ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .trellis_k4 };
    if (arch_admission.tagOf(&ds_stq) != null) {
        try t.expectEqual(expert_bias_math.RouterScoreKind.positive_score_with_bias, resolveRouterScoreKind(&ds_stq, null));
    }
    const qw_stq = ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4 };
    if (arch_admission.tagOf(&qw_stq) != null) {
        try t.expectEqual(expert_bias_math.RouterScoreKind.pre_softmax_logit, resolveRouterScoreKind(&qw_stq, null));
    }
}
