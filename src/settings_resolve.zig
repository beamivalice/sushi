//! Where a launch flag, a `model-settings.json` value and a default meet: an explicit flag outranks the file, which
//! outranks the default. A flag the operator did not pass is null, never a value beside a "given" bit.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const setting_source = @import("setting_source.zig");
const model_mod = @import("model.zig");
const arch_config = @import("arch/config.zig");
const arch_vtable = @import("arch/vtable.zig");
const cooler_side = @import("cooler_side.zig");
const sched_policy = @import("sched_policy.zig");
const prefill_chunk_policy = @import("prefill_chunk_policy.zig");
const prefix_policy = @import("prefix_policy.zig");
const disk_placement = @import("disk_placement.zig");
const loop_spec = @import("loop_spec.zig");
const status = @import("status.zig");
const server_state = @import("runtime_state.zig");

comptime {
    std.debug.assert(prefix_policy.DEFAULT_DISK_CAP == disk_placement.DEFAULT_DISK_CAP);
}

/// Where a load's value for one key came from. A request's own field outranks all of them.
pub const Source = setting_source.Source;
pub const Setting = setting_source.Setting;
pub const resolve = setting_source.resolve;
pub const sourceLabel = setting_source.sourceLabel;

/// The launch flags no load params carry: set once by `main` before the first load, null = not given.
pub const Launch = struct {
    /// `--prefill-chunk-max` / `--prefill-chunk-min`: the rows every model's prefill chunk is chosen within.
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
};

pub const SharedState = struct {
    launch: Launch = .{},
};
pub const state_cell = shared_cell.Shared(SharedState, "settings_resolve_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const static_chunk_rungs = setting_source.static_chunk_rungs;
pub const static_chunk_rungs_text = setting_source.static_chunk_rungs_text;
pub const isStaticChunkRung = setting_source.isStaticChunkRung;

/// The rows a model's prefill chunk is chosen within. `max_given` / `min_given`: a flag or a model-settings key named
/// it; else it is the model's own default.
pub const ChunkBounds = struct {
    min: u32,
    max: u32,
    max_given: bool = false,
    min_given: bool = false,
    /// A given min above the model's default max raised the max to it.
    raised_by_min: bool = false,
    /// The given min is model-settings.json's, not `--prefill-chunk-min`.
    min_from_file: bool = false,
};

/// Physical RAM at or above which static-bill Cooler loads widen their default chunk toward the arch's start width.
pub const wide_default_chunk_min_ram_bytes: u64 = 384 * (@as(u64, 1) << 30);

pub fn snapStaticChunkRung(width: u32) u32 {
    for (static_chunk_rungs) |r| if (r <= width) return r;
    return static_chunk_rungs[static_chunk_rungs.len - 1];
}

/// The widest chunk a model's prefill runs when no bound names its max, for a host with `total_mem_bytes` of RAM:
/// on static-bill Cooler loads, the arch's static default (widened up to `min(staticChunkMax, prefillStartWidth)` on
/// `>= 384 GiB` hosts); otherwise the widest ladder rung at or below `prefillStartWidth`.
pub fn defaultChunkMaxForMem(config: *const model_mod.ModelConfig, total_mem_bytes: u64) u32 {
    if (arch_config.hasLedgerTerms(config) and cooler_side.formatGap(config) == null) {
        const widest = arch_config.staticChunkMax(config);
        if (widest != 0) {
            const base = arch_config.staticChunkDefault(config);
            const target = if (total_mem_bytes >= wide_default_chunk_min_ram_bytes)
                @min(widest, @max(base, config.prefillStartWidth()))
            else
                base;
            return snapStaticChunkRung(target);
        }
    }
    return snapStaticChunkRung(@min(config.prefillStartWidth(), chunk_rung_top));
}

/// `defaultChunkMaxForMem` for this host's physical RAM.
pub fn defaultChunkMax(config: *const model_mod.ModelConfig) u32 {
    return defaultChunkMaxForMem(config, status.getTotalMemBytes());
}

/// An omitted `--prefill-chunk-min`: the narrowest rung, never above the max.
pub fn defaultChunkMin(max: u32) u32 {
    return @min(static_chunk_rungs[static_chunk_rungs.len - 1], max);
}

/// A model's chunk bounds from the launch flag, else the model-settings.json key, else the defaults. The ONE decision:
/// `bills` formats its refusal, and the forward and the bill read its `.bounds`. A given min above the model's DEFAULT max
/// raises the max to the min (`raised_by_min`); above a GIVEN max it is refused by name.
pub const ChunkBoundRefusal = union(enum) {
    not_a_rung: struct { rows: u32, name: []const u8 },
    min_above_given_max: struct { min: u32, min_name: []const u8, max: u32, max_name: []const u8 },
    min_above_arch_ceiling: struct { min: u32, min_name: []const u8, ceiling: u32 },

    /// A bound model-settings.json names is at fault: the file is edited without a restart, so the next load retries.
    pub fn fromFile(self: ChunkBoundRefusal) bool {
        const eql = std.mem.eql;
        return switch (self) {
            .not_a_rung => |g| eql(u8, g.name, file_max_name) or eql(u8, g.name, file_min_name),
            .min_above_given_max => |m| eql(u8, m.min_name, file_min_name) or eql(u8, m.max_name, file_max_name),
            .min_above_arch_ceiling => |m| eql(u8, m.min_name, file_min_name),
        };
    }
};

const file_max_name = "model-settings.json prefill_chunk_max";
const file_min_name = "model-settings.json prefill_chunk_min";

/// The widest chunk this model's prefill width reaches at a short prompt: a named min above it is refused.
pub fn chunkCeiling(config: *const model_mod.ModelConfig) u32 {
    const plan_ceiling: u32 = @intCast(prefill_chunk_policy.boundedPrefillChunk(max_chunk_rung, config.prefillScoreHeadDim(), config.num_attention_heads, 1, config.has_sliding_window, config.isMoe(), config.longCtxGated()));
    const arch_ceiling = arch_config.prefillChunkCeiling(config);
    return if (arch_ceiling != 0) @min(plan_ceiling, arch_ceiling) else plan_ceiling;
}

pub const BoundsPick = union(enum) {
    bounds: ChunkBounds,
    refused: ChunkBoundRefusal,
};

/// Explicit launch/server environment for pure setting resolution (used by `memory-bill`
/// and tests without mutating `server_state.*` or `settings_resolve.launch`).
pub const ResolveEnv = struct {
    max_concurrent_flag: ?u32 = null,
    server_max_concurrent: ?u32 = null,
    prefix_cache_disk_flag: ?prefix_policy.DiskCacheAsk = null,
    server_disk_cache_gb: ?u32 = null,
    prefix_cache_mem_flag: ?prefix_policy.RamCacheAsk = null,
    server_ram_cache_tenths: ?u32 = null,
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
    loop_flag: loop_spec.LoopSpec = .{},
    total_mem_bytes: ?u64 = null,

    pub fn fromProcess() ResolveEnv {
        return .{
            .max_concurrent_flag = server_state.shared().max_concurrent_flag,
            .server_max_concurrent = server_state.maxConcurrentFile(),
            .prefix_cache_disk_flag = server_state.shared().prefix_cache_disk_flag,
            .server_disk_cache_gb = server_state.serverDiskCacheGb(),
            .prefix_cache_mem_flag = server_state.shared().prefix_cache_mem_flag,
            .server_ram_cache_tenths = server_state.serverRamCacheTenths(),
            .prefill_chunk_max = shared().launch.prefill_chunk_max,
            .prefill_chunk_min = shared().launch.prefill_chunk_min,
            .loop_flag = server_state.shared().loop_flag,
            .total_mem_bytes = status.getTotalMemBytes(),
        };
    }
};

pub fn chunkBoundsWith(config: *const model_mod.ModelConfig, env: ResolveEnv) BoundsPick {
    const Bound = struct { rows: u32, name: []const u8 };
    const max: ?Bound = if (env.prefill_chunk_max) |v| .{ .rows = v, .name = "--prefill-chunk-max" } else if (config.overrides.prefill_chunk_max) |v| .{ .rows = v, .name = file_max_name } else null;
    const min: ?Bound = if (env.prefill_chunk_min) |v| .{ .rows = v, .name = "--prefill-chunk-min" } else if (config.overrides.prefill_chunk_min) |v| .{ .rows = v, .name = file_min_name } else null;
    for ([_]?Bound{ max, min }) |given| if (given) |g| if (!isStaticChunkRung(g.rows)) {
        return .{ .refused = .{ .not_a_rung = .{ .rows = g.rows, .name = g.name } } };
    };
    const default_max = if (env.total_mem_bytes) |mem| defaultChunkMaxForMem(config, mem) else defaultChunkMax(config);
    const raised = max == null and min != null and min.?.rows > default_max;
    const hi: u32 = if (max) |g| g.rows else if (raised) min.?.rows else default_max;
    const lo: u32 = if (min) |g| g.rows else defaultChunkMin(hi);
    if (lo > hi) return .{ .refused = .{ .min_above_given_max = .{ .min = lo, .min_name = min.?.name, .max = hi, .max_name = max.?.name } } };
    // A named min the width funnel caps at a short prompt would be under-run by every request: refuse the load instead.
    if (min) |named| {
        const ceiling = chunkCeiling(config);
        if (ceiling < lo) return .{ .refused = .{ .min_above_arch_ceiling = .{ .min = lo, .min_name = named.name, .ceiling = ceiling } } };
    }
    return .{ .bounds = .{ .min = lo, .max = hi, .max_given = max != null or raised, .min_given = min != null, .raised_by_min = raised, .min_from_file = if (min) |g| std.mem.eql(u8, g.name, file_min_name) else false } };
}

pub fn chunkBounds(config: *const model_mod.ModelConfig) BoundsPick {
    return chunkBoundsWith(config, ResolveEnv.fromProcess());
}

/// The widest chunk a no-flag load ran with: the model's max where a bound named it, else 8192 (the
/// old global default). A bound-free load keeps every figure it had, and the checkpoint stride it must cover.
pub const chunk_rung_top: u32 = 8192;
/// The widest prefill chunk rung any explicit `--prefill-chunk-max` / `prefill_chunk_max` bound may name.
pub const max_chunk_rung: u32 = static_chunk_rungs[0];

/// The rows one batched tick of this model carries: the arch's own bound, else the shared batch width. An exclusive
/// model has one.
pub fn maxConcurrentCapFor(config: *const model_mod.ModelConfig) u32 {
    if (arch_config.exclusiveDecode(config)) return 1;
    const cap: ?usize = blk: {
        const vt = arch_vtable.ofModelType(config.model_type) orelse break :blk null;
        const arch_cap = if (vt.sched.row_cap) |f| f(config) else null;
        const rows = if (vt.sched.cooler_rows) |f| f(config).rows else 1;
        break :blk @min(arch_cap orelse rows, rows);
    };
    return @intCast(cap orelse sched_policy.MAX_BATCH_GROUP);
}

pub const ConcurrencyPick = struct { value: u32, source: model_mod.ConcurrencySource };

pub fn concurrencyPickWith(config: *const model_mod.ModelConfig, env: ResolveEnv) ConcurrencyPick {
    if (env.max_concurrent_flag) |v| return .{ .value = v, .source = .flag };
    if (config.overrides.max_concurrent) |v| return .{ .value = v, .source = .model_key };
    if (env.server_max_concurrent) |v| return .{ .value = v, .source = .server_key };
    return .{ .value = 1, .source = .default };
}

pub fn concurrencyPick(config: *const model_mod.ModelConfig) ConcurrencyPick {
    return concurrencyPickWith(config, ResolveEnv.fromProcess());
}

/// Pure `resolveConcurrency` taking an explicit `ResolveEnv` instead of reading process globals.
pub fn resolveConcurrencyWith(config: *model_mod.ModelConfig, env: ResolveEnv) void {
    const pick = concurrencyPickWith(config, env);
    config.max_kv_tokens = config.overrides.max_kv_tokens orelse 0;
    // A context frozen by an earlier load never outlives a lower cap.
    const cap = config.contextCap();
    if (cap > 0 and config.pinned_context > cap) config.pinned_context = cap;
    config.max_concurrent_source = pick.source;
    config.max_concurrent = if (arch_config.exclusiveDecode(config)) 1 else @min(pick.value, maxConcurrentCapFor(config));
}

/// Resolves `max_concurrent` onto the config: `--max-concurrent`, else the model's key, else the saved
/// `server.max_concurrent`, else 1. A value is held to the model's own batched width. An arch whose decode state can
/// never batch (`exclusiveDecode`) is fixed at 1; a model that owns its state only at runtime (DeepSeek when it does not
/// serve rows, a streamed GLM) is left to the admission gate's runtime `ownsModuleDecodeState` answer. Silent: it runs
/// again once the streaming plan sets residency (`streaming_budget.applyStreamingPlan`), which a resident load's rows read, and
/// `model_load.logConcurrency` names a held value once the load has its own.
pub fn resolveConcurrency(config: *model_mod.ModelConfig) void {
    resolveConcurrencyWith(config, ResolveEnv.fromProcess());
}

/// Server-scope SSD ask from explicit `ResolveEnv` (flag > `server.prefix_cache_disk_gb` > default auto 20 GiB cap).
pub fn serverDiskAskWith(env: ResolveEnv) prefix_policy.DiskCacheAsk {
    if (env.prefix_cache_disk_flag) |f| return f;
    if (env.server_disk_cache_gb) |gb| {
        return .{
            .mode = if (gb == 0) .off else .cap,
            .bytes = @as(u64, gb) << 30,
            .source = .server_key,
        };
    }
    return .{
        .mode = .auto,
        .bytes = prefix_policy.DEFAULT_DISK_CAP,
        .source = .default,
    };
}

/// Server-scope SSD ask (flag > `server.prefix_cache_disk_gb` > default auto 20 GiB cap).
pub fn serverDiskAsk() prefix_policy.DiskCacheAsk {
    return serverDiskAskWith(ResolveEnv.fromProcess());
}

/// Server-scope RAM ask from explicit `ResolveEnv` (flag > `server.prefix_cache_mem_gb` > default off).
pub fn serverRamAskWith(env: ResolveEnv) prefix_policy.RamCacheAsk {
    if (env.prefix_cache_mem_flag) |f| return f;
    if (env.server_ram_cache_tenths) |t| {
        return .{
            .enabled = t > 0,
            .bytes = prefix_policy.tenthsGbToBytes(t),
            .source = .server_key,
        };
    }
    return .{
        .enabled = false,
        .bytes = 0,
        .source = .default,
    };
}

/// Server-scope RAM ask (flag > `server.prefix_cache_mem_gb` > default off).
pub fn serverRamAsk() prefix_policy.RamCacheAsk {
    return serverRamAskWith(ResolveEnv.fromProcess());
}

/// 4-tier SSD prefix-cache resolution from explicit `ResolveEnv`.
pub fn diskCacheAskWith(config: *const model_mod.ModelConfig, env: ResolveEnv) prefix_policy.DiskCacheAsk {
    if (env.prefix_cache_disk_flag) |f| return f;
    if (config.prefix_cache.modelDiskGbOr(config.overrides.prefix_cache_disk_gb)) |gb| {
        return .{
            .mode = if (gb == 0) .off else .cap,
            .bytes = @as(u64, gb) << 30,
            .source = .model_key,
        };
    }
    return serverDiskAskWith(env);
}

/// 4-tier SSD prefix-cache resolution (`--prefix-cache-disk` > `<model>.prefix_cache_disk_gb` >
/// `server.prefix_cache_disk_gb` > default auto 20 GiB cap).
pub fn diskCacheAsk(config: *const model_mod.ModelConfig) prefix_policy.DiskCacheAsk {
    return diskCacheAskWith(config, ResolveEnv.fromProcess());
}

/// 4-tier RAM prefix-cache resolution from explicit `ResolveEnv`.
pub fn ramCacheAskWith(config: *const model_mod.ModelConfig, env: ResolveEnv) prefix_policy.RamCacheAsk {
    if (env.prefix_cache_mem_flag) |f| return f;
    if (config.overrides.prefix_cache_mem_tenths) |t| {
        return .{
            .enabled = t > 0,
            .bytes = prefix_policy.tenthsGbToBytes(t),
            .source = .model_key,
        };
    }
    return serverRamAskWith(env);
}

/// 4-tier RAM prefix-cache resolution (`--prefix-cache-mem` > `<model>.prefix_cache_mem_gb` >
/// `server.prefix_cache_mem_gb` > default off).
pub fn ramCacheAsk(config: *const model_mod.ModelConfig) prefix_policy.RamCacheAsk {
    return ramCacheAskWith(config, ResolveEnv.fromProcess());
}

pub fn prefixCachePlanWith(config: *const model_mod.ModelConfig, env: ResolveEnv) prefix_policy.PrefixCachePlan {
    return .{
        .disk = diskCacheAskWith(config, env),
        .ram = ramCacheAskWith(config, env),
    };
}

pub fn prefixCachePlan(config: *const model_mod.ModelConfig) prefix_policy.PrefixCachePlan {
    return prefixCachePlanWith(config, ResolveEnv.fromProcess());
}

/// Pure `resolvePrefixCache` taking an explicit `ResolveEnv`.
pub fn resolvePrefixCacheWith(config: *model_mod.ModelConfig, env: ResolveEnv) void {
    config.prefix_cache.setModelDiskGb(config.overrides.prefix_cache_disk_gb);
    const plan = prefixCachePlanWith(config, env);
    config.prefix_cache.plan = plan;
    config.prefix_cache.setDiskAsk(plan.disk);
    config.prefix_cache.stamped = true;
}

/// Stamps the resolved per-model prefix-cache plan onto `config.prefix_cache`.
pub fn resolvePrefixCache(config: *model_mod.ModelConfig) void {
    resolvePrefixCacheWith(config, ResolveEnv.fromProcess());
}

/// Resolved loop launch spec and provenance (`flag > model-settings.json > default OFF`).
pub const ResolvedLoop = struct {
    spec: loop_spec.LoopSpec = .{},
    source: model_mod.LoopConfig.Source = .default,
};

/// Resolves launch-level loop flags against per-model `model-settings.json` overrides under the strict
/// default-off invariant:
///   1. Launch `--no-loop` / `--loop off` forces loop OFF regardless of `model-settings.json` (`source = .flag`).
///   2. Launch `--loop [<dir>]` or `--loop-depth >= 2` enables loop (`source = .flag`), filling any unset
///      sub-knobs (`depth`, `cd_omega`, `cd_ref`) from `model-settings.json`, then defaults.
///   3. Otherwise, on loop-capable architectures (`supported == true`), `model-settings.json` `loop: true`
///      enables the baked `<model-dir>/loop/` adapter (`enabled = true, dir = null`, `source = .model`),
///      taking sub-knobs from flag > model setting > defaults; `loop: false` forces OFF (`source = .model`).
///   4. Otherwise (default or unsupported arch), loop stays OFF (`spec = .{}`, `source = .default`), even if
///      `loop_depth` / `loop_cd_omega` / `loop_cd_ref` were set in `model-settings.json`.
pub fn resolveLoopSpec(flag: loop_spec.LoopSpec, overrides: model_mod.LoadOverrides, supported: bool) ResolvedLoop {
    if (!supported) return .{};
    if (flag.no_loop) {
        return .{ .spec = flag, .source = .flag };
    }
    if (flag.isRequested()) {
        var spec = flag;
        if (spec.depth == null) spec.depth = overrides.loop_depth;
        if (!spec.cd_omega_given) if (overrides.loop_cd_omega) |w| {
            spec.cd_omega = @floatCast(w);
            spec.cd_omega_given = true;
        };
        if (!spec.cd_ref_given) if (overrides.loop_cd_ref) |r| {
            spec.cd_ref = r;
            spec.cd_ref_given = true;
        };
        if (!spec.exit_cos_given) if (overrides.loop_exit_cos) |e| {
            spec.exit_cos = @floatCast(e);
        };
        if (!spec.kv_mode_given) if (overrides.loop_kv) |k| {
            spec.kv_mode = k;
        };
        if (!spec.route_reuse_given) if (overrides.loop_route_reuse) |rr| {
            spec.route_reuse = rr;
        };
        return .{ .spec = spec, .source = .flag };
    }
    // Launch `--loop-depth 1` without `--loop` pins single-pass execution: model-settings.json
    // cannot re-enable looping or inject `cd_omega` at depth 1.
    if (flag.depth != null and !flag.enabled and flag.dir == null) {
        return .{ .spec = flag, .source = .flag };
    }
    if (overrides.loop) |on| {
        if (!on) return .{ .spec = .{}, .source = .model };
        var spec: loop_spec.LoopSpec = .{ .enabled = true, .dir = null };
        spec.depth = flag.depth orelse overrides.loop_depth;
        if (flag.cd_omega_given) {
            spec.cd_omega = flag.cd_omega;
            spec.cd_omega_given = true;
        } else if (overrides.loop_cd_omega) |w| {
            spec.cd_omega = @floatCast(w);
            spec.cd_omega_given = true;
        }
        if (flag.cd_ref_given) {
            spec.cd_ref = flag.cd_ref;
            spec.cd_ref_given = true;
        } else if (overrides.loop_cd_ref) |r| {
            spec.cd_ref = r;
            spec.cd_ref_given = true;
        }
        if (flag.exit_cos_given) {
            spec.exit_cos = flag.exit_cos;
            spec.exit_cos_given = true;
        } else if (overrides.loop_exit_cos) |e| {
            spec.exit_cos = @floatCast(e);
        }
        if (flag.kv_mode_given) {
            spec.kv_mode = flag.kv_mode;
            spec.kv_mode_given = true;
        } else if (overrides.loop_kv) |k| {
            spec.kv_mode = k;
        }
        if (flag.route_reuse_given) {
            spec.route_reuse = flag.route_reuse;
            spec.route_reuse_given = true;
        } else if (overrides.loop_route_reuse) |rr| {
            spec.route_reuse = rr;
        }
        return .{ .spec = spec, .source = .model };
    }
    return .{};
}

/// Pure `resolveLoop` taking an explicit `ResolveEnv` instead of reading `server_state.loop_flag`.
pub fn resolveLoopWith(config: *model_mod.ModelConfig, supported: bool, env: ResolveEnv) void {
    const r = resolveLoopSpec(env.loop_flag, config.overrides, supported);
    config.loop.spec = r.spec;
    config.loop.source = r.source;
    if (!config.loop.active) {
        config.loop.planned_active = false;
        config.loop.probed = false;
        config.loop.depth = 1;
        config.loop.trained_passes = 1;
        config.loop.core_start = 0;
        config.loop.core_end = 0;
        config.loop.resident_bytes = 0;
        config.loop.digest = 0;
        config.loop.delta_rms_match = false;
        config.loop.w_dtype_tag = 0;
        config.loop.cd_omega = 0;
        config.loop.cd_ref = .prev;
        config.loop.exit_cos = loop_spec.default_exit_cos;
        config.loop.kv_mode = loop_spec.default_kv_mode;
        config.loop.route_reuse = loop_spec.default_route_reuse;
    }
}

/// Stamps the resolved `LoopSpec` and provenance onto `config.loop`, preserving `baked_available` and
/// active runtime state if already populated.
pub fn resolveLoop(config: *model_mod.ModelConfig, supported: bool) void {
    resolveLoopWith(config, supported, ResolveEnv.fromProcess());
}
