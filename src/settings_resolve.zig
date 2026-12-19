//! Where a launch flag, a `model-settings.json` value and a default meet: an explicit flag outranks the file, which
//! outranks the default. A flag the operator did not pass is null, never a value beside a "given" bit.
const std = @import("std");
const setting_source = @import("setting_source.zig");
const settings_schema = @import("settings_schema.zig");
const model_settings = @import("model_settings.zig");
const model_mod = @import("model.zig");
const arch_config = @import("arch/config.zig");
const arch_sched = @import("arch/sched.zig");
const cooler_side = @import("cooler_side.zig");
const sched_policy = @import("sched_policy.zig");
const prefill_plan = @import("prefill_plan.zig");
const prefix_policy = @import("prefix_policy.zig");
const disk_placement = @import("disk_placement.zig");
const loop_spec = @import("loop_spec.zig");
const status = @import("status.zig");
const expectError = @import("test_expect.zig").expectError;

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
    /// `--drafter` was given.
    drafter: bool = false,
    /// `--prefill-chunk-max` / `--prefill-chunk-min`: the rows every model's prefill chunk is chosen within.
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
};

pub var launch: Launch = .{};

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

fn snapStaticChunkRung(width: u32) u32 {
    for (static_chunk_rungs) |r| if (r <= width) return r;
    return static_chunk_rungs[static_chunk_rungs.len - 1];
}

/// The widest chunk a model's prefill runs when no bound names its max, for a host with `total_mem_bytes` of RAM:
/// on static-bill Cooler loads, the arch's static default (widened up to `min(staticChunkMax, prefillStartWidth)` on
/// `>= 384 GiB` hosts); otherwise the widest ladder rung at or below `prefillStartWidth`.
pub fn defaultChunkMaxForMem(config: *const model_mod.ModelConfig, total_mem_bytes: u64) u32 {
    if (arch_config.hasLedgerTerms(config) and cooler_side.onEngine(config)) {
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
    const plan_ceiling: u32 = @intCast(prefill_plan.boundedPrefillChunk(max_chunk_rung, config.prefillScoreHeadDim(), config.num_attention_heads, 1, config.has_sliding_window, config.isMoe(), config.longCtxGated()));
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
            .max_concurrent_flag = server_state.max_concurrent_flag,
            .server_max_concurrent = server_state.maxConcurrentFile(),
            .prefix_cache_disk_flag = server_state.prefix_cache_disk_flag,
            .server_disk_cache_gb = server_state.serverDiskCacheGb(),
            .prefix_cache_mem_flag = server_state.prefix_cache_mem_flag,
            .server_ram_cache_tenths = server_state.serverRamCacheTenths(),
            .prefill_chunk_max = launch.prefill_chunk_max,
            .prefill_chunk_min = launch.prefill_chunk_min,
            .loop_flag = server_state.loop_flag,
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
    return @intCast(arch_sched.rowCap(config) orelse sched_policy.MAX_BATCH_GROUP);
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
    }
}

/// Stamps the resolved `LoopSpec` and provenance onto `config.loop`, preserving `baked_available` and
/// active runtime state if already populated.
pub fn resolveLoop(config: *model_mod.ModelConfig, supported: bool) void {
    resolveLoopWith(config, supported, ResolveEnv.fromProcess());
}

const testing = std.testing;
const kv_quant = @import("kv_quant_config.zig");
const http = @import("http.zig");
const server_state = @import("server_state.zig");

const KV = kv_quant.KVQuantConfig;

fn expectSetting(comptime T: type, want_value: T, want_source: Source, got: Setting(T)) !void {
    try testing.expectEqualDeep(want_value, got.value);
    try testing.expectEqual(want_source, got.source);
}

test "resolve: the flag outranks the file, which outranks the default" {
    try expectSetting(u8, 3, .default, resolve(u8, null, null, 3));
    try expectSetting(u8, 2, .model_settings, resolve(u8, null, 2, 3));
    try expectSetting(u8, 1, .flag, resolve(u8, 1, 2, 3));
    try expectSetting(bool, false, .flag, resolve(bool, false, true, true));
}

// The precedence invariant (AGENTS.md, docs/server-lifecycle.md#settings) as a table: for every key, each
// (flag, file) pair resolves to the value and source below.

test "settings precedence: mtp is flag > file > on" {
    const rows = [_]struct { flag: ?bool, file: ?bool, on: bool, source: Source }{
        .{ .flag = null, .file = null, .on = true, .source = .default },
        .{ .flag = null, .file = true, .on = true, .source = .model_settings },
        .{ .flag = null, .file = false, .on = false, .source = .model_settings },
        .{ .flag = true, .file = null, .on = true, .source = .flag },
        .{ .flag = true, .file = false, .on = true, .source = .flag },
        .{ .flag = false, .file = null, .on = false, .source = .flag },
        .{ .flag = false, .file = true, .on = false, .source = .flag },
    };
    for (rows) |r| {
        const got = model_settings.MtpChoice.resolve(r.flag, r.file, model_settings.default_mtp);
        try testing.expectEqual(r.on, got.on);
        try testing.expectEqual(r.source, got.source);
    }
}

test "settings precedence: kv_quant is flag > file > the engine default" {
    const rows = [_]struct { flag: ?KV, file: ?KV, want: KV, source: Source }{
        .{ .flag = null, .file = null, .want = KV.engine_default, .source = .default },
        .{ .flag = null, .file = KV.dense, .want = KV.dense, .source = .model_settings },
        .{ .flag = null, .file = KV.affine(4), .want = KV.affine(4), .source = .model_settings },
        .{ .flag = KV.affine(6), .file = null, .want = KV.affine(6), .source = .flag },
        .{ .flag = KV.affine(6), .file = KV.dense, .want = KV.affine(6), .source = .flag },
        .{ .flag = KV.dense, .file = KV.affine(4), .want = KV.dense, .source = .flag },
    };
    for (rows) |r| {
        const got = kv_quant.KvCacheChoice.resolve(r.flag, r.file);
        try testing.expectEqualDeep(r.want, got.config);
        try testing.expectEqual(r.source, got.source);
    }
}

test "settings precedence: ctx_size is flag > file > auto, and 0 is auto on both sides" {
    const rows = [_]struct { flag: u32, file: u32, want: u32, source: Source }{
        .{ .flag = 0, .file = 0, .want = 0, .source = .default },
        .{ .flag = 0, .file = 8192, .want = 8192, .source = .model_settings },
        .{ .flag = 4096, .file = 0, .want = 4096, .source = .flag },
        .{ .flag = 4096, .file = 8192, .want = 4096, .source = .flag },
    };
    for (rows) |r| try expectSetting(u32, r.want, r.source, model_settings.contextPick(r.flag, r.file));
}

test "settings precedence: preserve_thinking is flag > file > default" {
    const bool_rows = [_]struct { flag: ?bool, file: ?bool, want: bool, source: Source }{
        .{ .flag = null, .file = null, .want = true, .source = .default },
        .{ .flag = null, .file = false, .want = false, .source = .model_settings },
        .{ .flag = false, .file = true, .want = false, .source = .flag },
        .{ .flag = true, .file = false, .want = true, .source = .flag },
    };
    for (bool_rows) |r| try expectSetting(bool, r.want, r.source, resolve(bool, r.flag, r.file, model_settings.default_preserve_thinking));
}

test "settings precedence: vision is flag > file > the load's default" {
    const rows = [_]struct { flag: ?bool, file: ?bool, default_on: bool, want: bool, source: Source }{
        .{ .flag = null, .file = null, .default_on = true, .want = true, .source = .default },
        .{ .flag = null, .file = null, .default_on = false, .want = false, .source = .default },
        .{ .flag = null, .file = true, .default_on = false, .want = true, .source = .model_settings },
        .{ .flag = null, .file = false, .default_on = true, .want = false, .source = .model_settings },
        .{ .flag = true, .file = false, .default_on = false, .want = true, .source = .flag },
        .{ .flag = false, .file = true, .default_on = true, .want = false, .source = .flag },
    };
    for (rows) |r| {
        const got = model_settings.VisionChoice.resolve(r.flag, r.file, r.default_on);
        try testing.expectEqual(r.want, got.on);
        try testing.expectEqual(r.source, got.source);
    }
}

test "settings precedence: the server keys are flag > file > default" {
    const check_rows = [_]struct { no_flag: bool, file: ?bool, want: bool, source: Source }{
        .{ .no_flag = false, .file = null, .want = true, .source = .default },
        .{ .no_flag = false, .file = false, .want = false, .source = .model_settings },
        .{ .no_flag = true, .file = true, .want = false, .source = .flag },
        .{ .no_flag = true, .file = null, .want = false, .source = .flag },
    };
    for (check_rows) |r| try expectSetting(bool, r.want, r.source, model_settings.autoCheck(r.no_flag, r.file));
    const skip_rows = [_]struct { flag: bool, file: ?bool, want: bool, source: Source }{
        .{ .flag = false, .file = null, .want = false, .source = .default },
        .{ .flag = false, .file = true, .want = true, .source = .model_settings },
        .{ .flag = true, .file = false, .want = true, .source = .flag },
    };
    for (skip_rows) |r| try expectSetting(bool, r.want, r.source, model_settings.skipMemPreflight(r.flag, r.file));
    const bind_rows = [_]struct { host: ?[]const u8, port: ?u16, file_port: u16, want_host: []const u8, want_port: u16 }{
        .{ .host = null, .port = null, .file_port = 12345, .want_host = server_state.default_host, .want_port = 12345 },
        .{ .host = null, .port = null, .file_port = 9000, .want_host = server_state.default_host, .want_port = 9000 },
        .{ .host = "0.0.0.0", .port = 8080, .file_port = 9000, .want_host = "0.0.0.0", .want_port = 8080 },
    };
    for (bind_rows) |r| {
        const bind = http.resolveBind(r.host, r.port, r.file_port);
        try testing.expectEqualStrings(r.want_host, bind.host);
        try testing.expectEqual(r.want_port, bind.port);
    }
}

test "settings precedence: the chunk bounds are flag > file > the model's defaults" {
    const saved = launch;
    defer launch = saved;
    var config = model_mod.ModelConfig{};
    config.arch = .{ .tag = null };
    config.model_type = "qwen4_exp";
    launch = .{};
    const quiet = chunkBounds(&config).bounds;
    try testing.expectEqual(defaultChunkMax(&config), quiet.max);
    try testing.expectEqual(@as(u32, 512), quiet.min);
    try testing.expect(!quiet.max_given and !quiet.min_given);
    config.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u32, 2048), chunkBounds(&config).bounds.max);
    try testing.expect(chunkBounds(&config).bounds.max_given);
    launch.prefill_chunk_max = 4096;
    launch.prefill_chunk_min = 1024;
    const picked = chunkBounds(&config).bounds;
    try testing.expectEqual(@as(u32, 4096), picked.max);
    try testing.expectEqual(@as(u32, 1024), picked.min);
    try testing.expect(picked.max_given and picked.min_given);
}

test "defaultChunkMaxForMem widens static-bill Cooler defaults on >= 384 GiB hosts and leaves <= 256 GiB unchanged" {
    const GiB: u64 = 1 << 30;
    if (arch_config.ofConfigType("deepseek_v41") != null) {
        var dsv41 = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
        cooler_side.forTest(&dsv41, true);
        try testing.expect(cooler_side.onEngine(&dsv41));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 0));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 128 * GiB));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 256 * GiB));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 384 * GiB - 1));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 384 * GiB));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 512 * GiB));
        const saved_mem = status.total_mem_override;
        defer status.total_mem_override = saved_mem;
        status.total_mem_override = 256 * GiB;
        try testing.expectEqual(@as(u32, 2048), defaultChunkMax(&dsv41));
        status.total_mem_override = 512 * GiB;
        try testing.expectEqual(@as(u32, 8192), defaultChunkMax(&dsv41));
        // Off-Cooler legacy MLX keeps the arch's start width regardless of RAM.
        cooler_side.forTest(&dsv41, false);
        try testing.expect(!cooler_side.onEngine(&dsv41));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 256 * GiB));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 512 * GiB));
    }
    if (arch_config.ofConfigType("hy_v4_flash") != null) {
        const hy4 = model_mod.ModelConfig{ .model_type = "hy_v4_flash" };
        try testing.expect(cooler_side.onEngine(&hy4));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&hy4, 128 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&hy4, 256 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&hy4, 384 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&hy4, 512 * GiB));
    }
    if (arch_config.ofConfigType("qwen4_exp") != null) {
        var qwen4 = model_mod.ModelConfig{
            .model_type = "qwen4_exp",
            .expert_layout = .exl3_k4,
            .expert_quant_codebook = .spec1,
        };
        cooler_side.forTest(&qwen4, true);
        try testing.expect(cooler_side.onEngine(&qwen4));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&qwen4, 128 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&qwen4, 256 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&qwen4, 384 * GiB));
        try testing.expectEqual(@as(u32, 4096), defaultChunkMaxForMem(&qwen4, 512 * GiB));
    }
}

test "snapStaticChunkRung snaps every width down to a valid static_chunk_rungs entry" {
    const cases = [_]struct { width: u32, want: u32 }{
        .{ .width = 0, .want = 512 },
        .{ .width = 511, .want = 512 },
        .{ .width = 512, .want = 512 },
        .{ .width = 1023, .want = 512 },
        .{ .width = 1024, .want = 1024 },
        .{ .width = 3000, .want = 2048 },
        .{ .width = 6000, .want = 4096 },
        .{ .width = 8192, .want = 8192 },
        .{ .width = 16383, .want = 8192 },
        .{ .width = 16384, .want = 16384 },
        .{ .width = std.math.maxInt(u32), .want = 16384 },
    };
    for (cases) |c| {
        const got = snapStaticChunkRung(c.width);
        try testing.expectEqual(c.want, got);
        try testing.expect(isStaticChunkRung(got));
    }
    // Generic models with no arch start width keep the safe 8192 default unless explicitly opted into 16384.
    const generic = model_mod.ModelConfig{};
    try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&generic, 512 * (@as(u64, 1) << 30)));
}

test "settings precedence: prefix_cache_disk and prefix_cache_mem obey flag > model_key > server_key > default" {
    const saved_disk_flag = server_state.prefix_cache_disk_flag;
    const saved_mem_flag = server_state.prefix_cache_mem_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    const saved_srv_mem = server_state.serverRamCacheTenths();
    defer {
        server_state.prefix_cache_disk_flag = saved_disk_flag;
        server_state.prefix_cache_mem_flag = saved_mem_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
        server_state.setServerRamCacheTenths(saved_srv_mem);
    }

    server_state.prefix_cache_disk_flag = null;
    server_state.prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);

    // 1. Defaults: SSD auto (20 GiB cap), RAM off.
    var cfg: model_mod.ModelConfig = .{};
    const p_def = prefixCachePlan(&cfg);
    try testing.expectEqual(.auto, p_def.disk.mode);
    try testing.expectEqual(prefix_policy.DEFAULT_DISK_CAP, p_def.disk.bytes);
    try testing.expectEqual(.default, p_def.disk.source);
    try testing.expect(!p_def.disk.explicit());
    try testing.expect(p_def.disk.enabled());
    try testing.expect(!p_def.ram.enabled);
    try testing.expectEqual(@as(u64, 0), p_def.ram.bytes);
    try testing.expectEqual(.default, p_def.ram.source);
    try testing.expect(p_def.anyEnabled());

    // 2. Server keys override defaults.
    server_state.setServerDiskCacheGb(50);
    server_state.setServerRamCacheTenths(45); // 4.5 GiB
    const p_srv = prefixCachePlan(&cfg);
    try testing.expectEqual(.cap, p_srv.disk.mode);
    try testing.expectEqual(@as(u64, 50) << 30, p_srv.disk.bytes);
    try testing.expectEqual(.server_key, p_srv.disk.source);
    try testing.expect(p_srv.disk.explicit());
    try testing.expect(p_srv.ram.enabled);
    try testing.expectEqual(prefix_policy.tenthsGbToBytes(45), p_srv.ram.bytes);
    try testing.expectEqual(.server_key, p_srv.ram.source);

    // 3. Model keys override server keys, including explicit 0 opt-out when server > 0.
    cfg.overrides.prefix_cache_disk_gb = 0;
    cfg.overrides.prefix_cache_mem_tenths = 0;
    const p_mod_off = prefixCachePlan(&cfg);
    try testing.expectEqual(.off, p_mod_off.disk.mode);
    try testing.expectEqual(@as(u64, 0), p_mod_off.disk.bytes);
    try testing.expectEqual(.model_key, p_mod_off.disk.source);
    try testing.expect(p_mod_off.disk.explicit());
    try testing.expect(!p_mod_off.disk.enabled());
    try testing.expect(!p_mod_off.ram.enabled);
    try testing.expectEqual(@as(u64, 0), p_mod_off.ram.bytes);
    try testing.expectEqual(.model_key, p_mod_off.ram.source);
    try testing.expect(!p_mod_off.anyEnabled());

    // 4. Model keys can also set positive caps while server is off.
    server_state.setServerDiskCacheGb(0);
    server_state.setServerRamCacheTenths(0);
    cfg.overrides.prefix_cache_disk_gb = 12;
    cfg.overrides.prefix_cache_mem_tenths = 80; // 8.0 GiB
    resolvePrefixCache(&cfg);
    try testing.expect(cfg.prefix_cache.stamped);
    try testing.expectEqual(@as(u64, 12) << 30, cfg.prefix_cache.diskAsk().bytes);
    try testing.expectEqual(@as(u64, 8) << 30, cfg.prefix_cache.plan.ram.bytes);
    try testing.expect(cfg.prefix_cache.plan.ram.enabled);
    // Live atomic override updates diskCacheAsk without mutating load-time cfg.overrides.
    cfg.prefix_cache.setModelDiskGb(5);
    try testing.expectEqual(@as(u64, 5) << 30, diskCacheAsk(&cfg).bytes);
    try testing.expectEqual(@as(?u32, 12), cfg.overrides.prefix_cache_disk_gb);
    cfg.prefix_cache.setModelDiskGb(null);
    try testing.expectEqual(.off, diskCacheAsk(&cfg).mode);
    try testing.expectEqual(.server_key, diskCacheAsk(&cfg).source);

    // 5. CLI flags outrank both model keys and server keys.
    server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    server_state.prefix_cache_mem_flag = .{ .enabled = true, .bytes = 3 << 30, .source = .flag };
    const p_flag = prefixCachePlan(&cfg);
    try testing.expectEqual(.off, p_flag.disk.mode);
    try testing.expectEqual(.flag, p_flag.disk.source);
    try testing.expectEqualStrings("--prefix-cache-disk", p_flag.disk.sourceName());
    try testing.expect(p_flag.ram.enabled);
    try testing.expectEqual(@as(u64, 3) << 30, p_flag.ram.bytes);
    try testing.expectEqual(.flag, p_flag.ram.source);
    try testing.expectEqualStrings("--prefix-cache-mem", p_flag.ram.sourceName());
    try testing.expect(p_flag.anyEnabled());
}

test "settings precedence: loop obeys launch flag > model-settings.json > strict default OFF" {
    const saved = server_state.loop_flag;
    defer server_state.loop_flag = saved;
    server_state.loop_flag = .{};

    // 1. Strict default OFF even when sub-knobs exist in model-settings.json without `loop: true`.
    const def = resolveLoopSpec(.{}, .{ .loop_depth = 4, .loop_cd_omega = 0.5, .loop_cd_ref = .first, .loop_exit_cos = 0.98 }, true);
    try testing.expect(!def.spec.isRequested());
    try testing.expectEqual(model_mod.LoopConfig.Source.default, def.source);
    try testing.expectEqual(@as(?u32, null), def.spec.depth);
    try testing.expectEqual(@as(f32, 0), def.spec.cd_omega);
    try testing.expectEqual(loop_spec.default_exit_cos, def.spec.exit_cos);
    try testing.expect(!def.spec.exit_cos_given);

    // 2. Model settings `loop: true` enables baked dir (`dir == null`) with model sub-knobs (`exit_cos_given` stays false so CLI > env > settings holds).
    const model_on = resolveLoopSpec(.{}, .{ .loop = true, .loop_depth = 3, .loop_cd_omega = 0.25, .loop_cd_ref = .first, .loop_exit_cos = 0.98 }, true);
    try testing.expect(model_on.spec.isRequested());
    try testing.expect(model_on.spec.enabled);
    try testing.expect(model_on.spec.dir == null);
    try testing.expectEqual(@as(?u32, 3), model_on.spec.depth);
    try testing.expectEqual(@as(f32, 0.25), model_on.spec.cd_omega);
    try testing.expect(model_on.spec.cd_omega_given);
    try testing.expectEqual(loop_spec.CdRef.first, model_on.spec.cd_ref);
    try testing.expect(model_on.spec.cd_ref_given);
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.98))), model_on.spec.exit_cos);
    try testing.expect(!model_on.spec.exit_cos_given);
    try testing.expectEqual(model_mod.LoopConfig.Source.model, model_on.source);

    // 3. Model settings `loop: false` keeps loop off with source `.model`.
    const model_off = resolveLoopSpec(.{}, .{ .loop = false, .loop_depth = 4, .loop_exit_cos = 0.98 }, true);
    try testing.expect(!model_off.spec.isRequested());
    try testing.expectEqual(loop_spec.default_exit_cos, model_off.spec.exit_cos);
    try testing.expectEqual(model_mod.LoopConfig.Source.model, model_off.source);

    // 4. Unsupported arch stays default-off for both model-settings.json and launch flags (launch flags are refused separately by `archFlagRefusal`).
    const unsup = resolveLoopSpec(.{}, .{ .loop = true, .loop_depth = 4, .loop_exit_cos = 0.98 }, false);
    try testing.expect(!unsup.spec.isRequested());
    try testing.expectEqual(loop_spec.default_exit_cos, unsup.spec.exit_cos);
    try testing.expectEqual(model_mod.LoopConfig.Source.default, unsup.source);
    const unsup_flag = resolveLoopSpec(.{ .enabled = true, .loop_flag_given = true }, .{ .loop = true }, false);
    try testing.expect(!unsup_flag.spec.isRequested());
    try testing.expect(!unsup_flag.spec.enabled);
    try testing.expectEqual(model_mod.LoopConfig.Source.default, unsup_flag.source);
    const unsup_no_loop = resolveLoopSpec(.{ .no_loop = true }, .{ .loop = true }, false);
    try testing.expect(!unsup_no_loop.spec.isRequested());
    try testing.expectEqual(model_mod.LoopConfig.Source.default, unsup_no_loop.source);

    // 4b. Launch `--loop-depth 1` without `--loop` pins single-pass execution: model-settings.json cannot re-enable looping or inject `cd_omega`/`exit_cos`.
    const flag_depth1 = resolveLoopSpec(.{ .depth = 1 }, .{ .loop = true, .loop_depth = 4, .loop_cd_omega = 0.25, .loop_cd_ref = .first, .loop_exit_cos = 0.98 }, true);
    try testing.expect(!flag_depth1.spec.isRequested());
    try testing.expect(!flag_depth1.spec.enabled);
    try testing.expectEqual(@as(?u32, 1), flag_depth1.spec.depth);
    try testing.expectEqual(@as(f32, 0), flag_depth1.spec.cd_omega);
    try testing.expect(!flag_depth1.spec.cd_omega_given);
    try testing.expect(!flag_depth1.spec.cd_ref_given);
    try testing.expectEqual(loop_spec.default_exit_cos, flag_depth1.spec.exit_cos);
    try testing.expect(!flag_depth1.spec.exit_cos_given);
    try testing.expectEqual(model_mod.LoopConfig.Source.flag, flag_depth1.source);

    // 5. Launch `--no-loop` / `--loop off` suppresses loop regardless of model-settings.json.
    const flag_off = resolveLoopSpec(.{ .no_loop = true, .loop_flag_given = true }, .{ .loop = true, .loop_depth = 4, .loop_cd_omega = 0.5, .loop_cd_ref = .first, .loop_exit_cos = 0.98 }, true);
    try testing.expect(!flag_off.spec.isRequested());
    try testing.expect(flag_off.spec.no_loop);
    try testing.expectEqual(loop_spec.default_exit_cos, flag_off.spec.exit_cos);
    try testing.expectEqual(model_mod.LoopConfig.Source.flag, flag_off.source);

    // 6. Launch `--loop <dir>` outranks model `loop: false`, inheriting unset sub-knobs from model settings while explicit flag sub-knobs win.
    const flag_on = resolveLoopSpec(
        .{ .enabled = true, .dir = "/tmp/custom-loop", .loop_flag_given = true, .cd_omega = 0, .cd_omega_given = true, .exit_cos = 1.0, .exit_cos_given = true },
        .{ .loop = false, .loop_depth = 5, .loop_cd_omega = 0.75, .loop_cd_ref = .first, .loop_exit_cos = 0.98 },
        true,
    );
    try testing.expect(flag_on.spec.isRequested());
    try testing.expectEqualStrings("/tmp/custom-loop", flag_on.spec.dir.?);
    try testing.expectEqual(@as(?u32, 5), flag_on.spec.depth);
    try testing.expectEqual(@as(f32, 0), flag_on.spec.cd_omega);
    try testing.expectEqual(loop_spec.CdRef.first, flag_on.spec.cd_ref);
    try testing.expectEqual(@as(f32, 1.0), flag_on.spec.exit_cos);
    try testing.expect(flag_on.spec.exit_cos_given);
    try testing.expectEqual(model_mod.LoopConfig.Source.flag, flag_on.source);

    const flag_inherit_exit = resolveLoopSpec(
        .{ .enabled = true, .loop_flag_given = true },
        .{ .loop = true, .loop_exit_cos = 0.95 },
        true,
    );
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.95))), flag_inherit_exit.spec.exit_cos);
    try testing.expect(!flag_inherit_exit.spec.exit_cos_given);

    // 7. Launch `--loop-depth 3` overrides model `loop: false` and `loop_depth: 6`.
    const flag_depth = resolveLoopSpec(.{ .depth = 3 }, .{ .loop = false, .loop_depth = 6 }, true);
    try testing.expect(flag_depth.spec.isRequested());
    try testing.expectEqual(@as(?u32, 3), flag_depth.spec.depth);
    try testing.expectEqual(model_mod.LoopConfig.Source.flag, flag_depth.source);

    // 8. `resolveLoop` stamps `config.loop` from `server_state.loop_flag` and preserves `baked_available`.
    var cfg = model_mod.ModelConfig{};
    cfg.loop.baked_available = true;
    cfg.overrides.loop = true;
    cfg.overrides.loop_depth = 4;
    resolveLoop(&cfg, true);
    try testing.expect(cfg.loop.baked_available);
    try testing.expect(cfg.loop.spec.isRequested());
    try testing.expectEqual(@as(?u32, 4), cfg.loop.spec.depth);
    try testing.expectEqual(model_mod.LoopConfig.Source.model, cfg.loop.source);

    server_state.loop_flag = .{ .no_loop = true };
    resolveLoop(&cfg, true);
    try testing.expect(!cfg.loop.spec.isRequested());
    try testing.expectEqual(model_mod.LoopConfig.Source.flag, cfg.loop.source);
}

test "settings_resolve: ResolveEnv resolves concurrency, prefix cache, chunk bounds, and loop purely" {
    const env: ResolveEnv = .{
        .max_concurrent_flag = 4,
        .prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 12 << 30, .source = .flag },
        .prefix_cache_mem_flag = .{ .enabled = true, .bytes = 2 << 30, .source = .flag },
        .prefill_chunk_max = 4096,
        .prefill_chunk_min = 1024,
        .loop_flag = .{ .enabled = true, .depth = 3, .loop_flag_given = true },
    };
    var cfg: model_mod.ModelConfig = .{};
    resolveConcurrencyWith(&cfg, env);
    resolvePrefixCacheWith(&cfg, env);
    resolveLoopWith(&cfg, true, env);
    try testing.expectEqual(@as(u32, 4), cfg.max_concurrent);
    try testing.expectEqual(@as(u64, 12 << 30), cfg.prefix_cache.plan.disk.bytes);
    try testing.expectEqual(@as(u64, 2 << 30), cfg.prefix_cache.plan.ram.bytes);
    try testing.expect(cfg.loop.spec.isRequested());
    try testing.expectEqual(@as(?u32, 3), cfg.loop.spec.depth);
}

test "settings_schema: every model and server key has unique names and coherent SSD/load reach" {
    for (settings_schema.model_keys, 0..) |a, i| {
        for (settings_schema.model_keys[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a.name, b.name));
        if (a.reaches_ssd_tier) try testing.expect(a.reaches_load);
    }
    for (settings_schema.server_keys, 0..) |a, i| {
        for (settings_schema.server_keys[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a.name, b.name));
        if (a.reaches_ssd_tier) try testing.expect(a.reaches_load);
    }
    for (settings_schema.board_keys, 0..) |a, i| {
        for (settings_schema.board_keys[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a.name, b.name));
        try testing.expect(!a.reaches_ssd_tier);
        try testing.expect(!a.reaches_load);
    }
    try testing.expect(settings_schema.reachesSsdTier("prefix_cache_disk_gb"));
    try testing.expect(settings_schema.reachesSsdTier("memory_budget_gb"));
    try testing.expect(settings_schema.reachesSsdTier("ssd_budget_gb"));
    try testing.expect(!settings_schema.reachesSsdTier("ctx_size"));
    try testing.expect(settings_schema.reachesLoad("ctx_size"));
    try testing.expect(!settings_schema.reachesLoad("port"));
}

test "settings_schema: pure CLI value parsers and memory-bill flag table enforce exact bounds" {
    try testing.expectEqual(@as(?u32, 1), settings_schema.parseMemoryBudgetCli("0.1"));
    try testing.expectEqual(@as(?u32, 455), settings_schema.parseMemoryBudgetCli("45.5"));
    try testing.expectEqual(@as(?u32, 5120), settings_schema.parseMemoryBudgetCli("512"));
    try testing.expectEqual(@as(?u32, null), settings_schema.parseMemoryBudgetCli("0"));
    try testing.expectEqual(@as(?u32, null), settings_schema.parseMemoryBudgetCli("512.1"));
    try testing.expectEqual(@as(?u32, null), settings_schema.parseMemoryBudgetCli("45.55"));
    try testing.expectEqual(@as(?u64, 64 << 30), settings_schema.parseSsdBudgetCli("64"));
    try testing.expectEqual(@as(?u64, null), settings_schema.parseSsdBudgetCli("0"));
    try testing.expectEqual(@as(?u64, 32 << 30), settings_schema.parseWiredMarginCli("32"));
    try testing.expectEqual(@as(?u64, null), settings_schema.parseWiredMarginCli("33"));
    try testing.expectEqual(@as(?u32, 4096), settings_schema.parseChunkRungCli("4096"));
    try testing.expectEqual(@as(?u32, null), settings_schema.parseChunkRungCli("3000"));
    try testing.expectEqual(@as(?u16, 16), settings_schema.parseDropExpertCli("16"));
    try testing.expectEqual(@as(?u16, null), settings_schema.parseDropExpertCli("12"));
    try testing.expectEqual(@as(u32, 1), try settings_schema.parseMaxConcurrentCli("1"));
    try expectError(error.BelowMin, settings_schema.parseMaxConcurrentCli("0"));
    try expectError(error.AboveMax, settings_schema.parseMaxConcurrentCli("65"));
    try testing.expect(settings_schema.removedFlagRefusal("--prefill-chunk=4096") != null);
    try testing.expect(settings_schema.removedFlagRefusal("--prefix-cache-entries") != null);
    try testing.expect(settings_schema.removedFlagRefusal("--ctx-size") == null);

    var st: settings_schema.BillFlagState = .{};
    const argv = [_][]const u8{
        "--ctx-size",          "8192",
        "--memory-budget-gb",  "45.5",
        "--kv-quant",          "8",
        "--prefill-chunk-max", "4096",
        "--prefill-chunk-min", "1024",
        "--max-concurrent",    "4",
        "--prefix-cache-disk", "10GB",
        "--prefix-cache-mem",  "2GB",
        "--wired-margin-gib",  "4",
        "--drop-expert",       "16",
        "--loop-depth",        "3",
        "--plan-envelope",     "/tmp/a.plan.bin",
        "--vision",            "--no-mtp",
        "--vision-bf16",       "--mtp-head-kv-quant",
        "--json",
    };
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
    }
    try testing.expectEqual(@as(u32, 8192), st.ctx_size);
    try testing.expectEqual(@as(u32, 455), st.memory_budget_tenths);
    try testing.expectEqual(@as(?u32, 4096), st.prefill_chunk_max);
    try testing.expectEqual(@as(?u32, 1024), st.prefill_chunk_min);
    try testing.expectEqual(@as(u32, 4), st.max_concurrent);
    try testing.expectEqual(@as(?u64, 4 << 30), st.wired_margin_bytes);
    try testing.expectEqual(@as(u16, 16), st.drop_expert);
    try testing.expectEqual(@as(?u32, 3), st.loop.depth);
    try testing.expectEqualStrings("/tmp/a.plan.bin", st.plan_envelope_path.?);
    try testing.expect(st.vision_on and st.mtp_off and st.vision_bf16 and st.mtp_head_kv_quant and st.json);
}
