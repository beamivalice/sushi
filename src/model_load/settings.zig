//! Pure host-tier (MLX-free) launch policy, settings resolution, preflight pricing, catalog scoping,
//! and parser helpers for model loading. Wired into `src/tests_host.zig`.
const std = @import("std");
const test_note = @import("../test_note.zig");
const settings_resolve = @import("../settings_resolve.zig");
const server_state = @import("../runtime_state.zig");
const arch_flags = @import("../arch/flags.zig");
const arch_config = @import("../arch/config.zig");
const arch_packs = @import("../arch/config.zig");
const admission = @import("../arch/config.zig");
const model_mod = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const kv_quant_mod = @import("../kv_quant.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const expert_plan = @import("../expert_plan_types.zig");
const spec_types = @import("../spec_types.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const disk_placement = @import("../disk_placement_client.zig");
const prefill_plan = @import("../prefill_plan.zig");
const bills_policy = @import("../billing/policy.zig");
const arch_kv_offload = @import("../arch/kv_offload.zig");
const status = @import("../status.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_refusal = @import("../billing/refusal.zig");
const streaming_budget_mod = @import("../billing/budget.zig");
const services_mod = @import("../arch/sched_types.zig");
const load_clock = @import("../load_clock.zig");
const loop_spec = @import("../loop_spec.zig");
const loop_catalog = @import("../loop_catalog.zig");
const log = @import("../log.zig");
const expectError = @import("../test_expect.zig").expectError;

const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const KVQuantConfig = kv_quant_mod.KVQuantConfig;
const KvCacheChoice = kv_quant_mod.KvCacheChoice;
const testing = std.testing;

pub fn applyTableCacheSettings(config: *ModelConfig, flags: @import("../flag_value.zig").TableCacheFlags, o: model_settings.Override) void {
    config.engram_flags = flags;
    const kind = arch_flags.engramKind(config);
    config.overrides.engram_cache_rows = if (kind != .none) o.engram_cache_rows else null;
    config.overrides.engram_resident_scales = if (kind == .scaled) o.engram_resident_scales else null;
}

/// Both load construction sites (here and main.zig's startup load) stamp the
/// per-model settings onto the config the bills and defaults read.
pub fn applyModelSettings(config: *ModelConfig, o: model_settings.Override) void {
    applyWithKv(config, o, server_state.shared().configured_kv_quant);
}

/// Offline evaluations must not silently inherit a lossy serving layout.
pub fn applyKldSettings(config: *ModelConfig, saved: model_settings.Override, opts: anytype) void {
    var o = saved;
    if (arch_config.fact(config, "own_kv_state")) o.kv_quant = null;
    applyWithKv(config, o, if (opts.kv_quant_given) opts.kv_quant_config else null);
}

pub fn applyWithKv(config: *ModelConfig, o: model_settings.Override, flag: ?KVQuantConfig) void {
    config.overrides.ctx = o.ctx_size orelse 0;
    config.overrides.kv_quant = o.kv_quant;
    if (o.kv_quant) |k| if (arch_flags.kvQuantRequestRefusal(config, k)) |why| {
        config.overrides.kv_quant = null;
        log.warn("[model-settings] kv_quant {s} ignored: {s}\n", .{ k.wireName(), why });
    };
    arch_flags.configureKv(config, flag);
    config.overrides.mtp = o.mtp;
    config.overrides.memory_budget_tenths = o.memory_budget_gb orelse 0;
    config.overrides.weight_budget_tenths = o.weight_budget_gb orelse 0;
    config.overrides.ssd_budget_gb = o.ssd_budget_gb orelse 0;
    config.overrides.budget_settings_conflict = o.budget_conflict;
    config.overrides.ssd_prefetch = o.ssd_prefetch;
    applyTableCacheSettings(config, config.engram_flags, o);
    config.overrides.preserve_thinking = o.preserve_thinking;
    config.overrides.vision = o.vision;
    config.overrides.vision_dynamic = o.vision_dynamic;
    config.overrides.max_tokens = o.max_tokens;
    config.overrides.temperature = o.temperature;
    config.overrides.top_p = o.top_p;
    config.overrides.top_k = o.top_k;
    config.overrides.expert_cache_bias = o.expert_cache_bias;
    if (o.expert_cache_bias) |b| if (b == .preset and b.preset == .auto) {
        const traits = admission.expertStream(config);
        if (!traits.cache_bias) {
            config.overrides.expert_cache_bias = null;
            log.warn("[model-settings] expert_cache_bias auto ignored: this model has no cache-favoring pick\n", .{});
        }
    };
    config.overrides.prefill_chunk_max = o.prefill_chunk_max;
    config.overrides.prefill_chunk_min = o.prefill_chunk_min;
    config.overrides.max_concurrent = o.max_concurrent;
    config.overrides.max_kv_tokens = o.max_kv_tokens;
    config.overrides.prefix_cache_disk_gb = o.prefix_cache_disk_gb;
    config.overrides.prefix_cache_mem_tenths = o.prefix_cache_mem_tenths;
    config.overrides.loop = o.loop;
    config.overrides.loop_depth = o.loop_depth;
    config.overrides.loop_cd_omega = o.loop_cd_omega;
    config.overrides.loop_cd_ref = o.loop_cd_ref;
    config.overrides.loop_exit_cos = o.loop_exit_cos;
    settings_resolve.resolveConcurrency(config);
    // D97 plans the KV-offload slab pool here, once `max_concurrent` is known and before any ledger term is priced.
    // Re-planned against post-weights headroom (`replanKvOffloadForHeadroom`) once shard bytes and machine ceiling are known.
    arch_kv_offload.planOnConfig(
        config,
        .{ .mode = server_state.activeKvOffloadMode().value },
        @intCast(bills_policy.defaultKvBits(config)),
        status.getTotalMemBytes(),
        server_state.kvOffloadRamOverrideBytes(),
    );
    settings_resolve.resolvePrefixCache(config);
    settings_resolve.resolveLoop(config, arch_flags.supportsLoop(config));
    if (!arch_flags.supportsLoopExit(config)) {
        config.loop.spec.exit_cos = loop_spec.default_exit_cos;
        config.loop.spec.exit_cos_given = false;
    }
    if (yarnFactorIgnoredLine(config, o.yarn_factor)) |line| log.warn("{s}\n", .{line});
    const resolved_budget = streaming_budget_mod.resolveBudgetDual(
        0,
        0,
        0,
        config.overrides.memory_budget_tenths,
        config.overrides.weight_budget_tenths,
        config.overrides.ssd_budget_gb,
        config.supportsExpertStreaming(),
    ) catch null;
    if (resolved_budget) |rb| if (rb.setting_ignored) {
        if (config.overrides.memory_budget_tenths > 0)
            log.warn("[model-settings] memory_budget_gb ignored: this checkpoint does not stream experts from SSD\n", .{});
        if (config.overrides.weight_budget_tenths > 0)
            log.warn("[model-settings] weight_budget_gb ignored: this checkpoint does not stream experts from SSD\n", .{});
        if (config.overrides.ssd_budget_gb > 0)
            log.warn("[model-settings] ssd_budget_gb ignored: this checkpoint does not stream experts from SSD\n", .{});
    };
}

/// Total load-time Metal-resident weight + expert-streaming cache/scratch bytes held before serving.
pub fn streamedHeldBytes(config: *const ModelConfig, weights_bytes: u64) u64 {
    if (!config.expert_streaming) return weights_bytes;
    return weights_bytes +| config.expert_cache_bytes +| config.expert_workspace_bytes +| config.expert_bounce_bytes;
}

/// Sizes the KV-offload slab pool BEFORE `solveMemoryBudgetForPack` carves it out of the streamed expert
/// cache: bounds headroom to `min(avail, budget) / 4` so a 32 GB streamed Mac never starves expert cache
/// (even at `max_concurrent > 1`), while 128 GB Macs scale cleanly up to `conc * 1 GiB`.
pub fn replanKvOffloadForStreamedBudget(config: *ModelConfig, budget_bytes: u64, avail_bytes: ?u64) void {
    if (!config.kv_offload_active) return;
    const ceiling = avail_bytes orelse status.getTotalMemBytes();
    const eff = if (budget_bytes > 0) @min(ceiling, budget_bytes) else ceiling;
    arch_kv_offload.planOnConfig(
        config,
        .{ .mode = server_state.activeKvOffloadMode().value },
        @intCast(bills_policy.defaultKvBits(config)),
        eff / 4,
        server_state.kvOffloadRamOverrideBytes(),
    );
}

/// Refines the D97 KV-offload slab pool against actual post-weights headroom (`avail_bytes - held_bytes`)
/// before preflight and ledger billing, so `max_concurrent > 1` on a 32 GB Mac and expert-streamed models
/// (where `held_bytes` includes `expert_cache + workspace + bounce`) never oversize past the GPU limit.
pub fn replanKvOffloadForHeadroom(config: *ModelConfig, weights_bytes: u64, avail_bytes: ?u64) void {
    if (!config.kv_offload_active) return;
    const ceiling = avail_bytes orelse status.getTotalMemBytes();
    const prev_slab = config.kv_offload_slab_bytes;
    const held = streamedHeldBytes(config, weights_bytes);
    const headroom = ceiling -| held;
    arch_kv_offload.planOnConfig(
        config,
        .{ .mode = server_state.activeKvOffloadMode().value },
        @intCast(bills_policy.defaultKvBits(config)),
        headroom,
        server_state.kvOffloadRamOverrideBytes(),
    );
    // When `solveMemoryBudgetForPack` already carved `prev_slab` out of the streamed expert cache,
    // never grow past what was reserved for `kv_offload_slab_bytes` (only allow shrinking to fit `avail_bytes`),
    // while never clamping below the current geometry's static admission minimum (e.g. after `stream_mtp_head` turns on).
    const kv_bits: u8 = @intCast(bills_policy.defaultKvBits(config));
    const min_bytes: u64 = if (arch_kv_offload.minSlabPool(config, kv_bits)) |m| m.min_bytes else 0;
    const cap_slab = @max(prev_slab, min_bytes);
    if (config.expert_streaming and prev_slab > 0 and server_state.kvOffloadRamOverrideBytes() == 0) {
        if (config.kv_offload_slab_bytes > cap_slab) config.kv_offload_slab_bytes = cap_slab;
        if (config.kv_offload_slab_bytes > prev_slab) {
            log.warn("[kv-offload] slab pool raised from {d} MiB to admission minimum {d} MiB (exceeds solved reserve by {d} MiB)\n", .{
                prev_slab >> 20,
                config.kv_offload_slab_bytes >> 20,
                (config.kv_offload_slab_bytes - prev_slab) >> 20,
            });
        }
    }
}

/// The label a load line gives for who decided `max_concurrent`.
pub fn concurrencySourceText(source: model_mod.ConcurrencySource) []const u8 {
    return switch (source) {
        .flag => "--max-concurrent",
        .model_key => "the model's max_concurrent in model-settings.json",
        .server_key => "server.max_concurrent in model-settings.json",
        .default => "the default",
    };
}

/// The load's concurrency line, and the reason when it serves fewer than were asked: read once the load is placed.
pub fn logConcurrency(config: *const ModelConfig) void {
    const pick = settings_resolve.concurrencyPick(config);
    const src = concurrencySourceText(pick.source);
    if (pick.value > config.max_concurrent and arch_config.exclusiveDecode(config)) {
        log.info("[concurrency] {s} serves one request at a time: max_concurrent {d} ({s}) is fixed at 1\n", .{ config.model_type, pick.value, src });
    } else if (pick.value > config.max_concurrent) {
        log.info("[concurrency] {s}: max_concurrent {d} ({s}) is above its {d}-row decode limit; serving {d}\n", .{ config.model_type, pick.value, src, config.max_concurrent, config.max_concurrent });
    } else log.info("[concurrency] {s}: max_concurrent {d} ({s})\n", .{ config.model_type, config.max_concurrent, src });
}

/// A saved `yarn_factor` the parse did not apply is ignored with this one line, never a refusal: the file outlives the arch it was saved for.
pub fn yarnFactorIgnoredLine(config: *const ModelConfig, saved: ?u8) ?[]const u8 {
    if (saved == null or config.overrides.yarn_factor != null) return null;
    return model_settings.unavailable("yarn_factor", arch_flags.settingsFit(config)) orelse "model-settings.json yarn_factor is ignored: the config.json was parsed without it";
}

/// A context the flag or the saved ctx_size asks above the model's `max_kv_tokens`: no request could ever hold it.
pub fn contextKvTokensRefusal(buf: []u8, config: *const ModelConfig, ctx_flag: u32) ?[]const u8 {
    const pick = model_settings.contextPick(ctx_flag, config.overrides.ctx);
    return model_settings.ctxAboveKvTokensLine(buf, pick.value, config.overrides.max_kv_tokens orelse 0, pick.source);
}

/// The line that refuses a load whose `--ctx-size`, or else model-settings.json `ctx_size`, is above the window the config
/// has under the settings and `--config-overrides`; null when it fits.
pub fn contextWindowRefusal(buf: []u8, config: *const ModelConfig, ctx_flag: u32) ?[]const u8 {
    const pick = model_settings.contextPick(ctx_flag, config.overrides.ctx);
    return model_settings.ctxAboveWindowLine(buf, pick.value, config.contextWindow(), config.overrides.yarn_factor, pick.source);
}

pub const LaunchRefusal = struct {
    err: error{
        ArchitectureUnsupported,
        CoolerRequired,
        GlmKvQuantUnsupported,
        LaunchFlagUnsupported,
        PrefillChunkSettingRefused,
        ContextSizeAboveWindow,
        ContextSizeAboveKvTokens,
    },
    line: []const u8,
};

/// What a load is for: one that serves requests warms, so an arch that bills on the ledger is on it
/// (`static_bill.onLedger`); an offline one (`sushi kld`) is on none.
pub const LoadUse = enum { serves, offline };

/// Why a load of `config` is refused before it reads a weight: its arch, unsupported checkpoint format,
/// a launch flag or saved kv_quant it cannot act on, a context above its window.
/// The cold-load pre-check, the load and offline mode ask the same question.
pub fn launchRefusal(buf: []u8, config: *const ModelConfig, kv_quant: ?KVQuantConfig, ctx_flag: u32, mtp_head_kv_quant: bool) ?LaunchRefusal {
    return launchRefusalFor(buf, config, kv_quant, ctx_flag, mtp_head_kv_quant, .serves);
}

/// `launchRefusal` of a load for `use`.
pub fn launchRefusalFor(buf: []u8, config: *const ModelConfig, kv_quant: ?KVQuantConfig, ctx_flag: u32, mtp_head_kv_quant: bool, use: LoadUse) ?LaunchRefusal {
    _ = use;
    if (model_mod.archGateLine(buf, config)) |line| return .{ .err = error.ArchitectureUnsupported, .line = line };
    if (arch_config.coolerGap(config)) |why| {
        const line = std.fmt.bufPrint(buf, "[load] {s}: unsupported checkpoint format — {s}", .{ config.model_type, why }) catch why;
        return .{ .err = error.CoolerRequired, .line = line };
    }
    const launch_kv = KvCacheChoice.resolve(kv_quant, config.overrides.kv_quant);
    if (arch_flags.kvQuantRequestRefusal(config, launch_kv.config)) |why| {
        const line = std.fmt.bufPrint(buf, "[kv-cache] {s}", .{why}) catch why;
        return .{ .err = error.GlmKvQuantUnsupported, .line = line };
    }
    if (arch_flags.archFlagRefusal(config, .{
        .kv_quant = kv_quant != null,
        .kv_quant_config = launch_kv.config,
        .kv_offload = config.kv_offload_active or server_state.activeKvOffloadMode().value == .on,
        .qwen_gdn_16 = !model_mod.shared().qwen_gdn_f32,
        .mtp_head_kv_quant = mtp_head_kv_quant,
        .drop_expert = config.drop_expert != 0,
        .ssd_prefetch = config.ssd_prefetch != null,
        .mtp_min_depth = if (depth_bounds.shared().active.min > 1) depth_bounds.shared().active.min else 0,
        .mtp_max_depth = depth_bounds.shared().active.max,
        .loop = server_state.shared().loop_flag,
        .lora = config.lora.spec,
        .mtp_lora = config.lora.mtp_spec,
    })) |why| return .{ .err = error.LaunchFlagUnsupported, .line = why };
    switch (bills_ledger.prefillChunkBounds(buf, config)) {
        .refused => |line| return .{ .err = if (settings_resolve.chunkBounds(config).refused.fromFile()) error.PrefillChunkSettingRefused else error.LaunchFlagUnsupported, .line = line },
        .bounds => {},
    }
    if (contextWindowRefusal(buf, config, ctx_flag)) |line| return .{ .err = error.ContextSizeAboveWindow, .line = line };
    if (contextKvTokensRefusal(buf, config, ctx_flag)) |line| return .{ .err = error.ContextSizeAboveKvTokens, .line = line };
    return null;
}

/// Stamps `config.loop.baked_available` and, when a loop adapter is requested, probes its manifest and
/// header-only resident weight estimate (`arch_flags.probeLoop`) ONLY when `arch_flags.supportsLoop(config)`
/// is true (loop-capable architecture running on Sushi Cooler). Non-loop arches and legacy MLX packs never
/// touch the filesystem.
pub fn stampLoopAvailability(io: std.Io, config: *ModelConfig, model_dir: []const u8) void {
    const supported = arch_flags.supportsLoop(config);
    config.loop.baked_available = if (supported)
        loop_catalog.hasBakedAdapter(io, model_dir)
    else
        false;
    if (!config.loop.active) {
        config.loop.planned_active = false;
        config.loop.probed = false;
        config.loop.depth = 1;
        config.loop.trained_passes = 1;
        config.loop.core_start = 0;
        config.loop.core_end = 0;
        config.loop.resident_bytes = 0;
        config.loop.digest = 0;
        config.loop.folded_rate_n = 0;
        config.loop.folded_dspark_rate_n = 0;
        config.loop.folded_dspark_has_extras = false;
        config.loop.folded_dspark_block_size = 0;
        config.loop.delta_rms_match = false;
        config.loop.w_dtype_tag = 0;
        config.loop.exit_cos = loop_spec.default_exit_cos;
        arch_flags.probeLoop(io, config, model_dir, supported and config.loop.spec.isRequested());
    }
}

/// True iff `a` and `b` name the same model directory (by canonical `realPath` resolution when both exist on disk,
/// avoiding cross-volume APFS per-volume inode collisions, and falling back to trailing-slash-trimmed lexical
/// equality for synthetic/virtual paths in unit tests).
pub fn sameModelDir(io: std.Io, a: []const u8, b: []const u8) bool {
    const ta = std.mem.trimEnd(u8, a, "/");
    const tb = std.mem.trimEnd(u8, b, "/");
    if (ta.len == 0 or tb.len == 0) return false;
    if (std.mem.eql(u8, ta, tb)) return true;
    const cwd = std.Io.Dir.cwd();
    var da = cwd.openDir(io, ta, .{}) catch return false;
    defer da.close(io);
    var db = cwd.openDir(io, tb, .{}) catch return false;
    defer db.close(io);
    var ba: [std.fs.max_path_bytes]u8 = undefined;
    var bb: [std.fs.max_path_bytes]u8 = undefined;
    const na = da.realPath(io, &ba) catch return false;
    const nb = db.realPath(io, &bb) catch return false;
    return std.mem.eql(u8, ba[0..na], bb[0..nb]);
}

/// Binds `--lora <dir>` onto `config.lora.spec` iff `lora_flag` is requested and applies to `model_dir`
/// (`lora_model_dir.len == 0` or `sameModelDir(io, model_dir, lora_model_dir)`). Secondary discovered
/// models in a multi-model registry keep `config.lora = .{}` so they load stock without failing `launchRefusal`.
/// When `--lora` binds and no CLI `--loop*` flag was supplied (`!loop_flag_given`), clears any `model-settings.json`
/// `"loop": true` override on `config.loop` so explicit CLI `--lora` takes precedence cleanly.
pub fn bindLoraForModelWith(
    io: std.Io,
    config: *ModelConfig,
    model_dir: []const u8,
    lora_flag: @import("../lora_spec.zig").LoraSpec,
    lora_model_dir: []const u8,
    loop_flag_any_given: bool,
) void {
    const applies = lora_flag.isRequested() and
        (lora_model_dir.len == 0 or sameModelDir(io, model_dir, lora_model_dir));
    if (applies) {
        config.lora.spec = lora_flag;
        if (!loop_flag_any_given and !config.loop.active) {
            config.loop = .{ .baked_available = config.loop.baked_available };
        }
    } else if (!config.lora.active) {
        config.lora = .{};
    }
}

/// Binds `--mtp-lora <dir>` onto `config.lora.mtp_spec` iff `mtp_lora_flag` is requested and applies
/// to `model_dir` (`lora_model_dir.len == 0` or `sameModelDir(io, model_dir, lora_model_dir)`).
pub fn bindMtpLoraForModelWith(
    io: std.Io,
    config: *ModelConfig,
    model_dir: []const u8,
    mtp_lora_flag: @import("../lora_spec.zig").LoraSpec,
    lora_model_dir: []const u8,
    loop_flag_any_given: bool,
) void {
    const applies = mtp_lora_flag.isRequested() and
        (lora_model_dir.len == 0 or sameModelDir(io, model_dir, lora_model_dir));
    if (applies) {
        config.lora.mtp_spec = mtp_lora_flag;
        if (!loop_flag_any_given and !config.loop.active) {
            config.loop = .{ .baked_available = config.loop.baked_available };
        }
    } else if (!config.lora.active) {
        config.lora.mtp_spec = .{};
    }
}

pub fn bindLoraForModel(io: std.Io, config: *ModelConfig, model_dir: []const u8) void {
    const st = server_state.shared();
    bindLoraForModelWith(io, config, model_dir, st.lora_flag, st.loraModelDir(), st.loop_flag.anyFlagGiven());
    bindMtpLoraForModelWith(io, config, model_dir, st.mtp_lora_flag, st.loraModelDir(), st.loop_flag.anyFlagGiven());
}

/// Binds `--lora` for `model_dir` and probes its manifest/safetensors headers (`arch_flags.probeLora`)
/// ONLY when `arch_flags.supportsLora(config)` is true. Non-LoRA arches and non-Cooler packs never touch disk.
pub fn stampLoraAvailabilityWith(
    io: std.Io,
    config: *ModelConfig,
    model_dir: []const u8,
    lora_flag: @import("../lora_spec.zig").LoraSpec,
    lora_model_dir: []const u8,
    loop_flag_any_given: bool,
) void {
    bindLoraForModelWith(io, config, model_dir, lora_flag, lora_model_dir, loop_flag_any_given);
    const supported = arch_flags.supportsLora(config);
    if (!config.lora.active) {
        config.lora.planned_active = false;
        config.lora.probed = false;
        config.lora.probe_err = null;
        config.lora.rank = 0;
        config.lora.scale = 0;
        config.lora.resident_bytes = 0;
        config.lora.digest = 0;
        config.lora.w_dtype_tag = 0;
        config.lora.round_tag = 0;
        arch_flags.probeLora(io, config, model_dir, supported and config.lora.spec.isRequested());
    }
}

pub fn stampLoraAvailability(io: std.Io, config: *ModelConfig, model_dir: []const u8) void {
    const st = server_state.shared();
    stampLoraAvailabilityWith(io, config, model_dir, st.lora_flag, st.loraModelDir(), st.loop_flag.anyFlagGiven());
    bindMtpLoraForModelWith(io, config, model_dir, st.mtp_lora_flag, st.loraModelDir(), st.loop_flag.anyFlagGiven());
}

/// The load lines for each setting and flag the model takes no effect from.
pub fn logIgnoredSettings(config: *const ModelConfig) void {
    if (arch_flags.settingsSsdPrefetchIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    if (arch_flags.expertCacheBiasIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    if (arch_flags.settingsKvQuantIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    if (arch_flags.settingsLoopIgnoredLine(config)) |line| log.info("{s}\n", .{line});
}

/// A load's MTP decision: `--mtp`/`--no-mtp` > the per-model `mtp` > on.
pub fn mtpChoiceFor(flag: ?bool, config: *const ModelConfig) model_settings.MtpChoice {
    return model_settings.MtpChoice.resolve(flag, config.overrides.mtp, model_settings.default_mtp);
}

/// The streaming gate's verdict on a load's MTP choice (`expert_plan.mtpUnderStreaming`). The gate
/// runs before the load marks its config streamed.
pub fn mtpStreamingVerdict(choice: model_settings.MtpChoice, head_supported: bool) expert_plan.MtpUnderStreaming {
    return expert_plan.mtpUnderStreaming(choice.on, choice.source == .model_settings, choice.source == .default, head_supported);
}

/// The layouts whose experts stream beside a resident drafting head; the pack's own head is read from disk only after this.
pub fn headLayoutSupported(config: *const ModelConfig, layout: expert_plan.quant.Layout) bool {
    return admission.streamedMtpHead(config, layout);
}

/// A resident load's drafting head from its MTP decision and whether the pack ships the head: kept when both hold,
/// missing (resolved off) for the default on a pack without one, refused for an asked-for one.
pub fn residentHead(mtp: model_settings.MtpChoice, ships: bool) error{MtpHeadMissing}!struct { kept: bool, missing: bool } {
    if (mtp.on and !ships and mtp.source != .default) return error.MtpHeadMissing;
    return .{ .kept = mtp.on and ships, .missing = mtp.on and !ships };
}

/// An engine-default MTP under expert streaming resolves off (`expert_plan.mtpUnderStreaming`):
/// the head is not loaded and the load log reads `off (streaming; default)`.
pub fn mtpDefaultOffUnderStreaming(choice: model_settings.MtpChoice, expert_streaming: bool, head_kept: bool) bool {
    return expert_streaming and !head_kept and choice.on and choice.source == .default;
}

/// The load's `[mtp]` line. The switch is `--mtp` whatever drafts: an arch whose head is its own block drafter
/// (`block`) is named beside it.
pub fn mtpLoadLine(buf: []u8, state: []const u8, why: []const u8, source: []const u8, block: ?spec_types.Kind) []const u8 {
    const drafting = if (std.mem.eql(u8, state, "on")) block else null;
    return std.fmt.bufPrint(buf, "[mtp] {s} ({s}{s}){s}{s}", .{ state, why, source, if (drafting != null) ", drafting with " else "", if (drafting) |k| k.label() else "" }) catch buf[0..0];
}

/// The SSD tier's hold grid: the checkpoint stride's base, so a point the checkpoint grid made is never off the hold grid
/// (a named `--prefill-chunk-max 2048` holds 2048-grid points; a bound-free load keeps the 8192 it always had).
pub fn ssdHoldStride(config: *const ModelConfig, stride: u32) u32 {
    return @intCast(prefill_plan.effectiveSsmCheckpointStride(stride, bills_ledger.checkpointStrideBase(config)));
}

pub const VisionMode = model_settings.VisionMode;
pub const VisionModeChoice = model_settings.VisionModeChoice;

/// Pure 3-state vision mode resolver with exact precedence:
/// `--no-vision` > `--vision-dynamic` (implies vision ON) / `--vision` > `model-settings.json` `vision`
/// > `model-settings.json` `vision_dynamic` > arch default (`Facts.vision_dynamic_default`).
/// `--no-vision-dynamic` forces `.resident` whenever vision is enabled (overriding file `vision_dynamic: true` and arch default).
pub fn visionModeForFlags(
    config: *const ModelConfig,
    streamed: bool,
    vision_flag: ?bool,
    vision_dynamic_flag: ?bool,
) VisionModeChoice {
    if (!config.has_vision) return .{ .mode = .off, .source = .default };
    const dyn_default = arch_config.fact(config, "vision_dynamic_default");
    if (vision_flag == false) return .{ .mode = .off, .source = .flag };
    if (vision_dynamic_flag == true) return .{ .mode = .dynamic, .source = .flag };
    if (vision_flag == true) {
        if (vision_dynamic_flag == false) return .{ .mode = .resident, .source = .flag, .negated_dynamic_flag = true };
        if (config.overrides.vision_dynamic) |vd| {
            return .{ .mode = if (vd) .dynamic else .resident, .source = if (vd) .model_settings else .flag };
        }
        return .{ .mode = if (dyn_default) .dynamic else .resident, .source = .flag };
    }
    if (config.overrides.vision) |file_v| {
        if (!file_v) return .{ .mode = .off, .source = .model_settings };
        if (vision_dynamic_flag == false) return .{ .mode = .resident, .source = .flag, .negated_dynamic_flag = true };
        if (config.overrides.vision_dynamic) |vd| {
            return .{ .mode = if (vd) .dynamic else .resident, .source = .model_settings };
        }
        return .{ .mode = if (dyn_default) .dynamic else .resident, .source = .model_settings };
    }
    if (config.overrides.vision_dynamic) |vd| {
        if (vd) {
            if (vision_dynamic_flag == false) {
                return if (visionDefaultOn(config, streamed))
                    .{ .mode = .resident, .source = .flag, .negated_dynamic_flag = true }
                else
                    .{ .mode = .off, .source = .default };
            }
            return .{ .mode = .dynamic, .source = .model_settings };
        }
        return if (visionDefaultOn(config, streamed))
            .{ .mode = .resident, .source = .model_settings }
        else
            .{ .mode = .off, .source = .default };
    }
    if (!visionDefaultOn(config, streamed)) return .{ .mode = .off, .source = .default };
    if (vision_dynamic_flag == false) return .{ .mode = .resident, .source = .flag, .negated_dynamic_flag = true };
    return .{ .mode = if (dyn_default) .dynamic else .resident, .source = .default };
}

/// Process-wide 3-state vision mode resolver reading launch flags (`--vision`/`--no-vision`,
/// `--vision-dynamic`/`--no-vision-dynamic`), `model-settings.json`, and arch defaults.
pub fn visionModeFor(config: *const ModelConfig, streamed: bool) VisionModeChoice {
    const s = model_settings.shared();
    return visionModeForFlags(config, streamed, s.vision_flag, s.vision_dynamic_flag);
}

/// The load's vision choice: `--vision`/`--no-vision` (and `--vision-dynamic` implying vision ON) >
/// the per-model `vision` > `vision_dynamic` > on, except off on a streamed load without `vision_on_streamed`.
pub fn visionChoiceFor(config: *const ModelConfig, streamed: bool) model_settings.VisionChoice {
    const s = model_settings.shared();
    const eff_flag: ?bool = s.vision_flag orelse if (s.vision_dynamic_flag == true) true else null;
    const eff_setting: ?bool = config.overrides.vision orelse if (config.overrides.vision_dynamic == true and s.vision_dynamic_flag != false) true else null;
    return model_settings.VisionChoice.resolve(eff_flag, eff_setting, visionDefaultOn(config, streamed));
}

pub fn visionDefaultOn(config: *const ModelConfig, streamed: bool) bool {
    return !streamed or arch_config.fact(config, "vision_on_streamed");
}

/// Should a cold load enable the checkpoint's vision tower (either resident or dynamic)?
pub fn coldLoadVision(config: *const ModelConfig, streamed: bool) bool {
    return config.has_vision and visionModeFor(config, streamed).on();
}

/// Should a cold load hold the vision tower weights permanently resident (false for `.off` and `.dynamic`)?
pub fn coldLoadResidentVision(config: *const ModelConfig, streamed: bool) bool {
    return config.has_vision and visionModeFor(config, streamed).mode == .resident;
}

/// Clears vision tower residency and dynamic-attach state across the load's live `ModelConfig` copies when
/// vision weights are missing so ledger planning and tower billing match `vision_ptr == null`.
pub fn clearMissingVisionTower(config: *ModelConfig, trunk_config: *ModelConfig) void {
    config.keeps_tower = false;
    config.vision_dynamic = false;
    config.vision_attach_bytes = 0;
    trunk_config.keeps_tower = false;
    trunk_config.vision_dynamic = false;
    trunk_config.vision_attach_bytes = 0;
}

pub const PreflightServing = struct { serving: ?services_mod.LoadServingBill, needed: u64 };

/// A load's requirement on a preflight reading, and its explicit context's serving bill: the context is priced on the room
/// the reading leaves once the weights are resident. A load on the ledger prices its measured arena beside the context
/// at its chunk's choice (D98), after its weights, and refuses there by name.
pub fn preflightServing(config: *const ModelConfig, weights: u64, mtp_on: bool, avail: bills_machine.SushiAvailable, bill_fn: ?services_mod.LoadServingBillFn) PreflightServing {
    const resident = weights;
    const serving = if (bill_fn) |bill| @import("../arch/sched_abi.zig").callLoadServingBill(bill, config, if (avail.bytes) |b| b -| resident else 0) else null;
    return .{ .serving = serving, .needed = bills_ledger.loadRequirementBytes(config, weights, mtp_on, if (serving) |b| b.needed else 0) };
}

/// Whether the model's family ships a smaller quantized pack than `model_dir`.
pub fn smallerPackOf(model_dir: []const u8) bills_refusal.LoadMemoryRefusal.SmallerPack {
    const smaller = arch_packs.smallerPack(model_dir) orelse return .unknown;
    return if (smaller) .exists else .none;
}

/// Zero-syscall shard byte total from an already-opened `CheckpointCatalog`.
pub fn modelDiskBytesFromCatalog(catalog: *const CheckpointCatalog) u64 {
    var total: u64 = 0;
    for (catalog.shards) |shard| total += shard.file_size;
    return total;
}

fn isSafeRelativeShardPath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfAny(u8, path, "\\\x00") != null) return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, "..") or std.mem.eql(u8, part, ".")) return false;
    }
    return true;
}

/// Sum of `*.safetensors` bytes in `model_dir` — the MLX weight footprint used
/// by the load pre-flight. Returns 0 if the dir can't be read (treated as
/// "unknown" by the caller, which then skips the check). Symlinked weights
/// count (statFile follows links) — an HF hub-cache snapshot is ALL symlinks.
pub fn modelDiskBytes(io: std.Io, model_dir: []const u8) u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return modelDiskBytesFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    // A pack's index names the shards the loader reads (including subdirectory
    // shards such as `mtp/weights.safetensors`); a stray shard beside them
    // (issue #274) is dead weight and must not be billed.
    var referenced: ?std.StringHashMapUnmanaged(void) = disk_placement.indexShardSet(io, dir);
    defer if (referenced) |*r| disk_placement.freeShardSet(r);
    var total: u64 = 0;
    if (referenced) |r| {
        var keys = r.keyIterator();
        while (keys.next()) |k| {
            const rel = k.*;
            if (!isSafeRelativeShardPath(rel)) continue;
            if (!std.mem.endsWith(u8, rel, ".safetensors")) continue;
            const st = dir.statFile(io, rel, .{}) catch continue;
            if (st.kind != .file) continue;
            total +|= @intCast(st.size);
        }
        return total;
    }
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        total +|= @intCast(st.size);
    }
    return total;
}

/// Opens the single-pass `CheckpointCatalog` once for a load or cold-load gate. Returns null when
/// `model_dir` cannot be opened up front so earlier refusal paths keep their exact error precedence
/// and real weight readers surface the underlying filesystem/header error directly.
pub fn openLoadCatalog(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) ?CheckpointCatalog {
    return CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{
        .scan_subdirs = config.pack_revision != null,
        .tolerate_bad_index = config.expert_layout != .trellis_k4,
    }) catch null;
}

/// Thread-scoped single-pass `CheckpointCatalog` handle shared by all four load entrypoints
/// (`serve`, `offline`, `kld`, `contract_test`). Must be initialized in place via `enter()` so the
/// thread-local catalog pointer remains valid until `deinit()`.
pub const LoadCatalogScope = struct {
    owned: ?CheckpointCatalog = null,
    active: ?*const CheckpointCatalog = null,
    scope: ?CheckpointCatalog.Scope = null,

    pub fn enter(
        self: *LoadCatalogScope,
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: *const ModelConfig,
        borrowed: ?*const CheckpointCatalog,
    ) void {
        self.owned = if (borrowed == null) openLoadCatalog(io, allocator, model_dir, config) else null;
        self.active = borrowed orelse if (self.owned) |*c| c else null;
        self.scope = if (self.active) |c| c.enter() else null;
    }

    pub fn deinit(self: *LoadCatalogScope) void {
        if (self.scope) |s| s.end();
        self.scope = null;
        if (self.owned) |*c| c.deinit();
        self.owned = null;
        self.active = null;
    }
};

/// Temporarily applies a resolved `overrides.mtp` flag on `config` during weight loading and `initTrunk`,
/// then restores the original setting on scope exit (including early errors) without copying `ModelConfig`.
pub const ScopedMtpOverride = struct {
    config: *ModelConfig,
    saved: ?bool,

    pub fn enter(config: *ModelConfig, resolved_on: bool) ScopedMtpOverride {
        const saved = config.overrides.mtp;
        config.overrides.mtp = resolved_on;
        return .{ .config = config, .saved = saved };
    }

    pub fn end(self: ScopedMtpOverride) void {
        self.config.overrides.mtp = self.saved;
    }
};

/// Distinguishes the four load entrypoints sharing `model_load`'s core loading and runtime setup primitives.
pub const LoadProfile = enum {
    serve,
    offline,
    kld,
    contract_test,

    pub fn publishesEngine(self: LoadProfile) bool {
        return switch (self) {
            .serve, .contract_test => true,
            .offline, .kld => false,
        };
    }

    pub fn appliesWiredPolicy(self: LoadProfile) bool {
        return switch (self) {
            .serve, .offline, .kld => true,
            .contract_test => false,
        };
    }

    pub fn appliesHeadKvQuant(self: LoadProfile) bool {
        return switch (self) {
            .serve, .offline => true,
            .kld, .contract_test => false,
        };
    }
};

/// Nine tenths of the freed bytes back from the wired set; other processes wire and unwire too.
pub fn unwireSettled(wired_before: u64, wired_now: u64, freed: u64) bool {
    return wired_before -| wired_now >= freed / 10 * 9;
}

/// Upper bound on `SUSHI_PREFILL_UBENCH=<N>` iterations so passing a token count (e.g. `4096`)
/// instead of an iteration count does not run thousands of cold prefill chunks.
pub const PREFILL_UBENCH_MAX_ITERS: usize = 64;

pub const PrefillUbenchIters = struct { n: usize, capped: bool, asked: usize };

pub fn parsePrefillUbenchIters(raw: []const u8) PrefillUbenchIters {
    const parsed = std.fmt.parseInt(usize, raw, 10) catch return .{ .n = 3, .capped = false, .asked = 3 };
    const clamped = @max(1, parsed);
    if (clamped > PREFILL_UBENCH_MAX_ITERS) {
        return .{ .n = PREFILL_UBENCH_MAX_ITERS, .capped = true, .asked = clamped };
    }
    return .{ .n = clamped, .capped = false, .asked = clamped };
}

/// `_ARMS` list: each comma-separated entry is an arm, `0` the reference, anything else the shipped one.
pub fn parseUbenchArms(raw: []const u8, out: *[16]?bool) usize {
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, raw, ',');
    while (it.next()) |a| {
        if (n == out.len) break;
        out[n] = a[0] != '0';
        n += 1;
    }
    return @max(n, 1);
}

/// What a load line and `/props` read for the MTP and KV keys.
const LaunchPicks = struct {
    mtp: model_settings.MtpChoice,
    kv: KvCacheChoice,

    fn of(mtp_flag: ?bool, kv_flag: ?KVQuantConfig, config: *const ModelConfig) LaunchPicks {
        return .{
            .mtp = mtpChoiceFor(mtp_flag, config),
            .kv = KvCacheChoice.resolve(kv_flag, config.overrides.kv_quant),
        };
    }
};

test "the load's [mtp] line names the arch's own drafter beside the switch, and nothing more for an MTP head or a switch that is off" {
    var buf: [192]u8 = undefined;
    try testing.expectEqualStrings("[mtp] on (--mtp), drafting with DSpark", mtpLoadLine(&buf, "on", "", "--mtp", .dspark));
    try testing.expectEqualStrings("[mtp] on (default), drafting with DSpark", mtpLoadLine(&buf, "on", "", "default", .dspark));
    try testing.expectEqualStrings("[mtp] on (default)", mtpLoadLine(&buf, "on", "", "default", null));
    try testing.expectEqualStrings("[mtp] off (streaming; default)", mtpLoadLine(&buf, "off", "streaming; ", "default", null));
    try testing.expectEqualStrings("[mtp] off (--no-mtp)", mtpLoadLine(&buf, "off", "", "--no-mtp", .dspark));
    try testing.expectEqualStrings("[mtp] off (model settings)", mtpLoadLine(&buf, "off", "", "model settings", .dspark));
}

test "a drafting head streams beside the experts only for the layouts its arch reads" {
    const rows = [_]struct { model_type: []const u8, exl3: bool, mxfp4_w123: bool }{
        .{ .model_type = "qwen4_exp", .exl3 = true, .mxfp4_w123 = false },
        .{ .model_type = "deepseek_v41", .exl3 = true, .mxfp4_w123 = true },
    };
    for (rows) |r| {
        if (@import("../arch/vtable.zig").ofModelType(r.model_type) == null) continue;
        const config = ModelConfig{ .model_type = r.model_type };
        for (std.enums.values(expert_plan.quant.Layout)) |layout| {
            const want = (layout == .trellis_k4 and r.exl3) or (layout == .mxfp4_w123 and r.mxfp4_w123);
            try testing.expectEqual(want, headLayoutSupported(&config, layout));
        }
    }
}

test "a resident load keeps the drafting head the pack ships, drops a default one it lacks and refuses an asked-for one" {
    const on_default: model_settings.MtpChoice = .{ .on = true, .source = .default };
    const on_flag: model_settings.MtpChoice = .{ .on = true, .source = .flag };
    const off_flag: model_settings.MtpChoice = .{ .on = false, .source = .flag };
    const kept = try residentHead(on_default, true);
    try testing.expect(kept.kept and !kept.missing);
    const dropped = try residentHead(on_default, false);
    try testing.expect(!dropped.kept and dropped.missing);
    try expectError(error.MtpHeadMissing, residentHead(on_flag, false));
    const off = try residentHead(off_flag, true);
    try testing.expect(!off.kept and !off.missing);
}

test "a streamed load drops only the engine-default MTP, never an asked-for one" {
    try testing.expect(mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, true, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, true, true));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, false, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .flag }, true, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = false, .source = .default }, true, false));
}

test "an explicit launch flag outranks model-settings.json for MTP and KV" {
    var file = ModelConfig{};
    file.overrides.mtp = false;
    file.overrides.kv_quant = .dense;

    const unflagged = LaunchPicks.of(null, null, &file);
    try testing.expect(!unflagged.mtp.on);
    try testing.expectEqual(settings_resolve.Source.model_settings, unflagged.mtp.source);
    try testing.expectEqualStrings("model-settings.json", unflagged.kv.sourceName());

    const flagged = LaunchPicks.of(true, KVQuantConfig.affine(4), &file);
    try testing.expect(flagged.mtp.on);
    try testing.expectEqualStrings("--mtp", flagged.mtp.sourceName());
    try testing.expectEqualStrings("kv4", flagged.kv.label());
    try testing.expectEqualStrings("--kv-quant", flagged.kv.sourceName());
}

test "the width a load warms its spec verify at is the one it resolved, a file kv_quant included" {
    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expectEqual(KVQuantConfig.engine_default, bills_policy.kvCacheForLaunch(&cfg, null).config);
    cfg.overrides.kv_quant = KVQuantConfig.affine(4);
    try testing.expectEqual(KVQuantConfig.affine(4), bills_policy.kvCacheForLaunch(&cfg, null).config);
    try testing.expectEqual(KVQuantConfig.affine(6), bills_policy.kvCacheForLaunch(&cfg, KVQuantConfig.affine(6)).config);
}

test "a model-settings kv_quant an arch cannot store is dropped at stamping, never a refused load" {
    try test_note.needArchs(&.{ "mistral5", "qwen4" });
    var m5 = ModelConfig{ .model_type = "mistral5" };
    applyModelSettings(&m5, .{ .kv_quant = .{ .scheme = .affine, .bits = 8, .group_size = 32 } });
    try testing.expect(m5.overrides.kv_quant == null);
    applyModelSettings(&m5, .{ .kv_quant = KVQuantConfig.symI8() });
    try testing.expectEqual(@as(u8, 8), m5.overrides.kv_quant.?.bits);
    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    applyModelSettings(&qwen, .{ .kv_quant = KVQuantConfig.affine(4) });
    try testing.expectEqual(@as(u8, 4), qwen.overrides.kv_quant.?.bits);
}

test "a saved expert_cache_bias auto or verylow stays active on cache_bias models and clears when cache_bias is false" {
    if (@import("../arch/meta.zig").ofModelType("hy_v4_flash") != null) {
        var hy = ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4 };
        applyModelSettings(&hy, .{ .expert_cache_bias = .{ .preset = .auto } });
        try testing.expectEqual(@as(?model_settings.ExpertCacheBias, .{ .preset = .auto }), hy.overrides.expert_cache_bias);
        applyModelSettings(&hy, .{ .expert_cache_bias = .{ .preset = .verylow } });
        try testing.expectEqual(@as(?model_settings.ExpertCacheBias, .{ .preset = .verylow }), hy.overrides.expert_cache_bias);
        var hy_bf16 = ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
        applyModelSettings(&hy_bf16, .{ .expert_cache_bias = .{ .preset = .auto } });
        try testing.expect(hy_bf16.overrides.expert_cache_bias == null);
    }
    if (@import("../arch/meta.zig").ofModelType("glm5_next") != null) {
        var glm = ModelConfig{ .model_type = "glm5_next" };
        applyModelSettings(&glm, .{ .expert_cache_bias = .{ .preset = .auto } });
        try testing.expect(glm.overrides.expert_cache_bias == null);
    }
    if (@import("../arch/meta.zig").ofModelType("qwen4_exp") != null) {
        var qw = ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4 };
        applyModelSettings(&qw, .{ .expert_cache_bias = .{ .preset = .auto } });
        try testing.expectEqual(@as(?model_settings.ExpertCacheBias, .{ .preset = .auto }), qw.overrides.expert_cache_bias);
    }
}

test "a saved yarn_factor an arch cannot read is ignored with a line naming why; one the parse applied says nothing" {
    try test_note.needArchs(&.{ "dsv41", "qwen4" });
    var dsv = ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(std.mem.indexOf(u8, yarnFactorIgnoredLine(&dsv, 4).?, "YaRN") != null);
    try testing.expect(yarnFactorIgnoredLine(&dsv, null) == null);
    var qwen = ModelConfig{ .model_type = "qwen4_exp", .overrides = .{ .yarn_factor = 4 } };
    try testing.expect(yarnFactorIgnoredLine(&qwen, 4) == null);
}

test "an explicit --mtp keeps the head on a streamed load, or refuses when it cannot" {
    const asked = mtpChoiceFor(true, &ModelConfig{});
    try testing.expectEqual(expert_plan.MtpUnderStreaming.keep, mtpStreamingVerdict(asked, true));
    try testing.expectEqual(expert_plan.MtpUnderStreaming.refuse, mtpStreamingVerdict(asked, false));
    var streamed = ModelConfig{};
    streamed.expert_streaming = true;
    try testing.expect(mtpChoiceFor(true, &streamed).on);
}

test "coldLoadVision honors --no-vision, --vision and the per-model vision, resident and streamed" {
    const saved = model_settings.shared().vision_flag;
    defer model_settings.shared().vision_flag = saved;
    var cfg = ModelConfig{ .has_vision = true };
    model_settings.shared().vision_flag = null;
    try testing.expect(coldLoadVision(&cfg, false));
    try testing.expect(!coldLoadVision(&cfg, true));
    try testing.expect(!coldLoadVision(&ModelConfig{}, false));
    model_settings.shared().vision_flag = false;
    try testing.expect(!coldLoadVision(&cfg, false));
    model_settings.shared().vision_flag = true;
    try testing.expect(coldLoadVision(&cfg, true));
    try testing.expect(!coldLoadVision(&ModelConfig{}, true));
    model_settings.shared().vision_flag = null;
    cfg.overrides.vision = true;
    try testing.expect(coldLoadVision(&cfg, true));
    cfg.overrides.vision = false;
    try testing.expect(!coldLoadVision(&cfg, false));
}

test "unwireSettled: the unload waits until most of the freed bytes left the wired set" {
    const gib: u64 = 1 << 30;
    try testing.expect(!unwireSettled(53 * gib, 37 * gib, 50 * gib)); // t+0.1 s in the measured unload
    try testing.expect(unwireSettled(53 * gib, 7 * gib, 50 * gib)); // t+0.7 s
    try testing.expect(unwireSettled(53 * gib, 60 * gib, 0)); // nothing freed, nothing to wait for
    try testing.expect(!unwireSettled(10 * gib, 12 * gib, 5 * gib)); // wired grew: never underflows
}

test "prefill ubench iteration parser caps token-sized values and keeps normal counts" {
    try testing.expectEqual(PrefillUbenchIters{ .n = 3, .capped = false, .asked = 3 }, parsePrefillUbenchIters("3"));
    try testing.expectEqual(PrefillUbenchIters{ .n = 1, .capped = false, .asked = 1 }, parsePrefillUbenchIters("0"));
    try testing.expectEqual(PrefillUbenchIters{ .n = 3, .capped = false, .asked = 3 }, parsePrefillUbenchIters("bad"));
    try testing.expectEqual(PrefillUbenchIters{ .n = 64, .capped = false, .asked = 64 }, parsePrefillUbenchIters("64"));
    try testing.expectEqual(PrefillUbenchIters{ .n = 64, .capped = true, .asked = 4096 }, parsePrefillUbenchIters("4096"));
}

test "prefill ubench arms parse one entry per comma, 0 the reference and an empty list the shipped arm" {
    var arms: [16]?bool = @splat(null);
    try testing.expectEqual(@as(usize, 4), parseUbenchArms("0,1,1,0", &arms));
    try testing.expectEqualSlices(?bool, &.{ false, true, true, false }, arms[0..4]);
    arms = @splat(null);
    try testing.expectEqual(@as(usize, 1), parseUbenchArms("", &arms));
    try testing.expectEqual(@as(?bool, null), arms[0]);
    try testing.expectEqual(@as(usize, 16), parseUbenchArms("1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0", &arms));
}

test "a saved ctx_size above the window the loaded config has is refused by name; a flag, an auto context and a fitting value are not" {
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144, .overrides = .{ .ctx = 1048576 } };
    const line = contextWindowRefusal(&buf, &c, 0).?;
    try testing.expectEqualStrings("[model-settings] ctx_size 1048576 is above the 262144-token window this model has without yarn_factor; lower ctx_size or set yarn_factor", line);

    c.rope_yarn = true;
    c.yarn_factor = 2;
    c.yarn_orig_max_pos = 262144;
    c.max_position_embeddings = 524288;
    c.overrides.yarn_factor = 2;
    try testing.expectEqualStrings("[model-settings] ctx_size 1048576 is above the 524288-token window this model has with yarn_factor 2; lower ctx_size or yarn_factor", contextWindowRefusal(&buf, &c, 0).?);

    c.rope_yarn = false;
    c.yarn_factor = 1;
    c.yarn_orig_max_pos = 0;
    c.max_position_embeddings = 262144;
    c.overrides.yarn_factor = 1;
    try testing.expectEqualStrings("[model-settings] ctx_size 1048576 is above the 262144-token window this model has with yarn_factor 1; lower ctx_size or raise yarn_factor", contextWindowRefusal(&buf, &c, 0).?);
    c.overrides.ctx = 262144;
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);

    c.rope_yarn = true;
    c.yarn_factor = 2;
    c.yarn_orig_max_pos = 262144;
    c.max_position_embeddings = 524288;
    c.overrides.yarn_factor = 2;
    c.overrides.ctx = 524288;
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);
    c.overrides.ctx = 0;
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);
    // An explicit launch flag outranks the file, so the file's value is not what loads.
    c.overrides.ctx = 1048576;
    try testing.expect(contextWindowRefusal(&buf, &c, 100000) == null);
}

test "an explicit --ctx-size above the window is refused by name, under the yarn_factor in force; 0 and a fitting value are not" {
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144 };
    try testing.expectEqualStrings("--ctx-size 1048576 is above the 262144-token window this model has without yarn_factor; lower --ctx-size or set yarn_factor", contextWindowRefusal(&buf, &c, 1048576).?);
    try testing.expect(contextWindowRefusal(&buf, &c, 262144) == null);
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);

    c.rope_yarn = true;
    c.yarn_factor = 2;
    c.yarn_orig_max_pos = 262144;
    c.max_position_embeddings = 524288;
    c.overrides.yarn_factor = 2;
    try testing.expectEqualStrings("--ctx-size 1048576 is above the 524288-token window this model has with yarn_factor 2; lower --ctx-size or yarn_factor", contextWindowRefusal(&buf, &c, 1048576).?);
    try testing.expect(contextWindowRefusal(&buf, &c, 524288) == null);

    // The flag outranks the file: a fitting flag loads whatever the file holds, a too-large one is the flag's refusal.
    c.overrides.ctx = 1048576;
    try testing.expect(contextWindowRefusal(&buf, &c, 100000) == null);
    try testing.expect(std.mem.startsWith(u8, contextWindowRefusal(&buf, &c, 2000000).?, "--ctx-size 2000000 "));
}

test "a prefill chunk min the arch cannot run is a refusal the next load retries when the file names it, fixed when the flag does" {
    try test_note.needArchs(&.{"qwen4"});
    const saved = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_attention_heads = 24, .head_dim = 192 };
    var buf: [512]u8 = undefined;
    settings_resolve.shared().launch = .{};
    cfg.overrides.prefill_chunk_min = 8192;
    const file = launchRefusal(&buf, &cfg, null, 0, false) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.PrefillChunkSettingRefused, file.err);
    cfg.overrides.prefill_chunk_min = null;
    settings_resolve.shared().launch = .{ .prefill_chunk_min = 8192 };
    const flag = launchRefusal(&buf, &cfg, null, 0, false) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.LaunchFlagUnsupported, flag.err);
}

test "a launch flag or saved kv_quant the arch cannot act on is refused with its line, the same answer for the pre-check and the load" {
    if (@import("../arch/vtable.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var buf: [384]u8 = undefined;
    const dsv = ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(launchRefusal(&buf, &dsv, KVQuantConfig.symI8(), 0, false) == null);
    const r8 = launchRefusal(&buf, &dsv, KVQuantConfig.affine(8), 0, false).?;
    try testing.expect(r8.err == error.GlmKvQuantUnsupported);
    const r = launchRefusal(&buf, &dsv, KVQuantConfig.affine(4), 0, false).?;
    try testing.expect(r.err == error.GlmKvQuantUnsupported);
    try testing.expect(std.mem.indexOf(u8, r.line, "deepseek_v41 only supports --kv-quant 8") != null);
    try testing.expect(launchRefusal(&buf, &dsv, null, 0, false) == null);
}

test "launchRefusal refuses --kv-offload on with default sym_i8 on unsupported arches, and allows kv4/kv6/off" {
    var buf: [384]u8 = undefined;
    const saved_mode = server_state.shared().kv_offload_flag;
    defer server_state.shared().kv_offload_flag = saved_mode;
    server_state.shared().kv_offload_flag = .on;

    for ([_][]const u8{"qwen4_exp"}) |mt| {
        if (@import("../arch/vtable.zig").ofModelType(mt) == null) continue;
        const cfg = ModelConfig{ .model_type = mt, .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
        const r_def = launchRefusal(&buf, &cfg, null, 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.LaunchFlagUnsupported, r_def.err);
        try testing.expect(std.mem.indexOf(u8, r_def.line, "--kv-quant 4|6|off") != null);
        const r_8 = launchRefusal(&buf, &cfg, KVQuantConfig.symI8(), 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.LaunchFlagUnsupported, r_8.err);
        try testing.expect(launchRefusal(&buf, &cfg, KVQuantConfig.affine(4), 0, false) == null);
        try testing.expect(launchRefusal(&buf, &cfg, KVQuantConfig.affine(6), 0, false) == null);
        try testing.expect(launchRefusal(&buf, &cfg, .dense, 0, false) == null);
    }
    if (@import("../arch/vtable.zig").ofModelType("deepseek_v41") != null) {
        const dsv = ModelConfig{ .model_type = "deepseek_v41" };
        try testing.expect(launchRefusal(&buf, &dsv, null, 0, false) == null);
        const r_ds8 = launchRefusal(&buf, &dsv, KVQuantConfig.symI8(), 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.LaunchFlagUnsupported, r_ds8.err);
    }
}

test "a model of no served arch is refused as such before any launch flag it cannot act on" {
    var buf: [384]u8 = undefined;
    const other = ModelConfig{ .model_type = "mistral", .drop_expert = 4 };
    const r = launchRefusal(&buf, &other, KVQuantConfig.affine(8), 0, false).?;
    try testing.expect(r.err == error.ArchitectureUnsupported);
    try testing.expect(std.mem.startsWith(u8, r.line, "model_type \"mistral\" is not served by this build ("));
}

test "model settings: max_concurrent is the launch flag, else the model key, else the saved server key, else 1; a value is held to the batch width" {
    try test_note.needArchs(&.{"qwen4"});
    const saved = server_state.shared().max_concurrent_flag;
    defer server_state.shared().max_concurrent_flag = saved;
    defer server_state.setMaxConcurrentFile(server_state.maxConcurrentFile());
    server_state.shared().max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);

    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u32, 1), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.default, qwen.max_concurrent_source);

    server_state.setMaxConcurrentFile(3);
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u32, 3), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.server_key, qwen.max_concurrent_source);

    applyModelSettings(&qwen, .{ .max_concurrent = 2 });
    try testing.expectEqual(@as(u32, 2), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.model_key, qwen.max_concurrent_source);

    // A model that owns its state only at runtime is not fixed by the config.
    try testing.expect(!arch_config.exclusiveDecode(&ModelConfig{ .model_type = "deepseek_v41" }));

    // An explicit launch flag outranks the model's key and the saved server key.
    server_state.shared().max_concurrent_flag = 4;
    applyModelSettings(&qwen, .{ .max_concurrent = 2 });
    try testing.expectEqual(@as(u32, 4), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.flag, qwen.max_concurrent_source);

    server_state.shared().max_concurrent_flag = null;
    var ds = ModelConfig{ .model_type = "deepseek_v41", .expert_resident = true };
    applyModelSettings(&ds, .{ .max_concurrent = 4 });
    try testing.expectEqual(@as(u32, 4), ds.max_concurrent);

    // A model runs no more rows than its batched tick carries, whoever asked for more.
    var batched = ModelConfig{ .model_type = "qwen4_exp" };
    const qcap = arch_flags.settingsFit(&batched).max_concurrent_cap;
    const over = qcap + 4;
    applyModelSettings(&batched, .{ .max_concurrent = over });
    try testing.expectEqual(qcap, batched.max_concurrent);
    server_state.setMaxConcurrentFile(over);
    applyModelSettings(&batched, .{});
    try testing.expectEqual(qcap, batched.max_concurrent);
    server_state.shared().max_concurrent_flag = over;
    applyModelSettings(&batched, .{});
    try testing.expectEqual(qcap, batched.max_concurrent);
    server_state.shared().max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);

    // max_kv_tokens is the key alone; unset is no cap.
    applyModelSettings(&qwen, .{ .max_kv_tokens = 65_536 });
    try testing.expectEqual(@as(u64, 65_536), qwen.max_kv_tokens);
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u64, 0), qwen.max_kv_tokens);
}

test "a context above the model's max_kv_tokens is refused by name, from the flag or the saved ctx_size; one under it, an unset cap or an auto context is not" {
    try test_note.needArchs(&.{"qwen4"});
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144 };
    c.overrides.max_kv_tokens = 4096;
    const r = launchRefusal(&buf, &c, null, 16384, false) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ContextSizeAboveKvTokens, r.err);
    try testing.expectEqualStrings("--ctx-size 16384 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", r.line);
    c.overrides.ctx = 8192;
    try testing.expectEqualStrings("[model-settings] ctx_size 8192 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower ctx_size or raise max_kv_tokens", (launchRefusal(&buf, &c, null, 0, false) orelse return error.TestExpectedRefusal).line);
    try testing.expect(launchRefusal(&buf, &c, null, 4096, false) == null);
    c.overrides.ctx = 0;
    try testing.expect(launchRefusal(&buf, &c, null, 0, false) == null);
    c.overrides.max_kv_tokens = null;
    try testing.expect(launchRefusal(&buf, &c, null, 16384, false) == null);
}

test "a context above an applied max_kv_tokens is refused as the cap, one above the model's window as the window" {
    try test_note.needArchs(&.{"qwen4"});
    var buf: [384]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    applyModelSettings(&c, .{ .max_kv_tokens = 4096 });
    try testing.expectEqual(@as(u64, 4096), c.max_kv_tokens);
    // Sushi Cooler (ledger archs) must refuse a context past max_kv_tokens as ContextSizeAboveKvTokens,
    // never hijacked by ledgerWindowRefusal.
    {
        const kv = launchRefusal(&buf, &c, null, 16384, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveKvTokens, kv.err);
        try testing.expectEqualStrings("--ctx-size 16384 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", kv.line);
        const win = launchRefusal(&buf, &c, null, 1_048_576, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveWindow, win.err);
        try testing.expectEqualStrings("--ctx-size 1048576 is above the 262144-token window this model has without yarn_factor; lower --ctx-size or set yarn_factor", win.line);
        try testing.expect(launchRefusal(&buf, &c, null, 4096, false) == null);
    }
    // With serve_defaults.context < ctx <= max_kv_tokens < contextWindow, explicit --ctx-size / ctx_size
    // within max_kv_tokens and contextWindow is admitted on Sushi Cooler; values above max_kv_tokens still
    // refuse with ContextSizeAboveKvTokens, and values above contextWindow refuse with ContextSizeAboveWindow.
    if (@import("../arch/vtable.zig").ofModelType("qwen4_exp") != null) {
        var cl = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
        cl.serve_defaults.context = 200_000;
        applyModelSettings(&cl, .{ .max_kv_tokens = 220_000 });
        const above_kv = launchRefusal(&buf, &cl, null, 250_000, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveKvTokens, above_kv.err);
        try testing.expect(launchRefusal(&buf, &cl, null, 210_000, false) == null);
    }
}

test "a fixed context between serve_defaults.context and the model window is admitted on Sushi Cooler, while contexts past the window are refused" {
    if (@import("../arch/vtable.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var buf: [384]u8 = undefined;
    var c = ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_048_576,
        .serve_defaults = arch_config.releaseServeDefaults("dsv41"),
    };
    try testing.expect(bills_ledger.ledgerArch(&c));
    try testing.expectEqual(@as(u32, 1_000_000), c.defaultContext());
    try testing.expectEqual(@as(u32, 1_048_576), c.contextWindow());

    // Explicit --ctx-size or model-settings ctx_size between serve_defaults.context (1M) and window (1,048,576) is admitted.
    try testing.expect(launchRefusal(&buf, &c, null, 1_048_576, false) == null);
    try testing.expect(launchRefusal(&buf, &c, null, 1_024_000, false) == null);
    c.overrides.ctx = 1_048_576;
    try testing.expect(launchRefusal(&buf, &c, null, 0, false) == null);
    c.overrides.ctx = 0;
    try testing.expect(launchRefusal(&buf, &c, null, 1_000_000, false) == null);
    try testing.expect(launchRefusal(&buf, &c, null, 0, false) == null);

    // Above max_position_embeddings is still refused cleanly (both serving and offline).
    const over = launchRefusal(&buf, &c, null, 1_048_577, false) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ContextSizeAboveWindow, over.err);
    c.overrides.ctx = 1_048_577;
    const over_setting = launchRefusal(&buf, &c, null, 0, false) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ContextSizeAboveWindow, over_setting.err);
    c.overrides.ctx = 0;
    try testing.expect(launchRefusalFor(&buf, &c, null, 1_048_576, false, .offline) == null);
    try testing.expectEqual(error.ContextSizeAboveWindow, (launchRefusalFor(&buf, &c, null, 1_048_577, false, .offline) orelse return error.TestExpectedRefusal).err);
}

test "load_clock accounts plan_ns and catalog_ns, avoids nested catalog double-counting, and formats them" {
    const ms_ns = std.time.ns_per_ms;
    const sample: load_clock.Phases = .{
        .catalog_ns = 12 * ms_ns,
        .headers_ns = 10 * ms_ns,
        .read_ns = 200 * ms_ns,
        .read_bytes = 2_000_000_000,
        .build_ns = 50 * ms_ns,
        .plan_ns = 34 * ms_ns,
        .pipelines_ns = 20 * ms_ns,
        .compiled = 7,
        .warm_ns = 100 * ms_ns,
        .wired_ns = 5 * ms_ns,
        .cache_ns = 40 * ms_ns,
        .total_ns = 500 * ms_ns,
    };
    // 500 - (12 + 10 + 200 + 50 + 34 + 20 + 100 + 5 + 40) = 29 ms.
    try testing.expectEqual(29 * ms_ns, sample.otherNs());

    var buf: [512]u8 = undefined;
    const text = load_clock.line(&buf, &sample);
    try testing.expect(std.mem.indexOf(u8, text, "catalog 12 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "plan 34 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "other 29 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "total 500 ms") != null);

    // Nested beginCatalog() spans (and any nested catalogDone) must charge catalog_ns only once (outermost span)
    // and never exceed total_ns; otherNs() saturates cleanly at 0 if phases exceed total_ns.
    const overflow_sample: load_clock.Phases = .{ .catalog_ns = 40 * ms_ns, .plan_ns = 30 * ms_ns, .total_ns = 50 * ms_ns };
    try testing.expectEqual(@as(u64, 0), overflow_sample.otherNs());

    const saved = load_clock.shared().load;
    defer load_clock.shared().load = saved;
    load_clock.begin();
    {
        const outer = load_clock.beginCatalog();
        defer outer.end();
        try testing.expect(outer.active);
        const nested_t0 = load_clock.now();
        {
            const inner = load_clock.beginCatalog();
            defer inner.end();
            try testing.expect(!inner.active);
            std.atomic.spinLoopHint();
        }
        load_clock.catalogDone(nested_t0);
        try testing.expectEqual(@as(u64, 0), load_clock.shared().load.catalog_ns);
    }
    const plan_t0 = load_clock.now();
    std.atomic.spinLoopHint();
    load_clock.planDone(plan_t0);
    load_clock.end();
    try testing.expectEqual(@as(u32, 0), load_clock.shared().load.catalog_depth);
    try testing.expect(load_clock.shared().load.catalog_ns <= load_clock.shared().load.total_ns);
    try testing.expect(load_clock.shared().load.plan_ns <= load_clock.shared().load.total_ns);
    try testing.expect(load_clock.shared().load.catalog_ns + load_clock.shared().load.plan_ns <= load_clock.shared().load.total_ns);
}

test "clearMissingVisionTower clears keeps_tower on both load and trunk configs" {
    var load_cfg: ModelConfig = .{ .model_type = "mistral5", .has_vision = true, .keeps_tower = true };
    var trunk_cfg: ModelConfig = .{ .model_type = "mistral5", .has_vision = true, .keeps_tower = true };
    clearMissingVisionTower(&load_cfg, &trunk_cfg);
    try testing.expect(!load_cfg.keeps_tower);
    try testing.expect(!trunk_cfg.keeps_tower);
}

test "ScopedMtpOverride: restores original overrides.mtp on normal exit and on early error" {
    const Helper = struct {
        fn run(cfg: *ModelConfig, resolved_on: bool, fail: bool) !bool {
            const scope = ScopedMtpOverride.enter(cfg, resolved_on);
            defer scope.end();
            const seen = cfg.overrides.mtp.?;
            if (fail) return error.SimulatedLoadFailure;
            return seen;
        }
    };
    for ([_]?bool{ null, true, false }) |orig| {
        for ([_]bool{ false, true }) |resolved| {
            var cfg: ModelConfig = .{};
            cfg.overrides.mtp = orig;
            try testing.expectEqual(resolved, try Helper.run(&cfg, resolved, false));
            try testing.expectEqual(orig, cfg.overrides.mtp);

            try expectError(error.SimulatedLoadFailure, Helper.run(&cfg, resolved, true));
            try testing.expectEqual(orig, cfg.overrides.mtp);
        }
    }
}

test "model_load/settings: loop launch flags refuse non-loop arches end-to-end, and stampLoopAvailability probes loop arches only" {
    const saved = server_state.shared().loop_flag;
    defer server_state.shared().loop_flag = saved;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{}" });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Non-loop arch: never probes baked adapter, refuses `--loop` via launchRefusal, ignores model-settings loop.
    if (@import("../arch/vtable.zig").ofModelType("mistral5") != null) {
        var non_loop = ModelConfig{ .model_type = "mistral5" };
        stampLoopAvailability(io, &non_loop, root);
        try testing.expect(!non_loop.loop.baked_available);

        server_state.shared().loop_flag = .{ .enabled = true, .loop_flag_given = true };
        var buf: [384]u8 = undefined;
        const r = launchRefusal(&buf, &non_loop, null, 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.LaunchFlagUnsupported, r.err);
        try testing.expect(std.mem.indexOf(u8, r.line, "--loop") != null);

        server_state.shared().loop_flag = .{};
        applyModelSettings(&non_loop, .{ .loop = true, .loop_depth = 3 });
        try testing.expect(!non_loop.loop.spec.isRequested());
        try testing.expect(arch_flags.settingsLoopIgnoredLine(&non_loop) != null);
    }

    // Loop-capable arch: probes baked adapter, stamps resolved LoopSpec from model-settings.json and launch flags.
    if (@import("../arch/vtable.zig").ofModelType("deepseek_v41") != null) {
        var ds = ModelConfig{ .model_type = "deepseek_v41" };
        stampLoopAvailability(io, &ds, root);
        try testing.expect(ds.loop.baked_available);

        server_state.shared().loop_flag = .{};
        applyModelSettings(&ds, .{ .loop = true, .loop_depth = 4, .loop_cd_omega = 0.25, .loop_cd_ref = .first });
        try testing.expect(ds.loop.spec.isRequested());
        try testing.expect(ds.loop.spec.dir == null);
        try testing.expectEqual(@as(?u32, 4), ds.loop.spec.depth);
        try testing.expectEqual(@as(f32, 0.25), ds.loop.spec.cd_omega);
        try testing.expectEqual(loop_spec.CdRef.first, ds.loop.spec.cd_ref);
        try testing.expectEqual(model_mod.LoopConfig.Source.model, ds.loop.source);
        try testing.expect(arch_flags.settingsLoopIgnoredLine(&ds) == null);

        // Launch `--no-loop` overrides model-settings.json `loop: true`.
        server_state.shared().loop_flag = .{ .no_loop = true };
        applyModelSettings(&ds, .{ .loop = true, .loop_depth = 4 });
        try testing.expect(!ds.loop.spec.isRequested());
        try testing.expectEqual(model_mod.LoopConfig.Source.flag, ds.loop.source);
        var buf: [384]u8 = undefined;
        try testing.expect(launchRefusal(&buf, &ds, null, 0, false) == null);
    }

    // Qwen3.8-Flash-Next: Cooler-only (STQ/EXL3 packs and BF16 checkpoints support loop; pure affine/MXFP4 packs and MLX opt-outs do not).
    if (@import("../arch/vtable.zig").ofModelType("qwen4_exp") != null) {
        var qtmp = testing.tmpDir(.{});
        defer qtmp.cleanup();
        try qtmp.dir.createDirPath(io, "loop");
        try qtmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var qroot_buf: [std.fs.max_path_bytes]u8 = undefined;
        const qroot = qroot_buf[0..try qtmp.dir.realPath(io, &qroot_buf)];

        // Pure affine pack (`expert_layout: .quantized_split`) and MXFP4 pack (`mxfp4_split`) are refused
        // at preflight with `error.CoolerRequired`, never probe `loop/`, and ignore saved `loop: true`.
        var affine_only = ModelConfig{
            .model_type = "qwen4_exp",
            .quant_bits = 8,
            .expert_layout = .quantized_split,
        };
        try testing.expect(!arch_flags.supportsLoop(&affine_only));
        stampLoopAvailability(io, &affine_only, qroot);
        try testing.expect(!affine_only.loop.baked_available);

        server_state.shared().loop_flag = .{};
        applyModelSettings(&affine_only, .{ .loop = true, .loop_depth = 2 });
        try testing.expect(!affine_only.loop.spec.isRequested());
        const ignored = arch_flags.settingsLoopIgnoredLine(&affine_only) orelse return error.TestExpectedIgnoredLine;
        try testing.expect(std.mem.indexOf(u8, ignored, "Sushi Cooler") != null);

        var buf: [384]u8 = undefined;
        const ref = launchRefusal(&buf, &affine_only, null, 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.CoolerRequired, ref.err);
        try testing.expect(std.mem.indexOf(u8, ref.line, "Sushi Cooler") != null);

        const mxfp4_only = ModelConfig{
            .model_type = "qwen4_exp",
            .expert_layout = .mxfp4_split,
        };
        const mxfp4_ref = launchRefusal(&buf, &mxfp4_only, null, 0, false) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.CoolerRequired, mxfp4_ref.err);
        try testing.expect(std.mem.indexOf(u8, mxfp4_ref.line, "Sushi Cooler") != null);

        // EXL3 pack (`codebook: .mcg` or `.mul1`, affine trunk) runs on Cooler and supports loop.
        server_state.shared().loop_flag = .{};
        for ([_]@TypeOf((ModelConfig{}).expert_quant_codebook){ .mcg, .mul1 }) |cb| {
            var exl3_cfg = ModelConfig{
                .model_type = "qwen4_exp",
                .quant_bits = 8,
                .expert_layout = .trellis_k4,
                .expert_quant_codebook = cb,
            };
            try testing.expect(arch_flags.supportsLoop(&exl3_cfg));
            stampLoopAvailability(io, &exl3_cfg, qroot);
            try testing.expect(exl3_cfg.loop.baked_available);
            applyModelSettings(&exl3_cfg, .{ .loop = true, .loop_depth = 2 });
            try testing.expect(exl3_cfg.loop.spec.isRequested());
            try testing.expect(arch_flags.settingsLoopIgnoredLine(&exl3_cfg) == null);
        }

        // STQ pack supports Cooler + loop.
        server_state.shared().loop_flag = .{};
        var stq = ModelConfig{
            .model_type = "qwen4_exp",
            .expert_layout = .trellis_k4,
            .expert_quant_codebook = .spec1,
        };
        try testing.expect(arch_flags.supportsLoop(&stq));
        stampLoopAvailability(io, &stq, qroot);
        try testing.expect(stq.loop.baked_available);
        applyModelSettings(&stq, .{ .loop = true, .loop_depth = 2 });
        try testing.expect(stq.loop.spec.isRequested());
        try testing.expect(arch_flags.settingsLoopIgnoredLine(&stq) == null);
    }
}

test "replanKvOffloadForHeadroom caps auto slab_pool using post-weights headroom on 32 GB conc=4" {
    try test_note.needArchs(&.{"qwen4"});
    const saved_mode = server_state.shared().kv_offload_flag;
    defer server_state.shared().kv_offload_flag = saved_mode;
    server_state.shared().kv_offload_flag = .on;

    // Representative 32 GB Mac serving Qwen4-35B-A3B: avail_bytes = 25,559 MiB, weights = 19,507 MiB, conc = 4.
    const mib: u64 = 1024 * 1024;
    const avail_32g: u64 = 25_559 * mib;
    const weights_qwen4: u64 = 19_507 * mib;
    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .max_concurrent = 4,
        .kv_offload_active = true,
    };

    // First plan against full RAM (the old oversized pre-weights call) -> would size ~4 GiB.
    replanKvOffloadForHeadroom(&cfg, 0, avail_32g);
    const oversized_bytes = cfg.kv_offload_slab_bytes;
    try testing.expect(oversized_bytes > 2048 * mib);

    // Replan against post-weights headroom (6,052 MiB) -> must drop to <= 1,024 MiB, leaving > 4 GiB headroom!
    replanKvOffloadForHeadroom(&cfg, weights_qwen4, avail_32g);
    try testing.expect(cfg.kv_offload_active);
    try testing.expect(cfg.kv_offload_slab_bytes <= 1024 * mib);
    try testing.expect(cfg.kv_offload_slab_bytes >= 256 * mib);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes % 16384);
    try testing.expect(weights_qwen4 + cfg.kv_offload_slab_bytes < avail_32g);
    try testing.expect(avail_32g - (weights_qwen4 + cfg.kv_offload_slab_bytes) > 4096 * mib);

    // On a 128 GB Mac (96 GiB avail, 20 GiB weights, conc=4), auto sizing naturally scales above 2 GiB
    // (safe now with 2D `[n_slabs, page_bytes]` slab wrap).
    replanKvOffloadForHeadroom(&cfg, 20 * 1024 * mib, 96 * 1024 * mib);
    try testing.expect(cfg.kv_offload_slab_bytes > 2048 * mib);
    try testing.expect(cfg.kv_offload_slab_bytes <= 4096 * mib);
}

test "replanKvOffloadForHeadroom accounts for streamed expert_cache + workspace + bounce under 32 GB GPU limit" {
    try test_note.needArchs(&.{"qwen4"});
    const saved_mode = server_state.shared().kv_offload_flag;
    defer server_state.shared().kv_offload_flag = saved_mode;
    server_state.shared().kv_offload_flag = .on;

    const mib: u64 = 1024 * 1024;
    const gpu_limit_32g: u64 = 24_900 * mib;
    const budget_26g: u64 = 26 * 1024 * mib;
    const trunk_mtp: u64 = 5_180 * mib; // 5.06 GiB trunk + MTP
    const expert_cache: u64 = 15_688 * mib; // ~15.32 GiB (261 slots/layer)
    const workspace: u64 = 642 * mib;
    const bounce: u64 = 768 * mib;

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .max_concurrent = 1,
        .stream_mtp_head = true,
        .expert_streaming = true,
        .expert_cache_bytes = expert_cache,
        .expert_workspace_bytes = workspace,
        .expert_bounce_bytes = bounce,
        .kv_offload_active = true,
    };

    // Pre-solve streamed budget cap keeps slab pool <= 1024 MiB even at mc=4 on 32 GB.
    cfg.max_concurrent = 4;
    replanKvOffloadForStreamedBudget(&cfg, budget_26g, gpu_limit_32g);
    try testing.expect(cfg.kv_offload_slab_bytes <= 1088 * mib);
    try testing.expect(cfg.kv_offload_slab_bytes >= 256 * mib);

    // Post-solve headroom replan subtracts `trunk_mtp + expert_cache + workspace + bounce` (~22.28 GiB),
    // leaving ~2.62 GiB headroom -> slab pool shrinks safely below 600 MiB so Metal stays well under 24.9 GiB!
    cfg.max_concurrent = 1;
    replanKvOffloadForStreamedBudget(&cfg, budget_26g, gpu_limit_32g);
    const pre_solve_slab = cfg.kv_offload_slab_bytes;
    replanKvOffloadForHeadroom(&cfg, trunk_mtp, gpu_limit_32g);
    const held = streamedHeldBytes(&cfg, trunk_mtp);
    try testing.expectEqual(trunk_mtp + expert_cache + workspace + bounce, held);
    try testing.expect(cfg.kv_offload_slab_bytes <= pre_solve_slab);
    try testing.expect(cfg.kv_offload_slab_bytes <= 600 * mib);
    try testing.expect(held + cfg.kv_offload_slab_bytes + 1_700 * mib < gpu_limit_32g);

    // If `stream_mtp_head` enables after the pre-solve replan, never clamp below the new geometry's `min_bytes`.
    var mtp_cfg = cfg;
    mtp_cfg.stream_mtp_head = true;
    const min_with_mtp = arch_kv_offload.minSlabPool(&mtp_cfg, @intCast(bills_policy.defaultKvBits(&mtp_cfg))).?.min_bytes;
    mtp_cfg.kv_offload_slab_bytes = min_with_mtp -| 64 * mib;
    replanKvOffloadForHeadroom(&mtp_cfg, trunk_mtp, gpu_limit_32g);
    try testing.expect(mtp_cfg.kv_offload_slab_bytes >= min_with_mtp);
}

test "tpConfigDigest distinguishes resolved max_concurrent across TP ranks" {
    const rpc = @import("../tp/rpc_types.zig");
    var a = ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120, .max_concurrent = 1 };
    var b = a;
    b.max_concurrent = 3;
    try testing.expect(!std.mem.eql(u8, &a.tpConfigDigest(), &b.tpConfigDigest()));
    const h0 = rpc.Handshake.init(0, 2, a.tpConfigDigest());
    const h1 = rpc.Handshake.init(1, 2, b.tpConfigDigest());
    try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1.encode())));
}

test "model_settings.publishEffortTables skips unregistered arch families without panicking" {
    const effort = @import("../effort.zig");
    const chat_vtable = @import("../arch/chat_vtable.zig");
    const arch_meta = @import("../arch/meta.zig");
    if (comptime !@hasField(arch_meta.Tag, "qwen4") or !@hasField(arch_meta.Tag, "mistral5")) return;
    chat_vtable.ensureRegistered();
    const tbl = chat_vtable.table_cell.get();
    const saved_entries = tbl.entries;
    const saved_ordered = tbl.ordered;
    const saved_count = tbl.count;
    defer {
        tbl.entries = saved_entries;
        tbl.ordered = saved_ordered;
        tbl.count = saved_count;
    }

    // Drop qwen4 from runtime chat_vtable while leaving mistral5 registered.
    tbl.entries[@backingInt(@field(arch_meta.Tag, "qwen4"))] = null;
    var n: usize = 0;
    for (tbl.entries) |opt| {
        if (opt) |vt| {
            tbl.ordered[n] = vt;
            n += 1;
        }
    }
    tbl.count = n;

    const empty_settings: model_settings.Settings = .{};
    model_settings.publishEffortTables(&empty_settings);
    try testing.expectEqualDeep(effort.Edits{}, model_settings.effortEdits(&empty_settings, .qwen4_exp, false));
}

test "model_parse does not infer omitted model_type when owning arch is not runtime-registered" {
    const model_parse = @import("../model_parse.zig");
    const vtable = @import("../arch/vtable.zig");
    const arch_meta = @import("../arch/meta.zig");
    vtable.ensureRegistered();
    const tbl: *vtable.Table = @ptrCast(@alignCast(vtable.table_cell.get().load(.acquire).?));
    inline for (arch_meta.infer_rules) |rule| {
        if (comptime arch_meta.has(rule.arch)) {
            var json_buf = std.ArrayList(u8).empty;
            defer json_buf.deinit(testing.allocator);
            try json_buf.append(testing.allocator, '{');
            for (rule.keys, 0..) |k, i| {
                if (i > 0) try json_buf.append(testing.allocator, ',');
                try json_buf.print(testing.allocator, "\"{s}\":{{}}", .{k});
            }
            try json_buf.append(testing.allocator, '}');

            const saved_entries = tbl.entries;
            const saved_ordered = tbl.ordered;
            const saved_count = tbl.count;
            defer {
                tbl.entries = saved_entries;
                tbl.ordered = saved_ordered;
                tbl.count = saved_count;
            }
            tbl.entries[@backingInt(@field(arch_meta.Tag, rule.arch))] = null;
            var n: usize = 0;
            for (tbl.entries) |opt| {
                if (opt) |vt| {
                    tbl.ordered[n] = vt;
                    n += 1;
                }
            }
            tbl.count = n;

            const cfg = try model_parse.parseConfigFromJson(testing.allocator, json_buf.items);
            defer {
                var mut_cfg = cfg;
                mut_cfg.deinit(testing.allocator);
            }
            try testing.expectEqualStrings("unsupported", cfg.model_type);
            try testing.expect(!std.mem.eql(u8, rule.model_type, cfg.model_type));
        }
    }
}

test "modelDiskBytes fallback includes indexed subdirectory shards and skips stray or unsafe entries" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const makeShard = struct {
        fn build(allocator: std.mem.Allocator, payload_len: usize) ![]u8 {
            var hbuf: [128]u8 = undefined;
            const hdr = try std.fmt.bufPrint(&hbuf, "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ payload_len, payload_len });
            const out = try allocator.alloc(u8, 8 + hdr.len + payload_len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8..][0..hdr.len], hdr);
            @memset(out[8 + hdr.len ..], 0);
            return out;
        }
    }.build;

    const top_shard = try makeShard(testing.allocator, 64);
    defer testing.allocator.free(top_shard);
    const mtp_shard = try makeShard(testing.allocator, 4096);
    defer testing.allocator.free(mtp_shard);

    try tmp.dir.createDirPath(io, "pack/mtp");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.safetensors", .data = "0123456789abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-00001.safetensors", .data = top_shard });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/mtp/weights.safetensors", .data = mtp_shard });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/stray.safetensors", .data = "ignored-stray-bytes" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/mtp/stray.safetensors", .data = "ignored-nested-stray" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pack/model.safetensors.index.json",
        .data = "{\"weight_map\":{\"a\":\"model-00001.safetensors\",\"b\":\"mtp/weights.safetensors\"}}",
    });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const pack_dir = try std.fmt.allocPrint(testing.allocator, "{s}/pack", .{root});
    defer testing.allocator.free(pack_dir);

    var cat = try CheckpointCatalog.openWithOptions(testing.allocator, io, pack_dir, .{});
    defer cat.deinit();
    const expected: u64 = top_shard.len + mtp_shard.len;
    try testing.expectEqual(expected, modelDiskBytesFromCatalog(&cat));
    // Fallback path (no active scoped CheckpointCatalog) must match `modelDiskBytesFromCatalog`.
    try testing.expectEqual(expected, modelDiskBytes(io, pack_dir));

    // Unsafe traversal path in index must not be billed outside pack_dir.
    try tmp.dir.writeFile(io, .{
        .sub_path = "pack/model.safetensors.index.json",
        .data = "{\"weight_map\":{\"a\":\"model-00001.safetensors\",\"b\":\"mtp/weights.safetensors\",\"c\":\"../outside.safetensors\"}}",
    });
    try testing.expectEqual(expected, modelDiskBytes(io, pack_dir));
}

test "visionModeForFlags enforces exact precedence and clearMissingVisionTower resets all vision fields" {
    var cfg = ModelConfig{ .has_vision = true };

    // Default resident -> .resident; default streamed (non-vision_on_streamed) -> .off.
    try testing.expectEqual(VisionMode.resident, visionModeForFlags(&cfg, false, null, null).mode);
    try testing.expectEqual(VisionMode.off, visionModeForFlags(&cfg, true, null, null).mode);

    // --vision-dynamic implies vision ON even on streamed default-off models.
    const dyn_flag = visionModeForFlags(&cfg, true, null, true);
    try testing.expectEqual(VisionMode.dynamic, dyn_flag.mode);
    try testing.expectEqualStrings("--vision-dynamic", dyn_flag.sourceName());

    // --no-vision outranks everything including --vision-dynamic and file settings.
    cfg.overrides.vision = true;
    cfg.overrides.vision_dynamic = true;
    const no_vis = visionModeForFlags(&cfg, false, false, true);
    try testing.expectEqual(VisionMode.off, no_vis.mode);
    try testing.expectEqualStrings("--no-vision", no_vis.sourceName());

    // File vision=false outranks file vision_dynamic=true.
    cfg.overrides.vision = false;
    cfg.overrides.vision_dynamic = true;
    const file_off = visionModeForFlags(&cfg, false, null, null);
    try testing.expectEqual(VisionMode.off, file_off.mode);
    try testing.expectEqualStrings("model-settings.json", file_off.sourceName());

    // File vision=null + vision_dynamic=true enables dynamic mode; --no-vision-dynamic forces resident.
    cfg.overrides.vision = null;
    cfg.overrides.vision_dynamic = true;
    try testing.expectEqual(VisionMode.dynamic, visionModeForFlags(&cfg, false, null, null).mode);
    const neg_dyn = visionModeForFlags(&cfg, false, null, false);
    try testing.expectEqual(VisionMode.resident, neg_dyn.mode);
    try testing.expectEqualStrings("--no-vision-dynamic", neg_dyn.sourceName());

    // Text-only checkpoint always resolves to .off.
    const text_only = ModelConfig{ .has_vision = false };
    try testing.expectEqual(VisionMode.off, visionModeForFlags(&text_only, false, true, true).mode);

    // clearMissingVisionTower clears keeps_tower, vision_dynamic, and vision_attach_bytes on both copies.
    var c1 = ModelConfig{ .has_vision = true, .keeps_tower = true, .vision_dynamic = true, .vision_attach_bytes = 1 << 30 };
    var c2 = c1;
    clearMissingVisionTower(&c1, &c2);
    try testing.expect(!c1.visionEnabled() and c1.vision_attach_bytes == 0);
    try testing.expect(!c2.visionEnabled() and c2.vision_attach_bytes == 0);
}
