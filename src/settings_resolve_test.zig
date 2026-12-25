//! Unit tests extracted from `src/settings_resolve.zig` so `settings_resolve.zig` stays free of `http.zig`.
//! Rooted in `src/tests_host_core.zig`.
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;
const sr = @import("settings_resolve.zig");
const settings_schema = @import("settings_schema.zig");
const flag_value = @import("flag_value.zig");
const runtime_cells = @import("runtime_cells.zig");
const model_settings = @import("model_settings.zig");
const model_mod = @import("model.zig");
const arch_config = @import("arch/config.zig");
const cooler_side = @import("cooler_side.zig");
const prefix_policy = @import("prefix_policy.zig");
const loop_spec = @import("loop_spec.zig");
const status = @import("status.zig");
const kv_quant = @import("kv_quant_config.zig");
const http = @import("http.zig");
const server_state = @import("runtime_state.zig");

const Source = sr.Source;
const Setting = sr.Setting;
const resolve = sr.resolve;
const ResolveEnv = sr.ResolveEnv;
const chunkBounds = sr.chunkBounds;
const defaultChunkMax = sr.defaultChunkMax;
const defaultChunkMaxForMem = sr.defaultChunkMaxForMem;
const snapStaticChunkRung = sr.snapStaticChunkRung;
const isStaticChunkRung = sr.isStaticChunkRung;
const prefixCachePlan = sr.prefixCachePlan;
const resolvePrefixCache = sr.resolvePrefixCache;
const resolvePrefixCacheWith = sr.resolvePrefixCacheWith;
const diskCacheAsk = sr.diskCacheAsk;
const resolveLoopSpec = sr.resolveLoopSpec;
const resolveLoop = sr.resolveLoop;
const resolveLoopWith = sr.resolveLoopWith;
const resolveConcurrencyWith = sr.resolveConcurrencyWith;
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
    const saved = sr.shared().launch;
    defer sr.shared().launch = saved;
    var config = model_mod.ModelConfig{};
    config.arch = .{ .tag = null };
    config.model_type = "qwen4_exp";
    sr.shared().launch = .{};
    const quiet = chunkBounds(&config).bounds;
    try testing.expectEqual(defaultChunkMax(&config), quiet.max);
    try testing.expectEqual(@as(u32, 512), quiet.min);
    try testing.expect(!quiet.max_given and !quiet.min_given);
    config.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u32, 2048), chunkBounds(&config).bounds.max);
    try testing.expect(chunkBounds(&config).bounds.max_given);
    sr.shared().launch.prefill_chunk_max = 4096;
    sr.shared().launch.prefill_chunk_min = 1024;
    const picked = chunkBounds(&config).bounds;
    try testing.expectEqual(@as(u32, 4096), picked.max);
    try testing.expectEqual(@as(u32, 1024), picked.min);
    try testing.expect(picked.max_given and picked.min_given);
}

test "defaultChunkMaxForMem widens static-bill Cooler defaults on >= 384 GiB hosts and leaves <= 256 GiB unchanged" {
    const GiB: u64 = 1 << 30;
    if (arch_config.ofConfigType("deepseek_v41") != null) {
        var dsv41 = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
        try testing.expect(cooler_side.formatGap(&dsv41) == null);
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 0));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 128 * GiB));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 256 * GiB));
        try testing.expectEqual(@as(u32, 2048), defaultChunkMaxForMem(&dsv41, 384 * GiB - 1));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 384 * GiB));
        try testing.expectEqual(@as(u32, 8192), defaultChunkMaxForMem(&dsv41, 512 * GiB));
        const saved_mem = status.shared().total_mem_override;
        defer status.shared().total_mem_override = saved_mem;
        status.shared().total_mem_override = 256 * GiB;
        try testing.expectEqual(@as(u32, 2048), defaultChunkMax(&dsv41));
        status.shared().total_mem_override = 512 * GiB;
        try testing.expectEqual(@as(u32, 8192), defaultChunkMax(&dsv41));
    }
    if (arch_config.ofConfigType("qwen4_exp") != null) {
        var qwen4 = model_mod.ModelConfig{
            .model_type = "qwen4_exp",
            .expert_layout = .trellis_k4,
            .expert_quant_codebook = .spec1,
        };
        try testing.expect(cooler_side.formatGap(&qwen4) == null);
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
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_mem_flag = server_state.shared().prefix_cache_mem_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    const saved_srv_mem = server_state.serverRamCacheTenths();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.shared().prefix_cache_mem_flag = saved_mem_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
        server_state.setServerRamCacheTenths(saved_srv_mem);
    }

    server_state.shared().prefix_cache_disk_flag = null;
    server_state.shared().prefix_cache_mem_flag = null;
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
    server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    server_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = 3 << 30, .source = .flag };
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
    const saved = server_state.shared().loop_flag;
    defer server_state.shared().loop_flag = saved;
    server_state.shared().loop_flag = .{};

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

    server_state.shared().loop_flag = .{ .no_loop = true };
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

test "repro: kv_offload_dir and models_dir reject embedded NUL, control bytes, and parent traversal" {
    const kv_spec = settings_schema.findKey(&settings_schema.server_keys, "kv_offload_dir").?;
    const models_spec = settings_schema.findKey(&settings_schema.server_keys, "models_dir").?;

    const bad_paths = [_][]const u8{
        "",
        "relative/dir",
        "/var/kv\x00evil",
        "/var/kv\nevil",
        "/var/kv\x1fevil",
        "/var/kv\x7fevil",
        "/var/kv/../etc",
        "/..",
        "/var/\xff/badutf8",
    };
    for (bad_paths) |p| {
        try testing.expect(!settings_schema.isValidAbsoluteDirSyntax(p));
        try testing.expect(!settings_schema.isValidKvOffloadDirCli(p));
        try expectError(error.InvalidSetting, model_settings.validate(kv_spec, .{ .string = p }));
        try expectError(error.InvalidSetting, model_settings.validate(models_spec, .{ .string = p }));
    }

    // Valid absolute path passes both validate and CLI check.
    try testing.expect(settings_schema.isValidAbsoluteDirSyntax("/var/kv"));
    try testing.expect(settings_schema.isValidKvOffloadDirCli("/var/kv"));
    try model_settings.validate(kv_spec, .{ .string = "/var/kv" });
    try model_settings.validate(models_spec, .{ .string = "/var/kv" });

    // File parser (`model_settings.server`) also rejects traversal/control bytes on disk.
    var bad_file = try model_settings.parse(testing.allocator, "{\"server\":{\"kv_offload_dir\":\"/var/kv/../etc\",\"models_dir\":\"/var/m\\u0000x\"}}");
    defer bad_file.deinit();
    const srv_bad = model_settings.server(&bad_file);
    try testing.expectEqual(@as(?[]const u8, null), srv_bad.kv_offload_dir);
    try testing.expectEqual(@as(?[]const u8, null), srv_bad.models_dir);
}

test "vision_dynamic: LaunchFlag specs, BillFlagState parsing and conflict checks, LaunchLocks, ModelOverrides JSON round-trip, and ModelConfig.visionEnabled" {
    // 1. LaunchFlag specs for --vision-dynamic / --no-vision-dynamic.
    const vd_flag = flag_value.parseLaunchFlag("--vision-dynamic") orelse return error.TestUnexpectedResult;
    const vd_spec = flag_value.launchFlagSpec(vd_flag);
    try testing.expectEqual(flag_value.LaunchFlag.vision_dynamic, vd_flag);
    try testing.expectEqualStrings("--vision-dynamic", vd_spec.name);
    try testing.expect(!vd_spec.takes_value);
    try testing.expect(vd_spec.in_help);
    try testing.expect(!flag_value.isLaunchValueFlag("--vision-dynamic"));

    const nvd_flag = flag_value.parseLaunchFlag("--no-vision-dynamic") orelse return error.TestUnexpectedResult;
    const nvd_spec = flag_value.launchFlagSpec(nvd_flag);
    try testing.expectEqual(flag_value.LaunchFlag.no_vision_dynamic, nvd_flag);
    try testing.expectEqualStrings("--no-vision-dynamic", nvd_spec.name);
    try testing.expect(!nvd_spec.takes_value);
    try testing.expect(nvd_spec.in_help);
    try testing.expect(!flag_value.isLaunchValueFlag("--no-vision-dynamic"));

    // 2. settings_schema.model_keys & runtime_cells key-table parity (29 keys) + LaunchLocks.
    try testing.expectEqual(@as(usize, 29), runtime_cells.model_settings_model_key_names.len);
    const key_spec = settings_schema.findKey(&settings_schema.model_keys, "vision_dynamic") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(.bool, key_spec.kind);
    try testing.expect(key_spec.reaches_load);
    try testing.expect(!key_spec.reaches_ssd_tier);
    try testing.expectEqualStrings("--vision-dynamic", key_spec.cli_flag.?);
    try testing.expectEqualStrings("--no-vision-dynamic", key_spec.cli_neg_flag.?);
    try testing.expect(settings_schema.reachesLoad("vision_dynamic"));

    var locks: runtime_cells.ModelSettingsLaunchLocks = .{};
    try testing.expect(!locks.vision_dynamic.set);
    try testing.expect(!locks.model("vision_dynamic").?.set);
    locks.vision_dynamic.pin("on", .{});
    locks.modelMut("vision_dynamic").pin("on", .{});
    try testing.expect(locks.vision_dynamic.set);
    try testing.expectEqualStrings("on", locks.vision_dynamic.text());
    try testing.expectEqualStrings("on", locks.model("vision_dynamic").?.text());

    // 3. BillFlagState parsing and conflict checks (--vision-dynamic / --no-vision-dynamic / --no-vision).
    {
        var st: settings_schema.BillFlagState = .{};
        const argv = [_][]const u8{"--vision-dynamic"};
        var i: usize = 0;
        try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
        try testing.expect(st.vision_dynamic_on and !st.vision_dynamic_off);
        try testing.expect(st.visionConflict() == null);
        try testing.expectEqual(@as(?bool, true), try st.visionDynamicFlag());
    }
    {
        var st: settings_schema.BillFlagState = .{};
        const argv = [_][]const u8{"--no-vision-dynamic"};
        var i: usize = 0;
        try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
        try testing.expect(!st.vision_dynamic_on and st.vision_dynamic_off);
        try testing.expect(st.visionConflict() == null);
        try testing.expectEqual(@as(?bool, false), try st.visionDynamicFlag());
    }
    {
        var st: settings_schema.BillFlagState = .{};
        const argv = [_][]const u8{ "--vision-dynamic", "--no-vision-dynamic" };
        var i: usize = 0;
        while (i < argv.len) : (i += 1) {
            try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
        }
        const c = st.visionConflict() orelse return error.TestUnexpectedResult;
        try testing.expect(std.mem.indexOf(u8, c.flag, "--vision-dynamic") != null);
        try expectError(error.FlagConflict, st.visionDynamicFlag());
    }
    {
        var st: settings_schema.BillFlagState = .{};
        const argv = [_][]const u8{ "--no-vision", "--vision-dynamic" };
        var i: usize = 0;
        while (i < argv.len) : (i += 1) {
            try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
        }
        const c = st.visionConflict() orelse return error.TestUnexpectedResult;
        try testing.expect(std.mem.indexOf(u8, c.flag, "--no-vision") != null);
        try expectError(error.FlagConflict, st.visionDynamicFlag());
    }
    {
        var st: settings_schema.BillFlagState = .{};
        const argv = [_][]const u8{ "--vision", "--vision-dynamic" };
        var i: usize = 0;
        while (i < argv.len) : (i += 1) {
            try testing.expect(settings_schema.parseMemoryBillFlag(&st, &argv, &i).? == .consumed);
        }
        try testing.expect(st.visionConflict() == null);
        try testing.expectEqual(@as(?bool, true), try st.visionDynamicFlag());
    }

    // 4. ModelOverrides (model_settings.Override) JSON round-trip, validation, and Fit gating.
    {
        try model_settings.validate(key_spec, .{ .bool = true });
        try model_settings.validate(key_spec, .{ .bool = false });
        try expectError(error.InvalidSetting, model_settings.validate(key_spec, .{ .string = "true" }));
        try expectError(error.InvalidSetting, model_settings.validate(key_spec, .{ .integer = 1 }));

        const vis_fit: model_settings.Fit = .{ .arch = "mistral5", .streams_experts = false, .has_vision = true };
        const txt_fit: model_settings.Fit = .{ .arch = "mistral5", .streams_experts = false, .has_vision = false };
        try testing.expect(model_settings.applies("vision_dynamic", vis_fit));
        try testing.expect(!model_settings.applies("vision_dynamic", txt_fit));

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir_buf: [512]u8 = undefined;
        const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
        var path_buf: [600]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

        try model_settings.writeEdits(testing.allocator, testing.io, path, "/m/vlm", &.{
            .{ .key = "vision", .value = .{ .bool = true } },
            .{ .key = "vision_dynamic", .value = .{ .bool = true } },
        });
        {
            var s = model_settings.load(testing.allocator, testing.io, path);
            defer s.deinit();
            const o = s.lookup("/m/vlm");
            try testing.expect(!o.isEmpty());
            try testing.expectEqual(@as(?bool, true), o.vision);
            try testing.expectEqual(@as(?bool, true), o.vision_dynamic);
        }
        try model_settings.writeEdits(testing.allocator, testing.io, path, "/m/vlm", &.{
            .{ .key = "vision_dynamic", .value = .{ .bool = false } },
        });
        {
            var s = model_settings.load(testing.allocator, testing.io, path);
            defer s.deinit();
            try testing.expectEqual(@as(?bool, false), s.lookup("/m/vlm").vision_dynamic);
        }
        try model_settings.writeEdits(testing.allocator, testing.io, path, "/m/vlm", &.{
            .{ .key = "vision", .value = null },
            .{ .key = "vision_dynamic", .value = null },
        });
        {
            var s = model_settings.load(testing.allocator, testing.io, path);
            defer s.deinit();
            try testing.expect(s.lookup("/m/vlm").isEmpty());
        }
    }

    // 5. ModelConfig.visionEnabled(), vision_dynamic, vision_attach_bytes, snapshot(), and Facts default.
    {
        const off: model_mod.ModelConfig = .{};
        try testing.expect(!off.keeps_tower);
        try testing.expect(!off.vision_dynamic);
        try testing.expectEqual(@as(u64, 0), off.vision_attach_bytes);
        try testing.expectEqual(@as(?bool, null), off.overrides.vision_dynamic);
        try testing.expect(!off.visionEnabled());

        const resident: model_mod.ModelConfig = .{ .has_vision = true, .keeps_tower = true, .vision_dynamic = false, .vision_attach_bytes = 0 };
        try testing.expect(resident.visionEnabled());

        const dynamic: model_mod.ModelConfig = .{
            .has_vision = true,
            .keeps_tower = false,
            .vision_dynamic = true,
            .vision_attach_bytes = 512 << 20,
            .overrides = .{ .vision_dynamic = true },
        };
        try testing.expect(!dynamic.keeps_tower);
        try testing.expect(dynamic.vision_dynamic);
        try testing.expect(dynamic.visionEnabled());
        const snap = dynamic.snapshot();
        try testing.expect(snap.vision_dynamic);
        try testing.expectEqual(@as(u64, 512 << 20), snap.vision_attach_bytes);
        try testing.expectEqual(@as(?bool, true), snap.overrides.vision_dynamic);
        try testing.expect(snap.visionEnabled());

        const default_facts: arch_config.Facts = .{};
        try testing.expect(!default_facts.vision_dynamic_default);
    }
}
