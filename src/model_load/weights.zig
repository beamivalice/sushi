//! Weight, trunk, vision tower, DFlash assistant, round-cost table, and runtime setup loading
//! primitives shared by serving, offline single-prompt, KLD scoring, and Cooler contract tests.
const std = @import("std");
const settings = @import("settings.zig");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const chat_mod = @import("../chat.zig");
const vision_mod = @import("../vision.zig");
const dflash_mod = @import("../dflash.zig");
const round_cost_mod = @import("../round_cost.zig");
const chip_mod = @import("../chip.zig");
const sampler = @import("../sampler.zig");
const server_state = @import("../server_state.zig");
const setting_source = @import("../setting_source.zig");
const segment_cache_mod = @import("../text/segment_cache.zig");
const prompt_tok_cache_mod = @import("../text/prompt_tok_cache.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_io = @import("../expert_io.zig");
const tensor_core = @import("../tensor/core.zig");
const bills_machine = @import("../billing/machine.zig");
const status = @import("../status.zig");
const wired_pin = @import("../wired_pin.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const load_clock = @import("../load_clock.zig");
const log = @import("../log.zig");
const arch_config = @import("../arch/config.zig");
const arch_state = @import("../arch/handle.zig");
const arch_load = @import("../arch/handle.zig");
const arch_packs = @import("../arch/config.zig");
const drafter_mod = @import("../arch/drafter.zig");
const expectError = @import("../test_expect.zig").expectError;

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const DflashModel = dflash_mod.DflashModel;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const testing = std.testing;

/// Maps `settings.LoadProfile` to the MLX closure compile set.
fn compileSetFor(profile: settings.LoadProfile) arch_state.CompileSet {
    return switch (profile) {
        .serve, .contract_test => .all,
        .offline, .kld => .gates,
    };
}

/// Points a load's expert engine at the config admission reads: what a prefill may still borrow, and its own share of
/// the lent decoder pools.
pub fn publishEngine(xfm: *Trunk, config: *ModelConfig) void {
    const engine = xfm.expert_stream orelse return;
    engine.borrow_publish = &config.expert_borrow_bytes;
    engine.lent_publish = &config.expert_lent_bytes;
    engine.publishBorrowable();
}

/// JIT-compiles the activation kernels, bound to this thread's MLX stream. Skipped when there's no GPU backend
/// (iOS Simulator's CPU-only MLX): mlx_compile is Metal kernel fusion and asks for a GPU stream that doesn't exist;
/// the runtime falls back to the uncompiled paths when compiled_* stays null. A Cooler load compiles none: an MLX
/// closure would run its forwards' chains off the engine of our own, which runs each chain op by op instead.
pub fn compileClosures(xfm: *Trunk, set: arch_state.CompileSet) void {
    if (mlx.noGpuBackend() or mlx.engine.isStream(xfm.s)) return;
    if (xfm.config.hidden_act == .gelu_approx) {
        xfm.compileGelu();
        xfm.compileGeglu();
    }
    if (xfm.moe_layers != null) xfm.compileMoeRouting();
    arch_state.compile(xfm, set);
}

/// `Trunk.init` for a caller that bills from its own copy of the config: the copy takes what the load decided.
pub fn initTrunk(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, weights: *Weights) !Trunk {
    const t = try Trunk.init(io, allocator, config.*, weights);
    arch_config.adoptLoaded(config, &t.config);
    config.affine_prefill = t.config.affine_prefill;
    return t;
}

/// The MLX message behind a failed load step, for its log line.
pub fn latchedCause(buf: *[512]u8) []const u8 {
    return mlx.peekErrorMessage(buf) orelse "no MLX message";
}

/// An MLX error the load raised and nothing handled is said once and cleared, so it cannot become the first request's
/// `MlxFailure`. A step whose result matters returns `error.MlxError` through `mlx.check` and stops the load; what is
/// latched here came from a call nobody checked, after the weights bound and the warmups ran.
pub fn settleLoadLatch(had_error: bool) void {
    if (had_error) return; // raised before the load began: it belongs to someone else
    var buf: [512]u8 = undefined;
    const msg = mlx.takeError(&buf) orelse return;
    log.warn("[load] MLX raised an error nothing handled during the load; cleared so the first request does not fail on it: {s}\n", .{msg});
}

fn formatWireRaiseCmd(buf: []u8, total_needed: u64) []const u8 {
    const mb = bills_machine.wiredLimitMbThatFits(
        total_needed +| bills_machine.USER_WIRE_MARGIN_BYTES,
        0,
        status.getTotalMemBytes(),
    ) orelse return "";
    return bills_machine.wireLimitsCommand(buf, mb);
}

/// Rounds non-zero byte counts up to at least 1 MiB so sub-1 MiB shortfalls never log `"0 MB"`.
pub fn bytesToMbCeil(bytes: u64) u64 {
    return if (bytes == 0) 0 else (bytes +| ((1 << 20) - 1)) >> 20;
}

/// Retries `mlock` on any live weight regions, expert slabs, or static arenas whose initial pin failed
/// (called at load settlement and when another co-resident model unloads and frees wire quota).
pub fn retryWiredPin() void {
    model_weights.retryUnpinned();
    expert_io.retryUnpinned();
    tensor_core.retryUnpinnedArenas();
    tensor_core.retryUnpinnedExternalSlabs();
}

/// Emits the `--wired auto` degradation warning when any live resident memory remains unpinned.
fn warnUnpinnedIfAuto(snap: wired_pin.Snapshot) void {
    if (snap.unpinned_bytes == 0 or snap.mode != .auto) return;
    var cmd_buf: [192]u8 = undefined;
    const cmd = formatWireRaiseCmd(&cmd_buf, snap.pinned_bytes +| snap.unpinned_bytes);
    if (cmd.len > 0) {
        log.warn("[wired] {d} MB left unwired (errno={d}, {s}; check vm.user_wire_limit/vm.global_user_wire_limit); idle pages may be compressed by macOS. Raise with: {s}\n", .{
            bytesToMbCeil(snap.unpinned_bytes),
            snap.last_errno,
            wired_pin.errnoLabel(snap.last_errno),
            cmd,
        });
    } else {
        log.warn("[wired] {d} MB left unwired (errno={d}, {s}; check vm.user_wire_limit/vm.global_user_wire_limit); idle pages may be compressed by macOS\n", .{
            bytesToMbCeil(snap.unpinned_bytes),
            snap.last_errno,
            wired_pin.errnoLabel(snap.last_errno),
        });
    }
}

/// Joins any in-flight deferred background pin worker, finishes pending pins, retries any
/// live weight regions, expert slabs, or static arenas whose initial `mlock` failed during
/// transient load-time peak, then enforces strict `--wired on` if any model memory stays unpinned.
pub fn settleWiredPin() error{WiredPinFailed}!void {
    model_weights.joinAndPinPending();
    retryWiredPin();
    const snap = wired_pin.snapshot();
    if (snap.mode != .on) return;
    if (!snap.supported) {
        log.err("[wired] --wired on failed: mlock pinning is only supported on macOS\n", .{});
        return error.WiredPinFailed;
    }
    if (snap.unpinned_bytes > 0) {
        var cmd_buf: [192]u8 = undefined;
        const cmd = formatWireRaiseCmd(&cmd_buf, snap.pinned_bytes +| snap.unpinned_bytes);
        if (cmd.len > 0) {
            log.err("[wired] --wired on failed: locked {d} MB, {d} MB could not be pinned (errno={d}, {s}); raise limits with: {s}\n", .{
                bytesToMbCeil(snap.pinned_bytes),
                bytesToMbCeil(snap.unpinned_bytes),
                snap.last_errno,
                wired_pin.errnoLabel(snap.last_errno),
                cmd,
            });
        } else {
            log.err("[wired] --wired on failed: locked {d} MB, {d} MB could not be pinned (errno={d}, {s})\n", .{
                bytesToMbCeil(snap.pinned_bytes),
                bytesToMbCeil(snap.unpinned_bytes),
                snap.last_errno,
                wired_pin.errnoLabel(snap.last_errno),
            });
        }
        return error.WiredPinFailed;
    }
}

pub fn logWiredPolicy(limit: ?usize) void {
    const snap = wired_pin.snapshot();
    if (limit) |bytes| {
        if (snap.mode == .off) {
            log.info("[wired] limit={d} MB, pin=off\n", .{bytes >> 20});
        } else if (snap.pinned_bytes > 0 or snap.unpinned_bytes > 0) {
            log.info("[wired] limit={d} MB, pin={s} locked={d} MB\n", .{ bytes >> 20, snap.mode.label(), bytesToMbCeil(snap.pinned_bytes) });
        } else {
            log.info("[wired] limit={d} MB\n", .{bytes >> 20});
        }
    } else if (snap.mode == .off) {
        if (snap.supported and !mlx.noGpuBackend()) {
            log.info("[wired] pin=off (engine; macOS may compress idle pages)\n", .{});
        } else {
            log.info("[wired] pin=off\n", .{});
        }
    } else if (snap.pinned_bytes > 0 or snap.unpinned_bytes > 0) {
        log.info("[wired] pin={s} locked={d} MB (engine)\n", .{ snap.mode.label(), bytesToMbCeil(snap.pinned_bytes) });
    } else {
        log.debug("[wired] MLX's limit left as it is (no GPU, or the load is the engine's)\n", .{});
    }
    warnUnpinnedIfAuto(snap);
}

pub const TrunkCoreArgs = struct {
    profile: settings.LoadProfile,
    model_dir: []const u8,
    config: *ModelConfig,
    catalog: ?*const CheckpointCatalog = null,
    load_vision: bool = false,
    /// When set, temporarily scopes `config.overrides.mtp` during weight load + `initTrunk` and restores
    /// the original value on both `config` and `out_xfm.config` (including on early errors).
    mtp_override: ?bool = null,
    /// Optional callback invoked after `resolveWeightPrefix` and immediately before `initTrunk`
    /// (used by serving loads to settle async `cooler_pipelines.Plan` before Metal setup kernels).
    on_before_trunk: ?*const fn (ctx: *anyopaque) void = null,
    on_before_trunk_ctx: ?*anyopaque = null,
    out_weights: *Weights,
    out_xfm: *Trunk,
};

/// Unified core trunk load shared by serving, offline single-prompt, KLD scoring, and contract tests:
/// opens/reuses a single-pass `CheckpointCatalog`, loads weights, resolves weight prefix, runs any
/// pre-trunk hook, builds `Trunk` (adopting loaded config fields), and publishes the expert engine.
pub fn loadTrunkCore(io: std.Io, allocator: std.mem.Allocator, args: TrunkCoreArgs) !void {
    var cat_scope: settings.LoadCatalogScope = .{};
    cat_scope.enter(io, allocator, args.model_dir, args.config, args.catalog);
    defer cat_scope.deinit();

    const saved_mtp = args.config.overrides.mtp;
    const mtp_scope: ?settings.ScopedMtpOverride = if (args.mtp_override) |on| settings.ScopedMtpOverride.enter(args.config, on) else null;
    defer if (mtp_scope) |s| s.end();

    args.out_weights.* = if (cat_scope.active) |c|
        try model_weights.loadWeightsForConfigWithCatalog(io, allocator, c, args.config, args.load_vision)
    else
        try model_weights.loadWeightsForConfig(io, allocator, args.model_dir, args.config, args.load_vision);
    errdefer args.out_weights.deinit();

    model_weights.resolveWeightPrefix(args.config, args.out_weights);

    if (args.on_before_trunk) |cb| cb(args.on_before_trunk_ctx.?);

    const build_clock: ?load_clock.Outer = if (args.profile == .serve) load_clock.outer() else null;
    args.out_xfm.* = try initTrunk(io, allocator, args.config, args.out_weights);
    errdefer args.out_xfm.deinit();
    if (args.mtp_override != null) {
        args.out_xfm.config.overrides.mtp = saved_mtp;
    }
    if (build_clock) |bc| load_clock.buildDone(bc);
    if (args.profile.publishesEngine()) publishEngine(args.out_xfm, args.config);
}

/// Binds tokenizer stop tokens, chat template facts, segment cache, and reserved-token suppression mask
/// onto `config`/`tok`/`xfm`. Shared by serve and offline single-prompt loads.
pub fn bindTokenizerRuntime(config: *ModelConfig, tok: *Tokenizer, chat_config: *const ChatConfig, xfm: *Trunk) !void {
    config.mergeTokenizerStops(tok);
    try tok.bindTemplate(chat_config.printedFacts(), config.eosTokenSlice(), &.{ config.image_token_id, config.video_token_id });
    try tok.enableSegmentCache(segment_cache_mod.default_budget);
    try tok.enablePromptTokCache(prompt_tok_cache_mod.DEFAULT_MAX_TOTAL_BYTES);
    const ban = server_state.activeBanScript();
    sampler.installSuppressMaskWith(xfm, tok, config.eosTokenSlice(), ban.value, setting_source.sourceLabel(ban.source, "--ban-script"));
}

pub const RuntimeSetupArgs = struct {
    profile: settings.LoadProfile,
    config: *const ModelConfig,
    xfm: *Trunk,
    kv_quant: trunk.KVQuantConfig = .dense,
    mtp_head_kv_quant: ?bool = null,
    compile_closures: bool = true,
};

/// Unified post-`initTrunk` runtime setup shared across all four load profiles: KV cache quantization,
/// MTP head KV quant, GPU wired-memory policy, and JIT closure compilation.
pub fn applyRuntimeSetup(args: RuntimeSetupArgs) !void {
    if (args.kv_quant.scheme != .off or args.xfm.cache.config.scheme != args.kv_quant.scheme) {
        try args.xfm.cache.reinit(args.config.num_hidden_layers, args.kv_quant);
    }
    if (args.mtp_head_kv_quant) |flag| Trunk.mtp_head_kv_quant_flag = flag;
    if (args.profile.appliesHeadKvQuant()) {
        try arch_state.applyHeadKvQuant(args.xfm, args.kv_quant);
    }
    if (args.profile.appliesWiredPolicy()) {
        switch (args.profile) {
            .serve => {
                // Set MLX's wired limit before vision/DFlash/warmups; `doLoadOnInferenceThread` runs
                // `settleWiredPin()` + `logWiredPolicy()` after `sealLedger` once every slab and arena is live.
                const wired_t0 = load_clock.now();
                _ = mlx.applyWiredPolicy();
                load_clock.wiredDone(wired_t0);
            },
            .offline => {
                try settleWiredPin();
                logWiredPolicy(mlx.applyWiredPolicy());
            },
            .kld => {
                try settleWiredPin();
                _ = mlx.applyWiredPolicy();
                warnUnpinnedIfAuto(wired_pin.snapshot());
            },
            .contract_test => {},
        }
    }
    if (args.compile_closures) compileClosures(args.xfm, compileSetFor(args.profile));
}

/// Initializes the checkpoint's vision tower when requested. `error.MissingVisionWeights` degrades cleanly
/// (clearing `keeps_tower` across both live config copies); any other error aborts the load.
pub fn loadVisionEncoder(
    allocator: std.mem.Allocator,
    config: *ModelConfig,
    xfm: *Trunk,
    weights: *Weights,
    load_vision: bool,
) !?*VisionEncoder {
    if (!load_vision) return null;
    const v = try allocator.create(VisionEncoder);
    if (VisionEncoder.init(allocator, config.*, weights)) |encoder| {
        v.* = encoder;
        return v;
    } else |err| {
        allocator.destroy(v);
        if (err == error.MissingVisionWeights) {
            log.warn("Vision weights missing — vision disabled (model may have been quantized without vision tower)\n", .{});
            settings.clearMissingVisionTower(config, &xfm.config);
            return null;
        }
        return err;
    }
}

/// Restores the persisted speculative round-cost table keyed per (chip, model, quant, OS build).
pub fn restoreRoundCostTable(
    allocator: std.mem.Allocator,
    io: std.Io,
    config: *const ModelConfig,
    model_dir: []const u8,
    xfm: *Trunk,
) void {
    var quant_buf: [32]u8 = undefined;
    const quant = std.fmt.bufPrint(&quant_buf, "q{d}g{d}", .{
        config.quant_bits,
        config.quant_group_size,
    }) catch "q?";
    var os_buf: [64]u8 = undefined;
    const os_build = trunk.macosProductVersion(&os_buf) orelse "";
    const rc_layout: round_cost_mod.Layout = round_cost_mod.layoutFor(.{ .layout = config.costLayout() });
    xfm.spec.round_cost.layout = rc_layout;
    var rc_key_buf: [64]u8 = undefined;
    const rc_key = round_cost_mod.cacheKey(&rc_key_buf, chip_mod.chipBrand(), model_dir, quant, os_build, rc_layout, round_cost_mod.engineBuildId());
    xfm.spec.round_cost_key.set(rc_key);
    if (round_cost_mod.loadCached(allocator, io, rc_key, rc_layout)) |t| {
        xfm.spec.round_cost = t;
        log.info("[spec-cost] round-cost table restored ({d} width cells, {d} serial cells)\n", .{ t.restored, t.restored_serial });
        if (t.restored_dropped > 0) log.info("[spec-cost] dropped {d} implausible persisted cell(s)\n", .{t.restored_dropped});
    }
}

/// Loads and binds an optional DFlash2 assistant sidecar, updating `drafter_block_size` when bound.
pub fn loadAndBindDflash(
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    xfm: *Trunk,
    drafter_dir: []const u8,
    kv_quant_config: trunk.KVQuantConfig,
    tok: *Tokenizer,
    drafter_block_size: *u32,
) !?*DflashModel {
    drafter_block_size.* = 0;
    if (drafter_dir.len == 0) return null;
    if (!dflash_mod.probeIsDflash(io, allocator, drafter_dir)) {
        log.err("Drafter at {s} is not a DFlash assistant (its config lacks block_size, mask_token_id and target_layer_ids)\n", .{drafter_dir});
        return error.UnsupportedDrafter;
    }
    if (!drafter_mod.supportsDflash(xfm)) {
        log.err("DFlash assistant at {s} refused: {s} models have no DFlash2 drafter\n", .{ drafter_dir, config.model_type });
        return error.DrafterUnsupported;
    }
    const d = try allocator.create(DflashModel);
    d.* = arch_load.loadDflash(io, allocator, xfm, drafter_dir) catch |err| {
        allocator.destroy(d);
        log.err("Failed to load DFlash assistant at {s}: {s}\n", .{ drafter_dir, @errorName(err) });
        return err;
    };
    errdefer {
        d.deinit();
        allocator.destroy(d);
    }
    const bound = arch_load.bindDflash(allocator, xfm, d, kv_quant_config, tok) catch |err| {
        log.err("DFlash assistant at {s} is incompatible with target: {s}\n", .{ drafter_dir, @errorName(err) });
        return err;
    };
    if (!bound) {
        log.err("--drafter: a DFlash2 assistant serves {s} only\n", .{arch_packs.dflash_targets_and});
        return error.DflashTargetMismatch;
    }
    const wide_lane = dflash_mod.wideVerifyLaneAvailable();
    const block_cap = dflash_mod.blockCapForMachine(chip_mod.chipBrand());
    drafter_block_size.* = dflash_mod.resolveBlockSize(d.config.block_size, wide_lane, block_cap.cap);
    if (try arch_load.dflashRowBounds(config, dflash_mod.drafter_min_depth, dflash_mod.drafter_max_depth, d.config.block_size)) |rows| {
        drafter_block_size.* = rows;
    }
    var cap_note_buf: [96]u8 = undefined;
    const cap_note: []const u8 = if (!wide_lane and arch_config.fact(config, "chip_capped_drafter_block") and !dflash_mod.drafterDepthExplicit() and d.config.block_size > drafter_block_size.*)
        std.fmt.bufPrint(&cap_note_buf, ", capped ({s} cap {d})", .{
            block_cap.label,
            block_cap.cap,
        }) catch ", capped"
    else
        "";
    log.info("DFlash drafter ready (block_size={d}{s}, wide_verify_lane={}, targets={any}).\n", .{
        drafter_block_size.*,
        cap_note,
        wide_lane,
        d.config.target_layer_ids,
    });
    arch_load.logDflashReady(config, drafter_block_size.*);
    return d;
}

/// Preloads the streamed expert cache before ledger open/warm when `xfm.expert_stream` is non-resident.
pub fn warmExpertStreamCache(io: std.Io, xfm: *Trunk) !void {
    const engine = xfm.expert_stream orelse return;
    if (engine.plan.resident) return;
    const layers = expert_plan.moeLayerCount(engine.geometry);
    const ranked = engine.warm_usage != null;
    const slots = expert_plan.warmedSlots(engine.plan.slots_per_layer, ranked);
    const bytes = if (ranked) engine.plan.cache_bytes else @as(u64, slots) * layers * engine.plan.expert_bytes;
    log.info("[expert-stream] cache warm: preloading {d:.3} GB ({s})\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, if (ranked) "every pool, most used experts first" else "80% of cache slots, lowest expert IDs" });
    const start = std.Io.Timestamp.now(io, .awake);
    const cache_t0 = load_clock.now();
    try engine.warmCache();
    load_clock.cacheDone(cache_t0);
    const elapsed_ns: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
    log.info("[expert-stream] cache warm complete: slots={d}/{d} per layer, layers={d}, bytes={d}, elapsed_ms={d}\n", .{
        slots, engine.plan.slots_per_layer, layers, bytes, elapsed_ns / std.time.ns_per_ms,
    });
}

fn readLoadLogForTest(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return buf[0..0];
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return buf[0..if (n > 0) @intCast(n) else 0];
}

test "an MLX error latched during a load is named in the log and does not reach the first request" {
    const dir = "/tmp/sushi-load-latch";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }
    mlx.installErrorHandler();
    var scratch: [512]u8 = undefined;
    _ = mlx.takeError(&scratch);

    mlx.latchErrorForTest("[array] expected a non-empty mlx_array");
    try testing.expect(mlx.errorPending());
    settleLoadLatch(false);
    try testing.expect(!mlx.errorPending());
    try mlx.checkError();
    mlx.latchErrorForTest("[decode] another request's failure");
    settleLoadLatch(true);
    try testing.expect(mlx.errorPending());
    _ = mlx.takeError(&scratch);

    log.closeFile();
    var buf: [2048]u8 = undefined;
    const text = readLoadLogForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, text, "expected a non-empty mlx_array") != null);
}

test "L-86: loadAndBindDflash resets stale drafter_block_size to zero when no drafter is bound" {
    var cfg = ModelConfig{};
    var stale: u32 = 8;
    const d = try loadAndBindDflash(testing.io, testing.allocator, &cfg, undefined, "", .dense, undefined, &stale);
    try testing.expect(d == null);
    try testing.expectEqual(@as(u32, 0), stale);
}

test "issue #790: settleWiredPin retries failed regions/slabs and enforces --wired on while allowing auto degradation" {
    const saved_mode = wired_pin.getMode();
    defer wired_pin.setMode(saved_mode);
    const Hook = struct {
        var fail: bool = true;
        fn lock(_: [*]const u8, _: usize) i32 {
            return if (fail) @intCast(@intFromEnum(std.c.E.AGAIN)) else 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {}
    };
    Hook.fail = true;
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);

    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    wired_pin.setMode(.on);
    const slab = try expert_io.PageSlab.create(testing.allocator, 4096);
    defer slab.destroy();
    var reg_opt: ?*model_weights.MappedRegion = try model_weights.ownedRegion(4096);
    errdefer if (reg_opt) |r| model_weights.destroyRegion(r);
    const reg_len = reg_opt.?.len;
    try testing.expectEqual(wired_pin.PinState.failed, reg_opt.?.pin_state);
    const shape = [_]c_int{@intCast(reg_len)};
    const arr = try model_weights.wrapOwned(&reg_opt, &shape, .uint8);
    defer _ = mlx.mlx_array_free(arr);

    try testing.expectEqual(wired_pin.PinState.failed, slab.pin_state);
    try testing.expectEqual(unp0 + slab.bytes.len + reg_len, wired_pin.unpinnedBytes());

    // Still failing under --wired on => error.WiredPinFailed.
    try expectError(error.WiredPinFailed, settleWiredPin());

    // Under --wired auto, degradation succeeds without failing the load.
    wired_pin.setMode(.auto);
    try settleWiredPin();

    // Once room opens up, settleWiredPin retries and pins both the slab and the wrapped MappedRegion under --wired on.
    Hook.fail = false;
    wired_pin.setMode(.on);
    try settleWiredPin();
    try testing.expectEqual(wired_pin.PinState.pinned, slab.pin_state);
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());
    try testing.expectEqual(pin0 + slab.bytes.len + reg_len, wired_pin.pinnedBytes());

    // `--wired off` sets MLX's wired limit to 0 when GPU is available and not at rest.
    if (!mlx.noGpuBackend() and mlx.maxRecommendedWorkingSet() > 0) {
        var orig: usize = 0;
        _ = mlx.mlx_set_wired_limit(&orig, 0);
        defer {
            var unused: usize = 0;
            _ = mlx.mlx_set_wired_limit(&unused, orig);
        }
        wired_pin.setMode(.off);
        if (mlx.applyWiredPolicy()) |lim| try testing.expectEqual(@as(usize, 0), lim);
    }

    // Freed failed MappedRegions (both unwrapped destroyRegion and wrapped unmapRegion) clear unpinned_bytes
    // and are cleanly skipped by a subsequent retryUnpinned().
    Hook.fail = true;
    wired_pin.setMode(.auto);
    const reg_unwrapped = try model_weights.ownedRegion(4096);
    try testing.expectEqual(wired_pin.PinState.failed, reg_unwrapped.pin_state);
    try testing.expectEqual(unp0 + reg_unwrapped.len, wired_pin.unpinnedBytes());
    model_weights.destroyRegion(reg_unwrapped);
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());

    var reg_wrapped: ?*model_weights.MappedRegion = try model_weights.ownedRegion(4096);
    errdefer if (reg_wrapped) |r| model_weights.destroyRegion(r);
    const wrapped_len = reg_wrapped.?.len;
    const wrapped_shape = [_]c_int{@intCast(wrapped_len)};
    const wrapped_arr = try model_weights.wrapOwned(&reg_wrapped, &wrapped_shape, .uint8);
    try testing.expectEqual(unp0 + wrapped_len, wired_pin.unpinnedBytes());
    _ = mlx.mlx_array_free(wrapped_arr);
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());
    Hook.fail = false;
    retryWiredPin();
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());

    // Sub-1 MiB byte counts round up to 1 MB so logs never report "0 MB left unwired".
    try testing.expectEqual(@as(u64, 0), bytesToMbCeil(0));
    try testing.expectEqual(@as(u64, 1), bytesToMbCeil(1));
    try testing.expectEqual(@as(u64, 1), bytesToMbCeil(16_384));
    try testing.expectEqual(@as(u64, 1), bytesToMbCeil(1 << 20));
    try testing.expectEqual(@as(u64, 2), bytesToMbCeil((1 << 20) + 1));
}

test "L1 differential parity: transient ownedRegionUnpinned skips mlock, deferred 1T background pin settles cleanly, and concurrent unmapRegion during pin_busy never races or leaks" {
    const saved = wired_pin.getMode();
    defer wired_pin.setMode(saved);

    const Hook = struct {
        var lock_calls: std.atomic.Value(usize) = .init(0);
        var unlock_calls: std.atomic.Value(usize) = .init(0);
        var active_locks: std.atomic.Value(usize) = .init(0);
        var max_concurrent_locks: std.atomic.Value(usize) = .init(0);
        var hold_in_lock: std.atomic.Value(bool) = .init(false);
        var entered_lock: std.atomic.Value(bool) = .init(false);

        fn lock(_: [*]const u8, _: usize) i32 {
            _ = lock_calls.fetchAdd(1, .acq_rel);
            const cur = active_locks.fetchAdd(1, .acq_rel) + 1;
            var prev = max_concurrent_locks.load(.monotonic);
            while (cur > prev) {
                prev = max_concurrent_locks.cmpxchgWeak(prev, cur, .monotonic, .monotonic) orelse break;
            }
            entered_lock.store(true, .release);
            var hold_wait: @import("../test_wait.zig").Bounded = .{ .what = "mlock test release" };
            while (hold_in_lock.load(.acquire)) {
                hold_wait.tick() catch break;
            }
            _ = active_locks.fetchSub(1, .acq_rel);
            return 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            _ = unlock_calls.fetchAdd(1, .acq_rel);
        }
    };
    Hook.lock_calls.store(0, .release);
    Hook.unlock_calls.store(0, .release);
    Hook.active_locks.store(0, .release);
    Hook.max_concurrent_locks.store(0, .release);
    Hook.hold_in_lock.store(false, .release);
    Hook.entered_lock.store(false, .release);
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.on);

    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    // 1. Transient region (`ownedRegionUnpinned`) NEVER calls mlock or munlock even after scheduleAsyncPin + settleWiredPin.
    var transient_reg: ?*model_weights.MappedRegion = try model_weights.ownedRegionUnpinned(4096);
    errdefer if (transient_reg) |r| model_weights.destroyRegion(r);
    const t_shape = [_]c_int{@intCast(transient_reg.?.len)};
    const transient_arr = try model_weights.wrapOwned(&transient_reg, &t_shape, .uint8);
    model_weights.scheduleAsyncPin();
    try settleWiredPin();
    try testing.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
    try testing.expectEqual(pin0, wired_pin.pinnedBytes());
    _ = mlx.mlx_array_free(transient_arr);
    try testing.expectEqual(@as(usize, 0), Hook.unlock_calls.load(.acquire));
    try testing.expectEqual(pin0, wired_pin.pinnedBytes());

    // 2. Deferred regions (`ownedRegionDeferredPin`) do NOT call mlock on allocation; single-threaded background
    //    worker pins them when scheduled, and settleWiredPin joins cleanly with max_concurrent_locks == 1.
    var r1: ?*model_weights.MappedRegion = try model_weights.ownedRegionDeferredPin(4096);
    errdefer if (r1) |r| model_weights.destroyRegion(r);
    var r2: ?*model_weights.MappedRegion = try model_weights.ownedRegionDeferredPin(8192);
    errdefer if (r2) |r| model_weights.destroyRegion(r);
    const len1 = r1.?.len;
    const len2 = r2.?.len;
    try testing.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
    const s1 = [_]c_int{@intCast(len1)};
    const s2 = [_]c_int{@intCast(len2)};
    const a1 = try model_weights.wrapOwned(&r1, &s1, .uint8);
    defer _ = mlx.mlx_array_free(a1);
    const a2 = try model_weights.wrapOwned(&r2, &s2, .uint8);
    defer _ = mlx.mlx_array_free(a2);
    model_weights.scheduleAsyncPin();
    model_weights.scheduleAsyncPin(); // duplicate schedule must NOT spawn a 2nd concurrent mlock thread
    try settleWiredPin();
    try testing.expectEqual(@as(usize, 1), Hook.max_concurrent_locks.load(.acquire));
    try testing.expectEqual(@as(usize, 2), Hook.lock_calls.load(.acquire));
    try testing.expectEqual(pin0 + len1 + len2, wired_pin.pinnedBytes());
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());

    // 3. Unmapping a region WHILE the background worker is mid-mlock (`pin_busy`) defers `destroyRegion`
    //    until mlock returns, then immediately munlocks & unmaps with zero UAF and exact pin accounting.
    var r3: ?*model_weights.MappedRegion = try model_weights.ownedRegionDeferredPin(4096);
    errdefer if (r3) |r| model_weights.destroyRegion(r);
    const s3 = [_]c_int{@intCast(r3.?.len)};
    const a3 = try model_weights.wrapOwned(&r3, &s3, .uint8);
    Hook.entered_lock.store(false, .release);
    Hook.hold_in_lock.store(true, .release);
    model_weights.scheduleAsyncPin();
    var enter_wait: @import("../test_wait.zig").Bounded = .{ .what = "bg pin worker entering mlock" };
    while (!Hook.entered_lock.load(.acquire)) {
        try enter_wait.tick();
    }
    // Free `a3` while background worker is inside `mlock(a3)`!
    _ = mlx.mlx_array_free(a3);
    Hook.hold_in_lock.store(false, .release);
    model_weights.joinAndPinPending();
    try testing.expectEqual(pin0 + len1 + len2, wired_pin.pinnedBytes());
    try testing.expectEqual(unp0, wired_pin.unpinnedBytes());
    try testing.expectEqual(@as(usize, 1), Hook.unlock_calls.load(.acquire));
}

test "L5 differential parity: weights_where strided TP column slice matches full-tensor reference slice byte-for-byte" {
    const weights_where = @import("../weights_where.zig");
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 300 rows x 64 cols BF16 (row stride = 128 B, TP=4 piece = 32 B) -> 38,400 B tensor.
    const rows: usize = 300;
    const cols: usize = 64;
    const payload = try a.alloc(u8, rows * cols * 2);
    defer a.free(payload);
    var rng = std.Random.DefaultPrng.init(0x7051_1ce0);
    rng.random().bytes(payload);

    const hdr = "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[300,64],\"data_offsets\":[0,38400]}}";
    const file = try a.alloc(u8, 8 + hdr.len + payload.len);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], hdr.len, .little);
    @memcpy(file[8..][0..hdr.len], hdr);
    @memcpy(file[8 + hdr.len ..], payload);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var cat = try CheckpointCatalog.open(a, io, dir_path);
    defer cat.deinit();

    const KeepAll = struct {
        fn keep(_: []const u8, _: void) bool {
            return true;
        }
    };
    const SliceCol = struct {
        lo: u32,
        hi: u32,
        grains: u32,
        fn slice(_: []const u8, _: []const u64, self: @This()) !?weights_where.TensorSlice {
            return .{ .axis = 1, .lo = self.lo, .hi = self.hi, .grains = self.grains };
        }
    };

    for ([_]u32{ 0, 1, 2, 3 }) |rank| {
        var w = try weights_where.loadWhereFromCatalogWithTransientSliced(
            "test-tp",
            a,
            &cat,
            {},
            KeepAll.keep,
            null,
            SliceCol{ .lo = rank, .hi = rank + 1, .grains = 4 },
            SliceCol.slice,
        );
        defer w.deinit();
        const arr = w.get("w.weight").?;
        try testing.expectEqualSlices(c_int, &.{ 300, 16 }, mlx.getShape(arr));
        try mlx.check(mlx.mlx_array_eval(arr));
        const got = mlx.mlx_array_data_uint8(arr).?[0 .. rows * 16 * 2];
        const piece: usize = 16 * 2;
        const stride: usize = cols * 2;
        const col_off: usize = @as(usize, rank) * piece;
        for (0..rows) |r| {
            try testing.expectEqualSlices(u8, payload[r * stride + col_off ..][0..piece], got[r * piece ..][0..piece]);
        }
    }
    model_weights.joinAndPinPending();
}
