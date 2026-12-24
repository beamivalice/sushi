//! What `sushi kld` asks of Hy4-Flash (`arch.zig` `kld`, reached through `src/arch/offline.zig`). Capture and compare
//! run the generic path, streamed: the model takes the request's latent width from its cache config at step 0
//! (`arch.zig` `forward`), so a capture or compare at `--kv-quant 8` or `16` runs the width it names.
const std = @import("std");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const kld = @import("../kld.zig");
const kv_quant = @import("../kv_quant.zig");
const layer_major = @import("hy4_layer_major.zig");
const model_load_settings = @import("../model_load/settings.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const model_settings = @import("../model_settings.zig");
const streaming_budget = @import("../billing/budget.zig");
const bills_machine = @import("../billing/machine.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_state = @import("hy4_state.zig");

/// The launch options Hy4 cannot honor, refused by name before the load: a flag that would silently do nothing, or
/// a latent width the model does not serve.
pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    _ = config;
    if (!servesKv(opts.kv_quant_config)) return error.Hy4KvQuantUnsupported;
    if (!opts.qwen_gdn_f32) return error.Hy4HasNoQwenGdnState;
    if (opts.hidden_out.len > 0) return error.Hy4HiddenCaptureUnsupported;
    if (opts.imatrix_out.len > 0) return error.Hy4ImatrixCaptureUnsupported;
    // The routing is the host's exact top-k, so the swap has nothing to act on; a compare takes the cache-favoring pick.
    if (opts.pick_tolerance > 0) return error.Hy4ExpertPickToleranceUnsupported;
    if (opts.drop_expert != 0) return error.Hy4DropExpertUnsupported;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// What a run needs before its load plans.
/// - The teacher carries no lossy step of its own: a capture's products are f32 (`hy4_forward.products`), and on a NAX
///   GPU MLX and the engine run f32 products on TF32 tiles unless `MLX_ENABLE_TF32=0`, which MLX reads at its first
///   product: it is set here and MLX's reading taken again (the CLI reads the GPU before any subcommand), and a process
///   whose MLX already multiplied with it on is refused by name. A compare runs the student as it is served: BF16 products.
/// - A layer-major capture pins a layer's whole union, so its load keeps a union workspace beside the cache.
pub fn beforeLoad(config: *model.ModelConfig, opts: kld.Options) !void {
    if (std.c.getenv("MLX_ENABLE_TF32")) |v| {
        if (!std.mem.eql(u8, std.mem.span(v), "0")) return error.Hy4KldNeedsTf32Off;
    } else if (setenv("MLX_ENABLE_TF32", "0", 0) != 0) return error.Hy4KldEnvironmentFailed;
    if (try @import("../tensor/matmul.zig").rereadTf32()) return error.Hy4KldTf32AlreadyRead;
    if (opts.layer_major) layerMajorLoad(config);
}

/// The products a load serves with, which the capture's f32 products must not outlive.
pub fn afterUnload(_: *const model.ModelConfig) void {}

fn layerMajorLoad(config: *model.ModelConfig) void {
    config.expert_union_within_cache = false;
}

/// Whether the layer-major calibration capture takes this run; the flags it cannot honor are refused by name.
pub fn accepts(config: *const model.ModelConfig, opts: kld.Options) !bool {
    if (!@import("../arch/config.zig").isOf(config, "hy4flash") or opts.command != .capture or !opts.layer_major) return false;
    if (opts.kv_quant_config.isQuant()) return error.Hy4LayerMajorNeedsBf16Latent;
    if (opts.hidden_out.len > 0) return error.Hy4HiddenCaptureUnsupported;
    if (opts.imatrix_windows != 0) return error.Hy4ImatrixWindowsUnsupported;
    // The encoder's Hessians come from the stored rows; the imatrix file's writer cannot take an engine load's arrays.
    if (opts.imatrix_out.len > 0) return error.Hy4ImatrixCaptureUnsupported;
    if (opts.tokens != 1) return error.Hy4LayerMajorNeedsOneRow;
    if (!opts.no_template or (opts.mtp orelse false) or (opts.wired_margin_bytes orelse 0) != 0) return error.Hy4CaptureNeedsLosslessStreaming;
    return true;
}

fn applyCaptureSettings(a: std.mem.Allocator, io: std.Io, cfg: *model.ModelConfig, opts: kld.Options) !streaming_budget.SsdBudgetChoice {
    cfg.engram_flags = opts.engram;
    model_load_settings.applyModelSettings(cfg, model_settings.overrideFor(a, io, opts.model_dir));
    const asked = try streaming_budget.resolveBudgetDual(opts.memory_budget_tenths, opts.weight_budget_tenths, opts.ssd_budget_bytes, cfg.overrides.memory_budget_tenths, cfg.overrides.weight_budget_tenths, cfg.overrides.ssd_budget_gb, cfg.supportsExpertStreaming());
    if (asked.mode == .total_memory) cfg.expert_memory_budget_tenths = asked.tenths;
    cfg.expert_weight_budget_tenths = asked.weight_cap_tenths;
    return asked;
}

/// Forward load options with `ssd_budget_bytes = floor` while preserving the effective memory budget
/// (from CLI `--memory-budget-gb` or `model-settings.json`) so host Engram caches match capture.
fn loadOptions(opts: kld.Options, floor: u64, effective_memory_budget_tenths: u32) kld.Options {
    var load = opts;
    load.ssd_budget_bytes = floor;
    load.engram_memory_budget_tenths = effective_memory_budget_tenths;
    load.ignore_model_settings_budget = true;
    load.memory_budget_tenths = 0;
    load.memory_budget_bytes = 0;
    load.weight_budget_tenths = 0;
    load.weight_budget_bytes = 0;
    return load;
}

/// The layer-major capture (`hy4_layer_major`): the load keeps its expert cache at the two-slot floor, and the rest of
/// the budget (the flag, else the setting, else serve's RAM default) buys windows a batch.
pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    if (opts.command != .capture or !opts.layer_major) return false;
    var cfg = try model_parse.parseConfig(io, a, opts.model_dir);
    defer cfg.deinit(a);
    if (!try accepts(&cfg, opts)) return false;
    const c = hy4_config.ofPtr(&cfg) orelse return error.Hy4ConfigMissing;
    const mode = try layer_major.modeFromOpts(opts);
    const asked = try applyCaptureSettings(a, io, &cfg, opts);
    layerMajorLoad(&cfg);
    const floor = try captureFloor(io, a, &cfg, opts.model_dir);
    const chunk = kld.promptChunk(&cfg);
    const rows: u64 = try longestWindow(a, io, opts);
    var settle: bills_machine.SettleBudget = .{};
    const budget = (try model_load_streaming.withRamDefault(io, a, &cfg, opts.model_dir, asked, streaming_budget.ramDefaultTierFor(&cfg), false, 0, &settle)).bytes;
    const loaded = try kld.loadModel(io, a, loadOptions(opts, floor, cfg.expert_memory_budget_tenths));
    defer loaded.deinit();
    // A window's pieces are measured on the load, dry (D104): the batch is what the budget holds beside it.
    const window = try layer_major.windowBytes(hy4_state.ofConst(&loaded.xfm).model orelse return error.Hy4ModelMissing, a, rows, chunk);
    const batch = if (opts.batch_windows != 0) opts.batch_windows else try layer_major.batchWindows(c, budget, floor, rows, window);
    try layer_major.checkBatch(c, budget, floor, rows, window, batch);
    try layer_major.runLoaded(a, io, loaded, opts, batch, chunk, out, mode);
    return true;
}

/// The longest window the prompts hold, which a batch is billed by.
fn longestWindow(a: std.mem.Allocator, io: std.Io, opts: kld.Options) !u64 {
    var prompts = try @import("../kld_fixture.zig").loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    var most: u64 = 0;
    for (prompts.items) |p| most = @max(most, if (p.ids) |ids| ids.len else p.text.len);
    if (most == 0) return error.NoPromptsFound;
    return most;
}

/// The cheapest `--ssd-budget-gb` the streamed load accepts with a layer's whole union pinned: the trunk it keeps, the
/// expert pool, the union, one token's picks, the bounce buffers and two slots a layer.
pub fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) !u64 {
    const c = hy4_config.ofPtr(cfg) orelse return error.Hy4ConfigMissing;
    const split = try @import("hy4_load.zig").streamedSplit(io, a, model_dir, cfg);
    const expert_plan = @import("../expert_plan_types.zig");
    const layout = try expert_plan.quant.streamingLayoutOfDir(a, io, cfg.model_type, model_dir, @intCast(cfg.num_hidden_layers), cfg.expertGeometry().first_moe_layer);
    const per_expert = (try expert_plan.expertBillFor(a, model_dir, cfg.expertGeometry(), layout)).expert_bytes;
    return layer_major.floorBudget(c, split.trunk +| @import("hy4_ledger.zig").engramCacheBytes(cfg) +| cfg.expertPoolBytes(), per_expert);
}

/// The latent widths the model stores (`arch.zig` `kvWidth`): BF16, or the engine's sym_i8_gs16 (zero bias).
fn servesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or std.meta.eql(kv, kv_quant.KVQuantConfig.symI8());
}

