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

/// What a run needs before its load plans.
/// - Teacher captures (window-major and `--layer-major`) enforce exact FP32 (`SUSHI_ENABLE_TF32=0`, legacy
///   `MLX_ENABLE_TF32`) so f32 products stay full FP32 on NAX GPUs, refusing either var non-zero or a process that
///   already read TF32 on. A compare runs the student as it is served and is left unrestricted.
/// - A layer-major capture pins a layer's whole union, so its load keeps a union workspace beside the cache.
pub fn beforeLoad(config: *model.ModelConfig, opts: kld.Options) !void {
    if (opts.command != .capture) return;
    @import("../tensor/matmul.zig").enforceExactF32ForKld() catch |e| return switch (e) {
        error.KldNeedsTf32Off => error.Hy4KldNeedsTf32Off,
        error.KldEnvironmentFailed => error.Hy4KldEnvironmentFailed,
        error.KldTf32AlreadyRead => error.Hy4KldTf32AlreadyRead,
        else => e,
    };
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

noinline fn applyCaptureSettings(a: std.mem.Allocator, io: std.Io, cfg: *model.ModelConfig, opts: kld.Options) !streaming_budget.SsdBudgetChoice {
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
    var settle: bills_machine.SettleBudget = .{};
    const budget = (try model_load_streaming.withRamDefault(io, a, &cfg, opts.model_dir, asked, streaming_budget.ramDefaultTierFor(&cfg), false, 0, &settle)).bytes;
    const loaded = try kld.loadModel(io, a, loadOptions(opts, floor, cfg.expert_memory_budget_tenths));
    defer loaded.deinit();
    const rows: u64 = try longestWindow(a, io, opts, &loaded.tok, c.vocab, c.max_pos);
    // A window's pieces are measured on the load, dry (D104): the batch is what the budget holds beside it.
    const window = try layer_major.windowBytes(hy4_state.ofConst(&loaded.xfm).model orelse return error.Hy4ModelMissing, a, rows, chunk);
    const batch = if (opts.batch_windows != 0) opts.batch_windows else try layer_major.batchWindows(c, budget, floor, rows, window);
    try layer_major.checkBatch(c, budget, floor, rows, window, batch);
    try layer_major.runLoaded(a, io, loaded, opts, batch, chunk, out, mode);
    return true;
}

/// The longest window the prompts hold (in tokens), which a batch is billed by.
noinline fn longestWindow(
    a: std.mem.Allocator,
    io: std.Io,
    opts: kld.Options,
    tok: ?*const @import("../text_chat.zig").tokenizer.Tokenizer,
    vocab: usize,
    max_pos: usize,
) !u64 {
    var prompts = try @import("../kld_fixture.zig").loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    return longestWindowFromPrompts(a, prompts.items, tok, vocab, max_pos);
}

noinline fn longestWindowFromPrompts(
    a: std.mem.Allocator,
    prompts: []const @import("../kld_fixture.zig").Prompt,
    tok: ?*const @import("../text_chat.zig").tokenizer.Tokenizer,
    vocab: usize,
    max_pos: usize,
) !u64 {
    if (prompts.len == 0) return error.NoPromptsFound;
    const lm = @import("../kld_layer_major.zig");
    const inputs = try lm.encodePrompts(a, prompts, tok, vocab, max_pos, error.InvalidHy4Prompt, error.Hy4ContextExceeded, error.InvalidHy4Prompt);
    defer lm.freeInputs(a, inputs);
    var most: u64 = 0;
    for (inputs) |ids| most = @max(most, ids.len);
    if (most == 0) return error.NoPromptsFound;
    return most;
}

/// The cheapest `--ssd-budget-gb` the streamed load accepts with a layer's whole union pinned: the trunk it keeps, the
/// expert pool, the union, one token's picks, the bounce buffers and two slots a layer.
pub noinline fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) !u64 {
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

test "hy4 kld_capture: beforeLoad leaves compare unrestricted and enforces exact FP32 on capture" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const matmul = @import("../tensor/matmul.zig");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    const a = testing.allocator;
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_canon) |v| {
        _ = env.setenv("SUSHI_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = env.unsetenv("SUSHI_ENABLE_TF32");
    };
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_legacy) |v| {
        _ = env.setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = env.unsetenv("MLX_ENABLE_TF32");
    };
    defer {
        matmul.cacheTf32ForTest(null);
        matmul.testPtrs().mlx_tf32_for_test.* = null;
    }

    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };

    // Compare must be a no-op even when SUSHI_ENABLE_TF32=1 or MLX_ENABLE_TF32=1.
    _ = env.setenv("SUSHI_ENABLE_TF32", "1", 1);
    _ = env.unsetenv("MLX_ENABLE_TF32");
    config.expert_union_within_cache = true;
    try beforeLoad(&config, .{ .command = .compare, .layer_major = true });
    try testing.expect(config.expert_union_within_cache);
    try expectError(error.Hy4KldNeedsTf32Off, beforeLoad(&config, .{ .command = .capture }));
    try expectError(error.Hy4KldNeedsTf32Off, beforeLoad(&config, .{ .command = .capture, .layer_major = true }));

    _ = env.unsetenv("SUSHI_ENABLE_TF32");
    _ = env.setenv("MLX_ENABLE_TF32", "1", 1);
    try beforeLoad(&config, .{ .command = .compare });
    try expectError(error.Hy4KldNeedsTf32Off, beforeLoad(&config, .{ .command = .capture }));

    // Conflicting canonical=0 + legacy=1 must still refuse capture.
    _ = env.setenv("SUSHI_ENABLE_TF32", "0", 1);
    try expectError(error.Hy4KldNeedsTf32Off, beforeLoad(&config, .{ .command = .capture }));

    // Unset env vars: capture sets SUSHI_ENABLE_TF32=0, refreshes TF32 off, and toggles layer-major union setting.
    _ = env.unsetenv("SUSHI_ENABLE_TF32");
    _ = env.unsetenv("MLX_ENABLE_TF32");
    matmul.cacheTf32ForTest(true);
    matmul.testPtrs().mlx_tf32_for_test.* = false;
    config.expert_union_within_cache = true;
    try beforeLoad(&config, .{ .command = .capture, .layer_major = false });
    try testing.expectEqualStrings("0", std.mem.span(std.c.getenv("SUSHI_ENABLE_TF32").?));
    try testing.expect(!(try matmul.gpu()).tf32);
    try testing.expect(config.expert_union_within_cache);

    try beforeLoad(&config, .{ .command = .capture, .layer_major = true });
    try testing.expect(!config.expert_union_within_cache);

    if ((try matmul.gpu()).nax) {
        _ = env.unsetenv("SUSHI_ENABLE_TF32");
        _ = env.unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.testPtrs().mlx_tf32_for_test.* = true;
        try expectError(error.Hy4KldTf32AlreadyRead, beforeLoad(&config, .{ .command = .capture }));
    }
}

test "hy4 kld_capture: longestWindow sizes raw-text prompts by token count, not UTF-8 byte length" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const tokenizer_mod = @import("../text_chat.zig").tokenizer;
    const fixture_mod = @import("../kld_fixture.zig");

    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.addTestToken(300, "ab");
    try tok.addTestMerge("a", "b", 0);
    try tok.addTestToken(301, "abab");
    try tok.addTestMerge("ab", "ab", 1);

    // Empty prompt list preserves error.NoPromptsFound.
    try expectError(error.NoPromptsFound, longestWindowFromPrompts(a, &.{}, &tok, 1024, 1024));

    // "abababab" is 8 UTF-8 bytes, but merges to 2 tokens ([301, 301]).
    // Even with max_pos = 4 (< 8 UTF-8 bytes, >= 2 tokens), encoding succeeds without false ContextExceeded.
    var raw_id = "raw".*;
    var raw_text = "abababab".*;
    const raw_only = [_]fixture_mod.Prompt{
        .{ .id = &raw_id, .text = &raw_text, .ids = null },
    };
    try testing.expectEqual(@as(u64, 2), try longestWindowFromPrompts(a, &raw_only, &tok, 1024, 4));

    // Mixed raw-text (8 bytes -> 2 tokens) and pre-tokenized (3 tokens) selects max token count = 3 (not 8).
    var ids_id = "ids".*;
    var empty_text = "".*;
    var pre_ids = [_]u32{ 10, 20, 30 };
    const mixed = [_]fixture_mod.Prompt{
        .{ .id = &raw_id, .text = &raw_text, .ids = null },
        .{ .id = &ids_id, .text = &empty_text, .ids = &pre_ids },
    };
    try testing.expectEqual(@as(u64, 3), try longestWindowFromPrompts(a, &mixed, &tok, 1024, 4));

    // Context exceeded on prompt 1 after prompt 0 succeeded must free prompt 0's encoded slice cleanly.
    try expectError(error.Hy4ContextExceeded, longestWindowFromPrompts(a, &mixed, &tok, 1024, 2));

    // Empty raw-text and empty pre-tokenized prompts return error.EmptyPrompt with zero leaks.
    var empty_ids = [_]u32{};
    const empty_raw = [_]fixture_mod.Prompt{
        .{ .id = &raw_id, .text = &raw_text, .ids = null },
        .{ .id = &ids_id, .text = &empty_text, .ids = null },
    };
    try expectError(error.EmptyPrompt, longestWindowFromPrompts(a, &empty_raw, &tok, 1024, 1024));
    const empty_pre = [_]fixture_mod.Prompt{
        .{ .id = &ids_id, .text = &empty_text, .ids = &empty_ids },
    };
    try expectError(error.EmptyPrompt, longestWindowFromPrompts(a, &empty_pre, null, 1024, 1024));

    // Pre-tokenized prompts work without a tokenizer; raw-text without a tokenizer returns InvalidHy4Prompt.
    const pre_only = [_]fixture_mod.Prompt{
        .{ .id = &ids_id, .text = &empty_text, .ids = &pre_ids },
    };
    try testing.expectEqual(@as(u64, 3), try longestWindowFromPrompts(a, &pre_only, null, 1024, 1024));
    try expectError(error.InvalidHy4Prompt, longestWindowFromPrompts(a, &raw_only, null, 1024, 1024));

    // Also exercise longestWindow end-to-end through JSONL prompt loading.
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "prompts.jsonl",
        .data = "{\"id\":\"p0\",\"prompt\":\"abababab\"}\n",
    });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const prompts_path = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{dir_path});
    defer a.free(prompts_path);
    try testing.expectEqual(@as(u64, 2), try longestWindow(a, io, .{ .prompts = prompts_path }, &tok, 1024, 1024));
}
