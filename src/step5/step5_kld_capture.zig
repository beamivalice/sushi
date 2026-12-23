//! What `sushi kld` asks of Step-5-Preview (`arch.zig` `kld`, reached through `src/arch/offline.zig`).
//! - `sushi kld capture --kv-quant off --tokens 512`: runs the generic streamed capture over `bf16_split` +
//!   `step5_expert_mv` with `SUSHI_ENABLE_TF32=0` enforced before load.
//! - `sushi kld capture --layer-major --tokens 1`: handled by `tryRun` -> `step5_layer_major.runLoaded`, keeping the
//!   expert cache at the two-slot-per-MoE-layer floor + full 352-expert union workspace while spending the rest of the
//!   budget on window batches.
//! - `sushi kld compare`: supports BF16 (`off`) and affine group-64 KV (`8`, `6`, `4`) via `step5_flags.storesKv`.
const std = @import("std");
const model = @import("../model.zig");
const kld = @import("../kld.zig");
const kv_quant = @import("../kv_quant.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const streaming_budget = @import("../billing/budget.zig");
const bills_machine = @import("../billing/machine.zig");
const expert_plan = @import("../expert_plan_types.zig");
const expert_store = @import("../expert_store_types.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const step5_config = @import("step5_config.zig");
const step5_flags = @import("step5_flags.zig");
const step5_state = @import("step5_state.zig");
const fwd_call = @import("step5_forward_call.zig");
const expectError = @import("../test_expect.zig").expectError;

fn isStep5Model(config: *const model.ModelConfig) bool {
    if (@import("../arch/config.zig").isOf(config, "step5")) return true;
    return std.mem.eql(u8, config.model_type, "step5_vl") or std.mem.eql(u8, config.model_type, "step5");
}

/// Launch options Step-5 cannot honor, refused by name before load.
pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    _ = config;
    if (!step5_flags.storesKv(opts.kv_quant_config)) return error.Step5KvQuantUnsupported;
    if (!opts.qwen_gdn_f32) return error.Step5HasNoQwenGdnState;
    if (opts.hidden_out.len > 0) return error.Step5HiddenCaptureUnsupported;
    if (opts.imatrix_out.len > 0) return error.Step5ImatrixCaptureUnsupported;
    if (opts.pick_tolerance > 0) return error.Step5ExpertPickToleranceUnsupported;
    if (opts.drop_expert != 0) return error.Step5DropExpertUnsupported;
}

/// Pre-load setup for `sushi kld` on Step-5:
/// - Forces exact FP32 (`SUSHI_ENABLE_TF32=0`, legacy `MLX_ENABLE_TF32`) for lossless FP32 residual / router / Gram
///   arithmetic and refuses a process where either var is non-zero or TF32 was already read enabled.
/// - Disables `expert_union_within_cache` on `--layer-major` so each MoE layer pins its full expert union once per batch.
pub fn beforeLoad(config: *model.ModelConfig, opts: kld.Options) !void {
    @import("../tensor/matmul.zig").enforceExactF32ForKld() catch |e| return switch (e) {
        error.KldNeedsTf32Off => error.Step5KldNeedsTf32Off,
        error.KldEnvironmentFailed => error.Step5KldEnvironmentFailed,
        error.KldTf32AlreadyRead => error.Step5KldTf32AlreadyRead,
        else => e,
    };
    if (opts.layer_major) layerMajorLoad(config);
}

/// Restores process-wide defaults after a `sushi kld` load tears down.
pub fn afterUnload(_: *const model.ModelConfig) void {}

fn layerMajorLoad(config: *model.ModelConfig) void {
    config.expert_union_within_cache = false;
}

/// Whether `step5_layer_major` owns this `sushi kld` run; incompatible flags are refused by name.
pub fn accepts(config: *const model.ModelConfig, opts: kld.Options) !bool {
    if (!isStep5Model(config) or opts.command != .capture or !opts.layer_major) return false;
    if (opts.kv_quant_config.isQuant()) return error.Step5LayerMajorNeedsBf16Kv;
    if (opts.hidden_out.len > 0) return error.Step5HiddenCaptureUnsupported;
    if (opts.imatrix_windows != 0) return error.Step5ImatrixWindowsUnsupported;
    if (opts.imatrix_out.len > 0) return error.Step5ImatrixCaptureUnsupported;
    if (opts.tokens != 1) return error.Step5LayerMajorNeedsOneRow;
    if (!opts.no_template or (opts.mtp orelse false) or (opts.wired_margin_bytes orelse 0) != 0) return error.Step5CaptureNeedsLosslessStreaming;
    return true;
}

fn loadOptions(opts: kld.Options, floor: u64) kld.Options {
    var load = opts;
    load.ignore_model_settings_budget = true;
    load.memory_budget_tenths = 0;
    load.memory_budget_bytes = 0;
    load.weight_budget_tenths = 0;
    load.weight_budget_bytes = 0;
    load.ssd_budget_bytes = floor;
    return load;
}

/// Layer-major calibration capture (`sushi kld capture --layer-major --tokens 1`): keeps the expert cache at the
/// two-slot-per-MoE-layer floor + full union workspace and spends the remaining budget on window batches.
pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    if (opts.command != .capture or !opts.layer_major) return false;
    var cfg = try @import("../model_parse.zig").parseConfig(io, a, opts.model_dir);
    defer cfg.deinit(a);
    if (!try accepts(&cfg, opts)) return false;
    const c = step5_config.ofPtr(&cfg) orelse return error.Step5ConfigMissing;
    const mode = try fwd_call.layerMajorModeFromOpts(opts);
    layerMajorLoad(&cfg);
    const floor = try captureFloor(io, a, &cfg, opts.model_dir);
    const chunk = kld.promptChunk(&cfg);
    const rows: u64 = try longestWindow(a, io, opts, null);
    const asked = try streaming_budget.resolveBudgetDual(opts.memory_budget_tenths, opts.weight_budget_tenths, opts.ssd_budget_bytes, cfg.overrides.memory_budget_tenths, cfg.overrides.weight_budget_tenths, cfg.overrides.ssd_budget_gb, cfg.supportsExpertStreaming());
    var settle: bills_machine.SettleBudget = .{};
    const budget = (try model_load_streaming.withRamDefault(io, a, &cfg, opts.model_dir, asked, streaming_budget.ramDefaultTierFor(&cfg), false, 0, &settle)).bytes;
    const loaded = try kld.loadModel(io, a, loadOptions(opts, floor));
    defer loaded.deinit();
    const m = step5_state.ofConst(&loaded.xfm).model orelse return error.Step5ModelMissing;
    const window = try fwd_call.layerMajorWindowBytes(m, a, rows, chunk);
    const batch = if (opts.batch_windows != 0) opts.batch_windows else try fwd_call.layerMajorBatchWindows(c, budget, floor, rows, window);
    try fwd_call.layerMajorCheckBatch(c, budget, floor, rows, window, batch);
    try fwd_call.layerMajorRunLoaded(a, io, @ptrCast(loaded), m, opts, batch, chunk, out, mode);
    return true;
}

/// Longest window length in tokens across the prompts file (used to bill batch carried residuals).
/// Uses `p.ids.len` when pre-tokenized, or tokenizes `p.text` via the model tokenizer (never raw UTF-8 byte length).
fn longestWindow(a: std.mem.Allocator, io: std.Io, opts: kld.Options, tok: ?*const tokenizer_mod.Tokenizer) !u64 {
    var prompts = try @import("../kld_fixture.zig").loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    var owned_tok: ?tokenizer_mod.Tokenizer = null;
    defer if (owned_tok) |*t| t.deinit();
    var most: u64 = 0;
    for (prompts.items) |p| {
        const len: u64 = if (p.ids) |ids| ids.len else blk: {
            const tk = tok orelse if (owned_tok) |*t| t else load: {
                var model_dir = try std.Io.Dir.cwd().openDir(io, opts.model_dir, .{});
                defer model_dir.close(io);
                var abs_buf: [std.fs.max_path_bytes]u8 = undefined;
                const abs = abs_buf[0..try model_dir.realPath(io, &abs_buf)];
                owned_tok = try tokenizer_mod.loadTokenizer(io, a, abs);
                break :load &owned_tok.?;
            };
            const ids = try tk.encodeRequest(a, p.text);
            defer a.free(ids);
            break :blk ids.len;
        };
        most = @max(most, len);
    }
    if (most == 0) return error.NoPromptsFound;
    return most;
}

/// Minimum `--ssd-budget-gb` accepted for layer-major capture with a whole MoE layer union pinned beside the cache
/// floor (skipping dense prefix `0..2` and trailing dense layer `91`).
pub fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) !u64 {
    const c = step5_config.ofPtr(cfg) orelse return error.Step5ConfigMissing;
    const split = try @import("../model_weights.zig").streamingResidentSplit(io, a, model_dir, cfg);
    const geo = cfg.expertGeometry();
    const layout = try expert_store.streamingLayoutOfDirRange(
        a,
        io,
        cfg.model_type,
        model_dir,
        @intCast(cfg.num_hidden_layers),
        geo.first_moe_layer,
        geo.last_moe_layer_excl,
    );
    const bill = try expert_plan.expertBillFor(a, model_dir, geo, layout);
    var shape = expert_plan.servedShape(geo, bill.shape);
    shape.pool_bytes = cfg.expertPoolBytes();
    shape.kept_bytes = if (cfg.expertKeepsScales()) bill.shape.scale_bytes else 0;
    return fwd_call.layerMajorFloorBudget(c, split.trunk, bill.expert_bytes, shape);
}

/// Standalone floor computation directly from `step5_config.Config` and checkpoint directory (`bf16_split` or `trellis_k4`).
pub fn captureFloorForConfig(io: std.Io, a: std.mem.Allocator, c: *const step5_config.Config, model_dir: []const u8, resident_bytes: u64) !struct { floor: u64, per_expert: u64, layout: expert_store.Layout, shape: expert_plan.quant.StoreShape } {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 * 1024 * 1024));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (wm != .object) return error.InvalidSafetensorsIndex;
    const map = wm.object;
    const layout = expert_store.layoutOfWeightMapForSource(
        .split_bf16_banks,
        expert_store.WeightMap.fromJson(&map),
        @intCast(c.num_hidden_layers),
        @intCast(c.firstMoeLayer()),
        @intCast(c.moeLayerEndExcl()),
    ) orelse return error.ExpertStreamingUnsupportedLayout;
    var is_pair_major = false;
    if (layout == .trellis_k4) {
        for (map.keys()) |k| {
            if (std.mem.endsWith(u8, k, ".trellis_pm")) {
                is_pair_major = true;
                break;
            }
        }
    }
    const geo: expert_plan.Geometry = .{
        .layers = @intCast(c.num_hidden_layers),
        .experts = @intCast(c.moe_num_experts),
        .hidden = c.hidden_size,
        .intermediate = c.moe_intermediate_size,
        .first_moe_layer = @intCast(c.firstMoeLayer()),
        .last_moe_layer_excl = @intCast(c.moeLayerEndExcl()),
        .union_within_cache = false,
        .trellis_n = 128,
        .tile_order = if (is_pair_major) .pair_major else .pack,
    };
    const bill = try expert_plan.expertBillFor(a, model_dir, geo, layout);
    const shape = expert_plan.servedShape(geo, bill.shape);
    return .{
        .floor = try fwd_call.layerMajorFloorBudget(c, resident_bytes, bill.expert_bytes, shape),
        .per_expert = bill.expert_bytes,
        .layout = layout,
        .shape = shape,
    };
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "kld: step5_vl takes its supported KV widths (off, kv8/6/4 group 64) and refuses unsupported options by name" {
    const config = model.ModelConfig{ .model_type = "step5_vl" };
    try refuse(&config, .{});
    for ([_]u8{ 8, 6, 4 }) |bits| try refuse(&config, .{ .kv_quant_config = kv_quant.KVQuantConfig.affine(bits) });
    for ([_]u8{ 2, 5 }) |bits| try expectError(error.Step5KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = .{ .scheme = .affine, .bits = bits, .group_size = 64 } }));
    var wide = kv_quant.KVQuantConfig.affine(8);
    wide.group_size = 128;
    try expectError(error.Step5KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = wide }));
    try expectError(error.Step5HasNoQwenGdnState, refuse(&config, .{ .qwen_gdn_f32 = false }));
    try expectError(error.Step5HiddenCaptureUnsupported, refuse(&config, .{ .hidden_out = "/x" }));
    try expectError(error.Step5ImatrixCaptureUnsupported, refuse(&config, .{ .imatrix_out = "/x.safetensors" }));
    try expectError(error.Step5ExpertPickToleranceUnsupported, refuse(&config, .{ .command = .compare, .pick_tolerance = 0.2 }));
    try refuse(&config, .{ .command = .compare, .cache_bias = .{ .raw = 0.5 } });
    try expectError(error.Step5DropExpertUnsupported, refuse(&config, .{ .command = .compare, .drop_expert = 8 }));
}

test "kld: step5 beforeLoad refuses TF32=1, sets TF32=0 cleanly, and disables expert_union_within_cache on layer-major" {
    const a = testing.allocator;
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_canon) |v| {
        _ = setenv("SUSHI_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("SUSHI_ENABLE_TF32");
    };
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_legacy) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    var config = model.ModelConfig{ .model_type = "step5_vl", .expert_union_within_cache = true };
    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    try expectError(error.Step5KldNeedsTf32Off, beforeLoad(&config, .{}));

    _ = unsetenv("MLX_ENABLE_TF32");
    _ = setenv("SUSHI_ENABLE_TF32", "1", 1);
    try expectError(error.Step5KldNeedsTf32Off, beforeLoad(&config, .{}));

    const matmul = @import("../tensor/matmul.zig");
    defer {
        matmul.cacheTf32ForTest(null);
        matmul.testPtrs().mlx_tf32_for_test.* = null;
    }
    if ((try matmul.gpu()).nax) {
        _ = unsetenv("SUSHI_ENABLE_TF32");
        _ = unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.testPtrs().mlx_tf32_for_test.* = true;
        try expectError(error.Step5KldTf32AlreadyRead, beforeLoad(&config, .{}));

        _ = unsetenv("SUSHI_ENABLE_TF32");
        _ = unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.testPtrs().mlx_tf32_for_test.* = false;
        try beforeLoad(&config, .{ .command = .capture, .layer_major = true });
        try testing.expectEqualStrings("0", std.mem.span(std.c.getenv("SUSHI_ENABLE_TF32").?));
        try testing.expect(!(try matmul.gpu()).tf32);
        try testing.expect(!config.expert_union_within_cache);
        afterUnload(&config);
    }
}

test "kld: step5 layer-major accepts lossless 1-row capture and refuses incompatible flags by name" {
    for ([_][]const u8{ "step5_vl", "step5" }) |mt| {
        const cfg = model.ModelConfig{ .model_type = mt };
        const ok = kld.Options{ .command = .capture, .layer_major = true, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 };
        try testing.expect(try accepts(&cfg, ok));
        var no_flag = ok;
        no_flag.ssd_budget_bytes = 0;
        try testing.expect(try accepts(&cfg, no_flag));
        try testing.expect(!try accepts(&cfg, .{ .command = .capture, .no_template = true, .tokens = 1 }));
        var bad = ok;
        bad.tokens = 4;
        try expectError(error.Step5LayerMajorNeedsOneRow, accepts(&cfg, bad));
        bad = ok;
        bad.kv_quant_config = kv_quant.KVQuantConfig.affine(8);
        try expectError(error.Step5LayerMajorNeedsBf16Kv, accepts(&cfg, bad));
        bad = ok;
        bad.no_template = false;
        try expectError(error.Step5CaptureNeedsLosslessStreaming, accepts(&cfg, bad));
        var margin = ok;
        margin.wired_margin_bytes = 0;
        try testing.expect(try accepts(&cfg, margin));
        margin.wired_margin_bytes = 1 << 30;
        try expectError(error.Step5CaptureNeedsLosslessStreaming, accepts(&cfg, margin));
        bad = ok;
        bad.imatrix_windows = 8;
        try expectError(error.Step5ImatrixWindowsUnsupported, accepts(&cfg, bad));
        bad = ok;
        bad.hidden_out = "/x";
        try expectError(error.Step5HiddenCaptureUnsupported, accepts(&cfg, bad));
        bad = ok;
        bad.imatrix_out = "/x.safetensors";
        try expectError(error.Step5ImatrixCaptureUnsupported, accepts(&cfg, bad));
    }
    try testing.expect(!try accepts(&model.ModelConfig{ .model_type = "deepseek_v41" }, .{ .command = .capture, .layer_major = true, .no_template = true, .tokens = 1 }));
}

test "kld: step5 capture floor matches exact 2-slot-per-MoE-layer + full union workspace budget ledger (STEP5_BF16_TINY_STQ)" {
    const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY_STQ") orelse std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
    defer a.free(cfg_path);
    const cfg_raw = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_raw);
    const c = try step5_config.parseSlice(a, cfg_raw);

    const resident: u64 = 64 << 20;
    const got = try captureFloorForConfig(io, a, &c, dir, resident);
    try testing.expectEqual(expert_store.Layout.bf16_split, got.layout);
    try testing.expectEqual(@as(u64, 3) * c.hidden_size * c.moe_intermediate_size * 2, got.per_expert);

    const ledger = try expert_plan.budgetLedger(
        got.floor,
        resident,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        got.per_expert,
        expert_plan.BOUNCE_BYTES,
        .{ .union_sets = 1 },
    );
    try testing.expectEqual(@as(u16, 2), ledger.slots_per_layer);
    try testing.expectEqual(@as(u64, c.moe_num_experts) * got.per_expert, ledger.workspace_bytes);
    try expectError(error.SsdBudgetBelowResident, expert_plan.budgetLedger(
        got.floor - 1,
        resident,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        got.per_expert,
        expert_plan.BOUNCE_BYTES,
        got.shape,
    ));
}

test "kld: step5 captureFloorForConfig on grouped STQ (trellis_k4) pack bills union_meta_bytes and layer_floor_bytes" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer a.free(root);

    // 4-layer Step-5 config: dense 0, MoE 1..2 (8 experts, 3 rate groups g0/g1/g2), trailing dense 3.
    var c: step5_config.Config = .{
        .vocab_size = 256,
        .hidden_size = 128,
        .intermediate_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_attention_groups = 2,
        .head_dim = 64,
        .sliding_window = 8,
        .use_moe = true,
        .moe_num_experts = 8,
        .moe_top_k = 2,
        .moe_intermediate_size = 128,
        .share_expert_dim = 128,
    };
    c.moe_layers[1] = true;
    c.moe_layers[2] = true;

    // Build a valid grouped pair-major STQ shard + index with 3 rate groups per MoE layer.
    const GroupSpec = struct { cnt: usize, gu_n: usize, dn_n: usize };
    const groups = [_]GroupSpec{
        .{ .cnt = 2, .gu_n = 64, .dn_n = 64 },
        .{ .cnt = 3, .gu_n = 48, .dn_n = 64 },
        .{ .cnt = 3, .gu_n = 32, .dn_n = 48 },
    };
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    var idx: std.Io.Writer.Allocating = .init(a);
    defer idx.deinit();
    try hdr.writer.writeAll("{\"__metadata__\":{\"tile_order\":\"pair_major\"}");
    try idx.writer.writeAll("{\"weight_map\":{");
    var off: u64 = 0;
    var first_wm = true;
    for ([_]u32{ 1, 2 }) |l| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            const is_down = std.mem.eql(u8, proj, "down_proj");
            for (groups, 0..) |g, gi| {
                const n = if (is_down) g.dn_n else g.gu_n;
                const t_bytes: u64 = @as(u64, g.cnt) * 4 * 8 * 2 * n * 2;
                const s_bytes: u64 = @as(u64, g.cnt) * 128 * 2;
                var name_buf: [128]u8 = undefined;
                const t_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.trellis_pm", .{ l, proj, gi });
                try hdr.writer.print(",\"{s}\":{{\"dtype\":\"U16\",\"shape\":[{d},4,8,2,{d}],\"data_offsets\":[{d},{d}]}}", .{ t_name, g.cnt, n, off, off + t_bytes });
                try idx.writer.print("{s}\"{s}\":\"model-experts.safetensors\"", .{ if (first_wm) "" else ",", t_name });
                first_wm = false;
                off += t_bytes;
                for ([_][]const u8{ "suh", "svh" }) |part| {
                    const s_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.{s}", .{ l, proj, gi, part });
                    try hdr.writer.print(",\"{s}\":{{\"dtype\":\"F16\",\"shape\":[{d},128],\"data_offsets\":[{d},{d}]}}", .{ s_name, g.cnt, off, off + s_bytes });
                    try idx.writer.print(",\"{s}\":\"model-experts.safetensors\"", .{s_name});
                    off += s_bytes;
                }
            }
        }
    }
    try hdr.writer.writeByte('}');
    try idx.writer.writeAll("}}");
    const hdr_bytes = hdr.written();
    const shard = try a.alloc(u8, 8 + hdr_bytes.len + @as(usize, @intCast(off)));
    defer a.free(shard);
    @memset(shard, 0);
    std.mem.writeInt(u64, shard[0..8], hdr_bytes.len, .little);
    @memcpy(shard[8..][0..hdr_bytes.len], hdr_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-experts.safetensors", .data = shard });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    const resident: u64 = 64 << 20;
    const got = try captureFloorForConfig(io, a, &c, root, resident);
    try testing.expectEqual(expert_store.Layout.trellis_k4, got.layout);
    try testing.expect(got.shape.union_meta_bytes > 0);
    try testing.expect(got.shape.layer_floor_bytes > 2 * got.per_expert);

    // Exercise the streamed (non-resident) branch of `budgetLedger` by clearing `all_bytes`:
    // `got.floor` must pass with exact `min_slots`, while `got.floor - 1` and the unshaped floor fail.
    var streamed_shape = got.shape;
    streamed_shape.all_bytes = 0;
    const want_slots: u16 = @intCast(@max(@as(u64, 2), try std.math.divCeil(u64, streamed_shape.layer_floor_bytes, got.per_expert)));
    try testing.expect(want_slots >= 3);
    const ledger = try expert_plan.budgetLedger(
        got.floor,
        resident,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        got.per_expert,
        expert_plan.BOUNCE_BYTES,
        streamed_shape,
    );
    try testing.expectEqual(want_slots, ledger.slots_per_layer);
    try expectError(error.SsdBudgetBelowResident, expert_plan.budgetLedger(
        got.floor - 1,
        resident,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        got.per_expert,
        expert_plan.BOUNCE_BYTES,
        streamed_shape,
    ));
    // Confirm the old unshaped formula would fail `SsdBudgetBelowResident` on this grouped STQ pack.
    const old_unshaped_floor = try fwd_call.layerMajorFloorBudget(&c, resident, got.per_expert, .{});
    try testing.expect(old_unshaped_floor < got.floor);
    try expectError(error.SsdBudgetBelowResident, expert_plan.budgetLedger(
        old_unshaped_floor,
        resident,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        got.per_expert,
        expert_plan.BOUNCE_BYTES,
        streamed_shape,
    ));
}

test "kld: step5 longestWindow tokenizes UTF-8 text prompts instead of using raw byte length" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer a.free(root);

    // Minimal byte-level BPE tokenizer where "hello" merges into 1 token (5 bytes -> 1 token) and
    // UTF-8 multi-byte "é" (0xC3 0xA9 -> 2 bytes: 'Ã', '©') merges into 1 token!
    const tok_json =
        \\{
        \\  "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "llo": 6, "hello": 7,
        \\      "Ã": 8, "©": 9, "Ã©": 10
        \\    },
        \\    "merges": ["h e", "l l", "ll o", "he llo", "Ã ©"]
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tok_json });
    // "hellohelloéé" = 14 UTF-8 bytes, but tokenizes to exactly 4 tokens ([7, 7, 10, 10]).
    // Second prompt gives explicit 3 `prompt_ids`.
    const prompts_jsonl =
        "{\"id\":\"utf8\",\"prompt\":\"hellohello\xc3\xa9\xc3\xa9\"}\n" ++
        "{\"id\":\"ids\",\"prompt_ids\":[1,2,3]}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = prompts_jsonl });
    const prompts_path = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts_path);

    const opts: kld.Options = .{ .model_dir = root, .prompts = prompts_path };
    const got = try longestWindow(a, io, opts, null);
    try testing.expectEqual(@as(u64, 4), got);

    // Also test with pre-loaded tokenizer passed directly.
    var tok = try tokenizer_mod.loadTokenizer(io, a, root);
    defer tok.deinit();
    try testing.expectEqual(@as(u64, 4), try longestWindow(a, io, opts, &tok));
}
