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
const expectError = @import("../test_expect.zig").expectError;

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
    @import("hy4_forward.zig").products = if (opts.command == .capture) .f32 else .bf16;
    if (opts.layer_major) layerMajorLoad(config);
}

/// The products a load serves with, which the capture's f32 products must not outlive.
pub fn afterUnload(_: *const model.ModelConfig) void {
    @import("hy4_forward.zig").products = .bf16;
}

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
    const c = cfg.hy4flash orelse return error.Hy4ConfigMissing;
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
    const window = try layer_major.windowBytes(loaded.xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing, a, rows, chunk);
    const batch = if (opts.batch_windows != 0) opts.batch_windows else try layer_major.batchWindows(&c, budget, floor, rows, window);
    try layer_major.checkBatch(&c, budget, floor, rows, window, batch);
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
    const c = cfg.hy4flash orelse return error.Hy4ConfigMissing;
    const split = try @import("hy4_load.zig").streamedSplit(io, a, model_dir, cfg);
    const expert_plan = @import("../expert_plan.zig");
    const layout = try expert_plan.quant.streamingLayoutOfDir(a, io, cfg.model_type, model_dir, @intCast(cfg.num_hidden_layers), cfg.expertGeometry().first_moe_layer);
    const per_expert = (try expert_plan.expertBillFor(a, model_dir, cfg.expertGeometry(), layout)).expert_bytes;
    return layer_major.floorBudget(&c, split.trunk +| @import("hy4_ledger.zig").engramCacheBytes(cfg) +| cfg.expertPoolBytes(), per_expert);
}

/// The latent widths the model stores (`arch.zig` `kvWidth`): BF16, or the engine's affine kv8 in groups of 64.
fn servesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or std.meta.eql(kv, kv_quant.KVQuantConfig.engine_default);
}

const testing = std.testing;
const api = @import("../tensor/api.zig");
const fixture_mod = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");

test "kld: hy_v4_flash takes its two latent widths and refuses by name what it cannot honor" {
    const config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    try refuse(&config, .{});
    try refuse(&config, .{ .kv_quant_config = kv_quant.KVQuantConfig.affine(8) });
    for ([_]u8{ 4, 6 }) |bits| try expectError(error.Hy4KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = kv_quant.KVQuantConfig.affine(bits) }));
    var wide = kv_quant.KVQuantConfig.affine(8);
    wide.group_size = 128;
    try expectError(error.Hy4KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = wide }));
    try expectError(error.Hy4HasNoQwenGdnState, refuse(&config, .{ .qwen_gdn_f32 = false }));
    try expectError(error.Hy4HiddenCaptureUnsupported, refuse(&config, .{ .hidden_out = "/x" }));
    try expectError(error.Hy4ImatrixCaptureUnsupported, refuse(&config, .{ .imatrix_out = "/x.safetensors" }));
    try expectError(error.Hy4ExpertPickToleranceUnsupported, refuse(&config, .{ .command = .compare, .pick_tolerance = 0.2 }));
    try refuse(&config, .{ .command = .compare, .cache_bias = .{ .raw = 0.5 } });
    try expectError(error.Hy4DropExpertUnsupported, refuse(&config, .{ .command = .compare, .drop_expert = 8 }));
}

test "kld: a hy_v4_flash run refuses TF32 products by name" {
    const a = testing.allocator;
    const fwd = @import("hy4_forward.zig");
    const was = fwd.products;
    defer fwd.products = was;
    const saved = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    try expectError(error.Hy4KldNeedsTf32Off, beforeLoad(&config, .{}));
}

extern "c" fn unsetenv(name: [*:0]const u8) c_int;

// The CLI reads the GPU before any subcommand, with the variable unset: TF32 on. Before MLX runs a product the run turns
// it off and MLX's own reading is taken again; once MLX has read it on, the run is refused by name.
test "kld: a hy_v4_flash run turns TF32 off after an early read, unless MLX has already multiplied with it on" {
    const matmul = @import("../tensor/matmul.zig");
    if (!(try matmul.gpu()).nax) return error.SkipZigTest;
    const a = testing.allocator;
    const saved = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    defer {
        matmul.cacheTf32ForTest(null);
        matmul.mlx_tf32_for_test = null;
    }
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    for ([_]bool{ false, true }) |mlx_read_on| {
        _ = unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.mlx_tf32_for_test = mlx_read_on;
        if (mlx_read_on) {
            try expectError(error.Hy4KldTf32AlreadyRead, beforeLoad(&config, .{}));
        } else {
            try beforeLoad(&config, .{});
            try testing.expect(!(try matmul.gpu()).tf32);
        }
    }
}

test "kld: a hy_v4_flash layer-major capture takes one row a window of lossless streaming and refuses the rest by name" {
    const cfg = model.ModelConfig{ .model_type = "hy_v4_flash" };
    const ok = kld.Options{ .command = .capture, .layer_major = true, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 };
    try testing.expect(try accepts(&cfg, ok));
    // No --ssd-budget-gb is no refusal: the batch is sized from the setting, else serve's RAM default.
    var no_flag = ok;
    no_flag.ssd_budget_bytes = 0;
    try testing.expect(try accepts(&cfg, no_flag));
    try testing.expect(!try accepts(&cfg, .{ .command = .capture, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 }));
    try testing.expect(!try accepts(&model.ModelConfig{ .model_type = "deepseek_v41" }, ok));
    var bad = ok;
    bad.tokens = 4;
    try expectError(error.Hy4LayerMajorNeedsOneRow, accepts(&cfg, bad));
    bad = ok;
    bad.kv_quant_config = kv_quant.KVQuantConfig.affine(8);
    try expectError(error.Hy4LayerMajorNeedsBf16Latent, accepts(&cfg, bad));
    bad = ok;
    bad.no_template = false;
    try expectError(error.Hy4CaptureNeedsLosslessStreaming, accepts(&cfg, bad));
    // A wired margin is refused where one is given and is not zero; an omitted flag gives none.
    var margin = ok;
    margin.wired_margin_bytes = 0;
    try testing.expect(try accepts(&cfg, margin));
    margin.wired_margin_bytes = 1 << 30;
    try expectError(error.Hy4CaptureNeedsLosslessStreaming, accepts(&cfg, margin));
    bad = ok;
    bad.imatrix_windows = 8;
    try expectError(error.Hy4ImatrixWindowsUnsupported, accepts(&cfg, bad));
    bad = ok;
    bad.hidden_out = "/x";
    try expectError(error.Hy4HiddenCaptureUnsupported, accepts(&cfg, bad));
    bad = ok;
    bad.imatrix_out = "/x.safetensors";
    try expectError(error.Hy4ImatrixCaptureUnsupported, accepts(&cfg, bad));
}

test "kld: the hy_v4_flash capture floor is the least budget the streamed load's plan accepts, a whole layer's union beside two slots a layer (HY4_BF16_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    layerMajorLoad(&cfg);
    const floor = try captureFloor(io, a, &cfg, dir);
    const plan = try model_load_streaming.planExpertStreaming(io, a, &cfg, dir, floor, false);
    try testing.expectEqual(@as(u64, cfg.num_experts) * plan.resolved.ledger.?.cache_bytes / (2 * cfg.expertLayerCount()), plan.resolved.ledger.?.workspace_bytes);
    try testing.expectEqual(@as(u16, 2), plan.cache.slots_per_layer);
    try expectError(error.SsdBudgetBelowResident, model_load_streaming.planExpertStreaming(io, a, &cfg, dir, floor - 1, false));
}

/// The tiny's oracle, read directly from `oracle.safetensors` on the host: its 48 ids and every position's logits [48, vocab].
const Oracle = struct {
    ids: [48]u32,
    logits: []f32,
    vocab: usize,

    fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Oracle {
        const path = try std.fmt.allocPrint(a, "{s}/oracle.safetensors", .{dir});
        defer a.free(path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
        defer a.free(raw);
        if (raw.len < 8) return error.InvalidSafetensors;
        const hlen = std.mem.readInt(u64, raw[0..8], .little);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[8 .. 8 + hlen], .{});
        defer parsed.deinit();
        const body = raw[8 + hlen ..];
        const root = parsed.value.object;
        var o: Oracle = .{ .ids = undefined, .logits = undefined, .vocab = 0 };
        const ids_meta = (root.get("ids") orelse return error.Hy4OracleIds).object;
        const ids = try decodeSafetensorF32(a, body, ids_meta, null);
        defer a.free(ids);
        for (&o.ids, ids[0..48]) |*d, v| d.* = @intFromFloat(v);
        const logits_meta = (root.get("logits") orelse return error.Hy4OracleLogits).object;
        var shape: [4]usize = @splat(0);
        o.logits = try decodeSafetensorF32(a, body, logits_meta, &shape);
        o.vocab = shape[1];
        return o;
    }
};

fn decodeSafetensorF32(a: std.mem.Allocator, body: []const u8, meta: std.json.ObjectMap, shape_out: ?*[4]usize) ![]f32 {
    const dt = meta.get("dtype").?.string;
    const off = meta.get("data_offsets").?.array.items;
    if (shape_out) |sh| {
        const dims = meta.get("shape").?.array.items;
        for (dims, 0..) |d, i| if (i < 4) {
            sh[i] = @intCast(d.integer);
        };
    }
    const bytes = body[@intCast(off[0].integer)..@intCast(off[1].integer)];
    if (std.mem.eql(u8, dt, "F32")) {
        const out = try a.alloc(f32, bytes.len / 4);
        for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        return out;
    } else if (std.mem.eql(u8, dt, "BF16")) {
        const out = try a.alloc(f32, bytes.len / 2);
        for (out, 0..) |*v, i| v.* = @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
        return out;
    } else if (std.mem.eql(u8, dt, "I32")) {
        const out = try a.alloc(f32, bytes.len / 4);
        for (out, 0..) |*v, i| v.* = @floatFromInt(std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little));
        return out;
    } else if (std.mem.eql(u8, dt, "U32")) {
        const out = try a.alloc(f32, bytes.len / 4);
        for (out, 0..) |*v, i| v.* = @floatFromInt(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        return out;
    } else if (std.mem.eql(u8, dt, "I64")) {
        const out = try a.alloc(f32, bytes.len / 8);
        for (out, 0..) |*v, i| v.* = @floatFromInt(std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little));
        return out;
    } else if (std.mem.eql(u8, dt, "U64")) {
        const out = try a.alloc(f32, bytes.len / 8);
        for (out, 0..) |*v, i| v.* = @floatFromInt(std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little));
        return out;
    }
    return error.UnsupportedDtype;
}

/// The worst |got - want| over a row, as a fraction of the row's peak.
fn rowError(got: []align(1) const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    var worst: f64 = 0;
    for (got, want) |x, y| {
        peak = @max(peak, @abs(y));
        worst = @max(worst, @abs(@as(f64, x) - y));
    }
    return worst / peak;
}

const Compared = struct { mean_kld: f64, top1: f64, positions: f64 };

fn compareJson(a: std.mem.Allocator, io: std.Io, path: []const u8) !Compared {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 22));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    const o = parsed.value.object;
    return .{ .mean_kld = try util.jsonNumber(o.get("mean_kld").?), .top1 = try util.jsonNumber(o.get("mean_top1").?), .positions = try util.jsonNumber(o.get("positions").?) };
}

test "kld: a hy_v4_flash teacher captured streamed holds the oracle's logits, a compare of the same load reads KLD 0, and a kv8 student a small non-zero KLD (HY4_BF16_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest);
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const was = fwd.products;
    defer fwd.products = was;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const oracle = try Oracle.read(arena, io, dir);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try arena.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    // The oracle's prompt with its own continuation forced, so each captured row is an oracle row; and a greedy one.
    var body: std.Io.Writer.Allocating = .init(arena);
    try body.writer.writeAll("{\"id\":\"oracle\",\"prompt_ids\":[");
    for (oracle.ids[0..40], 0..) |id, i| try body.writer.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    try body.writer.writeAll("],\"continuation_ids\":[");
    for (oracle.ids[40..48], 0..) |id, i| try body.writer.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    try body.writer.writeAll("]}\n{\"id\":\"greedy\",\"prompt_ids\":[");
    for (oracle.ids[3..20], 0..) |id, i| try body.writer.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    try body.writer.writeAll("]}\n");
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = body.written() });

    var probe = model.ModelConfig{ .model_type = "hy_v4_flash" };
    beforeLoad(&probe, .{}) catch |e| {
        if (e == error.Hy4KldTf32AlreadyRead) std.debug.print("this test runs the teacher: run it with MLX_ENABLE_TF32=0 (this process read TF32 on before it)\n", .{});
        return e;
    };
    var quiet: kld.Out = .{ .silent = true };
    const budget: u64 = 1 << 30;
    const teacher = try std.fmt.allocPrint(arena, "{s}/teacher", .{root});
    {
        const opts: kld.Options = .{ .model_dir = dir, .prompts = try std.fmt.allocPrint(arena, "{s}/prompts.jsonl", .{root}), .out_dir = teacher, .tokens = 6, .no_template = true, .ssd_budget_bytes = budget };
        const loaded = try kld.loadModel(io, a, opts);
        defer loaded.deinit();
        try testing.expect(loaded.xfm.expert_stream != null);
        try testing.expectEqual(fwd.Products.f32, fwd.products);
        try kld.runCapture(io, a, loaded, opts, &quiet);
    }
    var base = try fixture_mod.readBaseline(a, io, teacher);
    defer base.deinit();
    try testing.expectEqualStrings("bf16", base.kv_cache_format);
    const logits = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/prompts/00_oracle/logits.f32", .{teacher}), arena, .limited(1 << 26));
    const rows = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, logits));
    try testing.expectEqual(8 * oracle.vocab, rows.len);
    for (0..8) |r| {
        const err = rowError(rows[r * oracle.vocab ..][0..oracle.vocab], oracle.logits[(39 + r) * oracle.vocab ..][0..oracle.vocab]);
        if (!(err <= 2e-3)) {
            std.debug.print("captured row at {d}: {e} of the oracle's peak\n", .{ 39 + r, err });
            return error.OutsideBar;
        }
    }

    // A compare loads the student as served (BF16 products); these cells run it at the teacher's f32 so each measures
    // one thing: the teacher's own width reads it back exactly, the 8-bit latent costs a little.
    var kv8: f64 = 0;
    for ([_]kv_quant.KVQuantConfig{ kv_quant.KVQuantConfig.dense, kv_quant.KVQuantConfig.engine_default }) |kv| {
        const json_path = try std.fmt.allocPrint(arena, "{s}/compare-{s}.json", .{ root, kld.kvCacheFormat(kv) });
        const opts: kld.Options = .{ .command = .compare, .model_dir = dir, .fixture = teacher, .json_out = json_path, .kv_quant_config = kv, .ssd_budget_bytes = budget };
        {
            const loaded = try kld.loadModel(io, a, opts);
            defer loaded.deinit();
            try testing.expectEqual(fwd.Products.bf16, fwd.products);
            fwd.products = .f32;
            try kld.runCompare(io, a, loaded, opts, &quiet);
        }
        const c = try compareJson(arena, io, json_path);
        try testing.expectEqual(@as(f64, 8 + 6), c.positions);
        if (kv.scheme == .off) {
            try testing.expectEqual(@as(f64, 0), c.mean_kld);
            try testing.expectEqual(@as(f64, 1), c.top1);
        } else kv8 = c.mean_kld;
    }
    // The tiny's random routing magnifies any rounding: the bound says the 8-bit latent moves the logits, not by how much.
    try testing.expect(kv8 > 0 and kv8 < 0.1);
}

test "hy4 layer-major capture honors model-settings.json and preserves --memory-budget-gb" {
    const a = testing.allocator;
    const status = @import("../status.zig");
    const hy4_cfg = @import("hy4_config.zig");
    const gib: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = hy4_cfg.release_config });

    const trunk_bytes: u64 = 16 << 20;
    const bank_bytes: u64 = 512 * 16 * 16 * 2;
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    var idx: std.Io.Writer.Allocating = .init(a);
    defer idx.deinit();
    var off: u64 = 0;
    try hdr.writer.writeAll("{");
    try idx.writer.writeAll("{\"weight_map\":{");
    try hdr.writer.print("\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ trunk_bytes / 2, off, off + trunk_bytes });
    try idx.writer.writeAll("\"model.embed_tokens.weight\":\"model-00001-of-00001.safetensors\"");
    off += trunk_bytes;
    for (1..42) |l| {
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,16,16],\"data_offsets\":[{d},{d}]}}", .{ l, off, off + bank_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\"", .{l});
        off += bank_bytes;
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,16,16],\"data_offsets\":[{d},{d}]}}", .{ l, off, off + bank_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"", .{l});
        off += bank_bytes;
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");
    {
        var f = try tmp.dir.createFile(io, "model-00001-of-00001.safetensors", .{ .truncate = true });
        defer f.close(io);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, hdr.written().len, .little);
        try f.writePositionalAll(io, &len_buf, 0);
        try f.writePositionalAll(io, hdr.written(), 8);
        try f.setLength(io, 8 + hdr.written().len + off);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const saved_home = if (std.c.getenv("HOME")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_home) |v| {
        _ = setenv("HOME", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("HOME");
    };
    var dir_z: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(dir_z[0..dir.len], dir);
    dir_z[dir.len] = 0;
    try testing.expectEqual(@as(c_int, 0), setenv("HOME", dir_z[0..dir.len :0], 1));
    try tmp.dir.createDir(io, ".sushi", .default_dir);
    const ms_json = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"memory_budget_gb\":32}}}}", .{dir});
    defer a.free(ms_json);
    try tmp.dir.writeFile(io, .{ .sub_path = ".sushi/model-settings.json", .data = ms_json });

    const saved_mem = status.total_mem_override;
    defer status.total_mem_override = saved_mem;
    status.total_mem_override = 256 * gib;

    var cfg_try = try model_parse.parseConfig(io, a, dir);
    defer cfg_try.deinit(a);
    const no_flag: kld.Options = .{ .command = .capture, .layer_major = true, .model_dir = dir };
    const asked_try = try applyCaptureSettings(a, io, &cfg_try, no_flag);
    layerMajorLoad(&cfg_try);
    const floor_try_run = try captureFloor(io, a, &cfg_try, dir);
    const forwarded_try = loadOptions(no_flag, floor_try_run, cfg_try.expert_memory_budget_tenths);

    var cfg_cli = try model_parse.parseConfig(io, a, dir);
    defer cfg_cli.deinit(a);
    const cli_opts: kld.Options = .{ .command = .capture, .layer_major = true, .model_dir = dir, .memory_budget_tenths = 640, .engram = .{ .rows = .@"8M" } };
    const asked_cli = try applyCaptureSettings(a, io, &cfg_cli, cli_opts);
    layerMajorLoad(&cfg_cli);
    const floor_cli = try captureFloor(io, a, &cfg_cli, dir);
    const forwarded_load = loadOptions(cli_opts, floor_cli, cfg_cli.expert_memory_budget_tenths);

    var cfg_runtime = try model_parse.parseConfig(io, a, dir);
    defer cfg_runtime.deinit(a);
    model_load_settings.applyModelSettings(&cfg_runtime, model_settings.overrideFor(a, io, dir));
    layerMajorLoad(&cfg_runtime);
    const floor_runtime = try captureFloor(io, a, &cfg_runtime, dir);

    var cfg_runtime_cli = try model_parse.parseConfig(io, a, dir);
    defer cfg_runtime_cli.deinit(a);
    model_load_settings.applyModelSettings(&cfg_runtime_cli, model_settings.overrideFor(a, io, dir));
    cfg_runtime_cli.expert_memory_budget_tenths = cli_opts.memory_budget_tenths;
    cfg_runtime_cli.engram_flags = forwarded_load.engram;
    try testing.expectEqual(@as(?u64, 8 << 20), cfg_cli.engramOptions().pins.cache_rows);
    try testing.expectEqualDeep(cfg_runtime_cli.engramOptions(), cfg_cli.engramOptions());
    layerMajorLoad(&cfg_runtime_cli);
    const floor_runtime_cli = try captureFloor(io, a, &cfg_runtime_cli, dir);

    try testing.expectEqual(floor_runtime, floor_try_run);
    try testing.expectEqual(@as(u32, 320), asked_try.tenths);
    try testing.expectEqual(@as(u32, 320), cfg_try.expert_memory_budget_tenths);
    try testing.expectEqual(@as(u32, 320), forwarded_try.engram_memory_budget_tenths);
    try testing.expect(forwarded_try.ignore_model_settings_budget);
    try testing.expectEqual(floor_try_run, forwarded_try.ssd_budget_bytes);
    try testing.expectEqual(floor_runtime_cli, floor_cli);
    try testing.expectEqual(@as(u32, 640), asked_cli.tenths);
    try testing.expectEqual(@as(u32, 0), forwarded_load.memory_budget_tenths);
    try testing.expectEqual(@as(u64, 0), forwarded_load.memory_budget_bytes);
    try testing.expectEqual(floor_cli, forwarded_load.ssd_budget_bytes);
    try testing.expectEqual(cli_opts.memory_budget_tenths, forwarded_load.engram_memory_budget_tenths);
    // The load must see the exact two-slot floor, not the 640-tenths CLI flag or saved model-settings memory_budget_gb.
    try testing.expect(forwarded_load.ignore_model_settings_budget);
    const resolved = try kld.resolveKldBudget(&cfg_cli, forwarded_load);
    try testing.expectEqual(floor_cli, resolved.budget.bytes);
    try testing.expectEqual(streaming_budget.BudgetMode.weights_only, resolved.budget.mode);
    try testing.expectEqual(cli_opts.memory_budget_tenths, cfg_cli.expert_memory_budget_tenths);
}
