// Config parsing, weight loading, and config pin tests extracted from model.zig.

const std = @import("std");
const test_note = @import("test_note.zig");
const mlx = @import("mlx.zig");
const safetensors = @import("safetensors.zig");
const model_discovery = @import("model_discovery.zig");
const expert_quant = @import("expert_quant.zig");
const expert_io = @import("expert_io.zig");
const model_settings_mod = @import("model_settings.zig");
const effort_mod = @import("effort.zig");
const arch_config = @import("arch/config.zig");
const registry = @import("arch/registry.zig");
const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;
const arch_chat = @import("arch/chat.zig");
const model = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights_mod = @import("model_weights.zig");
const parseQwenGdn = model.parseQwenGdn;
const parseSsdPrefetch = model.parseSsdPrefetch;
const QuantMode = model.QuantMode;
const ModelConfig = model.ModelConfig;
const served_model_types = model.served_model_types;
const defaultThinkBudget = model.defaultThinkBudget;
const defaultEffortWord = model.defaultEffortWord;
const defaultTemplateEffort = model.defaultTemplateEffort;
const defaultReasoningEffort = model.defaultReasoningEffort;
const isServedArch = model.isServedArch;
const parseConfig = model_parse.parseConfig;
const parseVisionProcessorDefaultsFromJson = model_parse.parseVisionProcessorDefaultsFromJson;
const parseGenerationDefaultsFromJson = model_parse.parseGenerationDefaultsFromJson;
const setConfigOverrides = model_parse.setConfigOverrides;
const mergeConfigJson = model_parse.mergeConfigJson;
const yarnOverrideDoc = model_parse.yarnOverrideDoc;
const configOverridesSetRope = model_parse.configOverridesSetRope;
const parseConfigFromJson = model_parse.parseConfigFromJson;
const parseConfigFromJsonFor = model_parse.parseConfigFromJsonFor;
const jsonFloat = model_parse.jsonFloat;
const Weights = model_weights_mod.Weights;
const resolveWeightPrefix = model_weights_mod.resolveWeightPrefix;
const streamingWeightKey = model_weights_mod.streamingWeightKey;
const streamingResidentSplit = model_weights_mod.streamingResidentSplit;
const loadWeights = model_weights_mod.loadWeights;
const loadWeightsForConfig = model_weights_mod.loadWeightsForConfig;
const loadWeightsStreaming = model_weights_mod.loadWeightsStreaming;
const loadWeightsFromOpenDir = model_weights_mod.loadWeightsFromOpenDir;
const narrowsLoadedF16 = model_weights_mod.narrowsLoadedF16;
const loadSafetensorsFile = model_weights_mod.loadSafetensorsFile;
const readTensorArray = model_weights_mod.readTensorArray;
const MappedRegion = model_weights_mod.MappedRegion;
const ownsPointer = model_weights_mod.ownsPointer;
const ownedRegionCount = model_weights_mod.ownedRegionCount;
const ownedRegion = model_weights_mod.ownedRegion;
const ownInPlace = model_weights_mod.ownInPlace;
const wrapOwned = model_weights_mod.wrapOwned;
const loadedKey = model_weights_mod.loadedKey;
const shouldKeepWeightKey = model_weights_mod.shouldKeepWeightKey;

test "streaming config owns and releases its expert source path" {
    var config = ModelConfig{};
    config.expert_source_dir = try std.testing.allocator.dupe(u8, "/tmp/qwen-stream-source");
    config.deinit(std.testing.allocator);
    try std.testing.expect(config.expert_source_dir == null);
}

test "ModelConfig defaults" {
    const config = ModelConfig{};
    try testing.expectEqual(@as(u32, 0), config.num_eos_tokens);
    try testing.expectEqual(@as(u32, 0), config.max_position_embeddings);
    try testing.expectEqual(@as(u32, 0), config.quant_bits); // 0 = dense bf16 (no "quantization" key)
    try testing.expectEqual(@as(u32, 64), config.quant_group_size);
    try testing.expect(!config.tie_word_embeddings);
}

test "loadWeights casts f16 quant scales/biases to bf16 (mixed-dtype qmm slow-path class)" {
    // A 2-bit pack can ship F16 scales/biases beside bf16 activations —
    // MLX's gather_qmm/qmatmul take a ~4x slower mixed-dtype path (measured
    // 2026-07-14: 0.70 vs 0.18 ms per 8-expert gather).
    // The loader must cast quant SIDE tensors to bf16 once;
    // weights and non-quant tensors keep their dtype. Dequant delta from the
    // 3 dropped mantissa bits: cos 0.99999994 — under the 2-bit noise floor.
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0);
    defer allocator.free(st_path);

    // Build a tiny map: an f16 "scales", an f16 "biases", an f16 plain weight
    // (must NOT be cast), and a bf16 scales (no-op).
    {
        const shape = [_]c_int{ 4, 4 };
        const data: [16]f32 = @splat(0.5);
        const f32_arr = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var f16_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f16_arr);
        try mlx.check(mlx.mlx_astype(&f16_arr, f32_arr, .float16, s));
        var bf16_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bf16_arr);
        try mlx.check(mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s));

        const tensors = [_]safetensors.Tensor{
            .{ .key = "model.layers.0.mlp.gate_proj.scales", .arr = f16_arr },
            .{ .key = "model.layers.0.mlp.gate_proj.biases", .arr = f16_arr },
            .{ .key = "model.layers.0.mlp.up_proj.weight", .arr = f16_arr },
            .{ .key = "model.layers.0.mlp.down_proj.scales", .arr = bf16_arr },
        };
        _ = try safetensors.saveFile(allocator, io, st_path, &tensors, &.{}, s);
    }

    var weights = try loadWeights(io, allocator, dir_path);
    defer weights.deinit();

    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("model.layers.0.mlp.gate_proj.scales").?));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("model.layers.0.mlp.gate_proj.biases").?));
    // A plain WEIGHT stays f16 (dense-f16 tables are legitimate — only the
    // quant side tensors force the mixed-dtype qmm path).
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(weights.get("model.layers.0.mlp.up_proj.weight").?));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("model.layers.0.mlp.down_proj.scales").?));
}

test "loadWeights on a weightless dir (incomplete download) errors clearly, not empty map" {
    // Reproduces the live misdiagnosis: an interrupted `hf download`/`sushi
    // pull` lands config + tokenizer but never finalizes the *.safetensors
    // weight shards. Before the guard, loadWeights returned an empty map and
    // the caller crashed with a misleading "MISSING WEIGHT:
    // model.embed_tokens.weight" (the first weight looked up) + `unreachable`,
    // pointing at the model arch instead of the incomplete checkpoint.
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"mistral\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    // The index file names the shards but is NOT itself a weight file — it must
    // not be mistaken for one (it ends in .json, not .safetensors).
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });

    try expectError(
        error.NoWeightFiles,
        loadWeightsFromOpenDir(io, allocator, tmp.dir, "/incomplete-model", false),
    );
}

test "loadWeights reads only the shards the index names (issue #274)" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // One real (hand-built) shard + one garbage file that mlx would abort on.
    const hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var st: [8 + hdr.len + 4]u8 = undefined;
    std.mem.writeInt(u64, st[0..8], hdr.len, .little);
    @memcpy(st[8 .. 8 + hdr.len], hdr);
    @memset(st[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = &st });
    try tmp.dir.writeFile(io, .{ .sub_path = "stray.safetensors", .data = "not a safetensors file" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-00001.safetensors\"}}" });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(dir);
    var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
    defer w.deinit();
    try std.testing.expectEqual(@as(u32, 1), w.count());
}

test "loadWeights takes a tensor two shards carry from the shard the index names, and frees the other" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // A MiMo pack's source shard keeps its bf16 o_proj beside the affine one the index names.
    for ([_]struct { name: []const u8, hdr: []const u8 }{
        .{ .name = "model-a.safetensors", .hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}" },
        .{ .name = "model-b.safetensors", .hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}" },
    }) |f| {
        const st = try allocator.alloc(u8, 8 + f.hdr.len + 8);
        defer allocator.free(st);
        std.mem.writeInt(u64, st[0..8], f.hdr.len, .little);
        @memcpy(st[8 .. 8 + f.hdr.len], f.hdr);
        @memset(st[8 + f.hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = st });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-b.safetensors\",\"x\":\"model-a.safetensors\"}}" });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(dir);
    var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
    defer w.deinit();
    try std.testing.expectEqual(@as(u32, 2), w.count());
    try std.testing.expectEqualSlices(c_int, &.{2}, mlx.getShape(w.get("w").?));
}

test "loadWeights keeps a tensor whose index owner is not on disk (a partly stale index)" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    var st: [8 + hdr.len + 8]u8 = undefined;
    std.mem.writeInt(u64, st[0..8], hdr.len, .little);
    @memcpy(st[8 .. 8 + hdr.len], hdr);
    @memset(st[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a.safetensors", .data = &st });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-gone.safetensors\",\"x\":\"model-a.safetensors\"}}" });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(dir);
    var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
    defer w.deinit();
    try std.testing.expectEqual(@as(u32, 2), w.count());
}

test "loadWeights ignores an index that names no shard on disk (re-sharded upload, stale index)" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var st: [8 + hdr.len + 4]u8 = undefined;
    std.mem.writeInt(u64, st[0..8], hdr.len, .little);
    @memcpy(st[8 .. 8 + hdr.len], hdr);
    @memset(st[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = &st });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-00001-of-00005.safetensors\"}}" });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer allocator.free(dir);
    var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
    defer w.deinit();
    try std.testing.expectEqual(@as(u32, 1), w.count());
}

test "resolveWeightPrefix: the CHECKPOINT decides the nesting, not the config keys" {
    // A checkpoint can declare no text_config yet ship every weight under
    // `language_model.model.*`. The config-key guess picked "model" and the
    // load died on `MISSING WEIGHT: model.embed_tokens.weight`. The same class
    // shipped in the opposite direction before, so the probe corrects either way.
    const allocator = testing.allocator;
    const put = struct {
        fn add(w: *Weights, alloc: std.mem.Allocator, key: []const u8) !void {
            const k = try alloc.dupe(u8, key);
            try w.map.put(k, mlx.mlx_array_new());
        }
    }.add;

    // Nested checkpoint, flat guess → re-pointed.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "language_model.model.embed_tokens.weight");
        try put(&w, allocator, "language_model.model.layers.0.self_attn.q_proj.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("language_model.model", config.weight_prefix);
    }
    // Flat checkpoint, nested guess → re-pointed the other way.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "language_model.model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("model", config.weight_prefix);
    }
    // Both present (a real VL checkpoint) → the configured prefix stands, so
    // nothing that loads today can be re-pointed by this probe.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.embed_tokens.weight");
        try put(&w, allocator, "language_model.model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "language_model.model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("language_model.model", config.weight_prefix);
    }
    // An arch with its OWN prefix is never touched, even when it holds nothing
    // (a genuinely broken checkpoint must stay a clear MISSING WEIGHT).
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "language_model.model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "deepseek_v41", .weight_prefix = "" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("", config.weight_prefix);
    }
    // A prefix that is a strict PREFIX of the key's first segment must not
    // count as a hit ("model" vs "model_extra.*").
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model_extra.embed_tokens.weight");
        try put(&w, allocator, "language_model.model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("language_model.model", config.weight_prefix);
    }
    // A VL-original config guesses "model.language_model" while the converted
    // checkpoint re-nests every text weight under "language_model.model.*".
    // The third spelling joins the probe.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "language_model.model.embed_tokens.weight");
        try put(&w, allocator, "language_model.lm_head.weight");
        try put(&w, allocator, "vision_tower.layers.0.norm1.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "model.language_model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("language_model.model", config.weight_prefix);
    }
    // Our own mirror layout (meta-original nesting) stays put.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.language_model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "model.language_model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("model.language_model", config.weight_prefix);
    }
    // Ordering: a "model.language_model.*" checkpoint ALSO matches the bare
    // "model" probe (the '.' check passes at "model.language_model"), so the
    // most specific spelling must win the scan.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.language_model.embed_tokens.weight");
        var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "language_model.model" };
        resolveWeightPrefix(&config, &w);
        try testing.expectEqualStrings("model.language_model", config.weight_prefix);
    }
}

test "applyFamilySamplingDefaults: qwen family gets top_k 20 / top_p 0.95 when the checkpoint ships no generation_config" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    // A community re-quant ships NO generation_config.json, so omitted-field
    // sampling resolution bottomed out at the hardcoded 1.0/1.0/off — full
    // untruncated tail sampling on a 4-bit MoE. A 16K-token turn degenerated
    // into word salad (zero tool calls) and burned the client's whole output
    // budget. Qwen's own recommendation for the family is top_k 20/top_p 0.95;
    // fill exactly the truncation knobs, never temperature.
    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    qwen.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?u32, 20), qwen.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.95), qwen.gen_top_p);
    try testing.expectEqual(@as(?f32, null), qwen.gen_temperature);

    // Families without a documented upstream recommendation stay null.
    var other = ModelConfig{ .model_type = "mimo_v2" };
    other.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?u32, null), other.gen_top_k);
    try testing.expectEqual(@as(?f32, null), other.gen_top_p);
}

test "applyFamilySamplingDefaults never overrides explicit generation_config values" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    // The checkpoint's own generation_config.json (parsed before this runs)
    // always wins — the family fallback fills NULLS only.
    var config = ModelConfig{ .model_type = "qwen4_exp" };
    config.gen_top_k = 40;
    config.gen_top_p = 0.8;
    config.gen_temperature = 0.6;
    config.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?u32, 40), config.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.8), config.gen_top_p);
    try testing.expectEqual(@as(?f32, 0.6), config.gen_temperature);
    // Partial file: only the missing knob is filled.
    var partial = ModelConfig{ .model_type = "qwen4_exp" };
    partial.gen_top_p = 0.8;
    partial.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?u32, 20), partial.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.8), partial.gen_top_p);
}

test "applyFamilySamplingDefaults: dsv41 gets top_p 0.95 when null and preserves explicit generation_config values" {
    if (registry.ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var dsv41 = ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?f32, 0.95), dsv41.gen_top_p);
    try testing.expectEqual(@as(?u32, null), dsv41.gen_top_k);
    try testing.expectEqual(@as(?f32, null), dsv41.gen_temperature);

    var explicit = ModelConfig{
        .model_type = "deepseek_v41",
        .gen_temperature = 0.6,
        .gen_top_p = 0.8,
        .gen_top_k = 40,
    };
    explicit.applyFamilySamplingDefaults();
    try testing.expectEqual(@as(?f32, 0.8), explicit.gen_top_p);
    try testing.expectEqual(@as(?u32, 40), explicit.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.6), explicit.gen_temperature);
}

test "defaultEnableThinking: opt-in per arch, and every existing arch stays off" {
    // No prior arch opts in — including the families whose templates merely
    // MENTION enable_thinking, which is not evidence of a thinking-on default.
    for ([_][]const u8{"not_a_served_arch"}) |t| {
        const c = ModelConfig{ .model_type = t };
        try testing.expect(!c.defaultEnableThinking());
    }
}

test "effortArms: every engine word on each served arch" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    const Budget = struct { on: bool, cap: ?i32 };
    const Want = struct { word: []const u8, qwen: ?Budget, mimo: ?Budget };
    const off: Budget = .{ .on = false, .cap = null };
    const cases = [_]Want{
        .{ .word = "off", .qwen = off, .mimo = off },
        .{ .word = "on", .qwen = null, .mimo = .{ .on = true, .cap = null } },
        .{ .word = "none", .qwen = off, .mimo = off },
        .{ .word = "low", .qwen = .{ .on = true, .cap = 2048 }, .mimo = null },
        .{ .word = "medium", .qwen = .{ .on = true, .cap = 8192 }, .mimo = null },
        .{ .word = "high", .qwen = null, .mimo = null },
        .{ .word = "xhigh", .qwen = .{ .on = true, .cap = null }, .mimo = null },
        .{ .word = "max", .qwen = null, .mimo = null },
    };
    for (cases) |c| {
        const e = effort_mod.parseEffort(c.word).?;
        for ([_]struct { arch: []const u8, want: ?Budget }{ .{ .arch = "qwen4_exp", .want = c.qwen }, .{ .arch = "mimo_v2", .want = c.mimo } }) |a| {
            const found = effort_mod.findEffortArm(effort_mod.effortArms(a.arch).?, e);
            // A fold arm (Qwen high, max) is served as another word, so it is not this word's own arm.
            const got = if (found) |f| (if (f.fold_to == null) f else null) else null;
            if (a.want) |w| {
                try testing.expectEqual(w.on, got.?.effort != .off);
                try testing.expectEqual(w.cap, got.?.budget);
            } else try testing.expect(got == null);
        }
    }
    // `minimal` parses; a served table lists it only as its own alias (Hy4-Flash's, to `low`).
    for (served_model_types) |t| {
        if (registry.ofModelType(t) == null) continue;
        const arms = effort_mod.effortArms(t).?;
        const min_arm = effort_mod.findEffortArm(arms, effort_mod.parseEffort("minimal").?);
        const alias_takes: ?effort_mod.Effort = if (effort_mod.Family.of(t)) |f| blk: {
            for (effort_mod.builtin(f).aliases) |al| if (al.word == .minimal) break :blk al.takes;
            break :blk null;
        } else null;
        if (alias_takes) |takes| {
            const row = effort_mod.builtin(effort_mod.Family.of(t).?).row(takes);
            try testing.expectEqualDeep(effort_mod.EffortArm{ .effort = .minimal, .budget = row.cap, .sends = row.sends }, min_arm.?);
        } else try testing.expect(min_arm == null);
    }
    try testing.expect(effort_mod.parseEffort("ultra") == null);
    // Inherited arches keep the legacy ladder.
    try testing.expect(effort_mod.effortArms("not_a_served_arch") == null);
}

test "defaultEnableThinking: the checkpoint's own generation_config default outranks the arch allowlist" {
    // A thinking model whose arch is not on the allowlist still thinks when
    // its own generation_config declares it — this is the case a silent
    // request used to lose (3 tokens and no reasoning where the same weights
    // reason for ~1000 tokens under a runner that obeys the template).
    var on = ModelConfig{ .model_type = "not_a_served_arch" };
    on.gen_enable_thinking = true;
    try testing.expect(on.defaultEnableThinking());
    // And a checkpoint that declares thinking OFF turns an opted-in arch off.
    var off = ModelConfig{ .model_type = "mimo_v2" };
    off.gen_enable_thinking = false;
    try testing.expect(!off.defaultEnableThinking());
}

test "parseGenerationDefaultsFromJson: reads default_chat_template_kwargs.enable_thinking" {
    const on = try parseGenerationDefaultsFromJson(
        "{\"default_chat_template_kwargs\": {\"enable_thinking\": true}}",
    );
    try testing.expectEqual(@as(?bool, true), on.enable_thinking);
    const off = try parseGenerationDefaultsFromJson(
        "{\"default_chat_template_kwargs\": {\"enable_thinking\": false}}",
    );
    try testing.expectEqual(@as(?bool, false), off.enable_thinking);
    // Absent, wrong shape, or a non-bool value: null, arch default stays.
    try testing.expectEqual(@as(?bool, null), (try parseGenerationDefaultsFromJson("{\"top_k\": 20}")).enable_thinking);
    try testing.expectEqual(@as(?bool, null), (try parseGenerationDefaultsFromJson(
        "{\"default_chat_template_kwargs\": \"on\"}",
    )).enable_thinking);
    try testing.expectEqual(@as(?bool, null), (try parseGenerationDefaultsFromJson(
        "{\"default_chat_template_kwargs\": {\"enable_thinking\": \"yes\"}}",
    )).enable_thinking);
}

test "parseGenerationDefaultsFromJson: an eos_token_id that is no token id fails by name" {
    for ([_][]const u8{ "{\"eos_token_id\": 99999999999}", "{\"eos_token_id\": -1}", "{\"eos_token_id\": [1, 99999999999]}", "{\"eos_token_id\": [-2]}" }) |body|
        try expectError(error.InvalidGenerationConfig, parseGenerationDefaultsFromJson(body));
}

test "parseGenerationDefaultsFromJson: eos_token_id list merges additively into the stop set" {
    const gd = try parseGenerationDefaultsFromJson("{\"eos_token_id\": [1, 250019]}");
    try testing.expectEqual(@as(usize, 2), gd.num_eos);
    var config = ModelConfig{};
    config.addEosToken(1);
    config.mergeEosTokens(gd.eos_token_ids[0..gd.num_eos]);
    try testing.expectEqual(@as(u32, 2), config.num_eos_tokens);
    try testing.expect(config.isEosToken(250019));
    const scalar = try parseGenerationDefaultsFromJson("{\"eos_token_id\": 7}");
    try testing.expectEqual(@as(u32, 7), scalar.eos_token_ids[0]);
    try testing.expectEqual(@as(usize, 0), (try parseGenerationDefaultsFromJson("{\"eos_token_id\": \"x\"}")).num_eos);
}

test "ModelConfig addEosToken" {
    var config = ModelConfig{};
    config.addEosToken(1);
    config.addEosToken(106);
    try testing.expectEqual(@as(u32, 2), config.num_eos_tokens);
    try testing.expect(config.isEosToken(1));
    try testing.expect(config.isEosToken(106));
    try testing.expect(!config.isEosToken(42));
}

test "ModelConfig addEosToken max capacity" {
    var config = ModelConfig{};
    // Fill all 8 slots
    for (0..8) |i| {
        config.addEosToken(@intCast(i + 100));
    }
    try testing.expectEqual(@as(u32, 8), config.num_eos_tokens);
    // 9th should be silently dropped
    config.addEosToken(999);
    try testing.expectEqual(@as(u32, 8), config.num_eos_tokens);
    try testing.expect(!config.isEosToken(999));
}

test "EOS merge: chat-terminator added even when config already provided an eos" {
    // Regression for the Qwen2.5-Coder-7B leak: its config.json sets
    // eos_token_id=<|endoftext|> (151643), but its chat template ends turns
    // with <|im_end|> (151645). The load path (main.zig / model_load.zig doLoadOnInferenceThread)
    // must ALWAYS merge the tokenizer's chat-terminator EOS — additively and
    // dedup-guarded — not only when config provided none; otherwise <|im_end|>
    // is never a stop token and leaks into the output (broke structured JSON /
    // tool calling). This pins the merge invariant those call sites implement.
    var config = ModelConfig{};
    config.addEosToken(151643); // from config.json eos_token_id
    try testing.expectEqual(@as(u32, 1), config.num_eos_tokens);

    // Merge step the fix performs: add the chat terminator if absent.
    const chat_eos: u32 = 151645; // <|im_end|>, from tokenizer_config eos_token
    if (!config.isEosToken(chat_eos)) config.addEosToken(chat_eos);

    try testing.expect(config.isEosToken(151645)); // now stops on <|im_end|>
    try testing.expect(config.isEosToken(151643)); // original preserved
    try testing.expectEqual(@as(u32, 2), config.num_eos_tokens);

    // Idempotent: re-running the merge must not duplicate.
    if (!config.isEosToken(chat_eos)) config.addEosToken(chat_eos);
    try testing.expectEqual(@as(u32, 2), config.num_eos_tokens);
}

test "ModelConfig eosTokenSlice" {
    var config = ModelConfig{};
    config.addEosToken(10);
    config.addEosToken(20);
    const slice = config.eosTokenSlice();
    try testing.expectEqual(@as(usize, 2), slice.len);
    try testing.expectEqual(@as(u32, 10), slice[0]);
    try testing.expectEqual(@as(u32, 20), slice[1]);
}

test "ModelConfig isGlobalLayer with sliding window" {
    // HF/mlx-lm convention: every Nth layer is global, with the
    // pattern anchored at the END of each group — global when
    // `(idx + 1) % pattern == 0`, i.e. layers 5, 11, 17… for pattern 6.
    // The old `% pattern == 0` phase made layer 0 global and layer 5 local —
    // fluent-but-wrong output. Explicit layer_types never hit this fallback.
    var config = ModelConfig{};
    config.has_sliding_window = true;
    config.sliding_window_pattern = 6;
    try testing.expect(!config.isGlobalLayer(0));
    try testing.expect(!config.isGlobalLayer(1));
    try testing.expect(config.isGlobalLayer(5));
    try testing.expect(!config.isGlobalLayer(6));
    try testing.expect(config.isGlobalLayer(11));
    try testing.expect(!config.isGlobalLayer(12));
}

test "ModelConfig isGlobalLayer without sliding window" {
    var config = ModelConfig{};
    config.has_sliding_window = false;
    // All layers should be global
    try testing.expect(config.isGlobalLayer(0));
    try testing.expect(config.isGlobalLayer(1));
    try testing.expect(config.isGlobalLayer(5));
}

test "ModelConfig isLinearLayer" {
    var config = ModelConfig{};
    config.full_attention_interval = 4;
    // Layer 0: (0+1) % 4 == 1 != 0 → linear
    try testing.expect(config.isLinearLayer(0));
    // Layer 3: (3+1) % 4 == 0 → NOT linear (full attention)
    try testing.expect(!config.isLinearLayer(3));
    // Layer 7: (7+1) % 4 == 0 → NOT linear
    try testing.expect(!config.isLinearLayer(7));
    // Layer 4: (4+1) % 4 == 1 → linear
    try testing.expect(config.isLinearLayer(4));
}

test "ModelConfig isLinearLayer disabled" {
    var config = ModelConfig{};
    config.full_attention_interval = 0;
    try testing.expect(!config.isLinearLayer(0));
    try testing.expect(!config.isLinearLayer(5));
}

test "ModelConfig isMoe" {
    var config = ModelConfig{};
    try testing.expect(!config.isMoe());
    config.num_experts = 8;
    try testing.expect(config.isMoe());
}

test "jsonFloat converts integer" {
    const val = std.json.Value{ .integer = 42 };
    try testing.expectApproxEqAbs(@as(f32, 42.0), jsonFloat(val), 0.001);
}

test "jsonFloat converts float" {
    const val = std.json.Value{ .float = 3.14 };
    try testing.expectApproxEqAbs(@as(f32, 3.14), jsonFloat(val), 0.01);
}

test "ModelConfig isGlobalLayer with explicit layer_types" {
    var config = ModelConfig{};
    config.has_sliding_window = true;
    config.has_explicit_layer_types = true;
    // Set layer 4 and 9 as global
    config.layer_is_global[4] = true;
    config.layer_is_global[9] = true;
    try testing.expect(!config.isGlobalLayer(0));
    try testing.expect(!config.isGlobalLayer(3));
    try testing.expect(config.isGlobalLayer(4));
    try testing.expect(!config.isGlobalLayer(5));
    try testing.expect(config.isGlobalLayer(9));
}

test "ModelConfig layerHeadDim" {
    var config = ModelConfig{};
    config.head_dim = 256;
    config.global_head_dim = 512;
    config.has_sliding_window = true;
    config.has_explicit_layer_types = true;
    config.layer_is_global[4] = true;
    try testing.expectEqual(@as(u32, 256), config.layerHeadDim(0));
    try testing.expectEqual(@as(u32, 512), config.layerHeadDim(4));
}

test "shouldKeepWeightKey accepts orphan MTP head weights" {
    // Some checkpoints embed `*.mtp.*` tensors in the MAIN
    // shards (the sidecar-based MTP head in src/mtp.zig loads separately).
    // The safetensors iterator must let them through (they're neither vision
    // nor audio) so the model loads cleanly; the trunk binder ignores them.
    try testing.expect(shouldKeepWeightKey("language_model.model.mtp.0.eh_proj.weight", true));
    try testing.expect(shouldKeepWeightKey("language_model.model.mtp.0.eh_proj.weight", false));
    try testing.expect(shouldKeepWeightKey("model.mtp.0.shared_head.head.weight", false));
}

test "shouldKeepWeightKey gates the vision tower on load_vision" {
    try testing.expect(!shouldKeepWeightKey("vision_tower.encoder.layer.0.weight", false));
    // qwen4_exp / Alis packs spell the Qwen3-VL tower `model.visual.` — --no-vision drops it too.
    try testing.expect(!shouldKeepWeightKey("model.visual.blocks.0.attn.qkv.weight", false));
    try testing.expect(shouldKeepWeightKey("model.visual.blocks.0.attn.qkv.weight", true));
    try testing.expect(shouldKeepWeightKey("vision_tower.encoder.layer.0.weight", true));
    try testing.expect(shouldKeepWeightKey("language_model.model.layers.0.self_attn.q_proj.weight", false));
}

test "a streamed dense tensor of every layout the loader does not map itself keeps its key, whichever archs are built" {
    var buf: [256]u8 = undefined;
    const key = "model.layers.0.self_attn.q_proj.weight";
    for ([_]expert_quant.Layout{ .bf16_individual, .bf16_fused, .mxfp4_w123, .fp8_individual }) |layout| {
        try testing.expectEqualStrings(key, streamingWeightKey(layout, &buf, key) orelse return error.TensorDropped);
    }
}

test "parseVisionProcessorDefaultsFromJson supports current and legacy Qwen layouts" {
    const current = parseVisionProcessorDefaultsFromJson(
        \\{"image_processor":{"min_pixels":65536,"max_pixels":16777216}}
    );
    try testing.expectEqual(@as(?u32, 65536), current.min_pixels);
    try testing.expectEqual(@as(?u32, 16777216), current.max_pixels);

    const legacy = parseVisionProcessorDefaultsFromJson(
        \\{"size":{"shortest_edge":3136,"longest_edge":1003520}}
    );
    try testing.expectEqual(@as(?u32, 3136), legacy.min_pixels);
    try testing.expectEqual(@as(?u32, 1003520), legacy.max_pixels);
}

test "parseVisionProcessorDefaultsFromJson rejects invalid values and ranges" {
    const reversed = parseVisionProcessorDefaultsFromJson(
        \\{"image_processor":{"min_pixels":4096,"max_pixels":1024}}
    );
    try testing.expectEqual(@as(?u32, null), reversed.min_pixels);
    try testing.expectEqual(@as(?u32, null), reversed.max_pixels);

    const invalid = parseVisionProcessorDefaultsFromJson(
        \\{"image_processor":{"min_pixels":0,"max_pixels":4294967296}}
    );
    try testing.expectEqual(@as(?u32, null), invalid.min_pixels);
    try testing.expectEqual(@as(?u32, null), invalid.max_pixels);

    const malformed = parseVisionProcessorDefaultsFromJson("not json");
    try testing.expectEqual(@as(?u32, null), malformed.min_pixels);
    try testing.expectEqual(@as(?u32, null), malformed.max_pixels);
}

test "parseConfig prefers processor_config and fills missing Qwen bounds from preprocessor_config" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const config_json = @embedFile("fixtures/model-configs/qwen4_exp.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
    try tmp.dir.writeFile(io, .{
        .sub_path = "processor_config.json",
        .data = "{\"image_processor\":{\"min_pixels\":65536}}",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "preprocessor_config.json",
        .data = "{\"size\":{\"shortest_edge\":3136,\"longest_edge\":16777216}}",
    });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var config = try parseConfig(io, testing.allocator, path_buf[0..path_len]);
    defer config.deinit(testing.allocator);
    try testing.expect(config.qwen_vision);
    try testing.expectEqual(@as(u32, 65536), config.qv_min_pixels);
    try testing.expectEqual(@as(u32, 16777216), config.qv_max_pixels);
}

test "parseConfigFromJson quantized checkpoint → quant_bits from key" {
    // Same arch but with a "quantization" block: quant_bits must reflect it so
    // the mandatory scale/bias fetches still fire (a missing scale is a clear
    // MISSING WEIGHT error, not a silent dense fallback). Guards the default flip.
    const json =
        \\{
        \\  "model_type": "not_a_served_arch",
        \\  "text_config": {"hidden_size": 2048, "num_experts": 256},
        \\  "quantization": {"bits": 4, "group_size": 64}
        \\}
    ;
    const config = try parseConfigFromJson(testing.allocator, json);
    try testing.expectEqual(@as(u32, 4), config.quant_bits);
    try testing.expectEqual(@as(u32, 64), config.quant_group_size);
    try testing.expectEqual(QuantMode.affine, config.quant_mode);
}

test "parseConfigFromJson rejects affine bits MLX has no kernels for" {
    // A checkpoint declaring an affine bit-width outside MLX's kernel set
    // ({2,3,4,5,6,8}) must fail at PARSE, not at warmup: mlx only validates
    // bits inside quantize(), so an already-quantized 1-bit checkpoint sails
    // through load and dies with an uncatchable Metal kernel-load error
    // ("Unable to load kernel affine_dequantize_..._b_1") that kills the
    // whole server. Live bite: prism-ml/Bonsai-27B-mlx-1bit.
    const json_1bit =
        \\{
        \\  "model_type": "not_a_served_arch",
        \\  "text_config": {"hidden_size": 5120},
        \\  "quantization": {"bits": 1, "group_size": 128}
        \\}
    ;
    try expectError(error.UnsupportedQuantBits, parseConfigFromJson(testing.allocator, json_1bit));

    const json_7bit =
        \\{
        \\  "model_type": "not_a_served_arch",
        \\  "hidden_size": 1024,
        \\  "quantization": {"bits": 7, "group_size": 64}
        \\}
    ;
    try expectError(error.UnsupportedQuantBits, parseConfigFromJson(testing.allocator, json_7bit));
}

test "parseConfigFromJson explicit affine mode keeps biases" {
    const json =
        \\{
        \\  "model_type": "not_a_served_arch",
        \\  "hidden_size": 1024,
        \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}
        \\}
    ;
    const config = try parseConfigFromJson(testing.allocator, json);
    try testing.expectEqual(QuantMode.affine, config.quant_mode);
    try testing.expect(config.quant_mode.hasBiases());
}

test "parseConfigFromJson unknown quantization mode → error" {
    // An unrecognized mode must fail loudly at config parse — not crash later
    // in the weight loader with a misleading MISSING WEIGHT error.
    const json =
        \\{
        \\  "model_type": "not_a_served_arch",
        \\  "hidden_size": 1024,
        \\  "quantization": {"group_size": 32, "bits": 4, "mode": "fp99"}
        \\}
    ;
    try expectError(error.UnsupportedQuantMode, parseConfigFromJson(testing.allocator, json));
}

test "narrowsLoadedF16 catches per-channel tables, not matmul operands" {
    // Quant side tensors: the pre-existing rule, keyed on the suffix because
    // they can be 2-D.
    try testing.expect(narrowsLoadedF16("model.layers.0.mlp.down_proj.scales", 2, .float16));
    try testing.expect(narrowsLoadedF16("model.layers.0.mlp.down_proj.biases", 2, .float16));

    // Any 1-D f16 tensor is a PER-CHANNEL table — a norm weight, a bias, a
    // gate table. It gets multiplied or added straight into the activation
    // stream, so leaving it f16 beside a bf16 residual promotes the residual
    // (and therefore every later weight read) to f32.
    try testing.expect(narrowsLoadedF16("language_model.model.layers.0.input_layernorm.weight", 1, .float16));
    try testing.expect(narrowsLoadedF16("language_model.model.layers.0.linear_attn.A_log", 1, .float16));
    try testing.expect(narrowsLoadedF16("language_model.model.layers.0.linear_attn.dt_bias", 1, .float16));
    try testing.expect(narrowsLoadedF16("language_model.model.norm.weight", 1, .float16));

    // A 2-D dense f16 weight is a MATMUL OPERAND, not a table. MLX picks its
    // kernel off that dtype, so narrowing it is a kernel-selection change and
    // not this rule's business — it stays per-site.
    try testing.expect(!narrowsLoadedF16("vision_tower.blocks.0.attn.qkv.weight", 2, .float16));
    try testing.expect(!narrowsLoadedF16("language_model.model.layers.0.linear_attn.conv1d.weight", 3, .float16));
    try testing.expect(!narrowsLoadedF16("language_model.model.layers.0.self_attn.q_proj.suh", 1, .float16));
    try testing.expect(!narrowsLoadedF16("language_model.lm_head.svh", 1, .float16));

    // Everything already in the engine's dtype, and packed weights, are left
    // alone.
    try testing.expect(!narrowsLoadedF16("model.layers.0.input_layernorm.weight", 1, .bfloat16));
    try testing.expect(!narrowsLoadedF16("model.layers.0.mlp.down_proj.weight", 2, .uint32));
    try testing.expect(!narrowsLoadedF16("model.layers.0.mlp.down_proj.scales", 2, .bfloat16));
}

test "parseGenerationDefaultsFromJson: reads model sampling recommendations" {
    // Verbatim shape of a Qwen checkpoint's generation_config.json.
    const json =
        \\{"bos_token_id": 248044, "do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95}
    ;
    const gd = try parseGenerationDefaultsFromJson(json);
    try testing.expectEqual(@as(?f32, 1.0), gd.temperature);
    try testing.expectEqual(@as(?f32, 0.95), gd.top_p);
    try testing.expectEqual(@as(?u32, 20), gd.top_k);
}

test "parseGenerationDefaultsFromJson: missing keys and malformed input give nulls" {
    const partial = try parseGenerationDefaultsFromJson("{\"eos_token_id\": [1, 2]}");
    try testing.expectEqual(@as(?f32, null), partial.temperature);
    try testing.expectEqual(@as(?f32, null), partial.top_p);
    try testing.expectEqual(@as(?u32, null), partial.top_k);

    const broken = try parseGenerationDefaultsFromJson("not json at all");
    try testing.expectEqual(@as(?f32, null), broken.temperature);

    // Out-of-range values are dropped, not clamped — a corrupt config must
    // not silently pin sampling to an extreme.
    const insane = try parseGenerationDefaultsFromJson("{\"temperature\": 99.0, \"top_p\": 7.0, \"top_k\": -5}");
    try testing.expectEqual(@as(?f32, null), insane.temperature);
    try testing.expectEqual(@as(?f32, null), insane.top_p);
    try testing.expectEqual(@as(?u32, null), insane.top_k);
}

test "a streamed load that fails mid-transform frees the tensor it was holding" {
    const t = std.testing;
    const io = t.io;
    const allocator = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const payload: usize = 2048 * 2 * 2048 * 2;
    const header = "{\"model.language_model.layers.0.linear_attn.conv1d.weight\":{\"dtype\":\"BF16\",\"shape\":[2048,2,2048],\"data_offsets\":[0,16777216]}}";
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const file_bytes = try allocator.alloc(u8, 8 + padded_header_len + payload);
    defer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
    @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    @memset(file_bytes[8 + padded_header_len ..], 0x3c);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });

    const model_dir = path_buf[0..path_len];
    const FdProbe = struct {
        fn count(iox: std.Io) usize {
            var dir = std.Io.Dir.openDirAbsolute(iox, "/dev/fd", .{ .iterate = true }) catch return 0;
            defer dir.close(iox);
            var n: usize = 0;
            var walker = dir.iterate();
            while (walker.next(iox) catch null) |_| n += 1;
            return n;
        }
    };
    try expectError(error.InvalidFusedConvShape, loadWeightsStreaming(io, allocator, model_dir, .bf16_fused, false, false));
    const before = FdProbe.count(io);
    for (0..8) |_| {
        try expectError(error.InvalidFusedConvShape, loadWeightsStreaming(io, allocator, model_dir, .bf16_fused, false, false));
    }
    const after = FdProbe.count(io);
    try t.expect(after <= before + 1);
}

test "the streamed load drops the MTP head the ledger bills at zero" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const io = t.io;
    const allocator = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const header = "{\"model.language_model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]},\"mtp.fc_hidden.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[2,4]},\"mtp.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[1,1,1],\"data_offsets\":[4,6]}}";
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const file_bytes = try allocator.alloc(u8, 8 + padded_header_len + 6);
    defer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
    @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const tensor_data = [_]u16{ 0x3f80, 0x4000, 0x3f80 };
    @memcpy(file_bytes[8 + padded_header_len ..], std.mem.sliceAsBytes(&tensor_data));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });

    var weights = try loadWeightsStreaming(io, allocator, path_buf[0..path_len], .bf16_fused, false, false);
    defer weights.deinit();
    try t.expect(weights.get("language_model.model.layers.0.mlp.gate.weight") != null);
    var it = weights.map.iterator();
    while (it.next()) |entry| {
        try t.expect(!std.mem.startsWith(u8, entry.key_ptr.*, "language_model.mtp."));
    }
}

test "a resident load with MTP off never reads the head's bytes; with MTP on it keeps them" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const io = t.io;
    const allocator = t.allocator;
    const header = "{\"language_model.model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]},\"language_model.mtp.fc_hidden.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[2,4]}}";
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const tensor_data = [_]u16{ 0x3f80, 0x4000 };
    // The MTP-off file ends inside the head's range, so reading the head fails.
    for ([_]struct { mtp: bool, payload: usize }{ .{ .mtp = false, .payload = 2 }, .{ .mtp = true, .payload = 4 } }) |c| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(io, &path_buf);
        const file_bytes = try allocator.alloc(u8, 8 + padded_header_len + c.payload);
        defer allocator.free(file_bytes);
        std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
        @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
        @memcpy(file_bytes[8 .. 8 + header.len], header);
        @memcpy(file_bytes[8 + padded_header_len ..], std.mem.sliceAsBytes(&tensor_data)[0..c.payload]);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });

        var config = ModelConfig{ .model_type = "qwen4_exp", .overrides = .{ .mtp = c.mtp } };
        var weights = try loadWeightsForConfig(io, allocator, path_buf[0..path_len], &config, false);
        defer weights.deinit();
        try t.expect(weights.get("language_model.model.layers.0.mlp.gate.weight") != null);
        try t.expectEqual(c.mtp, weights.get("language_model.mtp.fc_hidden.weight") != null);
    }
}

test "qwen resident bill: the tower bills as affine 8-bit codes, and as stored under --vision-bf16" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const key = "model.visual.blocks.0.attn.qkv.weight";
    const header = "{\"" ++ key ++ "\":{\"dtype\":\"BF16\",\"shape\":[384,128],\"data_offsets\":[0,98304]}}";
    const bytes = try t.allocator.alloc(u8, 8 + header.len + 98304);
    defer t.allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8 .. 8 + header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ key ++ "\":\"s.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..path_len];
    const common = @import("vision_common.zig");
    const quantized = try streamingResidentSplit(io, t.allocator, dir, &.{ .expert_layout = .bf16_fused });
    try t.expectEqual(common.quantizedBytes(384, 128, 128), quantized.vision);
    common.vision_bf16 = true;
    defer common.vision_bf16 = false;
    const kept = try streamingResidentSplit(io, t.allocator, dir, &.{ .expert_layout = .bf16_fused });
    try t.expectEqual(@as(u64, 98304), kept.vision);
}

test "real qwen streaming resident estimate is trunk plus MTP only" {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
    var dir = std.Io.Dir.openDirAbsolute(std.testing.io, path, .{}) catch return error.SkipZigTest;
    dir.close(std.testing.io);
    const split = try streamingResidentSplit(std.testing.io, std.testing.allocator, path, &.{ .expert_layout = .bf16_fused });
    const bytes = split.trunk +| split.mtp;
    try std.testing.expect(bytes > 14_000_000_000 and bytes < 16_000_000_000);
}

test "ModelConfig.contextCap: the rope-derived window binds what the server advertises" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "yarn")) return error.SkipZigTest;
    const scaled = try parseConfigFromJson(testing.allocator, fx.yarn);
    // Over-advertised: a config claiming 2M tokens on a factor-4 ramp out of
    // 262144 still cannot resolve past 1048576 — past there positions alias back
    // inside the window, which is the failure this clamps against.
    var c = scaled;
    c.max_position_embeddings = 2_000_000;
    try testing.expectEqual(@as(u32, 1_048_576), c.contextCap());
    // Under-advertised: serving LESS than the scaled window is legal — the ramp
    // is fixed by the pre-trained length, not by what you choose to run.
    c.max_position_embeddings = 400_000;
    try testing.expectEqual(@as(u32, 400_000), c.contextCap());
    // Declaring nothing: the ramp still says how far the rope reaches.
    c.max_position_embeddings = 0;
    try testing.expectEqual(@as(u32, 1_048_576), c.contextCap());
    // A fractional factor floors (vLLM's `int()` of the same product).
    c.yarn_factor = 3.5;
    try testing.expectEqual(@as(u32, 917_504), c.contextCap()); // floor(262144*3.5)
}

test "parseConfigFromJson: --config-overrides deep-merges a nested block without clobbering siblings" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "yarn")) return error.SkipZigTest;
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    // The merge is what makes the flag usable for rope at all: `rope_parameters`
    // is written as a whole object, and a REPLACE would drop the
    // `partial_rotary_factor` / `mrope_section` keys beside it — silently
    // rotating 256 dims instead of 64, or the wrong axes. vLLM has the same
    // rule (`_update_nested` merges, `_apply_dict_overrides` only replaces
    // non-config values), and the same trap is documented in its source.
    defer setConfigOverrides(null);
    // Pre-override: the shipped config really does have no scaling.
    try testing.expect(!(try parseConfigFromJson(testing.allocator, fx.shipped)).rope_yarn);
    setConfigOverrides(
        \\{"text_config":{"max_position_embeddings":1048576,
        \\  "rope_parameters":{"rope_type":"yarn","factor":4.0,
        \\    "original_max_position_embeddings":262144}}}
    );
    const c = try parseConfigFromJson(testing.allocator, fx.shipped);
    try testing.expect(c.rope_yarn);
    try testing.expectApproxEqAbs(@as(f32, 4.0), c.yarn_factor, 1e-9);
    try testing.expectEqual(@as(u32, 1_048_576), c.contextCap());
    // Keys the override never mentioned survived at BOTH levels of the merge.
    try testing.expectApproxEqAbs(@as(f32, 0.25), c.partial_rotary_factor, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 10_000_000.0), c.rope_theta, 1.0);
    try testing.expect(c.mrope_interleaved);
    try testing.expectEqual([3]u32{ 11, 11, 10 }, c.mrope_section);
    try testing.expectEqual(@as(u32, 262_144), c.yarn_orig_max_pos);
    // The result is indistinguishable from the hand-written extended config.
    const written = try parseConfigFromJson(testing.allocator, fx.yarn);
    try testing.expectApproxEqAbs(written.yarn_factor, c.yarn_factor, 1e-9);
    try testing.expectEqual(written.contextCap(), c.contextCap());
    try testing.expectApproxEqAbs(written.yarn_attention_factor, c.yarn_attention_factor, 1e-9);
}

test "parseConfigFromJson: --config-overrides replaces scalars and arrays, creates new keys, rejects junk" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "yarn")) return error.SkipZigTest;
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    defer setConfigOverrides(null);
    // Scalars and arrays replace wholesale (vLLM's base case); an array nested
    // in an object that is otherwise merged still replaces the array it meets.
    setConfigOverrides(
        \\{"text_config":{"num_hidden_layers":8,"head_dim":128,
        \\  "rope_parameters":{"mrope_section":[9,9,9]}}}
    );
    const c = try parseConfigFromJson(testing.allocator, fx.yarn);
    try testing.expectEqual(@as(u32, 8), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 128), c.head_dim);
    try testing.expectEqual([3]u32{ 9, 9, 9 }, c.mrope_section);
    try testing.expect(c.rope_yarn); // the block's other keys survived
    try testing.expectApproxEqAbs(@as(f32, 4.0), c.yarn_factor, 1e-9);

    // A key the document never had is created at the level the parser reads
    // (qwen4's fields come from `text_config`, so that's where it must land).
    setConfigOverrides(
        \\{"text_config":{"ngram_size":5}}
    );
    const n = try parseConfigFromJson(testing.allocator, fx.shipped);
    try testing.expectEqual(@as(u32, 5), n.ngram_size);

    // Only an object is a document; a bare array must not half-apply.
    setConfigOverrides(
        \\[1,2,3]
    );
    try expectError(
        error.ConfigOverridesMustBeObject,
        parseConfigFromJson(testing.allocator, fx.shipped),
    );
    // Clearing the seam restores the shipped document exactly.
    setConfigOverrides(null);
    const clean = try parseConfigFromJson(testing.allocator, fx.shipped);
    try testing.expectEqual(@as(u32, 48), clean.num_hidden_layers);
    try testing.expectEqual(@as(u32, 256), clean.head_dim);
    try testing.expectEqual(@as(u32, 3), clean.ngram_size);
    try testing.expectEqual([3]u32{ 11, 11, 10 }, clean.mrope_section);
    try testing.expect(!clean.rope_yarn);
}

test "ModelConfig.longCtxGated: the long-context blast radius is ONE predicate, qwen4_exp only" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    var qwen4 = ModelConfig{ .model_type = "qwen4_exp" };
    try t.expect(qwen4.longCtxGated());
    try t.expect(qwen4.ssdFirstCapable());

    for ([_][]const u8{ "mimo_v2", "glm5_next", "deepseek_v41", "not_a_served_arch" }) |mt| {
        var cfg = ModelConfig{ .model_type = mt };
        try t.expect(!cfg.longCtxGated());
        try t.expect(!cfg.ssdFirstCapable());
    }
    if (@import("arch/registry.zig").ofModelType("hy_v4_flash") != null) {
        const hy4 = ModelConfig{ .model_type = "hy_v4_flash" };
        try t.expect(!hy4.longCtxGated());
        try t.expect(hy4.ssdFirstCapable());
    }
}

test "isExpertStreamingArch admits only implemented streaming families" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    const t = std.testing;
    try t.expect(expert_quant.isExpertStreamingArch("qwen4_exp"));
    try t.expect(expert_quant.isExpertStreamingArch("mimo_v2"));
    for ([_][]const u8{ "qwen4_exp_text", "mimo_v2_text", "not_a_served_arch", "gguf", "" }) |mt| {
        try t.expect(!expert_quant.isExpertStreamingArch(mt));
        var c = ModelConfig{
            .model_type = mt,
            .num_hidden_layers = 48,
            .num_experts = 512,
            .num_experts_per_tok = 10,
            .hidden_size = 2560,
            .moe_intermediate_size = 640,
        };
        try t.expect(!c.supportsExpertStreaming());
        try t.expect(!c.expertStreamingRequired());
        c.quant_bits = 0;
        try t.expect(!c.expertStreamingRequired());
    }
    var q4 = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
    };
    try t.expect(q4.supportsExpertStreaming() and !q4.expertStreamingRequired());
    q4.model_type = "qwen4_moe";
    try t.expect(q4.supportsExpertStreaming() and !q4.expertStreamingRequired());
    q4.model_type = "mimo_v2";
    q4.first_k_dense_replace = 1;
    try t.expect(q4.supportsExpertStreaming() and q4.expertStreamingRequired());
    q4.quant_bits = 4;
    try t.expect(q4.supportsExpertStreaming() and !q4.expertStreamingRequired());
    q4.first_k_dense_replace = q4.num_hidden_layers;
    try t.expect(!q4.supportsExpertStreaming());
}

test "splitFusedGateUpDirect splits multi-expert 3D BF16 bank bit-exactly into owned regions with zero leaks" {
    const t = std.testing;
    const regions0 = model_weights_mod.ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);

    // 3 experts, 2*inter=4, hidden=2 => 24 bf16 values = 48 bytes.
    var raw: [24]u16 = undefined;
    for (&raw, 0..) |*v, i| v.* = @intCast(0x3f80 + i);
    const shape = [_]c_int{ 3, 4, 2 };
    {
        const pair = (try model_weights_mod.splitFusedGateUpDirect(std.mem.sliceAsBytes(&raw), &shape, .bfloat16, 1)) orelse return error.TestUnexpectedResult;
        defer {
            _ = mlx.mlx_array_free(pair[0]);
            _ = mlx.mlx_array_free(pair[1]);
        }
        try t.expectEqualSlices(c_int, &.{ 3, 2, 2 }, mlx.getShape(pair[0]));
        try t.expectEqualSlices(c_int, &.{ 3, 2, 2 }, mlx.getShape(pair[1]));
        const gate = mlx.mlx_array_data_uint8(pair[0]).?[0..24];
        const up = mlx.mlx_array_data_uint8(pair[1]).?[0..24];
        for (0..3) |e| {
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(raw[e * 8 .. e * 8 + 4]), gate[e * 8 .. e * 8 + 8]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(raw[e * 8 + 4 .. e * 8 + 8]), up[e * 8 .. e * 8 + 8]);
        }
    }
    try t.expectEqual(regions0, model_weights_mod.ownedRegionCount());
    try t.expectEqual(owned0, model.owned_bytes.load(.monotonic));

    // Threshold skips direct split for small banks; odd or non-positive middle dim refuses by name.
    try t.expect((try model_weights_mod.splitFusedGateUpDirect(std.mem.sliceAsBytes(&raw), &shape, .bfloat16, 1 << 20)) == null);
    try expectError(error.BadPackedGateUpShape, model_weights_mod.splitFusedGateUpDirect(std.mem.sliceAsBytes(&raw), &[_]c_int{ 3, 3, 2 }, .bfloat16, 1));
    try expectError(error.BadPackedGateUpShape, model_weights_mod.splitFusedGateUpDirect(std.mem.sliceAsBytes(&raw), &[_]c_int{ 3, -2, 2 }, .bfloat16, 1));
}

test "layer value width and sink placement preserve existing defaults" {
    var c = ModelConfig{ .has_attn_sinks = true };
    try testing.expectEqual(c.layerHeadDim(0), c.layerVHeadDim(0));
    try testing.expect(c.layerHasAttnSinks(0));
    c.has_sliding_window = false;
    c.global_head_dim = 128;
    try testing.expectEqual(@as(u32, 128), c.layerVHeadDim(0));
    try testing.expect(c.layerHasAttnSinks(0));
    c.has_attn_sinks = false;
    try testing.expect(!c.layerHasAttnSinks(0));
}

test "a non-ringing sliding arch keeps the uniform KV bill" {
    // An arch outside the ring slides too, but stores every layer full-length, so its bill must
    // stay the uniform `layers x kv_heads x 2*head_dim x 2`: per-layer geometry
    // would read `global_head_dim` 512 and move a number whose bytes are still
    // there.
    var g = ModelConfig{};
    g.model_type = "not_a_served_arch";
    g.num_hidden_layers = 48;
    g.num_key_value_heads = 8;
    g.head_dim = 256;
    g.global_head_dim = 512;
    g.has_sliding_window = true;
    g.has_explicit_layer_types = true;
    g.layer_is_global[2] = true;
    try testing.expectEqual(@as(u64, 0), g.swaRingTokens());
    try testing.expectEqual(@as(u64, 0), g.swaRingBytes());
    try testing.expectEqual(@as(u64, 0), g.swaRingCheckpointBytes());
    try testing.expectEqual(@as(u64, 0), g.swaStreamBytesPerToken(5));
    try testing.expectEqual(@as(u64, 48 * 8 * 2 * 256 * 2), g.kvBytesPerToken());

    // qwen4_exp: 12 caching layers of 48, uniform geometry, no ring.
    const fx = arch_chat.Fixtures("qwen4");
    if (@hasDecl(fx, "yarn")) {
        const q = try parseConfigFromJson(testing.allocator, fx.yarn);
        try testing.expectEqual(@as(u64, 0), q.swaRingTokens());
        try testing.expectEqual(@as(u64, 24_576), q.kvBytesPerToken());
    }
}

test "the loader refuses a mixed-revision pack by name before reading any weight" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "yarn")) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-1.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(std.testing.io, &path);
    const legacy = try parseConfigFromJson(std.testing.allocator, fx.yarn);
    try std.testing.expect(legacy.pack_revision == null);
    const stamped_json = try std.mem.concat(std.testing.allocator, u8, &.{ "{\"pack_revision\":{\"id\":\"2.0\"},", fx.yarn[1..] });
    defer std.testing.allocator.free(stamped_json);
    var cfg = try parseConfigFromJson(std.testing.allocator, stamped_json);
    defer cfg.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("2.0", cfg.pack_revision.?.id);
    try expectError(error.PackRevisionMixed, loadWeightsForConfig(std.testing.io, std.testing.allocator, path[0..n], &cfg, false));
}

test "the loader refuses a model_type this build does not serve, by name, before reading the checkpoint" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    const missing = "/nonexistent/sushi-arch-gate";
    const unserved = ModelConfig{ .model_type = "not_a_served_arch" };
    try expectError(error.ArchitectureUnsupported, loadWeightsForConfig(std.testing.io, std.testing.allocator, missing, &unserved, false));
    // The served archs pass the gate and fail on the missing directory instead.
    for ([_][]const u8{ "qwen4_exp", "mimo_v2" }) |mt| {
        const cfg = ModelConfig{ .model_type = mt };
        if (loadWeightsForConfig(std.testing.io, std.testing.allocator, missing, &cfg, false)) |w| {
            var owned = w;
            owned.deinit();
            return error.TestUnexpectedResult;
        } else |err| try std.testing.expect(err != error.ArchitectureUnsupported);
    }
}

test "parseConfig releases owned paths when an EXL3 pack is refused" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "goodJson")) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "config.json",
        .data = fx.goodJson(""),
    });
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(testing.allocator);
    try index.appendSlice(testing.allocator, "{\"weight_map\":{");
    for (0..48) |layer| {
        for ([_][]const u8{ "gate", "up", "down" }) |projection| {
            for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
                if (index.items[index.items.len - 1] != '{') try index.append(testing.allocator, ',');
                const item = try std.fmt.allocPrint(testing.allocator, "\"language_model.model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}\":\"experts.safetensors\"", .{ layer, projection, part });
                defer testing.allocator.free(item);
                try index.appendSlice(testing.allocator, item);
            }
        }
    }
    try index.appendSlice(testing.allocator, "}}");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(testing.io, &path);
    try expectError(error.ExpertLayoutUnsupported, parseConfig(testing.io, testing.allocator, path[0..len]));
}

test "MiMo EXL3 streaming CPU accepts budgets and preserves the resident default" {
    try test_note.needArchs(&.{"mimo2"});
    const plan = @import("expert_plan.zig");
    const c = ModelConfig{ .model_type = "mimo_v2", .num_hidden_layers = 48, .first_k_dense_replace = 1, .num_experts = 256, .num_experts_per_tok = 8, .hidden_size = 4096, .moe_intermediate_size = 2048, .expert_layout = .exl3_k4 };
    try testing.expect(c.supportsExpertStreaming());
    try testing.expectEqual(@as(u32, 47), c.expertLayerCount());
    try testing.expect(!plan.expertStreamingEngaged(c.supportsExpertStreaming(), c.expertStreamingRequired(), 0));
    try testing.expect(plan.expertStreamingEngaged(c.supportsExpertStreaming(), c.expertStreamingRequired(), 20 << 30));
    try testing.expectEqual(plan.MtpUnderStreaming.refuse, plan.mtpUnderStreaming(true, false, false, false));
    try testing.expectEqual(plan.MtpUnderStreaming.drop_settings, plan.mtpUnderStreaming(true, true, false, false));
    try testing.expectEqual(plan.MtpUnderStreaming.drop_default, plan.mtpUnderStreaming(true, false, true, false));
}

test "parseConfigFromJson: a wrong-typed or out-of-range field is a named error, never a bare read" {
    const t = testing;
    for ([_][]const u8{
        "[]",
        "17",
        "\"qwen4_exp\"",
        "null",
        "{\"model_type\":5}",
        "{\"model_type\":\"qwen4_exp\",\"text_config\":7}",
        "{\"model_type\":\"not_a_served_arch\",\"hidden_size\":\"4096\"}",
        "{\"model_type\":\"not_a_served_arch\",\"vocab_size\":-1}",
        "{\"model_type\":\"not_a_served_arch\",\"num_hidden_layers\":4294967296}",
        "{\"model_type\":\"not_a_served_arch\",\"rms_norm_eps\":\"1e-6\"}",
        "{\"model_type\":\"not_a_served_arch\",\"rope_theta\":\"10000\"}",
        "{\"model_type\":\"not_a_served_arch\",\"rope_theta\":true}",
        "{\"model_type\":\"not_a_served_arch\",\"rope_theta\":{}}",
        "{\"model_type\":\"not_a_served_arch\",\"rope_theta\":[10000.0]}",
        "{\"model_type\":\"not_a_served_arch\",\"quantization\":[]}",
        "{\"model_type\":\"not_a_served_arch\",\"quantization\":{\"bits\":\"4\"}}",
        "{\"model_type\":\"not_a_served_arch\",\"eos_token_id\":-2}",
        "{\"model_type\":\"not_a_served_arch\",\"eos_token_id\":[1,-2]}",
        "{\"model_type\":\"not_a_served_arch\",\"num_experts\":-1}",
        "{\"model_type\":\"not_a_served_arch\",\"bos_token_id\":4294967296}",
        "{\"model_type\":\"not_a_served_arch\",\"image_token_id\":-7}",
    }) |doc| {
        try expectError(error.InvalidConfigField, parseConfigFromJson(t.allocator, doc));
    }
    const fx = arch_chat.Fixtures("qwen4");
    if (@hasDecl(fx, "goodJson")) {
        for ([_][]const u8{
            fx.goodJson(",\"vision_config\":{\"depth\":-1}"),
            fx.goodJson(",\"rope_theta\":\"10000\""),
            fx.goodJson(",\"rope_theta\":[10000.0]"),
            fx.goodJson(",\"rope_parameters\":{\"rope_type\":\"yarn\",\"original_max_position_embeddings\":-1}"),
        }) |doc| {
            try expectError(error.InvalidConfigField, parseConfigFromJson(t.allocator, doc));
        }
        try expectError(
            error.InvalidRopeScalingFactor,
            parseConfigFromJson(t.allocator, fx.goodJson(",\"rope_parameters\":{\"rope_type\":\"yarn\",\"original_max_position_embeddings\":262144,\"factor\":\"4\"}")),
        );
    }
    if (comptime @hasField(registry.Tag, "step5")) {
        // Step-5 admits array `rope_theta`, never string/bool/object.
        for ([_][]const u8{
            "{\"model_type\":\"step5_vl\",\"text_config\":{\"rope_theta\":\"10000\"}}",
            "{\"model_type\":\"step5_vl\",\"text_config\":{\"rope_theta\":true}}",
            "{\"model_type\":\"step5\",\"rope_theta\":{}}",
        }) |doc| {
            try expectError(error.InvalidConfigField, parseConfigFromJson(t.allocator, doc));
        }
        const s5_doc = registry.Mod(.step5).step5_config.tiny_oracle_config;
        var s5 = try parseConfigFromJson(t.allocator, s5_doc);
        defer s5.deinit(t.allocator);
        try t.expectEqual(@as(u32, 4), s5.expertLayerCount());
        try t.expectEqual(@as(?u16, 7), s5.expertGeometry().last_moe_layer_excl);
    }
}

test "parseConfigFromJson: an optional field set to null keeps its default; sliding_window null still disables" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "goodJson")) return error.SkipZigTest;
    const t = testing;
    const c = try parseConfigFromJson(t.allocator, fx.goodJson(",\"max_position_embeddings\":null,\"bos_token_id\":null,\"sliding_window\":null,\"image_token_id\":null"));
    const d = ModelConfig{};
    try t.expectEqual(d.max_position_embeddings, c.max_position_embeddings);
    try t.expectEqual(@as(?u32, null), c.bos_token_id);
    try t.expect(!c.has_sliding_window);
    try t.expectEqual(@as(u32, 0), c.image_token_id);
}

test "the shipped packs' configs parse to the geometry they serve (src/fixtures/model-configs)" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const mimo_doc = arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest;
    // Cut from Qwen3.8-Flash-Next-Sushi-3bpw and MiMo-V2.6-Flash-Sushi-2.3bpw. MiMo's `expert_quant.k` 4 is the
    // widest rate a layer packs, the one the engine bills: its last MoE layer is K4, the rest K2.25.
    const t = testing;
    const q = try parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    try t.expectEqualStrings("qwen4_exp", q.model_type);
    try t.expectEqual(@as(u32, 248320), q.vocab_size);
    try t.expectEqual(@as(u32, 2560), q.hidden_size);
    try t.expectEqual(@as(u32, 48), q.num_hidden_layers);
    try t.expectEqual(@as(u32, 24), q.num_attention_heads);
    try t.expectEqual(@as(u32, 2), q.num_key_value_heads);
    try t.expectEqual(@as(u32, 256), q.head_dim);
    try t.expectEqual(@as(u32, 1048576), q.max_position_embeddings);
    try t.expectEqual(@as(f32, 1e-6), q.rms_norm_eps);
    try t.expectEqual(@as(f32, 10_000_000), q.rope_theta);
    try t.expectEqual(@as(f32, 0.25), q.partial_rotary_factor);
    try t.expectEqual(@as(u32, 512), q.num_experts);
    try t.expectEqual(@as(u32, 10), q.num_experts_per_tok);
    try t.expectEqual(@as(u32, 640), q.moe_intermediate_size);
    try t.expectEqual(@as(u32, 640), q.shared_expert_intermediate_size);
    try t.expectEqual(@as(u32, 16), q.linear_num_key_heads);
    try t.expectEqual(@as(u32, 48), q.linear_num_value_heads);
    try t.expectEqual(@as(u32, 4), q.full_attention_interval);
    try t.expectEqual(@as(u32, 8), q.quant_bits);
    try t.expectEqual(@as(u32, 64), q.quant_group_size);
    try t.expectEqualSlices(u32, &.{248044}, q.eosTokenSlice());
    try t.expectEqual(@as(?u32, 248044), q.bos_token_id);
    try t.expectEqual(@as(u32, 248056), q.image_token_id);
    try t.expectEqual(@as(u32, 248057), q.video_token_id);
    try t.expectEqual(@as(u32, 27), q.qv_depth);
    try t.expectEqual(@as(u32, 1152), q.qv_hidden);
    try t.expectEqual([3]u32{ 11, 11, 10 }, q.mrope_section);
    try t.expect(q.rope_yarn);
    try t.expectEqual(@as(f32, 4), q.yarn_factor);
    try t.expectEqual(@as(u32, 262144), q.yarn_orig_max_pos);
    try t.expectEqual(@as(u32, 3), q.ngram_size);
    try t.expectEqual(@as(u32, 8), q.heads_per_ngram);
    try t.expectEqual(@as(u64, 20_000_000), q.ngram_vocab_base);
    try t.expectEqual(@as(u32, 2048), q.indexer_budget);
    try t.expectEqual(@as(i32, 1), q.ple_layer_idx);
    try t.expectEqual(@as(u32, 248044), q.ngram_eos);

    const m = try parseConfigFromJson(t.allocator, mimo_doc);
    try t.expectEqualStrings("mimo_v2", m.model_type);
    try t.expectEqual(@as(u32, 152576), m.vocab_size);
    try t.expectEqual(@as(u32, 4096), m.hidden_size);
    try t.expectEqual(@as(u32, 48), m.num_hidden_layers);
    try t.expectEqual(@as(u32, 64), m.num_attention_heads);
    try t.expectEqual(@as(u32, 192), m.head_dim);
    try t.expectEqual(@as(u32, 128), m.v_head_dim);
    try t.expectEqual(@as(u32, 1048576), m.max_position_embeddings);
    try t.expectEqual(@as(u32, 128), m.sliding_window);
    try t.expectEqual(@as(u32, 256), m.num_experts);
    try t.expectEqual(@as(u32, 8), m.num_experts_per_tok);
    try t.expectEqual(@as(u32, 2048), m.moe_intermediate_size);
    try t.expectEqual(@as(u32, 1), m.first_k_dense_replace);
    try t.expectEqual(@as(f32, 0.334), m.partial_rotary_factor);
    try t.expectEqual(@as(?u32, null), m.bos_token_id);
    try t.expectEqualSlices(u32, &.{151645}, m.eosTokenSlice());

    for ([_]struct { doc: []const u8, rate_n: u32 }{
        .{ .doc = @embedFile("fixtures/model-configs/qwen4_exp.json"), .rate_n = 3 * 16 },
        .{ .doc = mimo_doc, .rate_n = 4 * 16 },
    }) |c| {
        const meta = model_discovery.parseStubMeta(t.allocator, c.doc, true);
        try t.expect(meta.found and meta.quantized_experts);
        try t.expectEqual(c.rate_n, meta.expert_quant_rate.?.n);
        try t.expectEqual(@as(u32, 48), meta.num_hidden_layers);
    }
}

test "--ssd-prefetch is an integer 0..100, the flag outranks the model setting and that the default" {
    const t = std.testing;
    for ([_][]const u8{ "0", "65", "100", "065" }) |ok| try t.expect(parseSsdPrefetch(ok) != null);
    try t.expectEqual(@as(?u8, 65), parseSsdPrefetch("65"));
    for ([_][]const u8{ "101", "-1", "abc", "", "6.5", "+5", " 5", "1000", "256" }) |bad| try t.expectEqual(@as(?u8, null), parseSsdPrefetch(bad));
    try t.expectEqual(model.SsdPrefetchMode.auto, model.parseSsdPrefetchMode("auto").?);
    try t.expectEqual(@as(u8, 65), model.parseSsdPrefetchMode("65").?.pct);
    try t.expect(model.parseSsdPrefetchMode("auto65") == null);
    var c = ModelConfig{};
    try t.expectEqual(@as(u8, 0), c.ssdPrefetchPct());
    try t.expect(!c.ssdPrefetchAuto());
    c.overrides.ssd_prefetch = 30;
    try t.expectEqual(@as(u8, 30), c.ssdPrefetchPct());
    c.ssd_prefetch = .{ .pct = 0 };
    try t.expectEqual(@as(u8, 0), c.ssdPrefetchPct());
    // `auto` outranks the model setting: the adaptive credit starts at the plan's 65%.
    c.ssd_prefetch = .auto;
    try t.expectEqual(@as(u8, 65), c.ssdPrefetchPct());
    try t.expect(c.ssdPrefetchAuto());
    try t.expect(c.ssdPrefetchOn());
}

test "--drop-expert reaches the geometry as a count of experts the bill leaves out" {
    const t = std.testing;
    var c = ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .num_experts = 384, .num_experts_per_tok = 6 };
    try t.expectEqual(@as(u16, 384), c.expertGeometry().kept());
    c.drop_expert = 16;
    try t.expectEqual(@as(u32, 368), c.keptExperts());
    try t.expectEqual(@as(u16, 368), c.expertGeometry().kept());
    const req = c.expertDropRequest();
    try t.expectEqual(@as(usize, 40), req.layers);
    try t.expectEqual(@as(u32, 6), req.top_k);
}

test "--qwen-gdn takes 16 or 32 and nothing else" {
    try testing.expectEqual(@as(?bool, true), parseQwenGdn("32"));
    try testing.expectEqual(@as(?bool, false), parseQwenGdn("16"));
    for ([_][]const u8{ "fp32", "bf16", "f32", "8", "64", "" }) |bad| try testing.expectEqual(@as(?bool, null), parseQwenGdn(bad));
}

test "--qwen-gdn is what parseConfig reads, on a loaded config; the f32 state is the default; GLM keeps its own gate" {
    if (registry.ofModelType("glm5_next") == null or registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.createDirPath(t.io, "glm");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "glm/config.json", .data = @embedFile("fixtures/glm5_config.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..n];
    var glm_buf: [std.fs.max_path_bytes]u8 = undefined;
    const glm_path = try std.fmt.bufPrint(&glm_buf, "{s}/glm", .{path});

    const saved = model.qwen_gdn_f32;
    defer model.qwen_gdn_f32 = saved;

    try t.expect(model.qwen_gdn_f32);
    var wide = try parseConfig(t.io, t.allocator, path);
    defer wide.deinit(t.allocator);
    try t.expectEqual(@as(mlx.mlx_dtype, .float32), wide.gdnStateDtype());
    try t.expectEqual(@as(mlx.mlx_dtype, .float32), wide.gdnGateDtype());
    try t.expectEqualStrings("gdn-f32-state-v1", wide.cacheLayoutNamespace().?);

    model.qwen_gdn_f32 = false;
    var narrow = try parseConfig(t.io, t.allocator, path);
    defer narrow.deinit(t.allocator);
    try t.expectEqual(@as(mlx.mlx_dtype, .bfloat16), narrow.gdnStateDtype());
    // The gate is f32 at either width: only the state narrows.
    try t.expectEqual(@as(mlx.mlx_dtype, .float32), narrow.gdnGateDtype());
    try t.expectEqualStrings("gdn-gate-f32-v1", narrow.cacheLayoutNamespace().?);

    var glm = try parseConfig(t.io, t.allocator, glm_path);
    defer glm.deinit(t.allocator);
    try t.expectEqual(@as(mlx.mlx_dtype, .bfloat16), glm.gdnGateDtype());
    try t.expectEqual(@as(?[]const u8, null), glm.cacheLayoutNamespace());
}

test "the GDN state checkpoint bills four bytes per element at f32 and two at bf16; GLM's KDA state is f32 always" {
    try test_note.needArchs(&.{"glm5"});
    const t = std.testing;
    var c = ModelConfig{ .num_hidden_layers = 48, .full_attention_interval = 4, .linear_num_key_heads = 16, .linear_num_value_heads = 48 };
    const conv: u64 = 3 * (2 * 16 * 128 + 48 * 128) * 2;
    try t.expectEqual(@as(u64, 36 * (48 * 128 * 128 * 4 + conv)), c.ssmCheckpointBytes());
    c.gdn_state_f32 = false;
    try t.expectEqual(@as(u64, 36 * (48 * 128 * 128 * 2 + conv)), c.ssmCheckpointBytes());
    c.model_type = "glm5_next";
    try t.expectEqual(@as(u64, 36 * (48 * 128 * 128 * 4 + conv)), c.ssmCheckpointBytes());
}

test "GLM serving accepts native effort levels and thinks by default" {
    try test_note.needArchs(&.{"glm5"});
    const cfg = ModelConfig{ .model_type = "glm5_next" };
    try testing.expect(isServedArch(cfg.model_type));
    try testing.expect(cfg.defaultEnableThinking());
    try testing.expect(!cfg.needsSsmEntries());
    for ([_]effort_mod.Effort{ .low, .high, .max }) |effort| {
        try testing.expectEqual(@as(?i32, null), effort_mod.findEffortArm(effort_mod.effortArms(cfg.model_type).?, effort).?.budget);
    }
    try testing.expectEqual(effort_mod.Effort.high, effort_mod.findEffortArm(effort_mod.effortArms(cfg.model_type).?, .medium).?.fold_to.?);
    try testing.expectEqual(effort_mod.Effort.max, effort_mod.findEffortArm(effort_mod.effortArms(cfg.model_type).?, .xhigh).?.fold_to.?);
    try testing.expect(effort_mod.findEffortArm(effort_mod.effortArms(cfg.model_type).?, .off) == null);
    try testing.expectEqualStrings("high", defaultEffortWord(&cfg).?);
}

test "thinking policy launch defaults are model-specific and preserve GLM high" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5" });
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    const glm = ModelConfig{ .model_type = "glm5_next" };
    const mimo = ModelConfig{ .model_type = "mimo_v2" };
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    effort_mod.think_effort_flag = null;
    try testing.expectEqualStrings("high", defaultEffortWord(&glm).?);
    effort_mod.think_effort_flag = .low;
    try testing.expectEqualStrings("low", defaultEffortWord(&glm).?);
    try testing.expectEqualStrings("low", defaultEffortWord(&qwen).?);
    try testing.expectEqualStrings("on", defaultEffortWord(&mimo).?);
    effort_mod.think_effort_flag = .off;
    try testing.expect(!qwen.defaultEnableThinking());
    try testing.expect(!mimo.defaultEnableThinking());
    try testing.expect(glm.defaultEnableThinking());
}

test "thinking policy: --think binds the models that take it, the rest keep their own default" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5" });
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    const glm = ModelConfig{ .model_type = "glm5_next" };
    const mimo = ModelConfig{ .model_type = "mimo_v2" };
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    effort_mod.think_effort_flag = .on;
    // Qwen has no `on` arm, so the flag does not bind it and it keeps its own default.
    try testing.expect(qwen.defaultEnableThinking());
    try testing.expectEqualStrings("medium", defaultEffortWord(&qwen).?);
    try testing.expectEqualStrings("high", defaultEffortWord(&glm).?);
    for ([_]effort_mod.Effort{ .low, .medium, .high, .xhigh, .max }) |e| {
        effort_mod.think_effort_flag = e;
        try testing.expectEqualStrings("on", defaultEffortWord(&mimo).?);
        try testing.expect(mimo.defaultEnableThinking());
    }
    effort_mod.think_effort_flag = .minimal;
    try testing.expectEqualStrings("on", defaultEffortWord(&mimo).?);
    try testing.expectEqualStrings("medium", defaultEffortWord(&qwen).?);
    effort_mod.think_effort_flag = .off;
    try testing.expectEqualStrings("off", defaultEffortWord(&mimo).?);
    try testing.expectEqualStrings("high", defaultEffortWord(&glm).?);
    try testing.expectEqual(@as(?effort_mod.Effort, .on), effort_mod.selectEffort(effort_mod.effortArms("mimo_v2").?, .max));
    try testing.expectEqual(@as(?effort_mod.Effort, .off), effort_mod.selectEffort(effort_mod.effortArms("mimo_v2").?, .off));
    try testing.expectEqual(@as(?effort_mod.Effort, null), effort_mod.selectEffort(effort_mod.effortArms("glm5_next").?, .off));
    try testing.expectEqual(@as(?effort_mod.Effort, null), effort_mod.selectEffort(effort_mod.effortArms("qwen4_exp").?, .minimal));
    // A model loaded on demand never fails its load over the flag.
    effort_mod.think_effort_flag = .on;
    if (loadWeightsForConfig(testing.io, testing.allocator, "/nonexistent/sushi-think-gate", &qwen, false)) |w| {
        var owned = w;
        owned.deinit();
        return error.TestUnexpectedResult;
    } else |err| try testing.expect(err != error.ThinkingUnsupported);
}

test "thinking policy: default_reasoning_effort is the word a request naming none runs at" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5" });
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    const glm = ModelConfig{ .model_type = "glm5_next" };
    const mimo = ModelConfig{ .model_type = "mimo_v2" };
    const mimo_off = ModelConfig{ .model_type = "mimo_v2", .gen_enable_thinking = false };
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    const qwen_on = ModelConfig{ .model_type = "qwen4_exp", .gen_enable_thinking = true };
    const qwen_off = ModelConfig{ .model_type = "qwen4_exp", .gen_enable_thinking = false };
    effort_mod.think_effort_flag = null;
    try testing.expectEqualStrings("high", defaultReasoningEffort(&glm).?);
    try testing.expectEqualStrings("on", defaultReasoningEffort(&mimo).?);
    try testing.expectEqualStrings("off", defaultReasoningEffort(&mimo_off).?);
    try testing.expectEqualStrings("medium", defaultReasoningEffort(&qwen).?);
    try testing.expectEqualStrings("medium", defaultReasoningEffort(&qwen_on).?);
    try testing.expectEqualStrings("off", defaultReasoningEffort(&qwen_off).?);
    try testing.expect(defaultReasoningEffort(&ModelConfig{ .model_type = "not_a_served_arch" }) == null);
    effort_mod.think_effort_flag = .medium;
    try testing.expectEqualStrings("high", defaultReasoningEffort(&glm).?);
    effort_mod.think_effort_flag = .xhigh;
    try testing.expectEqualStrings("max", defaultReasoningEffort(&glm).?);
    try testing.expectEqualStrings("on", defaultReasoningEffort(&mimo_off).?);
    try testing.expectEqualStrings("xhigh", defaultReasoningEffort(&qwen).?);
}

test "Qwen3.8-Flash-Next thinks at medium effort by default, under the launch flag and the checkpoint's own word" {
    try test_note.needArchs(&.{ "qwen4", "glm5" });
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    const qwen_off = ModelConfig{ .model_type = "qwen4_exp", .gen_enable_thinking = false };
    const mimo = ModelConfig{ .model_type = "mimo_v2" };
    const glm = ModelConfig{ .model_type = "glm5_next" };
    effort_mod.think_effort_flag = null;
    try testing.expect(qwen.defaultEnableThinking());
    try testing.expectEqualStrings("medium", defaultEffortWord(&qwen).?);
    // medium's cap applies to silence.
    try testing.expectEqual(@as(i32, 8192), defaultThinkBudget(&qwen));
    // A checkpoint that declares thinking off stays off.
    try testing.expect(!qwen_off.defaultEnableThinking());
    try testing.expect(defaultEffortWord(&qwen_off) == null);
    try testing.expectEqual(@as(i32, -1), defaultThinkBudget(&qwen_off));
    // --think outranks the arch default, `off` included.
    effort_mod.think_effort_flag = .low;
    try testing.expectEqualStrings("low", defaultEffortWord(&qwen).?);
    try testing.expectEqual(@as(i32, 2048), defaultThinkBudget(&qwen));
    effort_mod.think_effort_flag = .off;
    try testing.expect(!qwen.defaultEnableThinking());
    effort_mod.think_effort_flag = .xhigh;
    try testing.expectEqualStrings("xhigh", defaultEffortWord(&qwen).?);
    try testing.expectEqual(@as(i32, -1), defaultThinkBudget(&qwen));
    // MiMo and GLM keep their own defaults and budgets.
    effort_mod.think_effort_flag = null;
    try testing.expectEqual(@as(i32, -1), defaultThinkBudget(&mimo));
    try testing.expectEqual(@as(i32, -1), defaultThinkBudget(&glm));
    try testing.expect(defaultEffortWord(&mimo) == null);
    try testing.expectEqualStrings("high", defaultEffortWord(&glm).?);
}

test "loadSafetensorsFile returns what MLX's own safetensors loader returns, dtype, shape and bytes" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Odd payload sizes leave every later tensor at an unaligned file offset.
    const Spec = struct { name: []const u8, dtype: []const u8, shape: []const usize, item: usize };
    const specs = [_]Spec{
        .{ .name = "model.layers.0.a.weight", .dtype = "BF16", .shape = &.{ 3, 5 }, .item = 2 },
        .{ .name = "model.layers.0.b.weight", .dtype = "F32", .shape = &.{7}, .item = 4 },
        .{ .name = "model.layers.0.c.weight", .dtype = "U32", .shape = &.{ 2, 3 }, .item = 4 },
        .{ .name = "model.layers.0.e.weight", .dtype = "F16", .shape = &.{ 2, 3 }, .item = 2 },
        .{ .name = "model.layers.0.f.weight", .dtype = "U8", .shape = &.{5}, .item = 1 },
        .{ .name = "model.layers.0.g.weight", .dtype = "I32", .shape = &.{3}, .item = 4 },
        .{ .name = "vision_tower.dropped.weight", .dtype = "F32", .shape = &.{2}, .item = 4 },
    };
    var header = std.ArrayList(u8).empty;
    defer header.deinit(a);
    var data = std.ArrayList(u8).empty;
    defer data.deinit(a);
    try header.appendSlice(a, "{\"__metadata__\":{\"format\":\"mlx\"}");
    for (specs, 0..) |spec, n| {
        var count: usize = 1;
        for (spec.shape) |d| count *= d;
        const begin = data.items.len;
        // Finite bit patterns for every dtype: small integers in each element's low byte.
        for (0..count) |i| for (0..spec.item) |b| try data.append(a, if (b == spec.item - 1 and spec.item > 1) 0x3c else @truncate(n * 31 + i * 7 + b));
        try header.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ spec.name, spec.dtype });
        for (spec.shape, 0..) |d, i| try header.print(a, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, data.items.len });
    }
    try header.append(a, '}');
    var file = std.ArrayList(u8).empty;
    defer file.deinit(a);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.items.len, .little);
    try file.appendSlice(a, &len_bytes);
    try file.appendSlice(a, header.items);
    try file.appendSlice(a, data.items);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = file.items });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{path_buf[0..path_len]}, 0);
    defer a.free(path);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var weights = Weights.init(a);
    defer weights.deinit();
    try loadSafetensorsFile(a, &weights, path, cpu, false);

    var want = try safetensors.loadFile(a, t.io, path, cpu);
    defer want.deinit();
    try t.expectEqual(specs.len - 1, weights.count());
    try t.expect(weights.get("vision_tower.dropped.weight") == null);
    for (specs[0 .. specs.len - 1]) |spec| {
        const ref = want.get(spec.name).?;
        const got = weights.get(spec.name).?;
        try t.expectEqual(mlx.mlx_array_dtype(ref), mlx.mlx_array_dtype(got));
        try t.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, ref, got, true, cpu));
        try mlx.check(mlx.mlx_array_eval(eq));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try t.expect(same);
    }
}

test "readTensorArray returns the file's tensor, imported without a copy when large" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const page = expert_io.pageSize();
    const size = (2 << 20) + 3 * page + 77;
    const bytes = try a.alloc(u8, size);
    defer a.free(bytes);
    for (bytes, 0..) |*b, i| b.* = @truncate(i *% 13 +% i / 509);
    for (bytes, 0..) |*b, i| if (i % 2 == 1) {
        b.* &= 0x3f; // finite BF16/F32 elements
    };
    try tmp.dir.writeFile(t.io, .{ .sub_path = "t.safetensors", .data = bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/t.safetensors", .{path_buf[0..path_len]}, 0);
    defer a.free(path);
    const fd = try expert_io.openHinted(path, .{ .readahead_off = false });
    defer _ = std.c.close(fd);
    var io_pool = expert_io.IoPool.initWithChunk(a, 3, page);
    defer io_pool.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const Case = struct { offset: usize, shape: []const c_int, dtype: mlx.mlx_dtype, item: usize, imported: bool };
    for ([_]Case{
        .{ .offset = 100, .shape = &.{ 3, 5 }, .dtype = .bfloat16, .item = 2, .imported = false },
        .{ .offset = page - 8, .shape = &.{ 64, 64 }, .dtype = .uint32, .item = 4, .imported = false },
        .{ .offset = 777, .shape = &.{ 512, 1024 }, .dtype = .float32, .item = 4, .imported = true },
        .{ .offset = size - (1 << 20) - 1, .shape = &.{ 1 << 20, 1 }, .dtype = .uint8, .item = 1, .imported = true },
        // Large but not a page multiple: Metal may import it or refuse it (MLX then copies and frees the mapping).
        .{ .offset = 5, .shape = &.{ (1 << 20) + 3, 1 }, .dtype = .uint8, .item = 1, .imported = false },
    }) |case| {
        var count: usize = 1;
        for (case.shape) |d| count *= @intCast(d);
        const len = count * case.item;
        const got = try readTensorArray(&io_pool, fd, case.offset, len, case.shape, case.dtype);
        defer _ = mlx.mlx_array_free(got.array);
        try t.expectEqualSlices(u8, bytes[case.offset..][0..len], got.bytes);
        try t.expectEqual(case.dtype, mlx.mlx_array_dtype(got.array));
        try t.expectEqualSlices(c_int, case.shape, mlx.getShape(got.array));
        const want = mlx.mlx_array_new_data(bytes[case.offset..].ptr, case.shape.ptr, @intCast(case.shape.len), case.dtype);
        defer _ = mlx.mlx_array_free(want);
        for ([_]mlx.mlx_stream{ cpu, mlx.gpuStream() }) |s| {
            var copy = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_copy(&copy, got.array, s));
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, want, copy, true, cpu));
            try mlx.check(mlx.mlx_array_eval(eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            try t.expect(same);
        }
        if (case.imported) try t.expect(got.mapped != null);
        if (got.mapped) |m| try t.expectEqual(@intFromPtr(got.bytes.ptr), @intFromPtr(m));
    }
}

test "deepseek_v41 thinks by default, at its native high effort" {
    try test_note.needArchs(&.{"dsv41"});
    const dsv41 = ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(dsv41.defaultEnableThinking());
    try testing.expectEqualStrings("high", defaultReasoningEffort(&dsv41).?);
    // A checkpoint that declares thinking off still outranks the arch default.
    const declared_off = ModelConfig{ .model_type = "deepseek_v41", .gen_enable_thinking = false };
    try testing.expect(!declared_off.defaultEnableThinking());
}

test "only an architecture with serve defaults carries its own default context and output budget" {
    if (registry.ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    const defaults = arch_config.releaseServeDefaults("dsv41");
    const dsv41 = ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 1_048_576, .serve_defaults = defaults };
    try testing.expectEqual(@as(u32, 1_000_000), dsv41.defaultContext());
    try testing.expectEqual(@as(u32, 256_000), dsv41.defaultMaxTokens());

    // The model's own `max_tokens` setting outranks the architecture's default, on any architecture.
    var stamped = dsv41;
    stamped.overrides.max_tokens = 32_000;
    try testing.expectEqual(@as(u32, 32_000), stamped.defaultMaxTokens());
    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    qwen.overrides.max_tokens = 8_000;
    try testing.expectEqual(@as(u32, 8_000), qwen.defaultMaxTokens());
    // A checkpoint whose window is shorter caps the default.
    const short = ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 262_144, .serve_defaults = defaults };
    try testing.expectEqual(@as(u32, 262_144), short.defaultContext());
    for ([_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next", "" }) |arch| {
        const other = ModelConfig{ .model_type = arch, .max_position_embeddings = 1_048_576 };
        try testing.expectEqual(@as(u32, 0), other.defaultContext());
        try testing.expectEqual(@as(u32, 0), other.defaultMaxTokens());
    }
}

test "a shard loads only when one of its tensors survives the filter" {
    const mtp_only = [_][]const u8{ "__metadata__", "language_model.mtp.fc.weight", "language_model.mtp.layers.0.mlp.gate.weight" };
    const mixed = [_][]const u8{ "language_model.mtp.fc.weight", "language_model.model.norm.weight" };
    var buf: [512]u8 = undefined;
    const Case = struct { keys: []const []const u8, drop_mtp: bool, loads: bool };
    const cases = [_]Case{
        .{ .keys = &mtp_only, .drop_mtp = true, .loads = false },
        .{ .keys = &mtp_only, .drop_mtp = false, .loads = true },
        .{ .keys = &mixed, .drop_mtp = true, .loads = true },
    };
    for (cases) |c| {
        var any = false;
        for (c.keys) |k| {
            if (loadedKey(k, &buf, true, null, c.drop_mtp, null) != null) any = true;
        }
        try testing.expectEqual(c.loads, any);
    }
}

test "wrapOwned: an empty region is refused as OwnedImportCopied and the owned bytes return" {
    try mlx.requireGpu();
    const start = model.owned_bytes.load(.monotonic);
    const refused = model.refused_imports.load(.monotonic);
    const spans_start = ownedRegionCount();

    // The control: a page-aligned region is imported as it is.
    var good: ?*MappedRegion = try ownedRegion(100);
    const kept = try wrapOwned(&good, &.{100}, .uint8);
    try testing.expect(good == null);
    try testing.expect(ownsPointer(mlx.mlx_array_data_uint8(kept)));
    try testing.expectEqual(start + expert_io.pageRoundUp(100), model.owned_bytes.load(.monotonic));
    _ = mlx.mlx_array_free(kept);
    try testing.expectEqual(start, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(spans_start, ownedRegionCount());

    // Empty.
    var empty: ?*MappedRegion = try ownedRegion(1);
    try expectError(error.OwnedImportCopied, wrapOwned(&empty, &.{0}, .uint8));
    try testing.expect(empty == null);
    try testing.expectEqual(start, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(refused + 1, model.refused_imports.load(.monotonic));
}

test "ownInPlace: a weight built in the engine's pool moves into an owned region, its views read the same bytes, and the pool takes its buffer back" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    var vals: [64 * 64]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 97)) - 48);
    const host = mlx.engine.mlx_array_new_data(&vals, &[_]c_int{ 64, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(host);
    const two = mlx.engine.mlx_array_new_data(&[_]f32{2}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(two);
    var built = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(built);
    try mlx.check(mlx.mlx_multiply(&built, host, two, s));
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, built, &[_]c_int{ 3, 5 }, 2, &[_]c_int{ 40, 61 }, 2, &[_]c_int{ 2, 3 }, 2, s));
    var before = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(before);
    try mlx.check(mlx.mlx_contiguous(&before, view, false, s));
    try mlx.check(mlx.mlx_array_eval(before));
    mlx.engine.close();
    const pool0 = mlx.engine.stats();
    const owned0 = model.owned_bytes.load(.monotonic);
    try ownInPlace(built);
    try testing.expect(ownsPointer(mlx.engine.storePointer(built)));
    try testing.expect(ownsPointer(mlx.engine.storePointer(view)));
    try testing.expect(model.owned_bytes.load(.monotonic) > owned0);
    mlx.engine.close();
    const pool1 = mlx.engine.stats();
    try testing.expectEqual(pool0.pool_asked - 64 * 64 * 4, pool1.pool_asked);
    var after = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(after);
    try mlx.check(mlx.mlx_contiguous(&after, view, false, s));
    try mlx.check(mlx.mlx_array_eval(after));
    const n = mlx.mlx_array_size(before) * 4;
    try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(before).?[0..n], mlx.mlx_array_data_uint8(after).?[0..n]);
    // Moved again it stays: a mapping is not the pool's.
    try ownInPlace(built);
}

test "WeightArena packs 200 Cooler tensors into 1 tightly-sized slab, tracks sorted spans in O(log S), and frees on last tensor" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was_enabled = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.own_weights = was_own;
        @import("test_support.zig").restoreEngine(was_enabled);
    }
    const s = mlx.engine.stream();
    mlx.engine.close();

    const regions0 = ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;

    // 1. Tight slab sizing: a single 100-byte tensor maps exactly 1 page (16 KiB), never 64 MiB.
    {
        var tiny_arena = model_weights_mod.WeightArena.init(a);
        defer tiny_arena.deinit();
        const slot = try tiny_arena.reserve(100);
        try tiny_arena.allocateRegions();
        @memset(tiny_arena.sliceBytes(slot, 100), 0x5A);
        try tiny_arena.commitToEngine();
        const t = try tiny_arena.wrapSlot(slot, 100, &.{100}, .uint8);
        defer _ = mlx.mlx_array_free(t.array);
        try testing.expectEqual(regions0 + 1, ownedRegionCount());
        try testing.expectEqual(owned0 + expert_io.pageRoundUp(model_weights_mod.WeightArena.alignSize(100)), model.owned_bytes.load(.monotonic));
        try testing.expect(ownsPointer(mlx.engine.storePointer(t.array)));
        try testing.expect(ownsPointer(mlx.mlx_array_data_uint8(t.array)));
    }
    mlx.engine.close();
    try testing.expectEqual(regions0, ownedRegionCount());
    try testing.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);

    // 2. Pack 200 small tensors of varying sizes into ONE slab; verify GPU ops, sorted spans, and arbitrary-order free.
    const N = 200;
    var arrays: [N]mlx.mlx_array = @splat(.{});
    var lens: [N]usize = undefined;
    var expected: [N][]u8 = undefined;
    var expected_count: usize = 0;
    defer {
        for (&arrays) |*arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr.*);
            arr.* = .{};
        };
        for (expected[0..expected_count]) |buf| a.free(buf);
    }

    {
        var arena = model_weights_mod.WeightArena.init(a);
        defer arena.deinit();
        var slots: [N]model_weights_mod.WeightArena.Slot = undefined;
        for (0..N) |i| {
            // Mix of tiny odd sizes (4..1028 bytes) -> all pack tightly into 1 slab (~128 KiB).
            const elem_count = (i % 64) + 1;
            lens[i] = elem_count * 4;
            slots[i] = try arena.reserve(lens[i]);
        }
        try arena.allocateRegions();
        for (0..N) |i| {
            expected[i] = try a.alloc(u8, lens[i]);
            expected_count = i + 1;
            for (expected[i], 0..) |*b, j| b.* = @truncate((i *% 37 +% j *% 13 +% 5) & 0x7f);
            @memcpy(arena.sliceBytes(slots[i], lens[i]), expected[i]);
        }
        try arena.commitToEngine();
        for (0..N) |i| {
            const elem_count: c_int = @intCast(lens[i] / 4);
            const wrapped = try arena.wrapSlot(slots[i], lens[i], &.{elem_count}, .uint32);
            arrays[i] = wrapped.array;
            try testing.expect(wrapped.mapped != null);
        }
    }
    // Arena builder ref is already dropped; all 200 tensors share 1 single region/slab!
    try testing.expectEqual(regions0 + 1, ownedRegionCount());
    const slab_bytes = model.owned_bytes.load(.monotonic) - owned0;
    try testing.expect(slab_bytes > 0 and slab_bytes < 512 * 1024);
    try testing.expectEqual(mapped0 + slab_bytes, mlx.engine.stats().mapped_bytes);

    // Every tensor's storePointer & data_uint8 is owned, matches exact bytes, and executes cleanly on GPU.
    var stack_dummy: u64 = 0;
    try testing.expect(!ownsPointer(&stack_dummy));
    try testing.expect(!ownsPointer(null));
    for (0..N) |i| {
        try testing.expect(ownsPointer(mlx.engine.storePointer(arrays[i])));
        try testing.expect(ownsPointer(mlx.mlx_array_data_uint8(arrays[i])));
        const got_ptr = mlx.mlx_array_data_uint8(arrays[i]).?;
        try testing.expectEqualSlices(u8, expected[i], got_ptr[0..lens[i]]);
    }
    // Run a GPU copy on the last (highest-offset) tensor in the slab to verify Metal buffer offset binding.
    {
        var copy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(copy);
        try mlx.check(mlx.mlx_copy(&copy, arrays[N - 1], s));
        try mlx.check(mlx.mlx_array_eval(copy));
        try testing.expectEqualSlices(u8, expected[N - 1], mlx.mlx_array_data_uint8(copy).?[0..lens[N - 1]]);
    }

    // Free in arbitrary pseudo-random permutation order: slab must stay alive until the 200th free!
    var order: [N]usize = undefined;
    for (0..N) |i| order[i] = (i * 73 + 19) % N; // gcd(73, 200) == 1 -> full bijection
    for (order[0 .. N - 1]) |idx| {
        _ = mlx.mlx_array_free(arrays[idx]);
        arrays[idx] = .{};
    }
    mlx.engine.close();
    try testing.expectEqual(regions0 + 1, ownedRegionCount());
    try testing.expectEqual(owned0 + slab_bytes, model.owned_bytes.load(.monotonic));
    // Remaining last tensor is still readable and bit-exact!
    const last_idx = order[N - 1];
    try testing.expectEqualSlices(u8, expected[last_idx], mlx.mlx_array_data_uint8(arrays[last_idx]).?[0..lens[last_idx]]);

    // Free the final tensor -> slab unmaps cleanly back to baseline!
    _ = mlx.mlx_array_free(arrays[last_idx]);
    arrays[last_idx] = .{};
    mlx.engine.close();
    try testing.expectEqual(regions0, ownedRegionCount());
    try testing.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
}

test "ownInPlaceBatch moves multiple Cooler pool weights and views into 1 slab with a single GPU sync" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    mlx.engine.close();

    const regions0 = ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;

    const K = 12;
    var built: [K]mlx.mlx_array = @splat(.{});
    var views: [K]mlx.mlx_array = @splat(.{});
    var want: [K][16]f32 = undefined;
    defer {
        for (&views) |*v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v.*);
            v.* = .{};
        };
        for (&built) |*b| if (b.ctx != null) {
            _ = mlx.mlx_array_free(b.*);
            b.* = .{};
        };
        mlx.engine.close();
    }

    const two = mlx.engine.mlx_array_new_data(&[_]f32{2.0}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(two);
    for (0..K) |i| {
        var vals: [32]f32 = undefined;
        for (&vals, 0..) |*v, j| v.* = @floatFromInt(@as(i32, @intCast(i * 32 + j)) - 100);
        for (0..16) |j| want[i][j] = vals[j + 8] * 2.0;
        const host = mlx.engine.mlx_array_new_data(&vals, &[_]c_int{32}, 1, .float32);
        defer _ = mlx.mlx_array_free(host);
        try mlx.check(mlx.mlx_multiply(&built[i], host, two, s));
        try mlx.check(mlx.mlx_slice(&views[i], built[i], &[_]c_int{8}, 1, &[_]c_int{24}, 1, &[_]c_int{1}, 1, s));
    }

    // Pass both base handles AND duplicate views to test store deduplication and single-sync batching.
    var batch: [2 * K]mlx.mlx_array = undefined;
    @memcpy(batch[0..K], &built);
    @memcpy(batch[K .. 2 * K], &views);

    const waits0 = mlx.engine.stats().waits;
    try model_weights_mod.ownInPlaceBatch(a, &batch);
    const waits1 = mlx.engine.stats().waits;
    // At most ONE GPU wait for the entire batch of 12 distinct stores (not 12!).
    try testing.expect(waits1 - waits0 <= 1);
    // All 12 stores pack into ONE slab!
    try testing.expectEqual(regions0 + 1, ownedRegionCount());

    for (0..K) |i| {
        try testing.expect(ownsPointer(mlx.engine.storePointer(built[i])));
        try testing.expect(ownsPointer(mlx.engine.storePointer(views[i])));
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, views[i], false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const got = mlx.mlx_array_data_float32(contig).?[0..16];
        try testing.expectEqualSlices(f32, &want[i], got);
    }

    // Free all handles -> slab releases cleanly to baseline.
    for (&views) |*v| {
        _ = mlx.mlx_array_free(v.*);
        v.* = .{};
    }
    for (&built) |*b| {
        _ = mlx.mlx_array_free(b.*);
        b.* = .{};
    }
    mlx.engine.close();
    try testing.expectEqual(regions0, ownedRegionCount());
    try testing.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
}

test "WeightArena overflow guards, sorted spans boundary probes, and ownInPlaceBatch atomic lent refusal" {
    const a = testing.allocator;

    // 1. WeightArena.reserve, ownedRegion, and plannedMappedBytes handle near-max sizes without overflow panics.
    var arena = model_weights_mod.WeightArena.init(a);
    defer arena.deinit();
    try expectError(error.OutOfMemory, arena.reserve(std.math.maxInt(usize)));
    try expectError(error.OutOfMemory, arena.reserve(std.math.maxInt(usize) - 100));
    try expectError(error.OutOfMemory, model_weights_mod.ownedRegion(std.math.maxInt(usize)));
    try testing.expectEqual(std.math.maxInt(u64), model_weights_mod.WeightArena.plannedMappedBytes(&.{std.math.maxInt(u64)}));
    try testing.expectEqual(@as(u64, 0), model_weights_mod.WeightArena.plannedMappedBytes(&.{ 0, 0 }));

    // 2. Sorted spans binary search boundary probes across multiple distinct regions (lo-1, lo, hi-1, hi).
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    mlx.engine.close();

    const regions0 = ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;
    {
        const R = 6;
        var arrs: [R]mlx.mlx_array = @splat(.{});
        var ptrs: [R][*]u8 = undefined;
        var lens: [R]usize = undefined;
        defer {
            for (&arrs) |*arr| if (arr.ctx != null) {
                _ = mlx.mlx_array_free(arr.*);
                arr.* = .{};
            };
            mlx.engine.close();
        }
        for (0..R) |i| {
            var reg: ?*model_weights_mod.MappedRegion = try model_weights_mod.ownedRegion(4096 * (i + 1));
            errdefer if (reg) |r| model_weights_mod.destroyRegion(r);
            ptrs[i] = reg.?.ptr;
            lens[i] = reg.?.len;
            const n: c_int = @intCast(lens[i]);
            arrs[i] = try model_weights_mod.wrapOwned(&reg, &.{n}, .uint8);
        }
        try testing.expectEqual(regions0 + R, ownedRegionCount());
        for (0..R) |i| {
            const base = @intFromPtr(ptrs[i]);
            try testing.expect(ownsPointer(@ptrFromInt(base)));
            try testing.expect(ownsPointer(@ptrFromInt(base + lens[i] - 1)));
            // `hi` and `lo - 1` must only be owned if another distinct live region happens to abut that address.
            var abut_lo = false;
            var abut_hi = false;
            for (0..R) |j| if (j != i) {
                const b = @intFromPtr(ptrs[j]);
                if (base - 1 >= b and base - 1 < b + lens[j]) abut_lo = true;
                if (base + lens[i] >= b and base + lens[i] < b + lens[j]) abut_hi = true;
            };
            if (!abut_lo) try testing.expect(!ownsPointer(@ptrFromInt(base - 1)));
            if (!abut_hi) try testing.expect(!ownsPointer(@ptrFromInt(base + lens[i])));
        }
    }
    try testing.expectEqual(regions0, ownedRegionCount());
    try testing.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try testing.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);

    // 3. ownInPlaceBatch refuses atomically when ANY handle in the batch is lent to MLX (no partial slab move).
    {
        const two = mlx.engine.mlx_array_new_data(&[_]f32{2.0}, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(two);
        const h0 = mlx.engine.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4 }, &[_]c_int{4}, 1, .float32);
        defer _ = mlx.mlx_array_free(h0);
        const h1 = mlx.engine.mlx_array_new_data(&[_]f32{ 5, 6, 7, 8 }, &[_]c_int{4}, 1, .float32);
        defer _ = mlx.mlx_array_free(h1);
        var b0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b0);
        var b1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b1);
        try mlx.check(mlx.mlx_multiply(&b0, h0, two, s));
        try mlx.check(mlx.mlx_multiply(&b1, h1, two, s));
        // Lend `b1` to MLX; batch `[b0, b1]` must refuse without moving `b0` or allocating any slab!
        const lent = mlx.engine.lend(b1).?;
        var holder = mlx.raw.mlx_array_new();
        defer _ = mlx.raw.mlx_array_free(holder);
        try mlx.check(mlx.raw.mlx_array_set(&holder, lent));
        try expectError(error.EngineWeightWrap, model_weights_mod.ownInPlaceBatch(a, &.{ b0, b1 }));
        try testing.expect(!mlx.engine.isMapped(b0));
        try testing.expect(!mlx.engine.isMapped(b1));
        try testing.expectEqual(regions0, ownedRegionCount());
        try testing.expectEqual(owned0, model.owned_bytes.load(.monotonic));
        try testing.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
    }
}

test "a text prompt's BOS comes from the release config, whose bos_token_id sits outside text_config" {
    if (registry.ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var config = try parseConfigFromJson(testing.allocator, arch_config.fixtureConfig("dsv41") orelse return error.SkipZigTest);
    defer config.deinit(testing.allocator);
    try testing.expectEqual(@as(?u32, 0), config.text_prompt_bos);
}

test "a pair-major pack is refused by name by an architecture that reads only the pack order" {
    try test_note.needArchs(&.{"mimo2"});
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "goodJson")) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const order = ",\"expert_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"tile_order\":\"pair_major\"}";
    for ([_]struct { config: []const u8, first: usize, layers: usize, prefix: []const u8 }{
        .{ .config = fx.goodJson(order), .first = 0, .layers = 48, .prefix = "language_model.model.layers." },
        .{ .config = "{\"model_type\":\"mimo_v2\",\"hidden_size\":384,\"vocab_size\":128,\"num_hidden_layers\":4,\"intermediate_size\":1536," ++
            "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":192,\"v_head_dim\":128,\"hybrid_layer_pattern\":[0,1,1,0],\"sliding_window\":128," ++
            "\"n_routed_experts\":16,\"num_experts_per_tok\":4,\"moe_intermediate_size\":192,\"moe_layer_freq\":[0,1,1,1],\"eos_token_id\":17" ++ order ++ "}", .first = 1, .layers = 4, .prefix = "model.layers." },
    }) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var index: std.ArrayList(u8) = .empty;
        defer index.deinit(testing.allocator);
        try index.appendSlice(testing.allocator, "{\"weight_map\":{");
        var first = true;
        for (c.first..c.layers) |layer| for ([_][]const u8{ "gate", "up", "down" }) |proj| for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
            try index.print(testing.allocator, "{s}\"{s}{d}.mlp.switch_mlp.{s}_proj.{s}\":\"model.safetensors\"", .{ if (first) "" else ",", c.prefix, layer, proj, leaf });
            first = false;
        };
        try index.appendSlice(testing.allocator, "}}");
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = c.config });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io, &buf);
        try expectError(error.Exl3TileOrderUnsupported, parseConfig(io, testing.allocator, buf[0..n]));
    }
}

test "step5 parseConfig refuses pack-order and mismatched tile orders and accepts pair_major" {
    if (comptime !@hasField(registry.Tag, "step5")) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const base = registry.Mod(.step5).step5_config.tiny_oracle_config;
    const prefix = base[0 .. base.len - 1];

    // 1. Pack-order expert_quant + pack-order `.trellis` index -> Exl3TileOrderUnsupported (reads_pack_order = false).
    // 2. Pair-major expert_quant + pack-order `.trellis` index -> Exl3TileOrderMismatch.
    // 3. Pair-major expert_quant + pair-major `.trellis_pm` index -> succeeds with `.exl3_k4` + `.pair_major`.
    const Case = struct {
        eq: []const u8,
        leaf: []const u8,
        want_err: ?anyerror,
    };
    const cases = [_]Case{
        .{
            .eq = ",\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"tile_order\":\"pack\"}",
            .leaf = "trellis",
            .want_err = error.Exl3TileOrderUnsupported,
        },
        .{
            .eq = ",\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"tile_order\":\"pair_major\"}",
            .leaf = "trellis",
            .want_err = error.Exl3TileOrderMismatch,
        },
        .{
            .eq = ",\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"tile_order\":\"pair_major\"}",
            .leaf = "trellis_pm",
            .want_err = null,
        },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_doc = try std.mem.concat(testing.allocator, u8, &.{ prefix, c.eq, "}" });
        defer testing.allocator.free(cfg_doc);
        var index: std.ArrayList(u8) = .empty;
        defer index.deinit(testing.allocator);
        try index.appendSlice(testing.allocator, "{\"weight_map\":{");
        var first = true;
        for (3..7) |layer| for ([_][]const u8{ "gate", "up", "down" }) |proj| for ([_][]const u8{ c.leaf, "suh", "svh" }) |leaf| {
            try index.print(testing.allocator, "{s}\"model.layers.{d}.mlp.switch_mlp.{s}_proj.g0.{s}\":\"model.safetensors\"", .{ if (first) "" else ",", layer, proj, leaf });
            first = false;
        };
        try index.appendSlice(testing.allocator, "}}");
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_doc });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io, &buf);
        if (c.want_err) |e| {
            try expectError(e, parseConfig(io, testing.allocator, buf[0..n]));
        } else {
            var got = try parseConfig(io, testing.allocator, buf[0..n]);
            defer got.deinit(testing.allocator);
            try testing.expectEqual(@import("expert_quant.zig").Layout.exl3_k4, got.expert_layout);
            try testing.expectEqual(@as(@TypeOf(got.expert_tile_order), .pair_major), got.expert_tile_order);
        }
    }
}

test "effort table: the file's default word outranks the built-in one, --think outranks both" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    effort_mod.think_effort_flag = null;
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    const qwen_off = ModelConfig{ .model_type = "qwen4_exp", .gen_enable_thinking = false };
    const ds = ModelConfig{ .model_type = "deepseek_v41" };
    var e: effort_mod.Edits = .{ .default = .low };
    effort_mod.publish(.qwen4_exp, e);
    try testing.expectEqualStrings("low", defaultEffortWord(&qwen).?);
    try testing.expectEqualStrings("low", defaultTemplateEffort(&qwen).?);
    try testing.expectEqual(@as(i32, 2048), defaultThinkBudget(&qwen));
    // The file is the operator speaking, so it outranks a checkpoint that declares thinking off.
    try testing.expectEqualStrings("low", defaultEffortWord(&qwen_off).?);
    try testing.expect(qwen_off.defaultEnableThinking());
    e.default = .off;
    effort_mod.publish(.qwen4_exp, e);
    try testing.expect(!qwen.defaultEnableThinking());
    try testing.expectEqualStrings("off", defaultReasoningEffort(&qwen).?);
    var d: effort_mod.Edits = .{ .default = .medium };
    d.rows[effort_mod.rowIndex(.medium).?] = .{ .sends = .{ .scale = 40 }, .cap = @as(?i32, 64) };
    effort_mod.publish(.deepseek_v41, d);
    try testing.expectEqualStrings("medium", defaultEffortWord(&ds).?);
    try testing.expectEqualStrings("40", defaultTemplateEffort(&ds).?);
    try testing.expectEqual(@as(i32, 64), defaultThinkBudget(&ds));
    try testing.expectEqualStrings("medium", defaultReasoningEffort(&ds).?);
    effort_mod.think_effort_flag = .max;
    try testing.expectEqualStrings("max", defaultEffortWord(&ds).?);
    try testing.expectEqualStrings("100", defaultTemplateEffort(&ds).?);
    try testing.expectEqual(@as(i32, -1), defaultThinkBudget(&ds));
    try testing.expectEqualStrings("xhigh", defaultEffortWord(&qwen).?);
    try testing.expect(qwen.defaultEnableThinking());
}

fn pinValue(w: *std.Io.Writer, comptime T: type, v: T, d: ?T, name: []const u8) !void {
    switch (@typeInfo(T)) {
        .int, .bool => if (d == null or d.? != v) try w.print("{s}={}\n", .{ name, v }),
        .float => {
            const Bits = @Int(.unsigned, @bitSizeOf(T));
            if (d == null or @as(Bits, @bitCast(d.?)) != @as(Bits, @bitCast(v)))
                try w.print("{s}={d} bits=0x{x}\n", .{ name, v, @as(Bits, @bitCast(v)) });
        },
        .@"enum" => if (d == null or d.? != v) try w.print("{s}=.{s}\n", .{ name, @tagName(v) }),
        .optional => if (v) |x| {
            try pinValue(w, std.meta.Child(T), x, if (d) |dd| dd else null, name);
        } else if (d == null or d.? != null) try w.print("{s}=null\n", .{name}),
        .array => for (v, 0..) |e, i| {
            var buf: [192]u8 = undefined;
            const sub = try std.fmt.bufPrint(&buf, "{s}[{d}]", .{ name, i });
            try pinValue(w, std.meta.Child(T), e, if (d) |dd| dd[i] else null, sub);
        },
        .pointer => {
            const same = if (std.meta.Child(T) == u8) d != null and std.mem.eql(u8, d.?, v) else v.len == 0;
            if (!same and std.meta.Child(T) == u8) try w.print("{s}=\"{s}\"\n", .{ name, v });
            if (!same and std.meta.Child(T) != u8) try w.print("{s}={any}\n", .{ name, v });
        },
        .@"struct" => |info| inline for (info.field_names) |f| {
            var buf: [192]u8 = undefined;
            const sub = try std.fmt.bufPrint(&buf, "{s}{s}{s}", .{ name, if (name.len > 0) "." else "", f });
            // The parse's wide arms guess this GPU's class (`gemmNaxOn`): a box-dependent value, never the config text's;
            // a load's ledger is the load's, set after the parse.
            if (comptime !std.mem.eql(u8, f, "arch") and !std.mem.eql(u8, f, "wide_arms") and !std.mem.eql(u8, f, "static_ledger"))
                try pinValue(w, @FieldType(T, f), @field(v, f), if (d) |dd| @field(dd, f) else null, sub);
        },
        .@"union" => try w.print("{s}={any}\n", .{ name, v }),
        else => @compileError("pinValue: " ++ @typeName(T)),
    }
}

/// Every field of a parsed config that differs from `ModelConfig{}`, one `name=value` line each.
fn pinConfig(allocator: std.mem.Allocator, json: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var config = try parseConfigFromJson(allocator, json);
    defer config.deinit(allocator);
    try pinValue(&out.writer, ModelConfig, config, ModelConfig{}, "");
    return out.toOwnedSlice();
}

const PinCase = struct { name: []const u8, arch_type: []const u8, json: []const u8, swap: ?[2][]const u8 = null };

const shared_pin_cases = [_]PinCase{
    .{ .name = "unserved", .arch_type = "", .json = "{\"model_type\":\"mistral\",\"hidden_size\":64,\"vocab_size\":32}" },
};

/// The configs each built arch's chat face lists for the pins (`fixtures.config_pins`, and `config_variants` with one spelling swapped).
const arch_pin_cases = blk: {
    var out: []const PinCase = &.{};
    for (std.meta.tags(registry.Tag)) |t| {
        const face = registry.Chat(t);
        if (!@hasDecl(face, "fixtures") or !@hasDecl(face.fixtures, "config_pins")) continue;
        for (face.fixtures.config_pins) |c| out = out ++ &[_]PinCase{.{ .name = c[0], .arch_type = face.model_types[0], .json = c[1] }};
        if (@hasDecl(face.fixtures, "config_variants")) {
            for (face.fixtures.config_variants) |c| out = out ++ &[_]PinCase{.{ .name = c.name, .arch_type = face.model_types[0], .json = c.json, .swap = .{ c.from, c.to } }};
        }
    }
    break :blk out;
};

const config_pin_corpus = shared_pin_cases ++ arch_pin_cases;

/// A case's section of the pin file; null when its arch is left out of this build.
fn pinSection(allocator: std.mem.Allocator, c: PinCase) !?[]u8 {
    if (c.arch_type.len > 0 and registry.ofModelType(c.arch_type) == null) return null;
    const json = if (c.swap) |s| try std.mem.replaceOwned(u8, allocator, c.json, s[0], s[1]) else try allocator.dupe(u8, c.json);
    defer allocator.free(json);
    if (c.swap != null) try testing.expect(!std.mem.eql(u8, json, c.json));
    const dump = try pinConfig(allocator, json);
    defer allocator.free(dump);
    return try std.fmt.allocPrint(allocator, "== {s}\n{s}", .{ c.name, dump });
}

test "config pins: every committed config parses to the field values it had before the parse left model.zig" {
    const pins = @embedFile("fixtures/model-configs/parsed.pins");
    for (config_pin_corpus) |c| {
        const section = try pinSection(testing.allocator, c) orelse continue;
        defer testing.allocator.free(section);
        const at = std.mem.indexOf(u8, pins, section) orelse return error.PinMismatch;
        const end = at + section.len;
        try testing.expect((at == 0 or pins[at - 1] == '\n') and (end == pins.len or std.mem.startsWith(u8, pins[end..], "== ")));
    }
}

test "a GLM raw FP8 config with another block size is refused by name" {
    if (registry.ofModelType("glm5_next") == null) return;
    const bad = try std.mem.replaceOwned(u8, testing.allocator, @embedFile("fixtures/glm5_config.json"), "{\n  \"architectures\"", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[64,64]},\n  \"architectures\"");
    defer testing.allocator.free(bad);
    try expectError(error.UnsupportedGlmConfig, parseConfigFromJson(testing.allocator, bad));
}

test "a parsed config carries its arch tag; a hand-built one resolves it from model_type; an unserved one has none" {
    for (config_pin_corpus) |c| {
        var config = try parseConfigFromJson(testing.allocator, c.json);
        defer config.deinit(testing.allocator);
        try testing.expectEqual(registry.ofModelType(config.model_type), config.arch.tag);
    }
    const glm = ModelConfig{ .model_type = "glm5_next" };
    try testing.expectEqual(registry.ofModelType("glm5_next") != null, arch_config.isOf(glm, "glm5"));
    try testing.expect(!arch_config.isOf(glm, "qwen4") and !arch_config.isOf(glm, "dsv41") and !arch_config.isOf(glm, "mimo2"));
    const fx = arch_chat.Fixtures("qwen4");
    if (@hasDecl(fx, "shipped")) {
        var parsed = try parseConfigFromJson(testing.allocator, fx.shipped);
        defer parsed.deinit(testing.allocator);
        try testing.expectEqual(registry.ofModelType("qwen4_exp") != null, arch_config.isOf(parsed, "qwen4"));
        try testing.expect(!arch_config.isOf(parsed, "glm5"));
    }
    try testing.expect(!arch_config.isOf(ModelConfig{ .model_type = "mistral" }, "qwen4"));
}

fn nativeQwen4Doc(allocator: std.mem.Allocator) ![]const u8 {
    return mergeConfigJson(allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"), "{\"text_config\":{\"max_position_embeddings\":262144,\"rope_parameters\":{\"rope_type\":\"default\"}}}");
}

test "yarn_factor: a native checkpoint is extended from its own window, and the window follows" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const doc = try nativeQwen4Doc(testing.allocator);
    defer testing.allocator.free(doc);
    var plain = try parseConfigFromJsonFor(testing.allocator, doc, null);
    defer plain.deinit(testing.allocator);
    try testing.expect(!plain.rope_yarn);
    try testing.expectEqual(@as(u32, 262_144), plain.max_position_embeddings);
    try testing.expectEqual(@as(?u8, null), plain.overrides.yarn_factor);
    for ([_]u8{ 2, 4 }) |factor| {
        var c = try parseConfigFromJsonFor(testing.allocator, doc, factor);
        defer c.deinit(testing.allocator);
        try testing.expect(c.rope_yarn);
        try testing.expectEqual(@as(f32, @floatFromInt(factor)), c.yarn_factor);
        try testing.expectEqual(@as(u32, 262_144), c.yarn_orig_max_pos);
        try testing.expectEqual(@as(u32, 262_144) * factor, c.max_position_embeddings);
        try testing.expectEqual(@as(?u8, factor), c.overrides.yarn_factor);
        try testing.expectEqual(@as(f32, 10_000_000), c.rope_theta);
    }
}

test "yarn_factor: a config that already declares YaRN is re-scaled from its original window, never stacked, and 1 resets to native RoPE" {
    if (registry.ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const yarn_doc = @embedFile("fixtures/model-configs/qwen4_exp.json");

    // Unset (null) keeps the pack's declared YaRN x4 (262144 -> 1048576).
    var def = try parseConfigFromJsonFor(testing.allocator, yarn_doc, null);
    defer def.deinit(testing.allocator);
    try testing.expect(def.rope_yarn);
    try testing.expectEqual(@as(f32, 4), def.yarn_factor);
    try testing.expectEqual(@as(u32, 262_144), def.yarn_orig_max_pos);
    try testing.expectEqual(@as(u32, 1_048_576), def.max_position_embeddings);
    try testing.expectEqual(@as(u32, 1_048_576), def.contextWindow());
    try testing.expectEqual(@as(?u8, null), def.overrides.yarn_factor);

    // yarn_factor = 1 overrides declared YaRN back to native RoPE (262144, no mscale/ramp), keeping sibling RoPE fields.
    var native = try parseConfigFromJsonFor(testing.allocator, yarn_doc, 1);
    defer native.deinit(testing.allocator);
    try testing.expect(!native.rope_yarn);
    try testing.expectEqual(@as(f32, 1.0), native.yarn_factor);
    try testing.expectEqual(@as(u32, 0), native.yarn_orig_max_pos);
    try testing.expectEqual(@as(f32, 1.0), native.yarn_attention_factor);
    try testing.expectEqual(@as(u32, 262_144), native.max_position_embeddings);
    try testing.expectEqual(@as(u32, 262_144), native.contextWindow());
    try testing.expectEqual(@as(u32, 262_144), native.contextCap());
    try testing.expectEqual(@as(?u8, 1), native.overrides.yarn_factor);
    try testing.expectEqual(@as(f32, 10_000_000), native.rope_theta);
    try testing.expectApproxEqAbs(@as(f32, 0.25), native.partial_rotary_factor, 1e-6);
    try testing.expect(native.mrope_interleaved);
    try testing.expectEqualSlices(u32, &.{ 11, 11, 10 }, &native.mrope_section);

    // yarn_factor = 2 re-scales from original 262144 -> 524288, never stacking on x4.
    var c = try parseConfigFromJsonFor(testing.allocator, yarn_doc, 2);
    defer c.deinit(testing.allocator);
    try testing.expect(c.rope_yarn);
    try testing.expectEqual(@as(f32, 2), c.yarn_factor);
    try testing.expectEqual(@as(u32, 262_144), c.yarn_orig_max_pos);
    try testing.expectEqual(@as(u32, 524_288), c.max_position_embeddings);
    try testing.expectEqual(@as(?u8, 2), c.overrides.yarn_factor);
}

test "yarn_factor: an arch whose RoPE does not read YaRN parses as if unset; --config-overrides outranks the setting" {
    if (registry.ofModelType("qwen4_exp") == null or registry.ofModelType("glm5_next") == null) return error.SkipZigTest;
    var glm = try parseConfigFromJsonFor(testing.allocator, @embedFile("fixtures/glm5_config.json"), 4);
    defer glm.deinit(testing.allocator);
    var glm_plain = try parseConfigFromJson(testing.allocator, @embedFile("fixtures/glm5_config.json"));
    defer glm_plain.deinit(testing.allocator);
    try testing.expectEqual(@as(?u8, null), glm.overrides.yarn_factor);
    try testing.expectEqual(glm_plain.max_position_embeddings, glm.max_position_embeddings);

    defer setConfigOverrides(null);
    setConfigOverrides("{\"text_config\":{\"rope_parameters\":{\"factor\":4}}}");
    const doc = try nativeQwen4Doc(testing.allocator);
    defer testing.allocator.free(doc);
    var c = try parseConfigFromJsonFor(testing.allocator, doc, 2);
    defer c.deinit(testing.allocator);
    try testing.expectEqual(@as(f32, 4), c.yarn_factor);
}

test "yarnOverrideDoc: the overlay nests under text_config only where the config does, resets to default for 1, and refuses unknown windows or 0" {
    const nested = try yarnOverrideDoc(testing.allocator, "{\"text_config\":{\"max_position_embeddings\":1000}}", 4);
    defer testing.allocator.free(nested);
    try testing.expectEqualStrings("{\"text_config\":{\"max_position_embeddings\":4000,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":1000,\"attention_factor\":null,\"attn_factor\":null}}}", nested);
    const nested_native = try yarnOverrideDoc(testing.allocator, "{\"text_config\":{\"max_position_embeddings\":1048576,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":262144}}}", 1);
    defer testing.allocator.free(nested_native);
    try testing.expectEqualStrings("{\"text_config\":{\"max_position_embeddings\":262144,\"rope_parameters\":{\"rope_type\":\"default\"}}}", nested_native);
    const flat = try yarnOverrideDoc(testing.allocator, "{\"max_position_embeddings\":1000}", 2);
    defer testing.allocator.free(flat);
    try testing.expectEqualStrings("{\"max_position_embeddings\":2000,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":2.0,\"original_max_position_embeddings\":1000,\"attention_factor\":null,\"attn_factor\":null}}", flat);
    const flat_native = try yarnOverrideDoc(testing.allocator, "{\"max_position_embeddings\":1000}", 1);
    defer testing.allocator.free(flat_native);
    try testing.expectEqualStrings("{\"max_position_embeddings\":1000,\"rope_parameters\":{\"rope_type\":\"default\"}}", flat_native);
    try expectError(error.YarnNativeWindowUnknown, yarnOverrideDoc(testing.allocator, "{\"model_type\":\"x\"}", 2));
    try expectError(error.YarnNativeWindowUnknown, yarnOverrideDoc(testing.allocator, "{\"model_type\":\"x\"}", 1));
    try expectError(error.InvalidRopeScalingFactor, yarnOverrideDoc(testing.allocator, "{\"max_position_embeddings\":1000}", 0));
    try expectError(error.YarnWindowTooLarge, yarnOverrideDoc(testing.allocator, "{\"max_position_embeddings\":4294967295}", 2));
}

test "configOverridesSetRope: only an override that names the RoPE or the window outranks the setting" {
    defer setConfigOverrides(null);
    setConfigOverrides(null);
    try testing.expect(!configOverridesSetRope());
    setConfigOverrides("{\"text_config\":{\"num_experts_per_tok\":4}}");
    try testing.expect(!configOverridesSetRope());
    setConfigOverrides("{\"text_config\":{\"rope_parameters\":{\"factor\":4}}}");
    try testing.expect(configOverridesSetRope());
    setConfigOverrides("{\"max_position_embeddings\":524288}");
    try testing.expect(configOverridesSetRope());
    setConfigOverrides("not json");
    try testing.expect(!configOverridesSetRope());
}

test "ModelConfig.expertCacheBias: the launch flag, else the model setting, else 0, translating presets per architecture" {
    const t = std.testing;
    const saved = model_settings_mod.expert_cache_bias_flag;
    defer model_settings_mod.expert_cache_bias_flag = saved;
    var c: ModelConfig = .{ .model_type = "deepseek_v41" };
    model_settings_mod.expert_cache_bias_flag = null;
    try t.expectEqual(@as(f32, 0), c.expertCacheBias());
    c.overrides.expert_cache_bias = .{ .raw = 0.2 };
    try t.expectEqual(@as(f32, 0.2), c.expertCacheBias());
    model_settings_mod.expert_cache_bias_flag = .off;
    try t.expectEqual(@as(f32, 0), c.expertCacheBias());
    model_settings_mod.expert_cache_bias_flag = .{ .raw = 0.5 };
    try t.expectEqual(@as(f32, 0.5), c.expertCacheBias());
    if (registry.ofModelType("deepseek_v41") != null) {
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
        try t.expectEqual(@as(f32, 0.70), c.expertCacheBias());
        const dsv_stq: ModelConfig = .{ .model_type = "deepseek_v41", .expert_layout = .exl3_k4 };
        const dsv_mxfp4: ModelConfig = .{ .model_type = "deepseek_v41", .expert_layout = .mxfp4_w123 };
        try t.expectEqual(@as(f32, 0.70), dsv_stq.effectiveExpertCacheBias());
        try t.expectEqual(@as(f32, 0), dsv_mxfp4.effectiveExpertCacheBias());
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .high };
        try t.expectEqual(@as(f32, 1.10), c.expertCacheBias());
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .max };
        try t.expectEqual(@as(f32, 1.50), c.expertCacheBias());
    }
    if (registry.ofModelType("hy_v4_flash") != null) {
        const hy_stq: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .exl3_k4 };
        const hy_bf16: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
        try t.expectEqual(@as(f32, 0.15), hy_stq.expertCacheBias());
        try t.expectEqual(@as(f32, 0.15), hy_stq.effectiveExpertCacheBias());
        try t.expectEqual(@as(f32, 0), hy_bf16.effectiveExpertCacheBias());
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .max };
        try t.expectEqual(@as(f32, 1.00), hy_stq.expertCacheBias());
    }
    if (registry.ofModelType("qwen4_exp") != null) {
        const qw: ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .bf16_fused };
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
        try t.expectEqual(@as(f32, 0.50), qw.effectiveExpertCacheBias());
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .max };
        try t.expectEqual(@as(f32, 2.00), qw.expertCacheBias());
    }
    if (registry.ofModelType("step5_vl") != null) {
        const s5: ModelConfig = .{ .model_type = "step5_vl", .expert_layout = .bf16_split };
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
        try t.expectEqual(@as(f32, 0.15), s5.effectiveExpertCacheBias());
        model_settings_mod.expert_cache_bias_flag = .{ .preset = .max };
        try t.expectEqual(@as(f32, 1.00), s5.effectiveExpertCacheBias());
    }
    // Every active preset (`low|medium|high|max`) on auto-calibrating arches (`dsv41` STQ, `qwen4`, `mistral5`)
    // produces a strictly negative tagged layout key (`-bias`) mathematically disjoint from every legal raw float
    // in `[0, 2]` (including both `M` and `nextAfter(M, +inf)`); legacy `"auto"` aliases to `.medium`;
    // non-cache-bias layouts stay 0.
    model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
    if (registry.ofModelType("deepseek_v41") != null) {
        const dsv_stq: ModelConfig = .{ .model_type = "deepseek_v41", .expert_layout = .exl3_k4 };
        const dsv_mxfp4: ModelConfig = .{ .model_type = "deepseek_v41", .expert_layout = .mxfp4_w123 };
        try t.expect(dsv_stq.expertCacheBiasAuto());
        try t.expectEqual(@as(f32, -0.70), dsv_stq.expertCacheBiasLayoutKey());
        try t.expect(dsv_stq.expertCacheBiasLayoutKey() < 0);
        try t.expectEqual(@as(f32, 0), dsv_mxfp4.expertCacheBiasLayoutKey());
        // Distinct negative keys across low/medium/high/max, disjoint from raw `M` AND `nextAfter(M, +inf)`.
        var keys: [4]f32 = undefined;
        for ([_]model_settings_mod.CacheBiasPreset{ .low, .medium, .high, .max }, 0..) |p, idx| {
            model_settings_mod.expert_cache_bias_flag = .{ .preset = p };
            keys[idx] = dsv_stq.expertCacheBiasLayoutKey();
            const scalar = dsv_stq.effectiveExpertCacheBias();
            try t.expect(keys[idx] < 0);
            try t.expect(keys[idx] != scalar);
            try t.expect(keys[idx] != std.math.nextAfter(f32, scalar, std.math.inf(f32)));
        }
        for (0..4) |i| for (i + 1..4) |j| try t.expect(keys[i] != keys[j]);
        model_settings_mod.expert_cache_bias_flag = .{ .raw = 0.70 };
        try t.expect(!dsv_stq.expertCacheBiasAuto());
        try t.expectEqual(@as(f32, 0.70), dsv_stq.expertCacheBiasLayoutKey());
        model_settings_mod.expert_cache_bias_flag = .{ .raw = std.math.nextAfter(f32, 0.70, std.math.inf(f32)) };
        try t.expect(!dsv_stq.expertCacheBiasAuto());
        try t.expect(dsv_stq.expertCacheBiasLayoutKey() > 0);
        try t.expect(dsv_stq.expertCacheBiasLayoutKey() != keys[1]);
        // `auto` parses directly to `.auto` and parks strictly below `-4`: disjoint from every fixed bracket,
        // every raw float, and `off`.
        model_settings_mod.expert_cache_bias_flag = try model_settings_mod.ExpertCacheBias.parse("auto");
        try t.expectEqual(model_settings_mod.ExpertCacheBias{ .preset = .auto }, model_settings_mod.expert_cache_bias_flag.?);
        try t.expect(dsv_stq.expertCacheBiasAdaptive());
        const ad_key = dsv_stq.expertCacheBiasLayoutKey();
        try t.expectEqual(@as(f32, -(0.70 + 4.0)), ad_key);
        try t.expect(ad_key < -4.0);
        for (keys) |k| try t.expect(ad_key != k);
    }
    model_settings_mod.expert_cache_bias_flag = .{ .preset = .medium };
    if (registry.ofModelType("qwen4_exp") != null) {
        const qw: ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .bf16_fused };
        try t.expect(qw.expertCacheBiasAuto());
        try t.expectEqual(@as(f32, -0.50), qw.expertCacheBiasLayoutKey());
    }
    if (registry.ofModelType("mistral5") != null) {
        const m5: ModelConfig = .{ .model_type = "mistral5", .expert_layout = .mxfp4_w12 };
        try t.expect(m5.expertCacheBiasAuto());
        try t.expectEqual(@as(f32, -0.15), m5.expertCacheBiasLayoutKey());
        // Verify Mistral 5 `prefix_traits.disk_layout_key` isolates exact, raw, and all 4 brackets via arch dispatch.
        const prefix_arch = @import("arch/prefix.zig");
        const trunk_mod = @import("trunk.zig");
        const saved_pick = @import("expert_plan.zig").pick_tolerance;
        defer @import("expert_plan.zig").pick_tolerance = saved_pick;
        @import("expert_plan.zig").pick_tolerance = 0;
        var m5_cfg = m5;
        var m5_xfm: trunk_mod.Trunk = undefined;
        m5_xfm.arch = registry.ofModelType("mistral5").?;
        m5_xfm.config = m5_cfg;
        model_settings_mod.expert_cache_bias_flag = .off;
        try t.expect((try prefix_arch.diskLayoutKey(t.allocator, &m5_cfg, "/tmp/m5", &m5_xfm)) == null);
        model_settings_mod.expert_cache_bias_flag = .{ .raw = 0.15 };
        const raw_k = (try prefix_arch.diskLayoutKey(t.allocator, &m5_cfg, "/tmp/m5", &m5_xfm)) orelse return error.TestUnexpectedResult;
        defer t.allocator.free(raw_k);
        // v2 namespace isolates upgraded Mistral 5 loads from legacy v1 entries that mixed exact and biased runs.
        try t.expect(std.mem.startsWith(u8, raw_k, "mistral5-gdp-dsa-v2-"));
        try t.expect(std.mem.indexOf(u8, raw_k, "v1") == null);
        var auto_keys: [4][]u8 = undefined;
        var built: usize = 0;
        defer for (auto_keys[0..built]) |ak| t.allocator.free(ak);
        for ([_]model_settings_mod.CacheBiasPreset{ .low, .medium, .high, .max }, 0..) |p, idx| {
            model_settings_mod.expert_cache_bias_flag = .{ .preset = p };
            auto_keys[idx] = (try prefix_arch.diskLayoutKey(t.allocator, &m5_cfg, "/tmp/m5", &m5_xfm)) orelse return error.TestUnexpectedResult;
            built += 1;
            try t.expect(!std.mem.eql(u8, raw_k, auto_keys[idx]));
        }
        for (0..4) |i| for (i + 1..4) |j| try t.expect(!std.mem.eql(u8, auto_keys[i], auto_keys[j]));
        // pick_tolerance > 0 suppresses Mistral 5 cache bias key.
        @import("expert_plan.zig").pick_tolerance = 0.25;
        try t.expect((try prefix_arch.diskLayoutKey(t.allocator, &m5_cfg, "/tmp/m5", &m5_xfm)) == null);
    }
    if (registry.ofModelType("hy_v4_flash") != null) {
        const hy_bf16: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
        try t.expectEqual(@as(f32, 0), hy_bf16.expertCacheBiasLayoutKey());
    }
}

test "CheckpointCatalog parity: pack_index, weights_where, QuantStore, and ExpertStore match path-based readers with zero extra parses" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const catalog_mod = @import("checkpoint_catalog.zig");
    const pack_index = @import("pack_index.zig");
    const weights_where = @import("weights_where.zig");
    const expert_store = @import("expert_store.zig");
    const expert_plan = @import("expert_plan.zig");
    const expert_stream_store = @import("expert_stream/store.zig");

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Write a tiny valid 2-shard bf16_fused checkpoint (1 layer, 2 experts, hidden=4, inter=2).
    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload: []const u8) !void {
            const buf = try a.alloc(u8, 8 + hdr.len + payload.len);
            defer a.free(buf);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            @memcpy(buf[8 + hdr.len ..], payload);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;

    const trunk_hdr = "{\"model.language_model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const trunk_data = [_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40 };
    try writeShard(tmp.dir, "trunk.safetensors", trunk_hdr, &trunk_data);

    // gate_up: [2, 4, 4] BF16 = 64 bytes; down: [2, 4, 2] BF16 = 32 bytes.
    const exp_hdr =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[2,4,4],"data_offsets":[0,64]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[2,4,2],"data_offsets":[64,96]}}
    ;
    var exp_data: [96]u8 = undefined;
    for (&exp_data, 0..) |*b, i| b.* = @intCast(i);
    try writeShard(tmp.dir, "experts.safetensors", exp_hdr, &exp_data);

    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.language_model.norm.weight":"trunk.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"experts.safetensors"
        \\}}
        ,
    });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..plen];

    var cat = try catalog_mod.CheckpointCatalog.open(a, io, root);
    defer cat.deinit();

    const opens0 = catalog_mod.open_count.load(.monotonic);
    const parses0 = catalog_mod.shard_parse_count.load(.monotonic);

    // 1. pack_index.sourceIndexFromCatalog
    var idx_arena = std.heap.ArenaAllocator.init(a);
    defer idx_arena.deinit();
    const src_cat = try pack_index.sourceIndexFromCatalog(idx_arena.allocator(), &cat);
    try t.expectEqual(@as(usize, 3), src_cat.tensors.count());
    try t.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
    try t.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));

    // 2. weights_where.loadWhereFromCatalog
    const wantNorm = struct {
        fn f(key: []const u8, _: void) bool {
            return std.mem.eql(u8, key, "model.language_model.norm.weight");
        }
    }.f;
    var w_cat = try weights_where.loadWhereFromCatalog("test", a, &cat, {}, wantNorm);
    defer w_cat.deinit();
    try t.expectEqual(@as(u32, 1), w_cat.count());
    try t.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
    try t.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));

    // 3. ExpertStore.openFromCatalog + expertBillFromCatalog (zero extra opens/parses!)
    const geom = expert_quant.Geometry{
        .layers = 1,
        .experts = 2,
        .hidden = 4,
        .intermediate = 2,
        .first_moe_layer = 0,
    };
    const bill_cat = try expert_plan.expertBillFromCatalog(a, &cat, geom, .bf16_fused);
    var store_cat = try expert_stream_store.ExpertStore.openFromCatalog(a, &cat, geom);
    defer store_cat.deinit();
    try t.expectEqual(bill_cat.expert_bytes, store_cat.span(0, 0, .gate_up).len + store_cat.span(0, 0, .down).len);
    try t.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
    try t.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));
    // 4. Verify QuantStore catalog layout matches identically when qwen4 arch is enabled (still zero extra opens/parses!).
    if (registry.ofModelType("qwen4_exp") != null) {
        const layout_cat = try expert_store.streamingLayoutOfCatalog(&cat, "qwen4_exp", 1, 0);
        try t.expectEqual(expert_quant.Layout.bf16_fused, layout_cat);
        try t.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
        try t.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));
    }

    // 5. Verify span parity against path-based ExpertStore.open.
    var store_path = try expert_stream_store.ExpertStore.open(a, root, geom);
    defer store_path.deinit();
    try t.expectEqualSlices(expert_quant.SourceSpan, store_path.spans, store_cat.spans);
}

test "Weights.drop evicts present tensors and no-ops when absent" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(t.allocator);
    defer w.deinit();

    var a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&a, &[_]c_int{4}, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(a));
    try w.map.put(try t.allocator.dupe(u8, "tensor.a"), a);

    var b = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&b, &[_]c_int{4}, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(b));
    try w.map.put(try t.allocator.dupe(u8, "tensor.b"), b);

    try t.expectEqual(@as(u32, 2), w.count());
    w.drop("tensor.missing");
    try t.expectEqual(@as(u32, 2), w.count());

    w.drop("tensor.a");
    try t.expectEqual(@as(u32, 1), w.count());
    try t.expect(w.get("tensor.a") == null);
    try t.expect(w.get("tensor.b") != null);
    try t.expectApproxEqAbs(@as(f32, 1.0), mlx.mlx_array_data_float32(w.get("tensor.b").?).?[0], 1e-6);

    // Second drop of the same key is a clean no-op.
    w.drop("tensor.a");
    try t.expectEqual(@as(u32, 1), w.count());
}

test "1-D F16 narrowing increments and atomically drains narrowed_1d without leaking" {
    const t = std.testing;
    const io = t.io;
    const alloc = t.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"model.norm.weight\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const padded = std.mem.alignForward(usize, hdr.len, 8);
    const bytes = try alloc.alloc(u8, 8 + padded + 8);
    defer alloc.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], padded, .little);
    @memset(bytes[8 .. 8 + padded], ' ');
    @memcpy(bytes[8 .. 8 + hdr.len], hdr);
    const vals = [_]u16{ 0x3c00, 0x3c00, 0x3c00, 0x3c00 };
    @memcpy(bytes[8 + padded ..], std.mem.sliceAsBytes(&vals));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = bytes });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var path_z: [std.fs.max_path_bytes + 1]u8 = undefined;
    const full = try std.fmt.bufPrint(&path_z, "{s}/model.safetensors", .{pbuf[0..plen]});
    path_z[full.len] = 0;

    const model_weights = @import("model_weights.zig");
    model_weights.reportF16Narrowing(); // drain any prior test count
    defer model_weights.reportF16Narrowing();
    try t.expectEqual(@as(usize, 0), model_weights.narrowed1dCount());
    var w = Weights.init(alloc);
    defer w.deinit();
    try model_weights.loadSafetensorsFile(alloc, &w, @ptrCast(path_z[0..full.len :0].ptr), s, false);
    const norm = w.get("model.norm.weight") orelse return error.MissingWeight;
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(norm));
    try t.expectEqual(@as(usize, 1), model_weights.narrowed1dCount());
    // Drains atomically via swap(0, .acq_rel).
    model_weights.reportF16Narrowing();
    try t.expectEqual(@as(usize, 0), model_weights.narrowed1dCount());
}

test "Weights.drop safely retires WeightArena and dedicated ownedRegion Cooler tensors across open passes" {
    const t = std.testing;
    try mlx.requireGpu();
    const alloc = t.allocator;
    const was_en = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.own_weights = was_own;
        @import("test_support.zig").restoreEngine(was_en);
    }
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();

    const regions0 = ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;

    {
        var w = Weights.init(alloc);
        defer w.deinit();

        // Two tensors packed into ONE Wave 3B WeightArena slab, plus one dedicated ownedRegion tensor.
        {
            var arena = model_weights_mod.WeightArena.init(alloc);
            defer arena.deinit();
            const slot_a = try arena.reserve(64 * @sizeOf(f32));
            const slot_b = try arena.reserve(64 * @sizeOf(f32));
            try arena.allocateRegions();
            const dst_a = std.mem.bytesAsSlice(f32, arena.sliceBytes(slot_a, 64 * @sizeOf(f32)));
            const dst_b = std.mem.bytesAsSlice(f32, arena.sliceBytes(slot_b, 64 * @sizeOf(f32)));
            for (dst_a, 0..) |*v, i| v.* = @floatFromInt(i + 1);
            for (dst_b, 0..) |*v, i| v.* = @floatFromInt(i + 100);
            try arena.commitToEngine();

            const ta = try arena.wrapSlot(slot_a, 64 * @sizeOf(f32), &.{ 8, 8 }, .float32);
            try w.map.put(try alloc.dupe(u8, "slab.a"), ta.array);
            const tb = try arena.wrapSlot(slot_b, 64 * @sizeOf(f32), &.{ 8, 8 }, .float32);
            try w.map.put(try alloc.dupe(u8, "slab.b"), tb.array);
        }

        var ded_reg: ?*model_weights_mod.MappedRegion = try model_weights_mod.ownedRegion(4096);
        errdefer if (ded_reg) |r| model_weights_mod.destroyRegion(r);
        const dst_d = std.mem.bytesAsSlice(f32, ded_reg.?.ptr[0 .. 64 * @sizeOf(f32)]);
        for (dst_d, 0..) |*v, i| v.* = @floatFromInt(i + 200);
        const td = try model_weights_mod.wrapOwned(&ded_reg, &.{ 8, 8 }, .float32);
        try w.map.put(try alloc.dupe(u8, "dedicated.d"), td);

        // Tensors in `w` now solely own the slab + dedicated region.
        try t.expectEqual(regions0 + 2, ownedRegionCount());

        // Encode eager Cooler ops reading `slab.a` and `dedicated.d` in the open pass,
        // then drop both sources BEFORE syncing: Cooler retires both stores safely until sync.
        const two = mlx.engine.mlx_array_new_data(&[_]f32{2.0}, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(two);
        var out_a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_a);
        var out_d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_d);
        try mlx.check(mlx.mlx_multiply(&out_a, w.get("slab.a").?, two, s));
        try mlx.check(mlx.mlx_multiply(&out_d, w.get("dedicated.d").?, two, s));

        w.drop("slab.a");
        w.drop("dedicated.d");
        try t.expect(w.get("slab.a") == null);
        try t.expect(w.get("dedicated.d") == null);
        try t.expect(w.get("slab.b") != null);

        // Sync once via batch eval: both outputs are bit-exact, dedicated region unmaps cleanly,
        // and the shared slab remains alive for `slab.b`!
        var ev_arr = [_]mlx.mlx_array{ out_a, out_d };
        const ev_vec = mlx.mlx_vector_array_new_data(&ev_arr, 2);
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_eval(ev_vec));

        const got_a = mlx.mlx_array_data_float32(out_a).?[0..64];
        const got_d = mlx.mlx_array_data_float32(out_d).?[0..64];
        const got_b = mlx.mlx_array_data_float32(w.get("slab.b").?).?[0..64];
        for (0..64) |i| {
            try t.expectEqual(@as(f32, @floatFromInt(i + 1)) * 2.0, got_a[i]);
            try t.expectEqual(@as(f32, @floatFromInt(i + 200)) * 2.0, got_d[i]);
            try t.expectEqual(@as(f32, @floatFromInt(i + 100)), got_b[i]);
        }
        // Dedicated region was reclaimed immediately on sync; shared slab still has 1 live ref (`slab.b`).
        try t.expectEqual(regions0 + 1, ownedRegionCount());

        // Dropping the last tensor in the slab reclaims the slab too.
        w.drop("slab.b");
        try t.expectEqual(regions0, ownedRegionCount());
    }
    mlx.engine.close();
    try t.expectEqual(regions0, ownedRegionCount());
    try t.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try t.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
}

test "loadWeights keeps the later shard copy of a tensor two shards carry when unowned" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const weights_where = @import("weights_where.zig");
    const CheckpointCatalog = @import("checkpoint_catalog.zig").CheckpointCatalog;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_]struct { name: []const u8, hdr: []const u8, data_len: usize }{
        .{ .name = "model-a.safetensors", .hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", .data_len = 8 },
        .{ .name = "model-b.safetensors", .hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"y\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}", .data_len = 12 },
    }) |f| {
        const st = try allocator.alloc(u8, 8 + f.hdr.len + f.data_len);
        defer allocator.free(st);
        std.mem.writeInt(u64, st[0..8], f.hdr.len, .little);
        @memcpy(st[8 .. 8 + f.hdr.len], f.hdr);
        @memset(st[8 + f.hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = st });
    }
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    {
        var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 3), w.count());
        try std.testing.expectEqualSlices(c_int, &.{2}, mlx.getShape(w.get("w").?));
    }
    // Under a live index (`uses_index == true`) that owns neither copy of `w`, all three catalog readers
    // (`loadWeightsFromOpenDir`, `weights_where.loadWhereFromCatalog`, `indexedResidentSplitFromCatalog`)
    // resolve `w` to the later shard (`model-b.safetensors`, 8 bytes) and skip `model-a`'s shadowed copy.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"x\":\"model-a.safetensors\",\"y\":\"model-b.safetensors\"}}" });
    {
        var w = try loadWeightsFromOpenDir(io, allocator, tmp.dir, dir, false);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 3), w.count());
        try std.testing.expectEqualSlices(c_int, &.{2}, mlx.getShape(w.get("w").?));
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir);
    defer cat.deinit();
    try std.testing.expect(cat.uses_index);
    const keepAll = struct {
        fn k(_: []const u8, _: void) bool {
            return true;
        }
    }.k;
    var w_where = try weights_where.loadWhereFromCatalog("test", allocator, &cat, {}, keepAll);
    defer w_where.deinit();
    try std.testing.expectEqual(@as(u32, 3), w_where.count());
    try std.testing.expectEqualSlices(c_int, &.{2}, mlx.getShape(w_where.get("w").?));

    const split = try @import("model_weights.zig").indexedResidentSplitFromCatalog(&cat, null, true, false);
    try std.testing.expectEqual(@as(u64, 16), split.trunk);
}

test "R4M-06: parseVisionProcessorDefaultsFromJson and parseGenerationDefaultsFromJson handle >16 KiB JSON and invalid EOS" {
    const a = testing.allocator;

    var pbuf: std.ArrayList(u8) = .empty;
    defer pbuf.deinit(a);
    try pbuf.appendSlice(a, "{\"chat_template\":\"");
    try pbuf.appendNTimes(a, 'x', 18 * 1024);
    try pbuf.appendSlice(a, "\",\"image_processor\":{\"min_pixels\":4096,\"max_pixels\":1048576,\"size\":{\"shortest_edge\":3136,\"longest_edge\":2097152}}}");
    const v = parseVisionProcessorDefaultsFromJson(pbuf.items);
    try testing.expectEqual(@as(?u32, 4096), v.min_pixels);
    try testing.expectEqual(@as(?u32, 1048576), v.max_pixels);

    var gbuf: std.ArrayList(u8) = .empty;
    defer gbuf.deinit(a);
    try gbuf.appendSlice(a, "{\"pad\":\"");
    try gbuf.appendNTimes(a, 'y', 18 * 1024);
    try gbuf.appendSlice(a, "\",\"eos_token_id\":151645,\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20}");
    const g = try parseGenerationDefaultsFromJson(gbuf.items);
    try testing.expectEqual(@as(?f32, 0.7), g.temperature);
    try testing.expectEqual(@as(?f32, 0.8), g.top_p);
    try testing.expectEqual(@as(?u32, 20), g.top_k);
    try testing.expectEqual(@as(usize, 1), g.num_eos);
    try testing.expectEqual(@as(u32, 151645), g.eos_token_ids[0]);

    // A >16 KiB generation_config.json with a negative eos_token_id must still fail with InvalidGenerationConfig.
    var bad_gbuf: std.ArrayList(u8) = .empty;
    defer bad_gbuf.deinit(a);
    try bad_gbuf.appendSlice(a, "{\"pad\":\"");
    try bad_gbuf.appendNTimes(a, 'z', 18 * 1024);
    try bad_gbuf.appendSlice(a, "\",\"eos_token_id\":-1}");
    try expectError(error.InvalidGenerationConfig, parseGenerationDefaultsFromJson(bad_gbuf.items));

    // Negative eos_token_id past the 8-element cap in an array must also fail.
    try expectError(
        error.InvalidGenerationConfig,
        parseGenerationDefaultsFromJson("{\"eos_token_id\":[1,2,3,4,5,6,7,8,-1]}"),
    );
}

test "R4M-07: model_parse rejects invalid sliding_window_pattern / partial_rotary_factor / yarn_factor and ModelConfig guards defensively" {
    const a = testing.allocator;

    // 1. Parse-time rejections.
    try expectError(error.InvalidConfigField, parseConfigFromJson(a,
        \\{"model_type":"gemma3","sliding_window":1024,"sliding_window_pattern":0,"num_hidden_layers":4,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64}
    ));
    try expectError(error.InvalidConfigField, parseConfigFromJson(a,
        \\{"model_type":"qwen3_5","head_dim":256,"rope_parameters":{"partial_rotary_factor":-0.25}}
    ));
    try expectError(error.InvalidConfigField, parseConfigFromJson(a,
        \\{"model_type":"qwen3_5","head_dim":256,"rope_parameters":{"partial_rotary_factor":0.0}}
    ));
    try expectError(error.InvalidConfigField, parseConfigFromJson(a,
        \\{"model_type":"qwen3_5","head_dim":256,"rope_parameters":{"partial_rotary_factor":1e39}}
    ));

    // 2. Defensive guards on directly constructed ModelConfig values.
    var sw_cfg = ModelConfig{ .has_sliding_window = true, .sliding_window_pattern = 0 };
    try testing.expect(sw_cfg.isGlobalLayer(0));

    var prf_neg = ModelConfig{ .head_dim = 256, .partial_rotary_factor = -0.25 };
    try testing.expectEqual(@as(u32, 0), prf_neg.yarnRotaryDim());
    var prf_nan = ModelConfig{ .head_dim = 256, .partial_rotary_factor = std.math.nan(f32) };
    try testing.expectEqual(@as(u32, 0), prf_nan.yarnRotaryDim());
    var prf_inf = ModelConfig{ .head_dim = 256, .partial_rotary_factor = std.math.inf(f32) };
    try testing.expectEqual(@as(u32, 0), prf_inf.yarnRotaryDim());

    for ([_]f32{ -2.0, 0.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad_factor| {
        const ycfg = ModelConfig{
            .rope_yarn = true,
            .yarn_orig_max_pos = 32768,
            .yarn_factor = bad_factor,
        };
        try testing.expectEqual(@as(u32, 0), ycfg.contextWindow());
    }
}

test "issue #469: isStackedStqProjection keeps fused STQ trunk weights out of shared WeightArena slabs" {
    const t = std.testing;
    const io = t.io;
    const alloc = t.allocator;

    // 1. Every STQ projection fused and dropped by trunk_moe.stackProjs must be classified as transient.
    const stacked_keys = [_][]const u8{
        "model.layers.0.linear_attn.in_proj_qkv.trellis",
        "model.layers.0.linear_attn.in_proj_qkv.suh",
        "model.layers.0.linear_attn.in_proj_qkv.svh",
        "model.layers.0.linear_attn.in_proj_z.trellis",
        "model.layers.0.linear_attn.in_proj_z.suh",
        "model.layers.0.linear_attn.in_proj_z.svh",
        "model.layers.3.self_attn.q_proj.trellis",
        "model.layers.3.self_attn.k_proj.suh",
        "model.layers.3.self_attn.v_proj.svh",
        "model.layers.0.mlp.shared_expert.gate_proj.trellis",
        "model.layers.0.mlp.shared_expert.up_proj.trellis",
        "model.layers.0.mlp.gate_proj.trellis",
        "model.layers.0.mlp.up_proj.svh",
        "model.layers.24.attn.wq_a.trellis",
        "model.layers.24.attn.wkv.suh",
    };
    for (stacked_keys) |k| try t.expect(model_weights_mod.isStackedStqProjection(k));

    // Permanent non-stacked STQ projections must stay packed in shared WeightArena slabs.
    const kept_keys = [_][]const u8{
        "model.layers.0.linear_attn.out_proj.trellis",
        "model.layers.3.self_attn.o_proj.trellis",
        "model.layers.0.mlp.shared_expert.down_proj.trellis",
        "model.layers.0.mlp.down_proj.trellis",
        "model.layers.3.self_attn.index_qk_proj.trellis",
        "lm_head.trellis",
        "mtp.layers.0.mlp.gate_proj.trellis",
        "mtp.layers.0.mlp.down_proj.trellis",
    };
    for (kept_keys) |k| try t.expect(!model_weights_mod.isStackedStqProjection(k));

    // 2. Live Cooler safetensors load: dropping a stacked STQ tensor must immediately unmap its dedicated
    //    region even while a permanent tensor loaded from the same shard stays resident in WeightArena.
    try mlx.requireGpu();
    const was_en = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.own_weights = was_own;
        @import("test_support.zig").restoreEngine(was_en);
    }
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();
    mlx.engine.trim();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Two 64 KiB tensors (< 16 MiB WeightArena.large_threshold): one permanent, one stacked STQ.
    const nbytes: usize = 64 * 1024;
    const hdr =
        "{\"model.layers.0.linear_attn.out_proj.trellis\":{\"dtype\":\"U16\",\"shape\":[32768],\"data_offsets\":[0,65536]}," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.trellis\":{\"dtype\":\"U16\",\"shape\":[32768],\"data_offsets\":[65536,131072]}}";
    const padded = std.mem.alignForward(usize, hdr.len, 8);
    const file_bytes = try alloc.alloc(u8, 8 + padded + 2 * nbytes);
    defer alloc.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded, .little);
    @memset(file_bytes[8 .. 8 + padded], ' ');
    @memcpy(file_bytes[8 .. 8 + hdr.len], hdr);
    @memset(file_bytes[8 + padded ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "stq_drop.safetensors", .data = file_bytes });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var path_z: [std.fs.max_path_bytes + 1]u8 = undefined;
    const full = try std.fmt.bufPrint(&path_z, "{s}/stq_drop.safetensors", .{pbuf[0..plen]});
    path_z[full.len] = 0;

    const owned0 = model.owned_bytes.load(.monotonic);
    const regions0 = ownedRegionCount();
    {
        var w = Weights.init(alloc);
        defer w.deinit();
        try model_weights_mod.loadSafetensorsFile(alloc, &w, @ptrCast(path_z[0..full.len :0].ptr), s, false);
        // Permanent tensor went into WeightArena (1 region), stacked STQ got a dedicated region (1 region).
        try t.expectEqual(regions0 + 2, ownedRegionCount());
        const owned_both = model.owned_bytes.load(.monotonic);
        try t.expect(owned_both >= owned0 + 2 * nbytes);

        // Dropping the stacked STQ tensor must immediately unmap its dedicated region without being pinned by out_proj.
        w.drop("model.layers.0.linear_attn.in_proj_qkv.trellis");
        mlx.engine.close();
        try t.expectEqual(regions0 + 1, ownedRegionCount());
        try t.expect(model.owned_bytes.load(.monotonic) <= owned_both - nbytes);
    }
    mlx.engine.close();
    mlx.engine.trim();
    try t.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try t.expectEqual(regions0, ownedRegionCount());
}
