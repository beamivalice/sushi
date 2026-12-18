const std = @import("std");
const store = @import("mistral5_store.zig");
const schema = @import("mistral5_weights.zig");
const fixtures = @import("mistral5_fixtures.zig");
const testing = std.testing;
const Config = @import("mistral5_config.zig").Config;
const ModelConfig = @import("../model.zig").ModelConfig;
const model_weights = @import("../model_weights.zig");
const Weights = model_weights.Weights;
const ResidentSplit = model_weights.ResidentSplit;
const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;
const ModelWeights = schema.ModelWeights;
const Allocator = std.mem.Allocator;

pub const Resident = struct {
    storage: Weights,
    model: ModelWeights,

    pub fn deinit(self: *Resident) void {
        self.model.deinit(self.storage.allocator);
        self.storage.deinit();
        self.* = undefined;
    }
};

fn open(io: std.Io, allocator: Allocator, model_dir: []const u8) !store.Source {
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    return store.Source.open(io, allocator, dir);
}

pub fn loadOpt(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const Config, load_vision: bool) !Resident {
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    var plan = try store.Plan.init(&src, config, load_vision);
    var storage = try plan.load(allocator);
    errdefer storage.deinit();
    return .{ .storage = storage, .model = try ModelWeights.init(allocator, config, &storage, src.has_vision and load_vision) };
}

pub fn load(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const Config) !Resident {
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    const with_vision = config.vision != null and src.has_vision;
    var plan = try store.Plan.init(&src, config, with_vision);
    var storage = try plan.load(allocator);
    errdefer storage.deinit();
    return .{ .storage = storage, .model = try ModelWeights.init(allocator, config, &storage, with_vision) };
}

/// True when this load streams trunk routed experts from SSD rather than keeping all 512 resident.
pub fn isStreamingActive(config: *const ModelConfig) bool {
    if (config.mistral5) |c| if (weight_bill.isPair1(&c)) return false;
    return config.expert_streaming and !config.expert_resident;
}

fn selected(config: *const ModelConfig, mtp_on: bool) !Config {
    var c = config.mistral5 orelse return error.Mistral5ConfigMissing;
    if (!mtp_on) c.mtp = null;
    return c;
}

pub fn weights(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?Weights {
    const c = try selected(config, config.stream_mtp_head);
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    var plan = try store.Plan.initWithOptions(&src, &c, load_vision, isStreamingActive(config));
    return try plan.load(allocator);
}

pub fn residentLoadBytes(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    const c = try selected(config, mtp_on);
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    const plan = try store.Plan.initWithOptions(&src, &c, load_vision, isStreamingActive(config));
    return (try plan.residentBytes()) +| weight_bill.draftTableBytes(&c);
}

const weight_bill = @import("mistral5_bill.zig");

/// Pure header-only `(trunk, mtp, vision)` resident weight split over `catalog` for `memory-bill` and streaming plans.
pub fn catalogResidentSplit(
    _: Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    streamed: bool,
    want_vision: bool,
    mtp_on: bool,
    _: bool,
) !?ResidentSplit {
    const c = config.mistral5 orelse return null;
    var trunk: u64 = 0;
    var mtp: u64 = 0;
    var vision: u64 = 0;
    for (catalog.tensors) |*entry| {
        if (catalog.get(entry.name) != entry) continue;
        const k = entry.name;
        if (store.isVisionKey(k)) {
            if (want_vision) vision +|= entry.nbytes;
            continue;
        }
        if (std.mem.startsWith(u8, k, "mtp_")) {
            if (mtp_on) mtp +|= weight_bill.heldTensorBytes(catalog, entry, &c);
            continue;
        }
        if (streamed and !weight_bill.isPair1(&c) and store.isTrunkExpertKey(k)) continue;
        trunk +|= weight_bill.heldTensorBytes(catalog, entry, &c);
    }
    return .{
        .trunk = trunk,
        .mtp = mtp +| if (mtp != 0) weight_bill.draftTableBytes(&c) else 0,
        .vision = vision,
    };
}

pub fn streamedSplit(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig) !?ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return catalogResidentSplit(allocator, cat, config, true, true, true, true);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return catalogResidentSplit(allocator, &cat, config, true, true, true, true);
}

const ManifestCollector = struct {
    arena: Allocator,
    keys: std.StringHashMapUnmanaged(void) = .empty,
    qscales: usize = 0,
    experts: usize = 0,
    vision: usize = 0,

    pub fn get(self: *ManifestCollector, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !@import("../tensor/api.zig").Arr {
        if (kind == .experts) {
            const count: usize = @intCast(shape[0]);
            const tail = suffix["experts.".len..];
            for (0..count) |id| {
                const name = try std.fmt.allocPrint(self.arena, "{s}experts.{d}.{s}", .{ prefix, id, tail });
                const gop = try self.keys.getOrPut(self.arena, name);
                if (gop.found_existing) return error.DuplicateWeight;
                self.experts += 1;
            }
            return @import("../tensor/api.zig").none;
        }
        const name = try std.mem.concat(self.arena, u8, &.{ prefix, suffix });
        const gop = try self.keys.getOrPut(self.arena, name);
        if (gop.found_existing) return error.DuplicateWeight;
        if (kind == .scale) self.qscales += 1;
        if (store.isVisionKey(name)) self.vision += 1;
        return @import("../tensor/api.zig").none;
    }
};

fn collectManifest(a: Allocator, c: *const Config, with_vision: bool) !ManifestCollector {
    var col = ManifestCollector{ .arena = a };
    var mw = try schema.describe(a, c, &col, with_vision);
    mw.deinit(a);
    if (with_vision) try schema.describeVision(c, &col);
    return col;
}

fn verifyRealIndexIfPresent(a: Allocator, dir_path: []const u8, c: *const Config, expected_total: usize) !void {
    const io = testing.io;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied => return,
        else => return err,
    };
    defer dir.close(io);
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    const aa = tmp.allocator();
    const raw = dir.readFileAlloc(io, store.index_name, aa, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied => return,
        else => return err,
    };
    const root = try std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{});
    const map = root.object.get("weight_map").?.object;
    const col = try collectManifest(aa, c, true);
    try testing.expectEqual(expected_total, map.count());
    try testing.expectEqual(expected_total, col.keys.count());
    for (map.keys()) |key| {
        try testing.expect(col.keys.contains(key));
    }
}

test "mistral5 consolidated shards stack MXFP4 by numeric expert id" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const index =
        \\{"weight_map":{"layers.5.experts.1.w1.weight":"a.safetensors","layers.5.experts.0.w1.weight":"b.safetensors","pre_mm_projector_norm.weight":"a.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = store.index_name, .data = index });
    const a =
        \\{"layers.5.experts.1.w1.weight":{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]},"pre_mm_projector_norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}
    ;
    const b =
        \\{"layers.5.experts.0.w1.weight":{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]}}
    ;
    inline for (.{ a, b }, .{ "a.safetensors", "b.safetensors" }, .{ "\x80\x7f\x00\x00", "\xab\xcd" }) |header, name, data| {
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, header.len, .little);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &(len ++ header.* ++ data.*) });
    }
    var src = try store.Source.open(io, testing.allocator, tmp.dir);
    defer src.deinit();
    try testing.expect(src.has_vision);
    try testing.expect(src.entries.contains("pre_mm_projector_norm.weight"));
    var dst: [4]u8 = undefined;
    var ops: [2]store.ReadOp = undefined;
    try testing.expectError(error.InvalidWeightShape, src.stack("layers.5.", "w1.weight", &.{ 2, 2, 1 }));
    try testing.expectError(error.MissingWeight, src.stack("layers.5.", "w1.weight", &.{ 3, 1, 2 }));
    const parts = try src.stack("layers.5.", "w1.weight", &.{ 2, 1, 2 });
    store.enqueue(parts, &dst, &ops);
    try store.readBatch(testing.allocator, &ops);
    try testing.expectEqualSlices(u8, &.{ 0xab, 0xcd, 0x80, 0x7f }, &dst);
}

test "mistral5 MXFP8 block-32 scale conversion, rounding, zeros, subnormals, and BF16 dequant" {
    try testing.expectError(error.InvalidScale, store.exponent(1.5));
    try testing.expectError(error.InvalidScale, store.exponent(0));
    const scales = [_]u8{ try store.exponent(0.5), try store.exponent(2) };
    var input: [64]u16 = @splat(0x3f80);
    input[0] = 0xbf88;
    input[1] = 0x3f98;
    input[2] = 0x3a80;
    input[63] = 0x4480;
    var codes: [64]u8 = undefined;
    try store.quantize(&input, &scales, &codes);
    try testing.expectEqualSlices(u8, &.{ 0xc0, 0x42, 1 }, codes[0..3]);
    try testing.expectEqual(0x40, codes[31]);
    try testing.expectEqual(0x30, codes[32]);
    try testing.expectEqual(0x7e, codes[63]);
    var output: [64]u16 = undefined;
    try store.dequantize(&codes, &scales, &output);
    input[0] = 0xbf80;
    input[1] = 0x3fa0;
    input[2] = 0x3a80;
    input[63] = 0x4460;
    try testing.expectEqualSlices(u16, &input, &output);

    // Exact zeros and BF16 subnormals at tiny E8M0 scale (s = 1 -> 2^-126).
    var tiny_in: [32]u16 = @splat(0x0000);
    tiny_in[1] = 0x8000; // -0.0
    tiny_in[2] = 0x0001; // 2^-133 -> / 2^-126 = 2^-7 = 4/512 -> code 4
    tiny_in[3] = 0x0002; // 2^-132 -> / 2^-126 = 2^-6 -> code 8
    tiny_in[4] = 0x0040; // 2^-127 -> / 2^-126 = 0.5 -> code 48
    var tiny_codes: [32]u8 = undefined;
    try store.quantize(&tiny_in, &.{1}, &tiny_codes);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x80, 4, 8, 48 }, tiny_codes[0..5]);
}

test "mistral5 Nano-95B and Flash-422B manifests match exact tensor counts and checkpoint indices" {
    var tmp = std.heap.ArenaAllocator.init(testing.allocator);
    defer tmp.deinit();
    const aa = tmp.allocator();

    const nano = try Config.parseParamsJson(aa, fixtures.config);
    const nano_col = try collectManifest(aa, &nano, true);
    try testing.expectEqual(60861, nano_col.keys.count());
    try testing.expectEqual(112, nano_col.qscales);
    try testing.expectEqual(276, nano_col.vision);
    try testing.expect(nano_col.keys.contains("mtp_layers.0.shortcut_moe_pre_norm.weight"));
    try testing.expect(nano_col.keys.contains("mtp_linear.qscale_weight"));

    const nano_text = try collectManifest(aa, &nano, false);
    try testing.expectEqual(60585, nano_text.keys.count());
    try testing.expectEqual(0, nano_text.vision);

    const flash = try Config.parseParamsJson(aa, fixtures.flash_config);
    const flash_col = try collectManifest(aa, &flash, true);
    try testing.expectEqual(77432, flash_col.keys.count());
    try testing.expectEqual(0, flash_col.qscales);
    try testing.expectEqual(276, flash_col.vision);
    try testing.expect(!flash_col.keys.contains("mtp_layers.0.shortcut_moe_pre_norm.weight"));
    try testing.expect(!flash_col.keys.contains("mtp_linear.qscale_weight"));
    try testing.expect(flash_col.keys.contains("layers.5.shortcut_moe_pre_norm.weight"));

    const flash_text = try collectManifest(aa, &flash, false);
    try testing.expectEqual(77156, flash_text.keys.count());
    try testing.expectEqual(0, flash_text.vision);

    if (std.c.getenv("SUSHI_MISTRAL5_NANO_REF_DIR")) |p| {
        try verifyRealIndexIfPresent(testing.allocator, std.mem.span(p), &nano, 60861);
    }
    if (std.c.getenv("SUSHI_MISTRAL5_FLASH_REF_DIR")) |p| {
        try verifyRealIndexIfPresent(testing.allocator, std.mem.span(p), &flash, 77432);
    }
}

test "mistral5 Plan prices raw and converted lossless trunks with vision and MTP" {
    const a = testing.allocator;
    const io = testing.io;
    // Build a minimal valid Mistral 5 config (dim=128, 2 blocks: M- and *E, 2 experts, 1 vision layer).
    const tiny_bf16_json =
        \\{
        \\"dim": 128, "n_layers": 4, "head_dim": 32, "hidden_dim": 64,
        \\"n_heads": 1, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 64,
        \\"max_position_embeddings": 128, "nope": "nope",
        \\"dsa": {"topk": 16, "n_heads": 1, "head_dim": 32, "norm_eps": 1e-6, "sharing": "off,off,full,off", "fp8_indexer": true, "fp8_kv_cache": true},
        \\"moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 32, "num_shared_experts": 1, "expert_latent_dim": 160, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "logit"},
        \\"vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 1, "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 8, "num_channels": 3, "max_image_size": 28, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true},
        \\"mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "dsa": {"topk": 16, "n_heads": 1, "head_dim": 32, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}},
        \\"hybrid_layer_pattern": "M-*E", "layer_naming_convention": "megatron",
        \\"ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        \\"gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 32, "v_head_dim": 32, "conv_kernel_size": 4, "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 1},
        \\"residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\}
    ;
    const c_bf16 = try Config.parseParamsJson(a, tiny_bf16_json);
    try testing.expect(!c_bf16.fp8_trunk);
    try testing.expect(!c_bf16.mtp.?.shortcut_moe);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var w = TestWriter{ .aa = aa };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const shard = try w.makeShard(tmp.dir, &c_bf16, true);
    const payload = shard[8 + w.hdr.items.len ..];
    @memcpy(payload[w.readout..][0..6], std.mem.asBytes(&[_]u16{ 0x3f80, 0xc000, 0x3f00 }));
    for (w.conv, 0..) |start, i| payload[start] = @intCast(i + 1);
    for (w.live.items) |span| @memset(payload[span[0]..span[1]], 0x11);
    // Five scales per row force byte padding in mode 2. The outlier is an escape.
    for (w.frame.items) |start| {
        for (0..32) |row| @memset(payload[start + row * 5 ..][0..5], @intCast(100 + row));
        payload[start + 9] = 150;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = shard });

    var src = try store.Source.open(io, a, tmp.dir);
    defer src.deinit();
    try testing.expect(src.has_vision);

    const plan_no_vis = try store.Plan.init(&src, &c_bf16, false);
    const plan_vis = try store.Plan.init(&src, &c_bf16, true);
    try testing.expectEqual(plan_no_vis.outputs.items.len + 15, plan_vis.outputs.items.len);
    const bytes_no_vis = try plan_no_vis.residentBytes();
    const bytes_vis = try plan_vis.residentBytes();
    try testing.expect(bytes_vis >= bytes_no_vis);

    var c_no_mtp = c_bf16;
    c_no_mtp.mtp = null;
    const plan_no_mtp = try store.Plan.init(&src, &c_no_mtp, false);
    try testing.expect(plan_no_mtp.outputs.items.len < plan_no_vis.outputs.items.len);

    const packer = @import("../encoder/mistral5_lossless_pack.zig");
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = tiny_bf16_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    for ([_]packer.DenseCodec{ .fast6_g1, .fast8 }) |codec| {
        var dest = testing.tmpDir(.{});
        defer dest.cleanup();
        const stats = try packer.convert(a, io, tmp.dir, dest.dir, .{ .trunk_codec = codec, .output_codec = if (codec == .fast8) .bf16 else .fast8, .workers = 1 });
        for (stats.scale_modes) |count| try testing.expect(count > 0);
        const params = try dest.dir.readFileAlloc(io, "params.json", aa, .limited(1 << 20));
        const config = try Config.parseParamsJson(a, params);
        var converted = try store.Source.open(io, a, dest.dir);
        defer converted.deinit();
        var plan = try store.Plan.init(&converted, &config, true);
        try testing.expectEqual(converted.entries.count(), plan.consumed);
        var storage = @import("../model_weights.zig").WeightArena.init(a);
        defer storage.deinit();
        try plan.fill(a, &storage);
        var mapped: usize = 0;
        for (storage.slabs.items) |slab| mapped += slab.region.?.len;
        try testing.expectEqual(mapped, try plan.residentBytes());
        var data: std.StringHashMapUnmanaged([]align(4) const u8) = .empty;
        for (plan.outputs.items) |out| {
            try testing.expect(out.size > 0);
            try data.putNoClobber(aa, out.name, @alignCast(storage.sliceBytes(out.slot, out.size)));
        }
        try testing.expectEqualSlices(f32, &.{ 1, -2, 0.5 }, std.mem.bytesAsSlice(f32, data.get("wide_residual_readout.read_logit").?));
        const conv = data.get("layers.0.attention.conv").?;
        for (0..3) |i| try testing.expectEqual(i + 1, conv[i * 32 * 4 * 2]);
        const prefix = "layers.2.experts.";
        try testing.expectEqualSlices(u32, &.{ 32, 32 }, std.mem.bytesAsSlice(u32, data.get(prefix ++ "expert_h").?));
        try testing.expectEqualSlices(u32, &.{ 0, 160 }, std.mem.bytesAsSlice(u32, data.get(prefix ++ "w1_offs16").?));
        const one = data.get(prefix ++ "w1_data").?;
        try testing.expect(std.mem.allEqual(u8, one[0..2560], 0));
        try testing.expect(std.mem.allEqual(u8, one[2560..], 0x11));
        try testing.expectEqualSlices(u8, &.{ 0, 2 }, data.get(prefix ++ "ws1.scale_mode").?);
        try testing.expectEqualSlices(u8, &.{ 0, 1 }, data.get(prefix ++ "ws2.scale_mode").?);
        try testing.expectEqualSlices(u32, &.{ 0, 0, 1 }, std.mem.bytesAsSlice(u32, data.get(prefix ++ "ws1.esc_off").?));
        try testing.expectEqualSlices(u32, &.{9}, std.mem.bytesAsSlice(u32, data.get(prefix ++ "ws1.esc_idx").?));
        try testing.expectEqualSlices(u8, &.{150}, data.get(prefix ++ "ws1.esc_val").?);

        // Verify compacted ragged checkpoint integrates with CheckpointCatalog, expert_store,
        // expert_plan, catalogResidentSplit, and skip_trunk_experts Plan!
        var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
        const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
        const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
        const dest_path = try std.fmt.allocPrint(aa, "{s}/.zig-cache/tmp/{s}", .{ cwd, dest.sub_path });
        var dest_cat = try CheckpointCatalog.open(a, io, dest_path);
        defer dest_cat.deinit();

        var mcfg = ModelConfig{
            .model_type = "mistral5",
            .mistral5 = config,
            .num_hidden_layers = config.n_blocks,
            .num_experts = config.moe.num_experts,
            .num_experts_per_tok = config.moe.top_k,
            .moe_intermediate_size = config.moe.expert_hidden_dim,
            .expert_hidden = config.moe.latent_dim,
            .moe_layer_count = config.num_moe_blocks,
            .first_k_dense_replace = 1,
            .last_moe_layer_excl = 2,
        };
        const expert_store = @import("../expert_store.zig");
        const expert_plan = @import("../expert_plan.zig");
        const geom = mcfg.expertGeometry();
        try testing.expectEqual(@as(u16, 1), expert_store.moeLayerCount(geom));
        const ragged_layout = try expert_store.streamingLayoutOfCatalogRange(&dest_cat, mcfg.model_type, geom.layers, geom.first_moe_layer, geom.last_moe_layer_excl);
        try testing.expectEqual(expert_store.Layout.mxfp4_w12_ragged, ragged_layout);
        const ragged_bill = try expert_plan.expertBillFromCatalog(a, &dest_cat, geom, ragged_layout);
        try testing.expect(ragged_bill.expert_bytes > 0);
        try testing.expect(ragged_bill.shape.all_bytes > 0);
        try testing.expectEqual(@as(u16, 0), ragged_bill.shape.union_sets);

        // Streamed resident split excludes trunk experts while keeping MTP when on and dropping MTP when off.
        const split_res = (try catalogResidentSplit(a, &dest_cat, &mcfg, false, true, true, true)).?;
        const split_str_mtp = (try catalogResidentSplit(a, &dest_cat, &mcfg, true, true, true, true)).?;
        const split_str_nomtp = (try catalogResidentSplit(a, &dest_cat, &mcfg, true, false, false, true)).?;
        var expert_payload: u64 = 0;
        for (plan.outputs.items) |out| {
            if (store.isTrunkExpertKey(out.name)) expert_payload += out.size;
        }
        try testing.expectEqual(expert_payload, ragged_bill.shape.all_bytes);
        try testing.expectEqual(expert_payload, split_res.trunk - split_str_mtp.trunk);
        try testing.expect(split_str_mtp.mtp > 0);
        try testing.expect(split_str_mtp.vision > 0);
        try testing.expectEqual(@as(u64, 0), split_str_nomtp.mtp);
        try testing.expectEqual(@as(u64, 0), split_str_nomtp.vision);

        // Plan with skip_trunk_experts skips trunk experts while preserving MTP experts when on.
        const plan_str = try store.Plan.initWithOptions(&converted, &config, false, true);
        try testing.expectEqual(converted.entries.count(), plan_str.consumed);
        try testing.expect(plan_str.outputs.items.len < plan.outputs.items.len);
        try testing.expect(try plan_str.residentBytes() <= try plan.residentBytes());
        var has_trunk_exp = false;
        var has_mtp_exp = false;
        for (plan_str.outputs.items) |out| {
            if (std.mem.startsWith(u8, out.name, "layers.2.experts.")) has_trunk_exp = true;
            if (std.mem.startsWith(u8, out.name, "mtp_layers.0.experts.")) has_mtp_exp = true;
        }
        try testing.expect(!has_trunk_exp);
        try testing.expect(has_mtp_exp);

        // Verify automatic streaming vs resident decision via streaming_budget.planFromGeometry.
        const sbudget = @import("../billing/budget.zig");
        const sgeom = sbudget.StreamingGeometry{
            .layout = ragged_layout,
            .raw_split = split_str_mtp,
            .bill = ragged_bill,
        };
        mcfg.stream_mtp_head = true;
        const generous = try sbudget.planFromGeometry(&sgeom, &mcfg, 64 << 30, true, 0, true);
        try testing.expect(generous.resolved.ledger != null);
        try testing.expect(generous.resolved.ledger.?.resident);
    }

    // Verify uncut dense MXFP4 checkpoint catalog detection, billing, and auto-streaming decision!
    var dense_cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dense_cwd_ptr = std.c.getcwd(&dense_cwd_buf, dense_cwd_buf.len) orelse return error.NoCwd;
    const dense_cwd = std.mem.span(@as([*:0]const u8, @ptrCast(dense_cwd_ptr)));
    const dense_path = try std.fmt.allocPrint(aa, "{s}/.zig-cache/tmp/{s}", .{ dense_cwd, tmp.sub_path });
    var dense_cat = try CheckpointCatalog.open(a, io, dense_path);
    defer dense_cat.deinit();
    var dense_cfg = ModelConfig{
        .model_type = "mistral5",
        .mistral5 = c_bf16,
        .num_hidden_layers = c_bf16.n_blocks,
        .num_experts = c_bf16.moe.num_experts,
        .num_experts_per_tok = c_bf16.moe.top_k,
        .moe_intermediate_size = c_bf16.moe.expert_hidden_dim,
        .expert_hidden = c_bf16.moe.latent_dim,
        .moe_layer_count = c_bf16.num_moe_blocks,
        .first_k_dense_replace = 1,
        .last_moe_layer_excl = 2,
    };
    const expert_store = @import("../expert_store.zig");
    const expert_plan = @import("../expert_plan.zig");
    const arch_cfg = @import("../arch/config.zig");
    const dgeom = dense_cfg.expertGeometry();
    const dense_layout = try expert_store.streamingLayoutOfCatalogRange(&dense_cat, dense_cfg.model_type, dgeom.layers, dgeom.first_moe_layer, dgeom.last_moe_layer_excl);
    try testing.expectEqual(expert_store.Layout.mxfp4_w12, dense_layout);
    try testing.expect(arch_cfg.fact(&dense_cfg, "streams_experts"));
    try testing.expect(arch_cfg.streamedMtpHead(&dense_cfg, .mxfp4_w12));
    try testing.expect(arch_cfg.streamedMtpHead(&dense_cfg, .mxfp4_w12_ragged));
    const dense_bill = try expert_plan.expertBillFromCatalog(a, &dense_cat, dgeom, dense_layout);
    try testing.expect(dense_bill.expert_bytes > 0);
    try testing.expectEqual(dense_bill.expert_bytes * c_bf16.moe.num_experts, dense_bill.shape.all_bytes);

    // Dense skip_trunk_experts with --no-mtp drops both trunk experts and mtp_*, keeping dense trunk only.
    const dense_str_nomtp = try store.Plan.initWithOptions(&src, &c_no_mtp, false, true);
    try testing.expectEqual(src.entries.count(), dense_str_nomtp.consumed);
    try testing.expectEqual(plan_no_mtp.outputs.items.len - 4, dense_str_nomtp.outputs.items.len);
    var dense_str_bytes: usize = 0;
    for (dense_str_nomtp.outputs.items) |out| dense_str_bytes += out.size;
    var dense_res_bytes: usize = 0;
    for (plan_no_mtp.outputs.items) |out| dense_res_bytes += out.size;
    try testing.expect(dense_str_bytes < dense_res_bytes);

    // Host test for streaming budget engagement on realistic Flash-422B geometry (non-contiguous 30 MoE blocks in 50 layers):
    // Resident Flash ~191 GB fits on 256 GB, streams on 128 GB!
    {
        const flash_c = try Config.parseParamsJson(aa, fixtures.flash_config);
        var flash_cfg = ModelConfig{
            .model_type = "mistral5",
            .mistral5 = flash_c,
            .num_hidden_layers = flash_c.n_blocks,
            .num_experts = flash_c.moe.num_experts,
            .num_experts_per_tok = flash_c.moe.top_k,
            .moe_intermediate_size = flash_c.moe.expert_hidden_dim,
            .expert_hidden = flash_c.moe.latent_dim,
            .moe_layer_count = flash_c.num_moe_blocks,
            .first_k_dense_replace = 3,
            .last_moe_layer_excl = 50,
            .stream_mtp_head = false,
        };
        const fg = flash_cfg.expertGeometry();
        try testing.expectEqual(@as(u16, 36), expert_store.moeLayerCount(fg));
        const per_exp = try expert_store.mxfp4W12ExpertBytes(fg.hidden, fg.intermediate);
        const sbudget = @import("../billing/budget.zig");
        const flash_geom = sbudget.StreamingGeometry{
            .layout = .mxfp4_w12,
            .raw_split = .{ .trunk = 11_400_000_000, .mtp = 8_000_000_000, .vision = 1_000_000_000 },
            .bill = .{ .expert_bytes = per_exp, .shape = .{ .all_bytes = per_exp * 512 * 36, .union_sets = 0 } },
        };
        // Explicit 96 GiB budget on 128 GB Mac engages streaming with partial slots/layer (< 512).
        const streamed_96g = try sbudget.planFromGeometry(&flash_geom, &flash_cfg, 96 << 30, false, 0, true);
        try testing.expect(!streamed_96g.resolved.ledger.?.resident);
        try testing.expect(streamed_96g.cache.slots_per_layer >= 2 and streamed_96g.cache.slots_per_layer < 512);
        // Generous 300 GiB budget stays fully resident (all 512 slots/layer).
        const resident_300g = try sbudget.planFromGeometry(&flash_geom, &flash_cfg, 300 << 30, false, 0, true);
        try testing.expect(resident_300g.resolved.ledger.?.resident);
        try testing.expectEqual(@as(u16, 512), resident_300g.cache.slots_per_layer);
    }

    // Verify scale decoder and hits-first helper in host tests too.
    const stream_mod = @import("mistral5_stream.zig");
    var dec_out: [8]u8 = undefined;
    try stream_mod.decodeRaggedScales(0, &.{ 120, 121, 122, 123 }, &.{}, &.{}, &.{}, 2, 2, dec_out[0..4]);
    try testing.expectEqualSlices(u8, &.{ 120, 121, 122, 123 }, dec_out[0..4]);
    var cached = [_]bool{ false, true, false, true };
    var seen = [_]bool{ false, false, false, false };
    var uniq: [4]u16 = undefined;
    const un = try stream_mod.collectHitsFirst(&.{ 2, 3, 0, 1, 2 }, 4, &cached, &seen, &uniq);
    try testing.expectEqualSlices(u16, &.{ 3, 1, 2, 0 }, uniq[0..un]);
}

test "mistral5_stream: cache bias resolves presets and raw router units" {
    var c = ModelConfig{ .model_type = "mistral5" };
    c.overrides.expert_cache_bias = .{ .preset = .medium };
    try std.testing.expect(c.effectiveExpertCacheBias() > 0);
    c.overrides.expert_cache_bias = .{ .raw = 0.375 };
    try std.testing.expectEqual(@as(f32, 0.375), c.effectiveExpertCacheBias());
}

// Emit a real safetensors shard + index from the schema itself.
const TestWriter = struct {
    aa: Allocator,
    scale: []const u8 = "F32",
    hdr: std.ArrayList(u8) = .empty,
    idx: std.ArrayList(u8) = .empty,
    offset: usize = 0,
    first: bool = true,
    live: std.ArrayList([2]usize) = .empty,
    frame: std.ArrayList(usize) = .empty,
    readout: usize = 0,
    conv: [3]usize = undefined,

    meta_offsets: std.ArrayList(usize) = .empty,
    pair1_meta: []const u32 = &.{},

    pub fn pair1Meta(self: *TestWriter, prefix: []const u8) !schema.Pair1Meta {
        const stride = self.pair1_meta.len / 2;
        try self.meta_offsets.append(self.aa, self.offset);
        try self.emit(try std.mem.concat(self.aa, u8, &.{ prefix, "experts.pair1_meta" }), &.{ 2, @intCast(stride) }, "U32", 4);
        return .{ .words = self.pair1_meta, .stride = stride };
    }

    fn makeShard(w: *TestWriter, dir: std.Io.Dir, cfg: *const Config, vision: bool) ![]u8 {
        const aa = w.aa;
        try w.hdr.append(aa, '{');
        try w.idx.appendSlice(aa, "{\"weight_map\":{");
        var dummy = try schema.describe(aa, cfg, w, vision);
        dummy.deinit(aa);
        if (vision) try schema.describeVision(cfg, w);
        try w.hdr.append(aa, '}');
        try w.idx.appendSlice(aa, "}}");
        try dir.writeFile(testing.io, .{ .sub_path = store.index_name, .data = w.idx.items });
        const shard = try aa.alloc(u8, 8 + w.hdr.items.len + w.offset);
        std.mem.writeInt(u64, shard[0..8], w.hdr.items.len, .little);
        @memcpy(shard[8..][0..w.hdr.items.len], w.hdr.items);
        @memset(shard[8 + w.hdr.items.len ..], 0);
        const bytes = std.mem.sliceAsBytes(w.pair1_meta);
        for (w.meta_offsets.items) |offset| @memcpy(shard[8 + w.hdr.items.len + offset ..][0..bytes.len], bytes);
        return shard;
    }

    fn emit(self: *@This(), name: []const u8, shape: []const c_int, wire: []const u8, elem: usize) !void {
        var nbytes: usize = elem;
        for (shape) |d| nbytes *= @intCast(d);
        if (!self.first) {
            try self.hdr.append(self.aa, ',');
            try self.idx.append(self.aa, ',');
        }
        self.first = false;
        try self.idx.print(self.aa, "\"{s}\":\"s.safetensors\"", .{name});
        try self.hdr.print(self.aa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, wire });
        for (shape, 0..) |d, i| {
            if (i > 0) try self.hdr.append(self.aa, ',');
            try self.hdr.print(self.aa, "{d}", .{d});
        }
        try self.hdr.print(self.aa, "],\"data_offsets\":[{d},{d}]}}", .{ self.offset, self.offset + nbytes });
        self.offset += nbytes;
    }

    pub fn get(self: *@This(), prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !@import("../tensor/api.zig").Arr {
        if (kind == .experts) {
            const cnt: usize = @intCast(shape[0]);
            const tail = suffix["experts.".len..];
            for (0..cnt) |id| {
                const name = try std.fmt.allocPrint(self.aa, "{s}experts.{d}.{s}", .{ prefix, id, tail });
                if (id == 1 and std.mem.eql(u8, tail, "w1.weight_scale")) try self.frame.append(self.aa, self.offset);
                if (id == 1) try self.live.append(self.aa, .{ self.offset, self.offset + @as(usize, @intCast(shape[1] * shape[2])) });
                try self.emit(name, shape[1..], "U8", 1);
            }
            return @import("../tensor/api.zig").none;
        }
        const name = try std.mem.concat(self.aa, u8, &.{ prefix, suffix });
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) self.readout = self.offset;
        for (schema.convNames, 0..) |key, i| {
            if (std.mem.eql(u8, suffix, key)) self.conv[i] = self.offset;
        }
        const wire: []const u8 = switch (kind) {
            .bf16, .widen, .fp8 => "BF16",
            .f32 => "F32",
            .i32 => "I32",
            .u16 => "U16",
            .f16 => "F16",
            .scale => self.scale,
            else => unreachable,
        };
        const elem: usize = switch (kind) {
            .bf16, .widen, .fp8 => 2,
            .f32, .i32 => 4,
            .u16, .f16 => 2,
            .scale => if (std.mem.eql(u8, self.scale, "F32")) 4 else 1,
            else => unreachable,
        };
        try self.emit(name, shape, wire, elem);
        return @import("../tensor/api.zig").none;
    }
};

test "mistral5 expert_store bills four dead experts in a packed trunk" {
    try checkPackedPayload("F32", .fast6_g1);
}

test "mistral5 packed byte scales" {
    try checkPackedPayload("F8_E8M0", .fast6_g1);
    try checkPackedPayload("U8", .fast8);
}

fn checkPackedPayload(scale: []const u8, codec: @import("../encoder/mistral5_lossless_pack.zig").DenseCodec) !void {
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const tiny_fp8_json =
        \\{
        \\"dim": 128, "n_layers": 2, "head_dim": 32, "hidden_dim": 128,
        \\"n_heads": 4, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 64,
        \\"max_position_embeddings": 128, "nope": "nope",
        \\"dsa": {"topk": 16, "n_heads": 1, "head_dim": 32, "norm_eps": 1e-6, "sharing": "full,off", "fp8_indexer": true, "fp8_kv_cache": true},
        \\"moe": {"num_experts": 4, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 32, "num_shared_experts": 1, "expert_latent_dim": 128, "expert_latent_rms_norm": true, "shortcut_moe_pos1": false, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "score"},
        \\"hybrid_layer_pattern": "*E", "layer_naming_convention": "megatron",
        \\"ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        \\"gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 32, "v_head_dim": 32, "conv_kernel_size": 4, "num_householder": 1},
        \\"residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\"quantization": {"qformat_weight": "fp8_e4m3", "block_size_out": 1, "block_size_in": 32, "quantize_attn_projections": true, "quantize_indexer_q_projection": true}
        \\}
    ;
    const cfg = try Config.parseParamsJson(a, tiny_fp8_json);

    var w = TestWriter{ .aa = aa, .scale = scale };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = tiny_fp8_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    const shard = try w.makeShard(tmp.dir, &cfg, false);
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = shard });
    var raw = try store.Source.open(io, a, tmp.dir);
    defer raw.deinit();
    _ = try store.Plan.init(&raw, &cfg, false);

    var dest = testing.tmpDir(.{});
    defer dest.cleanup();
    _ = try @import("../encoder/mistral5_lossless_pack.zig").convert(a, io, tmp.dir, dest.dir, .{ .trunk_codec = codec, .workers = 1 });

    const packed_params = try dest.dir.readFileAlloc(io, "params.json", aa, .limited(1 << 20));
    const packed_cfg = try Config.parseParamsJson(a, packed_params);
    var packed_src = try store.Source.open(io, a, dest.dir);
    defer packed_src.deinit();
    const plan = try store.Plan.init(&packed_src, &packed_cfg, false);
    var plan_payload: u64 = 0;
    for (plan.outputs.items) |out| plan_payload += out.size;

    var dest_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dest_len = try dest.dir.realPath(io, &dest_path_buf);
    var cat = try CheckpointCatalog.open(a, io, dest_path_buf[0..dest_len]);
    defer cat.deinit();
    const mcfg = ModelConfig{ .model_type = "mistral5", .mistral5 = packed_cfg };
    const split = (try catalogResidentSplit(a, &cat, &mcfg, false, false, false, true)).?;

    try testing.expect(split.trunk >= plan_payload);
}

test "mistral5 model_discovery parseStubMeta counts hybrid blocks" {
    const parseStubMeta = @import("../model_discovery.zig").parseStubMeta;
    const a = testing.allocator;
    const nano = parseStubMeta(a, fixtures.config, false);
    const flash = parseStubMeta(a, fixtures.flash_config, false);
    try testing.expectEqual(@as(u32, 40), nano.num_hidden_layers);
    try testing.expectEqual(@as(u32, 52), flash.num_hidden_layers);
}

test "mistral5 PAIR1 catalog charges resident groups and FAST6 vocabulary tables" {
    const a = testing.allocator;
    const meta =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1","embedding_codec":"fast6_g1","output_codec":"fast6_g1"},
    ;
    var c = try Config.parseParamsJson(a, meta ++ fixtures.config[1..]);
    try testing.expect(c.pack.?.output_codec == .fast6_g1 and c.pack.?.embedding_codec == .fast6_g1);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const layout = try @import("mistral5_config.zig").parseHybridPattern(arena.allocator(), "ME");
    c.n_blocks = 1;
    c.n_sublayers = 2;
    c.layers_buf[0] = layout.layers[0];
    @memcpy(c.sublayer_buf[0..2], layout.sublayer_to_block);
    c.dim = 128;
    c.vocab_size = 1024;
    c.moe.num_experts = 10;
    c.moe.expert_hidden_dim = 256;
    c.moe.latent_dim = 128;
    c.gdp.n_qk_heads = 2;
    c.gdp.n_v_heads = 2;
    c.n_heads = 2;
    for ([_][]const u32{ &.{ 4, 128, 32, 6, 256, 44 }, &.{ 4, 128, 40, 24, 6, 256, 36, 28 } }) |words| {
        const legacy = words.len == 6;
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var writer = TestWriter{ .aa = arena.allocator(), .pair1_meta = words };
        const shard = try writer.makeShard(tmp.dir, &c, false);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "s.safetensors", .data = shard });
        var src = try store.Source.open(testing.io, a, tmp.dir);
        defer src.deinit();
        const plan = try store.Plan.init(&src, &c, false);
        var path: [std.fs.max_path_bytes]u8 = undefined;
        var cat = try CheckpointCatalog.open(a, testing.io, path[0..try tmp.dir.realPath(testing.io, &path)]);
        defer cat.deinit();
        const config = ModelConfig{ .model_type = "mistral5", .mistral5 = c };
        const split = (try catalogResidentSplit(a, &cat, &config, false, false, true, false)).?;
        var trunk: u64 = 0;
        var mtp: u64 = 0;
        for (plan.outputs.items) |out| {
            if (std.mem.startsWith(u8, out.name, "mtp_")) mtp += out.size else trunk += out.size;
        }
        try testing.expectEqual(trunk, split.trunk);
        try testing.expect(mtp > 0);
        const poolBytes = @import("../tensor/pool_class.zig").poolBytes;
        const coarse = poolBytes(1024 * 128 / 8) + poolBytes(1024 * 2);
        try testing.expectEqual(mtp + coarse, split.mtp);
        const dir = path[0..try tmp.dir.realPath(testing.io, &path)];
        try testing.expectEqual(try plan.residentBytes() + coarse, (try residentLoadBytes(testing.io, a, dir, &config, false, true)).?);
        try testing.expectEqualDeep(split, (try catalogResidentSplit(a, &cat, &config, true, false, true, false)).?);
        try testing.expectEqual(0, (try catalogResidentSplit(a, &cat, &config, false, false, false, false)).?.mtp);
        try testing.expectEqualSlices(c_int, &.{ 6, 8, 8, 2, if (legacy) 44 else 36 }, src.entries.get("layers.0.experts.g1.w1.trellis_pm").?.entry.shape);
        try testing.expectEqualSlices(c_int, &.{ 6, 4, 16, 2, if (legacy) 44 else 28 }, src.entries.get("mtp_layers.0.experts.g1.w2.trellis_pm").?.entry.shape);
        const up = cat.get("layers.0.experts.g0.w1.trellis_pm").?;
        const down = cat.get("layers.0.experts.g0.w2.trellis_pm").?;
        try testing.expectEqual(@as(u64, if (legacy) 32 else 40) * 4 * 128 * 128 / 128, weight_bill.heldTensorBytes(&cat, up, &c));
        try testing.expectEqual(@as(u64, if (legacy) 32 else 24) * 4 * 128 * 128 / 128, weight_bill.heldTensorBytes(&cat, down, &c));
        try testing.expectEqualSlices(c_int, &.{ 1024, schema.fast6Words(128) }, src.entries.get("tok_embeddings.weight").?.entry.shape);
        try testing.expectEqualSlices(c_int, &.{ 1, 1024 }, src.entries.get("output.scales").?.entry.shape);
    }
    for ([_][]const u32{ &.{ 4, 128, 25, 24, 6, 256, 36, 28 }, &.{ 4, 128, 40, 25, 6, 256, 36, 28 } }) |bad| {
        var writer = TestWriter{ .aa = arena.allocator(), .pair1_meta = bad };
        try testing.expectError(error.InvalidWeightShape, schema.describe(arena.allocator(), &c, &writer, false));
    }
    try testing.expectError(error.InvalidWeightShape, schema.Pair1Meta.length(&.{ 2, 5 }));
}

test "mistral5 PAIR1 draft head codec selection" {
    const draft = @import("mistral5_shortlist.zig");
    try testing.expect(draft.supportsCoarse(.fast6_g1, 131072, 5632));
    try testing.expect(draft.supportsCoarse(.fast8, 4096, 128));
    try testing.expect(!draft.supportsCoarse(.bf16, 4096, 128));
    try testing.expect(!draft.supportsCoarse(.fast6_g1, 512, 128));
    try testing.expect(!draft.supportsCoarse(.fast6_g1, 4096, 129));
}

test "mistral5 calibration resumes binary rows and preserves prompt windows" {
    const capture = @import("mistral5_calib_capture.zig");
    try capture.testCaptureLayout();
    try capture.testDisabledRows();
    try capture.testPromptWindows();
}

test "mistral5 PAIR1 bypasses MXFP4 streaming discovery with and without a budget" {
    const a = testing.allocator;
    const meta =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1"},
    ;
    var config = try @import("../model_parse.zig").parseConfigFromJson(a, meta ++ fixtures.config[1..]);
    defer config.deinit(a);
    const bf16 = try std.mem.replaceOwned(u8, a, meta ++ fixtures.config[1..], "\"experts_fake_quant\": \"mxfp4\"", "\"experts_fake_quant\": null");
    defer a.free(bf16);
    var from_bf16 = try @import("../model_parse.zig").parseConfigFromJson(a, bf16);
    defer from_bf16.deinit(a);
    try testing.expect(!from_bf16.supportsExpertStreaming());
    const budget = @import("../billing/budget.zig");
    for ([_]u32{ 0, 640 }) |limit| {
        const checked = try budget.resolveBudgetChecked(&config, limit, 0, null, null);
        try testing.expect(!checked.streamed);
    }
    try testing.expect(!config.expertStreamingRequired());
    config.mistral5.?.pack.?.expert_format = .mxfp4;
    try testing.expect(config.supportsExpertStreaming() and config.expertStreamingRequired());
}
