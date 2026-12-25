//! Host-tier integration tests verifying Mistral-5 lossless packer (`src/bento/arch/mistral5_lossless_pack.zig`)
//! output round-trips cleanly through `mistral5_store.Plan` and `mistral5_load.catalogResidentSplit`.
//! Kept separate from `mistral5_load.zig` so runtime `mistral5` units do not import `src/bento/`.
const std = @import("std");
const testing = std.testing;
const store = @import("mistral5_store.zig");
const fixtures = @import("mistral5_fixtures.zig");
const load = @import("mistral5_load.zig");
const TestWriter = load.TestWriter;
const catalogResidentSplit = load.catalogResidentSplit;
const Config = @import("mistral5_config.zig").Config;
const ModelConfig = @import("../model.zig").ModelConfig;
const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;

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

    const packer = @import("../bento/arch/mistral5_lossless_pack.zig");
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
        const resident = try plan.residentBytes();
        try testing.expectEqual(mapped, resident);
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
            .num_hidden_layers = config.n_blocks,
            .num_experts = config.moe.num_experts,
            .num_experts_per_tok = config.moe.top_k,
            .moe_intermediate_size = config.moe.expert_hidden_dim,
            .expert_hidden = config.moe.latent_dim,
            .moe_layer_count = config.num_moe_blocks,
            .first_k_dense_replace = 1,
            .last_moe_layer_excl = 2,
        };
        Config.set(&mcfg, config);
        const expert_store = @import("../expert_store.zig");
        const expert_plan = @import("../expert_plan_types.zig");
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
        const draft = @import("mistral5_bill.zig").draftTableBytes(&config);
        try testing.expectEqual(resident + draft, split_res.trunk + split_res.mtp + split_res.vision);
        var hybrid = mcfg;
        Config.ofMut(&hybrid).?.pack.?.expert_format = .pair1;
        Config.ofMut(&hybrid).?.pack.?.hybrid_probe = true;
        const probe = (try catalogResidentSplit(a, &dest_cat, &hybrid, true, true, true, true)).?;
        try testing.expectEqualDeep(split_res, probe);
        try testing.expect(split_str_mtp.mtp > 0);
        try testing.expect(split_str_mtp.vision > 0);
        try testing.expectEqual(@as(u64, 0), split_str_nomtp.mtp);
        try testing.expectEqual(@as(u64, 0), split_str_nomtp.vision);

        // Plan with skip_trunk_experts skips trunk experts while preserving MTP experts when on.
        const plan_str = try store.Plan.initWithOptions(&converted, &config, false, true);
        try testing.expectEqual(converted.entries.count(), plan_str.consumed);
        try testing.expect(plan_str.outputs.items.len < plan.outputs.items.len);
        try testing.expectEqual(try plan_str.residentBytes() + draft, split_str_mtp.trunk + split_str_mtp.mtp);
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
        .num_hidden_layers = c_bf16.n_blocks,
        .num_experts = c_bf16.moe.num_experts,
        .num_experts_per_tok = c_bf16.moe.top_k,
        .moe_intermediate_size = c_bf16.moe.expert_hidden_dim,
        .expert_hidden = c_bf16.moe.latent_dim,
        .moe_layer_count = c_bf16.num_moe_blocks,
        .first_k_dense_replace = 1,
        .last_moe_layer_excl = 2,
    };
    Config.set(&dense_cfg, c_bf16);
    const expert_store = @import("../expert_store.zig");
    const expert_plan = @import("../expert_plan_types.zig");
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
        Config.set(&flash_cfg, flash_c);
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

test "mistral5 expert_store bills four dead experts in a packed trunk" {
    try checkPackedPayload("F32", .fast6_g1);
}

test "mistral5 packed byte scales" {
    try checkPackedPayload("F8_E8M0", .fast6_g1);
    try checkPackedPayload("U8", .fast8);
}

fn checkPackedPayload(scale: []const u8, codec: @import("../bento/arch/mistral5_lossless_pack.zig").DenseCodec) !void {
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
    _ = try @import("../bento/arch/mistral5_lossless_pack.zig").convert(a, io, tmp.dir, dest.dir, .{ .trunk_codec = codec, .workers = 1 });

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
    var mcfg = ModelConfig{ .model_type = "mistral5" };
    Config.set(&mcfg, packed_cfg);
    const split = (try catalogResidentSplit(a, &cat, &mcfg, false, false, false, true)).?;

    try testing.expect(split.trunk >= plan_payload);
}

test "mistral5 consolidated index supports streamed MTP head detection for pair1 STQ packs" {
    if (@import("../arch/vtable.zig").ofModelType("mistral5") == null) return error.SkipZigTest;
    const streaming = @import("../model_load/streaming.zig");
    const arch_load = @import("../arch/handle.zig");
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg = ModelConfig{
        .model_type = "mistral5",
        .num_hidden_layers = 40,
        .hidden_size = 3072,
        .num_experts = 512,
        .num_experts_per_tok = 10,
    };

    // Valid empty safetensors file (8-byte LE header len=2, "{}") so CheckpointCatalog.open succeeds.
    const empty_st = "\x02\x00\x00\x00\x00\x00\x00\x00{}";

    try tmp.dir.createDirPath(io, "with-mtp");
    var with_dir = try tmp.dir.openDir(io, "with-mtp", .{});
    defer with_dir.close(io);
    try with_dir.writeFile(io, .{ .sub_path = "consolidated-00001.safetensors", .data = empty_st });
    try with_dir.writeFile(io, .{
        .sub_path = "consolidated.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"layers.5.experts.pair1_meta":"consolidated-00001.safetensors",
        \\"layers.5.experts.g0.w1.trellis_pm":"consolidated-00001.safetensors",
        \\"mtp_linear.weight":"consolidated-00001.safetensors"
        \\}}
        ,
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const with_path = path_buf[0..try with_dir.realPath(io, &path_buf)];

    // Direct directory probe (before catalog scope).
    try testing.expectEqual(@as(?bool, true), arch_load.shipsHead(io, a, &cfg, with_path));
    try testing.expect(streaming.streamedHeadSupportedAt(io, a, &cfg, with_path));

    // Active CheckpointCatalog probe (load-time path).
    var with_cat = try CheckpointCatalog.open(a, io, with_path);
    defer with_cat.deinit();
    try testing.expect(streaming.streamedHeadSupportedFromCatalog(io, a, &with_cat, &cfg));

    // Pack without mtp_linear.weight must report false on both paths.
    try tmp.dir.createDirPath(io, "no-mtp");
    var no_dir = try tmp.dir.openDir(io, "no-mtp", .{});
    defer no_dir.close(io);
    try no_dir.writeFile(io, .{ .sub_path = "consolidated-00001.safetensors", .data = empty_st });
    try no_dir.writeFile(io, .{
        .sub_path = "consolidated.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"layers.5.experts.pair1_meta":"consolidated-00001.safetensors",
        \\"layers.5.experts.g0.w1.trellis_pm":"consolidated-00001.safetensors"
        \\}}
        ,
    });
    var no_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const no_path = no_path_buf[0..try no_dir.realPath(io, &no_path_buf)];

    try testing.expectEqual(@as(?bool, false), arch_load.shipsHead(io, a, &cfg, no_path));
    try testing.expect(!streaming.streamedHeadSupportedAt(io, a, &cfg, no_path));
    var no_cat = try CheckpointCatalog.open(a, io, no_path);
    defer no_cat.deinit();
    try testing.expect(!streaming.streamedHeadSupportedFromCatalog(io, a, &no_cat, &cfg));
}
