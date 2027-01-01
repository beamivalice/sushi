//! Zero-MLX host unit tests for Hy4.1-Flash config, census, flags, and Engram RowCache sizing.
const std = @import("std");
const testing = std.testing;
const hy4_config = @import("hy4_config.zig");
const hy4_census = @import("hy4_census.zig");
const hy4_flags = @import("hy4_flags.zig");
const kv_quant = @import("../kv_quant_config.zig");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const engram_store = @import("../engram_store_types.zig");
const expectError = @import("../test_expect.zig").expectError;

const release_tensors = @embedFile("fixtures/hy4_tensors.txt");

fn parseEdited(old: []const u8, new: []const u8) !hy4_config.Config {
    const at = std.mem.indexOf(u8, hy4_config.release_config, old) orelse return error.TestEditNotFound;
    const text = try std.mem.concat(testing.allocator, u8, &.{ hy4_config.release_config[0..at], new, hy4_config.release_config[at + old.len ..] });
    defer testing.allocator.free(text);
    return hy4_config.parseText(text);
}

fn dtypeBytes(d: []const u8) !u64 {
    if (std.mem.eql(u8, d, "BF16")) return 2;
    if (std.mem.eql(u8, d, "F32") or std.mem.eql(u8, d, "I32")) return 4;
    return error.TestUnknownDtype;
}

test "hy4.1 config: release parses to verified backbone and DFly2.1 geometry" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    try testing.expectEqual(@as(u32, 42), c.layers);
    try testing.expectEqual(@as(u32, 3072), c.dim);
    try testing.expectEqual(@as(u32, 120832), c.vocab);
    try testing.expectEqual(@as(u32, 12), c.sparseCount());
    for ([_]usize{ 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 }) |l| try testing.expectEqual(hy4_config.LayerKind.sparse, c.kinds[l]);
    for ([_]usize{ 2, 3, 4, 6, 40 }) |l| try testing.expectEqual(hy4_config.LayerKind.sliding, c.kinds[l]);
    try testing.expectEqual(@as(u32, 32), c.heads(0));
    try testing.expectEqual(@as(u32, 64), c.heads(2));
    try testing.expectEqual(@as(u32, 256), c.qkDim());
    try testing.expectEqual(@as(u32, 512), c.kv_lora);
    try testing.expectEqual(@as(u32, 256), c.v_dim);
    try testing.expectEqual(@as(u32, 512), c.window);
    try testing.expectEqual(@as(f64, 1e7), c.sparse_rope.theta);
    try testing.expectEqual(@as(f64, 1e4), c.sliding_rope.theta);
    try testing.expectEqual(@as(u32, 1), c.dense_layers);
    try testing.expectEqual(@as(u32, 13824), c.dense_inter);
    try testing.expectEqual(@as(u32, 512), c.experts);
    try testing.expectEqual(@as(u32, 16), c.top_k);
    try testing.expectEqual(@as(u32, 1536), c.moe_inter);
    try testing.expectEqual(@as(f32, 3.998), c.route_scale);
    try testing.expectEqual(hy4_config.Indexer{ .heads = 16, .head_dim = 128, .group = 4, .group_topk = 512 }, c.indexer);
    try testing.expectEqual(@as(u32, 4), c.hc_mult);
    try testing.expectEqual(@as(f32, 2.0), c.hc_magnitude);
    try testing.expectEqual(@as(u32, 120025), c.eos);
    try testing.expectEqual(@as(u32, 120120), c.image_id);
    try testing.expect(!c.engram.fp8_embedding);
    try testing.expectEqual(@as(u64, 660_006_416), c.engram.totalRows());
    try testing.expectEqualSlices(u32, &.{ 1, 11, 21, 31 }, c.engram.layers[0..4]);

    // DFly2.1 contract
    try testing.expectEqual(@as(u32, 5), c.dfly.layers);
    try testing.expectEqual(@as(u32, 8), c.dfly.block_size);
    try testing.expectEqual(@as(u32, 7), c.dfly.draft);
    try testing.expectEqual(@as(u32, 7), c.dfly.queryWidth());
    try testing.expectEqual(@as(u32, 0), c.dfly.slotOffset());
    try testing.expectEqual(@as(u32, 8), c.dfly.verifyWidth());
    try testing.expect(c.dfly.sample_from_anchor);
    try testing.expectEqual(hy4_config.MtpFusion.fuse012, c.dfly.mtp_fusion);
    try testing.expect(c.dfly.use_mtp_fuse012);
    try testing.expect(c.dfly.attn_causal);
    try testing.expect(c.dfly.attn_post_proj_norm);
    try testing.expect(c.dfly.enable_confidence_head);
    try testing.expect(c.dfly.confidence_head_with_lc);
    try testing.expect(c.dfly.enable_logit_correction);
    try testing.expectEqual(@as(u32, 128), c.dfly.logit_correction_rank);
    try testing.expectEqual(@as(u32, 3072), c.dfly.logit_correction_intermediate_size);
    try testing.expectEqual(@as(u32, 7), c.dfly.logit_correction_num_slots);
    try testing.expect(!c.dfly.enable_lm_head_fp32);
    try testing.expect(!c.dfly.has_own_lm_head);
    try testing.expect(!c.dfly.enable_ihc);
    try testing.expect(!c.dfly.enable_hidden_correction);
    try testing.expectEqual(@as(u32, 9216), c.dfly.intermediate_size);
    try testing.expectEqual(@as(u32, 41), c.dfly.targets[4]);
    try testing.expectEqual(@as(u32, 1152), c.vision.?.hidden);
    try testing.expectEqual(@as(u32, 3072), c.vision.?.out_hidden);
}

test "hy4.1 config: edit base matches live tencent/Hy4.1-flash config.json" {
    try testing.expectEqualDeep(try hy4_config.parseText(hy4_config.release_file), try hy4_config.parseText(hy4_config.release_config));
}

test "hy4.1 config: invalid forms are refused by name" {
    const edits = [_][2][]const u8{
        .{ "\"engram_fp8_embedding\": false", "\"engram_fp8_embedding\": true" },
        .{ "\"dfly_block_size\": 8", "\"dfly_block_size\": 9" },
        .{ "\"dfly_block_size\": 8", "\"dfly_block_size\": 1" },
        .{ "\"dfly_num_hidden_layers\": 5", "\"dfly_num_hidden_layers\": 4" },
        .{ "\"dfly_sample_from_anchor\": true", "\"dfly_sample_from_anchor\": false" },
        .{ "\"dfly_mtp_fusion\": \"fuse012\", \"dfly_use_mtp_fuse012\": true", "\"dfly_mtp_fusion\": \"slot0\", \"dfly_use_mtp_fuse012\": false" },
        .{ "\"dfly_mtp_fusion\": \"fuse012\"", "\"dfly_mtp_fusion\": \"slot0\"" },
        .{ "\"dfly_use_mtp_fuse012\": true", "\"dfly_use_mtp_fuse012\": false" },
        .{ "\"dfly_attn_causal\": true", "\"dfly_attn_causal\": false" },
        .{ "\"dfly_attn_post_proj_norm\": true", "\"dfly_attn_post_proj_norm\": false" },
        .{ "\"dfly_enable_confidence_head\": true, \"dfly_confidence_head_with_lc\": true", "\"dfly_enable_confidence_head\": false, \"dfly_confidence_head_with_lc\": false" },
        .{ "\"dfly_enable_confidence_head\": true", "\"dfly_enable_confidence_head\": false" },
        .{ "\"dfly_confidence_head_with_lc\": true", "\"dfly_confidence_head_with_lc\": false" },
        .{ "\"dfly_enable_logit_correction\": true", "\"dfly_enable_logit_correction\": false" },
        .{ "\"dfly_logit_correction_num_slots\": 7", "\"dfly_logit_correction_num_slots\": 5" },
        .{ "\"dfly_enable_lm_head_fp32\": false", "\"dfly_enable_lm_head_fp32\": true" },
        .{ "\"dfly_enable_hidden_correction\": false", "\"dfly_enable_hidden_correction\": true" },
        .{ "\"dfly_enable_ihc\": false", "\"dfly_enable_ihc\": true" },
        .{ "\"dfly_has_own_lm_head\": false", "\"dfly_has_own_lm_head\": true" },
        .{ "\"swiglu_limit\": 10.0", "\"swiglu_limit\": 1e30" },
        .{ "\"num_nextn_predict_layers\": 0", "\"num_nextn_predict_layers\": 1" },
        .{ "\"dfly_target_kv_layers\": [25, 29, 33, 37, 41]", "\"dfly_target_kv_layers\": [25, 29, 33, 37, 42]" },
        .{ "\"swa_pattern\": [0, 0, 1", "\"swa_pattern\": [1, 0, 1" },
    };
    for (edits) |e| try expectError(error.UnsupportedHy4Config, parseEdited(e[0], e[1]));
}

test "hy4.1 config: Engram RowCache row cap and byte bill gate on RAM headroom" {
    const owners = 4 * @sizeOf(engram_store.RowCache);
    const gib: u64 = 1 << 30;
    const c = try hy4_config.parseText(hy4_config.release_config);
    for ([_]u64{ 16 * gib, 32 * gib, 47 * gib }) |ram| {
        try testing.expectEqual(@as(u64, 0), hy4_config.engramCacheRowsCap(ram));
        try testing.expectEqual(@as(u64, 0), hy4_config.engramCacheBytesForRam(c.engram, ram));
    }
    for ([_]u64{ 0, 48 * gib, 128 * gib, 512 * gib }) |ram| {
        try testing.expectEqual(@as(u64, 1 << 20), hy4_config.engramCacheRowsCap(ram));
        try testing.expectEqual((@as(u64, 802) << 20) + owners, hy4_config.engramCacheBytesForRam(c.engram, ram));
    }

    // sym_i8_row Engram pack bills 98 B/row (vs 192 B/row BF16) and census validates U8 [rows, 98].
    const c_i8 = try parseEdited("\"dtype\": \"bfloat16\",", "\"dtype\": \"bfloat16\", \"engram_tables\": \"sym_i8_row\",");
    try testing.expect(c_i8.engram.sym_i8_row);
    try testing.expectEqual(@as(u32, 98), c_i8.engram.rowBytes());
    try testing.expectEqual(@as(u32, 192), c.engram.rowBytes());
    const bf16_bytes = hy4_config.engramCacheBytesForRam(c.engram, 128 * gib);
    const i8_bytes = hy4_config.engramCacheBytesForRam(c_i8.engram, 128 * gib);
    try testing.expect(i8_bytes < bf16_bytes);
    try testing.expectEqual(4 * engram_store.RowCache.bytesFor(1 << 20, 98, 0), i8_bytes);
    try testing.expect(hy4_census.isEngramTableShape(&c_i8, c_i8.engram.layers[0], "U8", &.{ c_i8.engram.rows[0], 98 }));
    try testing.expect(hy4_census.isEngramTableShape(&c_i8, c_i8.engram.layers[0], "BF16", &.{ c_i8.engram.rows[0], 96 }));
    try testing.expect(!hy4_census.isEngramTableShape(&c_i8, c_i8.engram.layers[0], "U8", &.{ c_i8.engram.rows[0], 96 }));
    try testing.expect(!hy4_census.isEngramTableShape(&c_i8, 0, "U8", &.{ c_i8.engram.rows[0], 98 }));
}

test "hy4.1 census: all 1,968 tensors map to their roles and exact byte totals" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    var bytes: std.EnumArray(hy4_census.Part, u64) = .initFill(0);
    var roles: std.EnumArray(hy4_census.Role, u32) = .initFill(0);
    var count: u32 = 0;
    var lines = std.mem.tokenizeScalar(u8, release_tensors, '\n');
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const name = f.next().?;
        var n = try dtypeBytes(f.next().?);
        var dims = std.mem.tokenizeScalar(u8, f.next().?, ',');
        while (dims.next()) |d| n *= try std.fmt.parseInt(u64, d, 10);
        const e = try hy4_census.roleOf(&c, name);
        bytes.getPtr(e.part(&c)).* += n;
        roles.getPtr(e.role).* += 1;
        count += 1;
    }
    try testing.expectEqual(@as(u32, 1968), count);
    for (std.enums.values(hy4_census.Role)) |r| try testing.expect(roles.get(r) > 0);
    const want = [_]struct { hy4_census.Part, u64 }{
        .{ .routed, 297_158_049_792 },    .{ .engram_table, 126_721_231_872 }, .{ .sliding_attn, 8_222_430_720 },
        .{ .sparse_attn, 1_703_523_840 }, .{ .dfly2, 1_704_230_480 },          .{ .shared, 1_160_773_632 },
        .{ .vision, 933_258_720 },        .{ .latent, 773_849_088 },           .{ .embedding, 742_391_808 },
        .{ .lm_head, 742_391_808 },       .{ .dense, 254_803_968 },            .{ .small, 416_755_796 },
    };
    var total: u64 = 0;
    for (want) |w| {
        try testing.expectEqual(w[1], bytes.get(w[0]));
        total += w[1];
    }
    try testing.expectEqual(@as(u64, 440_533_691_524), total);
}

test "hy4.1 census: DFly2.1 rejects hidden_correction and accepts STQ banks" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    const refused = [_][]const u8{
        "model.dfly_layers.hidden_correction.gate_proj.weight",
        "model.dfly_layers.hidden_correction.embed_norm.weight",
        "model.layers.42.input_layernorm.weight",
        "model.layers.2.self_attn.compressed_indexer.query_projection.weight",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis",
        "model.dfly_layers.5.input_layernorm.weight",
        "model.mtp.0.eh_proj.weight",
    };
    for (refused) |name| try expectError(error.UnknownHy4Tensor, hy4_census.roleOf(&c, name));

    const took = [_]struct { []const u8, hy4_census.Role }{
        .{ "model.dfly_layers.logit_correction.out_proj.trellis", .dfly2 },
        .{ "model.dfly_layers.logit_correction.gate_proj.suh", .dfly2 },
        .{ "model.dfly_layers.logit_correction.slot_scale", .dfly2 },
        .{ "model.dfly_layers.mtp_fusion.gate1", .dfly2 },
        .{ "model.dfly_layers.mtp_fusion.gate2", .dfly2 },
        .{ "model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis_pm", .routed_experts },
        .{ "model.layers.3.mlp.switch_mlp.down_proj.g2.svh", .routed_experts },
        .{ "lm_head.trellis", .lm_head },
    };
    for (took) |t| try testing.expectEqual(t[1], (try hy4_census.roleOf(&c, t[0])).role);
}

test "hy4.1 flags: kv_quant accepts sym_i8 gs=16 (8) and off, rejects affine 4/6/8" {
    try testing.expect(hy4_flags.storesKv(kv_quant.KVQuantConfig.symI8()));
    try testing.expect(hy4_flags.storesKv(kv_quant.KVQuantConfig.dense));
    try testing.expect(!hy4_flags.storesKv(kv_quant.KVQuantConfig.affine(4)));
    try testing.expect(!hy4_flags.storesKv(kv_quant.KVQuantConfig.affine(6)));
    try testing.expect(!hy4_flags.storesKv(kv_quant.KVQuantConfig.affine(8)));
    for ([_][]const u8{ "off", "0", "16", "4", "6", "8", "affine8" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        var listed = false;
        for (hy4_flags.kv_quant_choices) |c| listed = listed or std.mem.eql(u8, c, spelling);
        try testing.expectEqual(hy4_flags.storesKv(kv), listed);
        try testing.expectEqual(hy4_flags.storesKv(kv), hy4_flags.kvQuantRequestRefusal(kv) == null);
    }
}

test "hy4.1 flags: mtpDepthCap enforces DFly2.1 draft=7 and verify window=8" {
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash" };
    try testing.expect(hy4_flags.mtpDepthCap(&cfg) == null);

    hy4_config.set(&cfg, .{ .dfly = .{ .draft = 7, .block_size = 8 } });
    const rel = hy4_flags.mtpDepthCap(&cfg).?;
    try testing.expectEqual(@as(u32, 7), rel.max_depth);
    try testing.expectEqualStrings("hy_v4_flash's DFly2.1 block", rel.label);
    try testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 8 }) != null);
    try testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_min_depth = 7, .mtp_max_depth = 7 }) == null);

    hy4_config.set(&cfg, .{ .dfly = .{ .draft = 10, .block_size = 11 } });
    const capped = hy4_flags.mtpDepthCap(&cfg).?;
    try testing.expectEqual(@as(u32, 7), capped.max_depth);
    try testing.expectEqualStrings("hy_v4_flash's verify window", capped.label);
}

test "hy4.1 config: strict validation covers dense_layers, kv_lora, indexer, rope_theta, flags, tokens, and engram bounds" {
    // V3-17: first_k_dense_replace > num_hidden_layers (even when all mlp_layer_types are "dense")
    {
        const all_dense =
            \\"mlp_layer_types": ["dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense", "dense"],
            \\  "first_k_dense_replace": 43
        ;
        const old_mlp =
            \\"mlp_layer_types": ["dense", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"],
            \\  "first_k_dense_replace": 1
        ;
        try expectError(error.UnsupportedHy4Config, parseEdited(old_mlp, all_dense));
    }

    // V3-18: kv_lora_rank not divisible by 16
    try expectError(error.UnsupportedHy4Config, parseEdited("\"kv_lora_rank\": 512", "\"kv_lora_rank\": 520"));

    // V3-19: Engram head_dim overflow (`rowBytes()` 2*head_dim / head_dim+2) and multi-module totalRows u64 overflow
    try expectError(error.UnsupportedHy4Config, parseEdited(
        "\"engram_n_head_per_ngram\": 8, \"engram_n_embed_per_ngram\": 768",
        "\"engram_n_head_per_ngram\": 1, \"engram_n_embed_per_ngram\": 2147483648",
    ));
    try expectError(error.UnsupportedHy4Config, parseEdited(
        "\"engram_layer_head_vocab_sizes\": {\n   \"2\": [[10312007,",
        "\"engram_layer_head_vocab_sizes\": {\n   \"2\": [[9223372036854775800,",
    ));
    // Defense-in-depth: Engram.rowBytes() and totalRows() saturate instead of panicking on synthetic structs.
    var ov_eng: hy4_config.Engram = .{ .n = 2, .head_dim = 0x8000_0000 };
    ov_eng.rows[0] = std.math.maxInt(u64) - 5;
    ov_eng.rows[1] = 100;
    try testing.expectEqual(std.math.maxInt(u32), ov_eng.rowBytes());
    try testing.expectEqual(std.math.maxInt(u64), ov_eng.totalRows());

    // V3-20: engram_seed + 10007 * hash_id u32 overflow
    try expectError(error.UnsupportedHy4Config, parseEdited("\"engram_seed\": 0", "\"engram_seed\": 4294967295"));

    // V3-21: indexer group * group_topk exceeds c_int (2^31)
    try expectError(error.UnsupportedHy4Config, parseEdited(
        "\"compressed_indexer_compress_ratio\": 4, \"compressed_indexer_group_topk\": 512, \"compressed_indexer_candidate_topk\": 2048",
        "\"compressed_indexer_compress_ratio\": 32768, \"compressed_indexer_group_topk\": 65536, \"compressed_indexer_candidate_topk\": 2147483648",
    ));

    // V3-22: rope_theta underflows to f32 0.0 or overflows to f32 +inf
    try expectError(error.UnsupportedHy4Config, parseEdited("\"rope_theta\": 10000,", "\"rope_theta\": 1e-60,"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"rope_theta\": 10000000,", "\"rope_theta\": 1e40,"));

    // V3-33: flag() rejects non-boolean JSON values instead of silently returning false
    try expectError(error.UnsupportedHy4Config, parseEdited("\"attention_bias\": false", "\"attention_bias\": \"true\""));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": 1"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"attention_bias\": false", "\"attention_bias\": null"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"use_mla\": true", "\"use_mla\": \"true\""));

    try expectError(error.UnsupportedHy4Config, parseEdited("\"mrope_interleaved\": true", "\"mrope_interleaved\": false"));
    try expectError(error.UnsupportedHy4Config, parseEdited("[12, 10, 10]", "[10, 12, 10]"));
    // V3-34: special token IDs must be < vocab_size
    try expectError(error.UnsupportedHy4Config, parseEdited("\"eos_token_id\": 120025", "\"eos_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"bos_token_id\": 120000", "\"bos_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"pad_token_id\": 120002", "\"pad_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"engram_pad_id\": 120002", "\"engram_pad_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"image_token_id\": 120120", "\"image_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"image_start_token_id\": 120118", "\"image_start_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"image_end_token_id\": 120119", "\"image_end_token_id\": 120832"));
    try expectError(error.UnsupportedHy4Config, parseEdited("\"image_newline_token_id\": 120121", "\"image_newline_token_id\": 120832"));
}

test "hy4.1 engram: declared per-head prime order propagates to runtime Hash.initWithPrimes and rejects seed overflow" {
    const engram_types = @import("../engram_types.zig");
    // Swap the first two primes in module "2" while preserving the exact row sum.
    const c = try parseEdited(
        "\"2\": [[10312007, 10312021,",
        "\"2\": [[10312021, 10312007,",
    );
    try testing.expectEqual(@as(u64, 10312021), c.engram.primes[0][0]);
    try testing.expectEqual(@as(u64, 10312007), c.engram.primes[0][1]);

    var geo = c.engram.toGeometry(120818);
    const explicit_primes = c.engram.explicitPrimes();
    try testing.expectEqual(@as(u64, 10312021), explicit_primes[0][0]);
    try testing.expectEqual(@as(u64, 10312007), explicit_primes[0][1]);

    const h = try engram_types.Hash.initWithPrimes(geo, 120002, &explicit_primes);
    try testing.expectEqual(@as(u64, 10312021), h.primes[0][0]);
    try testing.expectEqual(@as(u64, 10312007), h.primes[0][1]);
    try testing.expectEqual(@as(u64, 10312021), h.offsets[0][1]);

    // V3-20: Hash.initWithPrimes also refuses derived seed overflow directly.
    geo.seed = std.math.maxInt(u32);
    try expectError(error.EngramGeometry, engram_types.Hash.initWithPrimes(geo, 120002, &explicit_primes));
}

test "hy4.1 flags: cacheGeometry exposes 256K..8M bounds while Auto stays 1M on >=48 GiB" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash" };
    hy4_config.set(&cfg, c);
    const geo = hy4_flags.cacheGeometry(&cfg);
    try testing.expectEqual(@as(u64, 256 << 10), geo.min_rows);
    try testing.expectEqual(@as(u64, 8 << 20), geo.max_rows);
    try testing.expectEqual(hy4_config.engramCacheBytesWithCap(c.engram, 256 << 10), geo.bytes(256 << 10, true));
    try testing.expectEqual(hy4_config.engramCacheBytesWithCap(c.engram, 512 << 10), geo.bytes(512 << 10, true));
}

fn appendSafetensorsEntry(
    a: std.mem.Allocator,
    hdr: *std.ArrayList(u8),
    offset: *u64,
    first: *bool,
    name: []const u8,
    dtype: []const u8,
    item_bytes: u64,
    shape: []const u64,
) !void {
    var elems: u64 = 1;
    for (shape) |d| elems *= d;
    const nbytes = elems * item_bytes;
    const lo = offset.*;
    const hi = lo + nbytes;
    offset.* = hi;
    if (!first.*) try hdr.append(a, ',');
    first.* = false;
    try hdr.appendSlice(a, "\"");
    try hdr.appendSlice(a, name);
    try hdr.appendSlice(a, "\":{\"dtype\":\"");
    try hdr.appendSlice(a, dtype);
    try hdr.appendSlice(a, "\",\"shape\":[");
    var num_buf: [32]u8 = undefined;
    for (shape, 0..) |d, i| {
        if (i > 0) try hdr.append(a, ',');
        try hdr.appendSlice(a, try std.fmt.bufPrint(&num_buf, "{d}", .{d}));
    }
    try hdr.appendSlice(a, "],\"data_offsets\":[");
    try hdr.appendSlice(a, try std.fmt.bufPrint(&num_buf, "{d},{d}", .{ lo, hi }));
    try hdr.appendSlice(a, "]}");
}

fn writeSyntheticHy4VisionCatalog(
    a: std.mem.Allocator,
    io: std.Io,
    tmp: *std.testing.TmpDir,
    v: hy4_config.Vision,
    mode: enum { missing, bf16, fast8 },
) !@import("../checkpoint_catalog.zig").CheckpointCatalog {
    const catalog_mod = @import("../checkpoint_catalog.zig");
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: u64 = 0;
    var first = true;
    // Always include a non-vision trunk tensor so the shard is valid and we verify trunk bytes are excluded.
    try appendSafetensorsEntry(a, &hdr, &off, &first, "model.norm.weight", "BF16", 2, &.{3072});
    if (mode != .missing) {
        const d: u64 = v.hidden;
        const inter: u64 = v.inter;
        const p: u64 = v.patch;
        const dm: u64 = d * v.merge * v.merge;
        const out_h: u64 = v.out_hidden;
        const pos_rows: u64 = @import("hy4_ledger.zig").default_vision_pos_rows;
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.embeddings.patch_embedding.weight", "BF16", 2, &.{ d, 3, p, p });
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.embeddings.patch_embedding.bias", "BF16", 2, &.{d});
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.embeddings.position_embedding.weight", "BF16", 2, &.{ pos_rows, d });
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.norm.weight", "BF16", 2, &.{d});
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.proj.0.weight", "BF16", 2, &.{ dm, dm });
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.proj.0.bias", "BF16", 2, &.{dm});
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.proj.2.weight", "BF16", 2, &.{ out_h, dm });
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.proj.2.bias", "BF16", 2, &.{out_h});
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.perceive.image_newline", "BF16", 2, &.{out_h});

        const Proj = struct { stem: []const u8, out_dim: u64, in_dim: u64 };
        const projs = [_]Proj{
            .{ .stem = "self_attn.q_proj", .out_dim = d, .in_dim = d },
            .{ .stem = "self_attn.k_proj", .out_dim = d, .in_dim = d },
            .{ .stem = "self_attn.v_proj", .out_dim = d, .in_dim = d },
            .{ .stem = "self_attn.o_proj", .out_dim = d, .in_dim = d },
            .{ .stem = "mlp.dense_h_to_4h", .out_dim = inter, .in_dim = d },
            .{ .stem = "mlp.dense_4h_to_h", .out_dim = d, .in_dim = inter },
        };
        var nbuf: [160]u8 = undefined;
        for (0..v.layers) |li| {
            for ([_][]const u8{
                "input_layernorm.weight",
                "input_layernorm.bias",
                "post_attention_layernorm.weight",
                "post_attention_layernorm.bias",
            }) |ln| {
                const k = try std.fmt.bufPrint(&nbuf, "vit.layers.{d}.{s}", .{ li, ln });
                try appendSafetensorsEntry(a, &hdr, &off, &first, k, "BF16", 2, &.{d});
            }
            for (projs) |pr| {
                const wk = try std.fmt.bufPrint(&nbuf, "vit.layers.{d}.{s}.weight", .{ li, pr.stem });
                if (mode == .fast8) {
                    const k_pad = ((pr.in_dim + 127) / 128) * 128;
                    try appendSafetensorsEntry(a, &hdr, &off, &first, wk, "I8", 1, &.{ pr.out_dim, k_pad });
                    const sk = try std.fmt.bufPrint(&nbuf, "vit.layers.{d}.{s}.scales", .{ li, pr.stem });
                    try appendSafetensorsEntry(a, &hdr, &off, &first, sk, "F16", 2, &.{ k_pad / 128, pr.out_dim });
                } else {
                    try appendSafetensorsEntry(a, &hdr, &off, &first, wk, "BF16", 2, &.{ pr.out_dim, pr.in_dim });
                }
                const bk = try std.fmt.bufPrint(&nbuf, "vit.layers.{d}.{s}.bias", .{ li, pr.stem });
                try appendSafetensorsEntry(a, &hdr, &off, &first, bk, "BF16", 2, &.{pr.out_dim});
            }
        }
    }
    try hdr.append(a, '}');

    const raw = try a.alloc(u8, 8 + hdr.items.len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], hdr.items.len, .little);
    @memcpy(raw[8..], hdr.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    return catalog_mod.CheckpointCatalog.openWithOptions(a, io, dir_path, .{ .strict_file_bounds = false });
}

test "hy4.1 dynamic vision: has_vision_weights and vision_attach_bytes across BF16, FAST8, and missing catalogs" {
    const a = testing.allocator;
    const io = testing.io;
    const arch_media = @import("../arch/media.zig");
    const hy4_ledger = @import("hy4_ledger.zig");
    const hy4_media = @import("hy4_media.zig");

    const c = try hy4_config.parseText(hy4_config.release_config);
    const v = c.vision.?;
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .has_vision = true };
    hy4_config.set(&cfg, c);

    // 1. Missing vision weights: has_vision_weights == false, vision_attach_bytes == null.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var cat = try writeSyntheticHy4VisionCatalog(a, io, &tmp, v, .missing);
        defer cat.deinit();
        try testing.expect(!hy4_media.hasVisionWeights(&cat, &cfg));
        try testing.expect(!arch_media.hasVisionWeights(&cat, &cfg));
        try testing.expectEqual(@as(?u64, null), hy4_media.visionAttachBytes(&cat, &cfg, false));
        try testing.expectEqual(@as(?u64, null), arch_media.visionAttachBytes(&cat, &cfg, true));
    }

    // 2. BF16 vision weights: exact 933,258,720 B (~933 MB) matching visionResidentBytesDefault(.bf16).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var cat = try writeSyntheticHy4VisionCatalog(a, io, &tmp, v, .bf16);
        defer cat.deinit();
        const want_bf16 = hy4_ledger.visionResidentBytesDefault(v, .bf16);
        try testing.expectEqual(@as(u64, 933_258_720), want_bf16);
        try testing.expect(hy4_media.hasVisionWeights(&cat, &cfg));
        try testing.expect(arch_media.hasVisionWeights(&cat, &cfg));
        try testing.expectEqual(@as(?u64, want_bf16), hy4_media.visionAttachBytes(&cat, &cfg, false));
        try testing.expectEqual(@as(?u64, want_bf16), arch_media.visionAttachBytes(&cat, &cfg, true));
    }

    // 3. FAST8 vision weights: exact 530,127,552 B (~530 MB) matching visionResidentBytesDefault(.fast8).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var cat = try writeSyntheticHy4VisionCatalog(a, io, &tmp, v, .fast8);
        defer cat.deinit();
        const want_fast8 = hy4_ledger.visionResidentBytesDefault(v, .fast8);
        try testing.expectEqual(@as(u64, 530_127_552), want_fast8);
        try testing.expect(hy4_media.hasVisionWeights(&cat, &cfg));
        try testing.expect(arch_media.hasVisionWeights(&cat, &cfg));
        try testing.expectEqual(@as(?u64, want_fast8), hy4_media.visionAttachBytes(&cat, &cfg, false));
        try testing.expectEqual(@as(?u64, want_fast8), arch_media.visionAttachBytes(&cat, &cfg, true));

        // Text-only config (vision == null) reports false / null even when the pack holds vit.* tensors.
        var text_c = c;
        text_c.vision = null;
        var text_cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .has_vision = false };
        hy4_config.set(&text_cfg, text_c);
        try testing.expect(!hy4_media.hasVisionWeights(&cat, &text_cfg));
        try testing.expectEqual(@as(?u64, null), hy4_media.visionAttachBytes(&cat, &text_cfg, false));
    }
}

test "hy4.1 dynamic vision: Hy4TowerUnbilled guard permits detached/dry dynamic vision while enforcing resident billing" {
    const hy4_arch = @import("arch.zig");

    // Off (neither resident nor dynamic): requires zero resident or loaded tower weights.
    try hy4_arch.checkTowerBilling(false, false, false, false);
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(false, false, true, false));
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(false, false, false, true));
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(false, false, true, true));

    // Resident (`keeps_tower = true, vision_dynamic = false`): requires resident weights or loaded tower.
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(true, false, false, false));
    try hy4_arch.checkTowerBilling(true, false, true, false);
    try hy4_arch.checkTowerBilling(true, false, false, true);
    try hy4_arch.checkTowerBilling(true, false, true, true);

    // Dynamic (`keeps_tower = false, vision_dynamic = true`): permits detached (false/false) and dry phantom
    // tower (false/true), while rejecting unbilled resident tower weights in trunk `loader_weights`.
    try hy4_arch.checkTowerBilling(false, true, false, false);
    try hy4_arch.checkTowerBilling(false, true, false, true);
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(false, true, true, false));
    try expectError(error.Hy4TowerUnbilled, hy4_arch.checkTowerBilling(false, true, true, true));
}

test "hy4.1 dynamic vision: visionEncodeArenaFloor and M-RoPE billing/positions honor visionEnabled()" {
    const a = testing.allocator;
    const chat = @import("../chat_types.zig");
    const hy4_ledger = @import("hy4_ledger.zig");
    const hy4_media = @import("hy4_media.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);

    var off_cfg: model.ModelConfig = .{
        .model_type = "hy_v4_flash",
        .has_vision = true,
        .keeps_tower = false,
        .vision_dynamic = false,
        .qv_merge = c.vision.?.merge,
        .vision_start_token_id = c.image_start_id,
        .image_token_id = c.image_id,
    };
    hy4_config.set(&off_cfg, c);

    var res_cfg = off_cfg;
    res_cfg.keeps_tower = true;

    var dyn_cfg = off_cfg;
    dyn_cfg.vision_dynamic = true;
    dyn_cfg.vision_attach_bytes = 530_127_552;

    // 1. visionEncodeArenaFloor & chunkTransientFloor: 0 when off, identical > 0 for resident and dynamic.
    const floor_off = hy4_ledger.visionEncodeArenaFloor(&off_cfg);
    const floor_res = hy4_ledger.visionEncodeArenaFloor(&res_cfg);
    const floor_dyn = hy4_ledger.visionEncodeArenaFloor(&dyn_cfg);
    try testing.expectEqual(@as(u64, 0), floor_off);
    try testing.expect(floor_res > 0);
    try testing.expectEqual(floor_res, floor_dyn);
    try testing.expectEqual(@as(?u64, floor_dyn), hy4_ledger.chunkTransientFloor(&dyn_cfg));

    // 2. ledgerTerms M-RoPE (`thw`) billing: dynamic matches resident and exceeds vision-off.
    const terms_off = hy4_ledger.ledgerTerms(&off_cfg, 8, 4096).?;
    const terms_res = hy4_ledger.ledgerTerms(&res_cfg, 8, 4096).?;
    const terms_dyn = hy4_ledger.ledgerTerms(&dyn_cfg, 8, 4096).?;
    try testing.expect(terms_dyn.per_token > terms_off.per_token);
    try testing.expect(terms_dyn.fixed > terms_off.fixed);
    try testing.expectEqual(terms_res.per_token, terms_dyn.per_token);
    try testing.expectEqual(terms_res.fixed, terms_dyn.fixed);

    // 3. Interleaved M-RoPE positions compute identically under `vision_dynamic = true, keeps_tower = false`.
    const image = chat.ImageData{ .pixels = "", .width = 32, .height = 32, .grid_h = 2, .grid_w = 2 };
    const ids = [_]u32{ 1, c.image_start_id, c.image_id, c.image_id, c.image_end_id, 2 };
    const mrope_res = try hy4_media.mropePositions(a, &ids, &.{image}, &.{}, &res_cfg);
    defer if (mrope_res.pos) |p| a.free(p);
    const mrope_dyn = try hy4_media.mropePositions(a, &ids, &.{image}, &.{}, &dyn_cfg);
    defer if (mrope_dyn.pos) |p| a.free(p);
    try testing.expectEqual(mrope_res.total, mrope_dyn.total);
    try testing.expectEqual(mrope_res.delta, mrope_dyn.delta);
    try testing.expectEqualSlices(i32, mrope_res.pos.?, mrope_dyn.pos.?);
}

test "M-06: hy4_plan wideInteriorProbeDepths brackets score-sheet and spanWidth sawtooth peaks and bumps envelope version" {
    const hy4_plan = @import("hy4_plan.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);

    // 1. Envelope version bumped past hy4flash-v5 and keys differentiate mlp_rows and index_score_sheet_bytes.
    try testing.expectEqualStrings("hy4flash-v6", hy4_plan.envelope_arch);
    const mk: manifest.Key = .{ .scope = @splat('a'), .build = @splat('1') };
    const base_in: hy4_plan.EnvelopeKeyInput = .{
        .manifest_key = mk,
        .reach = 1_048_576,
        .joined = 16,
        .kv = kv_quant.KVQuantConfig.symI8(),
        .encode = .{ .max_patches = 16384, .attn_rows = hy4_config.vision_attn_query_rows, .mlp_rows = hy4_config.vision_mlp_rows, .codec = 1, .vision = c.vision.? },
    };
    const k0 = hy4_plan.envelopeKey(base_in);
    var alt_mlp = base_in;
    alt_mlp.encode.?.mlp_rows = 4096;
    try testing.expect(!std.mem.eql(u8, &k0, &hy4_plan.envelopeKey(alt_mlp)));
    var alt_sheet = base_in;
    alt_sheet.index_score_sheet_bytes = 256 << 20;
    try testing.expect(!std.mem.eql(u8, &k0, &hy4_plan.envelopeKey(alt_sheet)));

    // 2. Interior sawtooth probe depths at 1M context cover both score-sheet peaks and spanWidth halving ceilings.
    var buf: [8]usize = undefined;
    const depths = hy4_plan.wideInteriorProbeDepths(&c, 1_048_576, 4096, &buf);
    try testing.expect(depths.len >= 5);
    var saw_span256 = false;
    var saw_span128 = false;
    var saw_span64 = false;
    var saw_unsplit = false;
    for (depths) |n| {
        try testing.expect(n > 0 and n < 1_048_576 - 4096);
        if (n == 131_072 - 4096) saw_span256 = true;
        if (n == 262_144 - 4096) saw_span128 = true;
        if (n == 524_288 - 4096) saw_span64 = true;
        if (n == 32_768 - 4096) saw_unsplit = true;
    }
    try testing.expect(saw_span256 and saw_span128 and saw_span64 and saw_unsplit);

    // 3. Narrow reach below sparse floor emits zero interior probes.
    try testing.expectEqual(@as(usize, 0), hy4_plan.wideInteriorProbeDepths(&c, 2048, 512, &buf).len);
}

test "M-06: hy4 ViT encode chunking bounds 4.19MP arena and score-sheet tiling brackets every sawtooth peak" {
    const hy4_ledger = @import("hy4_ledger.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);
    const v = c.vision.?;

    // 1. ViT encode chunking constants & closed-form 4.19MP arena bound (< 1.2 GiB, down from ~2.8+ GiB).
    try testing.expectEqual(@as(u32, 128), hy4_config.vision_attn_query_rows);
    try testing.expectEqual(@as(u32, 2048), hy4_config.vision_mlp_rows);
    const max_patches: u64 = hy4_config.vision_max_pixels / (v.patch * v.patch);
    const max_bf16 = hy4_ledger.encodeArenaBytesFor(&c, v, max_patches, .bf16);
    const max_fast8 = hy4_ledger.encodeArenaBytesFor(&c, v, max_patches, .fast8);
    try testing.expect(max_bf16 > 0 and max_bf16 < (1200 << 20));
    try testing.expect(max_fast8 > 0 and max_fast8 < (1200 << 20));
    // Small grids still differentiate BF16 vs FAST8 linear scratch.
    try testing.expect(hy4_ledger.encodeArenaBytesFor(&c, v, 64, .bf16) != hy4_ledger.encodeArenaBytesFor(&c, v, 64, .fast8));

    // 2. Score-sheet tiling caps every tile to <= 128 MiB and indexScorePeakGroups brackets all peaks.
    try testing.expectEqual(@as(u64, 32), hy4_config.indexScoreRowsPerTile(32, 262_144));
    try testing.expectEqual(@as(u64, 4096), hy4_config.indexScoreRowsPerTile(4096, 8192));
    try testing.expectEqual(@as(u64, 128), hy4_config.indexScoreRowsPerTile(4096, 262_144));
    for ([_]struct { rows: u64, max_g: u64 }{
        .{ .rows = 240, .max_g = 160_000 },
        .{ .rows = 256, .max_g = 262_144 },
        .{ .rows = 300, .max_g = 196_608 },
        .{ .rows = 512, .max_g = 262_144 },
        .{ .rows = 2048, .max_g = 196_608 },
        .{ .rows = 3000, .max_g = 20_000 },
        .{ .rows = 4096, .max_g = 262_144 },
    }) |tc| {
        var peak_buf: [5]u64 = undefined;
        const peaks = hy4_config.indexScorePeakGroups(tc.rows, tc.max_g, &peak_buf);
        try testing.expect(peaks.len > 0);
        var probed_max: u64 = hy4_config.indexScoreRowsPerTile(tc.rows, tc.max_g) * tc.max_g * 4;
        for (peaks) |pg| {
            try testing.expect(pg > 0 and pg < tc.max_g);
            probed_max = @max(probed_max, hy4_config.indexScoreRowsPerTile(tc.rows, pg) * pg * 4);
        }
        var g: u64 = 1;
        while (g <= tc.max_g) : (g += 1) {
            const sheet = hy4_config.indexScoreRowsPerTile(tc.rows, g) * g * 4;
            try testing.expect(sheet <= hy4_config.index_score_sheet_bytes);
            try testing.expect(sheet <= probed_max);
        }
    }
}

test "hy4 kernel_contracts: Chain, Absorb, and HcMixNorm fits agree 1:1 with metallib fcFilter" {
    const kc = @import("kernel_contracts.zig");
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    // 1. Chain: direct steel scores/values + swiglu_finish_prepare_i8 + gated_prepared_into.
    const sc_dir_ins = [_]catalog.RuntimeInput{
        .{ .name = "ql", .dtype = .float32 },
        .{ .name = "qp", .dtype = .float32 },
        .{ .name = "c", .dtype = .bfloat16 },
        .{ .name = "pe", .dtype = .bfloat16 },
        .{ .name = "cf", .dtype = .bfloat16 },
        .{ .name = "pef", .dtype = .bfloat16 },
        .{ .name = "rows", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    const sv_dir_ins = [_]catalog.RuntimeInput{
        .{ .name = "pp", .dtype = .float32 },
        .{ .name = "c", .dtype = .bfloat16 },
        .{ .name = "cf", .dtype = .bfloat16 },
        .{ .name = "rows", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    for ([_]i32{ 16, 32, 64, 96 }) |h| {
        for ([_]i32{ 16, 32, 128, 512 }) |n| {
            for ([_]i32{ 32, 64, 512 }) |lat| {
                for ([_]i32{ 0, 32, 64, 96 }) |rope| {
                    const fits = kc.Chain.fits(.{ .h = h, .n = n, .lat = lat, .rope = rope });
                    if (fits) {
                        const sp = kc.Chain.steelPlan(h, n, lat).?;
                        const vp = kc.Chain.steelPlan(h, lat, n).?;
                        const sc_targs = [_]catalog.RuntimeTarg{
                            .{ .name = "N", .value = .{ .int = n } },
                            .{ .name = "R", .value = .{ .int = rope } },
                            .{ .name = "MODE", .value = .{ .int = 0 } },
                            .{ .name = "H", .value = .{ .int = h } },
                            .{ .name = "NPART", .value = .{ .int = sp.parts } },
                            .{ .name = "PK", .value = .{ .int = sp.pk } },
                        };
                        const sv_targs = [_]catalog.RuntimeTarg{
                            .{ .name = "W", .value = .{ .int = lat } },
                            .{ .name = "MODE", .value = .{ .int = 0 } },
                            .{ .name = "KSG", .value = .{ .int = 1 } },
                            .{ .name = "H", .value = .{ .int = h } },
                            .{ .name = "NPART", .value = .{ .int = vp.parts } },
                            .{ .name = "PK", .value = .{ .int = vp.pk } },
                        };
                        try testing.expect(catalog.resolve("sushi_hy4_steel_scores_direct", &sc_dir_ins, &.{.float32}, &sc_targs, &res));
                        try testing.expect(catalog.resolve("sushi_hy4_steel_values_direct", &sv_dir_ins, &.{.float32}, &sv_targs, &res));
                    }
                }
            }
        }
    }
    // Out-of-contract Chain FCs are rejected by metallib.
    const bad_sc_targs = [_]catalog.RuntimeTarg{
        .{ .name = "N", .value = .{ .int = 24 } },
        .{ .name = "R", .value = .{ .int = 64 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
        .{ .name = "H", .value = .{ .int = 32 } },
        .{ .name = "NPART", .value = .{ .int = 1 } },
        .{ .name = "PK", .value = .{ .int = 512 } },
    };
    try testing.expect(!catalog.resolve("sushi_hy4_steel_scores_direct", &sc_dir_ins, &.{.float32}, &bad_sc_targs, &res));

    // 2. Absorb: GEMV, wide SG, and NAX (q, v, gated, prepared) runtime-accepted configs resolve in metallib.
    const abs_q_ins = [_]catalog.RuntimeInput{ .{ .name = "kvb", .dtype = .bfloat16 }, .{ .name = "q", .dtype = .float32 } };
    const abs_v_ins = [_]catalog.RuntimeInput{ .{ .name = "kvb", .dtype = .bfloat16 }, .{ .name = "u", .dtype = .float32 } };
    const abs_prep_ins = [_]catalog.RuntimeInput{
        .{ .name = "kvb", .dtype = .bfloat16 },
        .{ .name = "u", .dtype = .float32 },
        .{ .name = "gate", .dtype = .bfloat16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "row0", .dtype = .int32 },
    };
    for ([_]struct { heads: i32, nope: i32, v: i32, lat: i32 }{
        .{ .heads = 32, .nope = 192, .v = 256, .lat = 512 },
        .{ .heads = 64, .nope = 192, .v = 256, .lat = 512 },
        .{ .heads = 32, .nope = 128, .v = 128, .lat = 256 },
        .{ .heads = 32, .nope = 16, .v = 64, .lat = 64 },
    }) |g| {
        const gemv_ok = kc.Absorb.fits(.{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.lat, .rows = 4, .mode = .gemv });
        const q_gemv_targs = [_]catalog.RuntimeTarg{
            .{ .name = "TW", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RT", .value = .{ .int = 4 } },
            .{ .name = "NSG", .value = .{ .int = kc.Absorb.gemvTSimdgroups(g.lat) } },
            .{ .name = "HEADS", .value = .{ .int = g.heads } },
            .{ .name = "ROWS", .value = .{ .int = g.nope + g.v } },
            .{ .name = "NOPE", .value = .{ .int = g.nope } },
            .{ .name = "VDIM", .value = .{ .int = g.v } },
            .{ .name = "LAT", .value = .{ .int = g.lat } },
            .{ .name = "QS", .value = .{ .int = g.nope } },
            .{ .name = "R", .value = .{ .int = 4 } },
            .{ .name = "ROW_MAJOR", .value = .{ .boolean = false } },
        };
        try testing.expectEqual(gemv_ok, catalog.resolve("sushi_hy4_absorb_q", &abs_q_ins, &.{.float32}, &q_gemv_targs, &res));
        try testing.expectEqual(gemv_ok, catalog.resolve("sushi_hy4_absorb_v", &abs_v_ins, &.{.float32}, &q_gemv_targs, &res));

        const sg_ok = kc.Absorb.fits(.{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.lat, .rows = 32, .mode = .wide_sg });
        const nax_ok = kc.Absorb.fits(.{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.lat, .mode = .nax });
        const prep_sg_ok = kc.Absorb.fits(.{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.lat, .rows = 32, .mode = .wide_sg, .prepared_into = true });
        const sg_v_targs = [_]catalog.RuntimeTarg{
            .{ .name = "ROWS", .value = .{ .int = g.nope + g.v } },
            .{ .name = "NOPE", .value = .{ .int = g.nope } },
            .{ .name = "VDIM", .value = .{ .int = g.v } },
            .{ .name = "LAT", .value = .{ .int = g.lat } },
        };
        try testing.expectEqual(sg_ok, catalog.resolve("sushi_hy4_absorb_v_sg", &abs_v_ins, &.{.float32}, &sg_v_targs, &res));
        try testing.expectEqual(nax_ok, catalog.resolve("sushi_hy4_absorb_v_nax", &abs_v_ins, &.{.float32}, &sg_v_targs, &res));
        const prep_targs = [_]catalog.RuntimeTarg{
            .{ .name = "HEADS", .value = .{ .int = g.heads } },
            .{ .name = "ROWS", .value = .{ .int = g.nope + g.v } },
            .{ .name = "NOPE", .value = .{ .int = g.nope } },
            .{ .name = "VDIM", .value = .{ .int = g.v } },
            .{ .name = "LAT", .value = .{ .int = g.lat } },
        };
        try testing.expectEqual(prep_sg_ok, catalog.resolve("sushi_hy4_absorb_v_sg_prepared_into", &abs_prep_ins, &.{.float16}, &prep_targs, &res));

        // BF16 NAX absorb kernels (`q_nax_bf16`, `v_nax_gated_bf16`, `v_nax_prepared_into_bf16`).
        const sg_q_targs = [_]catalog.RuntimeTarg{
            .{ .name = "ROWS", .value = .{ .int = g.nope + g.v } },
            .{ .name = "NOPE", .value = .{ .int = g.nope } },
            .{ .name = "LAT", .value = .{ .int = g.lat } },
        };
        try testing.expectEqual(nax_ok, catalog.resolve("sushi_hy4_absorb_q_nax_bf16", &abs_q_ins, &.{.bfloat16}, &sg_q_targs, &res));
        try testing.expect(!catalog.resolve("sushi_hy4_absorb_q_nax_bf16", &abs_q_ins, &.{.float32}, &sg_q_targs, &res));

        const abs_gated_bf16_ins = [_]catalog.RuntimeInput{
            .{ .name = "kvb", .dtype = .bfloat16 },
            .{ .name = "u", .dtype = .bfloat16 },
            .{ .name = "gate", .dtype = .bfloat16 },
            .{ .name = "row0", .dtype = .int32 },
        };
        const abs_gated_f32_ins = [_]catalog.RuntimeInput{
            .{ .name = "kvb", .dtype = .bfloat16 },
            .{ .name = "u", .dtype = .float32 },
            .{ .name = "gate", .dtype = .bfloat16 },
            .{ .name = "row0", .dtype = .int32 },
        };
        for ([_]catalog.Dtype{ .float32, .bfloat16 }) |odt| {
            const gated_targs = [_]catalog.RuntimeTarg{
                .{ .name = "OT", .value = .{ .dtype = odt } },
                .{ .name = "HEADS", .value = .{ .int = g.heads } },
                .{ .name = "ROWS", .value = .{ .int = g.nope + g.v } },
                .{ .name = "NOPE", .value = .{ .int = g.nope } },
                .{ .name = "VDIM", .value = .{ .int = g.v } },
                .{ .name = "LAT", .value = .{ .int = g.lat } },
            };
            try testing.expectEqual(nax_ok, catalog.resolve("sushi_hy4_absorb_v_nax_gated_bf16", &abs_gated_bf16_ins, &.{odt}, &gated_targs, &res));
            try testing.expect(!catalog.resolve("sushi_hy4_absorb_v_nax_gated_bf16", &abs_gated_f32_ins, &.{odt}, &gated_targs, &res));
        }

        const abs_prep_bf16_ins = [_]catalog.RuntimeInput{
            .{ .name = "kvb", .dtype = .bfloat16 },
            .{ .name = "u", .dtype = .bfloat16 },
            .{ .name = "gate", .dtype = .bfloat16 },
            .{ .name = "suh", .dtype = .float16 },
            .{ .name = "row0", .dtype = .int32 },
        };
        const prep_nax_ok = kc.Absorb.fits(.{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.lat, .mode = .nax, .prepared_into = true });
        try testing.expectEqual(prep_nax_ok, catalog.resolve("sushi_hy4_absorb_v_nax_prepared_into_bf16", &abs_prep_bf16_ins, &.{.float16}, &prep_targs, &res));
        try testing.expect(!catalog.resolve("sushi_hy4_absorb_v_nax_prepared_into_bf16", &abs_prep_ins, &.{.float16}, &prep_targs, &res));
    }

    // 2b. NAX BF16 range attention (`sushi_hy4_attn_range_bf16`, L=512, R=64, HB=16, KT=16, NSG=9, BQ=2).
    const attn_bf16_targs = [_]catalog.RuntimeTarg{
        .{ .name = "L", .value = .{ .int = 512 } },
        .{ .name = "R", .value = .{ .int = 64 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 9 } },
        .{ .name = "BQ", .value = .{ .int = 2 } },
    };
    for ([_]catalog.Dtype{ .float32, .bfloat16 }) |sink_dt| {
        const attn_bf16_ins = [_]catalog.RuntimeInput{
            .{ .name = "ql", .dtype = .bfloat16 },
            .{ .name = "qp", .dtype = .float32 },
            .{ .name = "kc", .dtype = .bfloat16 },
            .{ .name = "kp", .dtype = .bfloat16 },
            .{ .name = "sink", .dtype = sink_dt },
            .{ .name = "meta", .dtype = .int32 },
        };
        try testing.expect(catalog.resolve("sushi_hy4_attn_range_bf16", &attn_bf16_ins, &.{.bfloat16}, &attn_bf16_targs, &res));
        try testing.expect(!catalog.resolve("sushi_hy4_attn_range_bf16", &attn_bf16_ins, &.{.float32}, &attn_bf16_targs, &res));
        var bad_ql = attn_bf16_ins;
        bad_ql[0].dtype = .float32;
        try testing.expect(!catalog.resolve("sushi_hy4_attn_range_bf16", &bad_ql, &.{.bfloat16}, &attn_bf16_targs, &res));
    }
    const attn_bf16_ins_f32s = [_]catalog.RuntimeInput{
        .{ .name = "ql", .dtype = .bfloat16 },
        .{ .name = "qp", .dtype = .float32 },
        .{ .name = "kc", .dtype = .bfloat16 },
        .{ .name = "kp", .dtype = .bfloat16 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    for ([_]struct { idx: usize, val: i32 }{
        .{ .idx = 0, .val = 256 }, // L != 512
        .{ .idx = 1, .val = 32 }, // R != 64
        .{ .idx = 3, .val = 32 }, // KT != 16
        .{ .idx = 4, .val = 5 }, // NSG != 9
        .{ .idx = 5, .val = 1 }, // BQ != 2
    }) |bad| {
        var t = attn_bf16_targs;
        t[bad.idx].value = .{ .int = bad.val };
        try testing.expect(!catalog.resolve("sushi_hy4_attn_range_bf16", &attn_bf16_ins_f32s, &.{.bfloat16}, &t, &res));
    }

    // 3. HcMixNorm: all 7 narrow/wide forms + hc_ident_mix_expand parity.
    const hc_plain_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
    };
    const hc_parts_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "op", .dtype = .float32 },
        .{ .name = "osvh", .dtype = .float16 },
        .{ .name = "ow", .dtype = .bfloat16 },
        .{ .name = "pin", .dtype = .float32 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
    };
    for ([_]i32{ 16, 256, 512, 1024, 1536 }) |tg| {
        for ([_]i32{ 0, 64, 3072, 3200 }) |d| {
            const plain_targs = [_]catalog.RuntimeTarg{
                .{ .name = "TG", .value = .{ .int = tg } },
                .{ .name = "HC", .value = .{ .int = 4 } },
                .{ .name = "MIXN", .value = .{ .int = 8 } },
                .{ .name = "D", .value = .{ .int = d } },
            };
            try testing.expectEqual(
                kc.HcMixNorm.fits(.{ .tg = tg, .d = d, .form = .plain }),
                catalog.resolve("sushi_hy4_hc_mix_norm", &hc_plain_ins, &.{ .float32, .float32 }, &plain_targs, &res),
            );
            const parts_targs = plain_targs ++ [_]catalog.RuntimeTarg{
                .{ .name = "OSPLIT", .value = .{ .int = 8 } },
                .{ .name = "OEPS", .value = .{ .int = 0 } },
            };
            try testing.expectEqual(
                kc.HcMixNorm.fits(.{ .tg = tg, .d = d, .form = .expand_parts, .osplit = 8 }),
                catalog.resolve("sushi_hy4_hc_expand_parts_mix_norm", &hc_parts_ins, &.{ .float32, .float32, .float32 }, &parts_targs, &res),
            );
        }
    }
}

test "hy4 kernel_contracts: Chain.steelValuesFits agrees 1:1 with sushi_hy4_steel_values_groups and sushi_hy4_steel_values metallib fcFilter" {
    const kc = @import("kernel_contracts.zig");
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    const sv_ins = [_]catalog.RuntimeInput{
        .{ .name = "pp", .dtype = .float32 },
        .{ .name = "c", .dtype = .float32 },
    };

    // Valid N=16, W=512: steelValuesFits(64, 16, 512) == true (steelPlan(64, 512, 16) = {parts:1, pk:16}),
    // matching hy4_chain.steelValuesGroups's exact RuntimeTargs, yet metallib fcFilterFor(.steel_values_groups)
    // wrongly enforces `n >= 32` and rejects it (causing late runtime JIT compilation).
    try testing.expect(kc.Chain.steelValuesFits(64, 16, 512));
    const plan16 = kc.Chain.steelPlan(64, 512, 16).?;
    const grp_n16_targs = [_]catalog.RuntimeTarg{
        .{ .name = "W", .value = .{ .int = 512 } },
        .{ .name = "N", .value = .{ .int = 16 } },
        .{ .name = "H", .value = .{ .int = 64 } },
        .{ .name = "U", .value = .{ .int = 2 } },
        .{ .name = "NPART", .value = .{ .int = plan16.parts } },
        .{ .name = "PK", .value = .{ .int = plan16.pk } },
    };
    try testing.expect(catalog.resolve("sushi_hy4_steel_values_groups", &sv_ins, &.{.float32}, &grp_n16_targs, &res));

    // Invalid W in {8, 16, 24} (< 32): steelValuesFits is false, and both fcFilters must reject them.
    for ([_]i32{ 8, 16, 24 }) |bad_w| {
        try testing.expect(!kc.Chain.steelValuesFits(64, 32, bad_w));
        const g_t = [_]catalog.RuntimeTarg{
            .{ .name = "W", .value = .{ .int = bad_w } },
            .{ .name = "N", .value = .{ .int = 32 } },
            .{ .name = "H", .value = .{ .int = 64 } },
            .{ .name = "U", .value = .{ .int = 4 } },
            .{ .name = "NPART", .value = .{ .int = 1 } },
            .{ .name = "PK", .value = .{ .int = 32 } },
        };
        try testing.expect(!catalog.resolve("sushi_hy4_steel_values_groups", &sv_ins, &.{.float32}, &g_t, &res));
        const s_t = [_]catalog.RuntimeTarg{
            .{ .name = "W", .value = .{ .int = bad_w } },
            .{ .name = "PA", .value = .{ .int = 0 } },
            .{ .name = "CA", .value = .{ .int = 0 } },
            .{ .name = "H", .value = .{ .int = 64 } },
            .{ .name = "U", .value = .{ .int = 4 } },
            .{ .name = "NPART", .value = .{ .int = 1 } },
            .{ .name = "PK", .value = .{ .int = 32 } },
        };
        try testing.expect(!catalog.resolve("sushi_hy4_steel_values", &sv_ins, &.{.float32}, &s_t, &res));
    }
    const grp_w16_targs = [_]catalog.RuntimeTarg{
        .{ .name = "W", .value = .{ .int = 16 } },
        .{ .name = "N", .value = .{ .int = 32 } },
        .{ .name = "H", .value = .{ .int = 64 } },
        .{ .name = "U", .value = .{ .int = 4 } },
        .{ .name = "NPART", .value = .{ .int = 1 } },
        .{ .name = "PK", .value = .{ .int = 32 } },
    };
    try testing.expect(!catalog.resolve("sushi_hy4_steel_values_groups", &sv_ins, &.{.float32}, &grp_w16_targs, &res));

    const solo_w16_targs = [_]catalog.RuntimeTarg{
        .{ .name = "W", .value = .{ .int = 16 } },
        .{ .name = "PA", .value = .{ .int = 0 } },
        .{ .name = "CA", .value = .{ .int = 0 } },
        .{ .name = "H", .value = .{ .int = 64 } },
        .{ .name = "U", .value = .{ .int = 4 } },
        .{ .name = "NPART", .value = .{ .int = 1 } },
        .{ .name = "PK", .value = .{ .int = 32 } },
    };
    try testing.expect(!catalog.resolve("sushi_hy4_steel_values", &sv_ins, &.{.float32}, &solo_w16_targs, &res));
}

test "hy4.1 expert_bias: ExpertBiasSpec, unified scale, auto parity, packed [2*E] math, and gap calibration" {
    const hy4_arch = @import("arch.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const eb_preset = @import("../expert_bias/preset.zig");
    const eb_contract = @import("../expert_bias/contract.zig");
    const eb_math = @import("../expert_bias/math.zig");
    const eb_auto = @import("../expert_bias/bias_auto.zig");

    // 1. Sealed ExpertBiasSpec + expert_bias_token + CacheBiasScale.unified + expertStream auto parity.
    comptime eb_contract.verifyBound(hy4_arch.ExpertBiasSpec, hy4_arch.expert_bias_token);
    try testing.expect(hy4_arch.expert_bias_token.isValid());
    try testing.expectEqualStrings("hy4flash", hy4_arch.expert_bias_token.arch);
    try testing.expectEqual(eb_preset.CacheBiasScale.unified, hy4_arch.cache_bias_scale);
    try testing.expectEqual(eb_preset.CacheBiasScale.unified, hy4_arch.expert_bias_token.preset_scale);

    const stq_cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4 };
    const bf16_cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
    try testing.expectEqual(eb_contract.RouterScoreKind.positive_score_with_bias, hy4_arch.ExpertBiasSpec.routerScoreKind(&stq_cfg).?);
    try testing.expectEqual(@as(?eb_contract.RouterScoreKind, null), hy4_arch.ExpertBiasSpec.routerScoreKind(&bf16_cfg));
    const stq_traits = hy4_arch.expertStream(&stq_cfg);
    try testing.expect(stq_traits.cache_bias);
    const bf16_traits = hy4_arch.expertStream(&bf16_cfg);
    try testing.expect(!bf16_traits.cache_bias);

    // 2. hy4_route biasWidthValid accepts [E] and [2*E] and rejects invalid widths.
    try testing.expect(hy4_types.biasWidthValid(512, 512));
    try testing.expect(hy4_types.biasWidthValid(1024, 512));
    try testing.expect(!hy4_types.biasWidthValid(0, 0));
    try testing.expect(!hy4_types.biasWidthValid(0, 512));
    try testing.expect(!hy4_types.biasWidthValid(511, 512));
    try testing.expect(!hy4_types.biasWidthValid(513, 512));
    try testing.expect(!hy4_types.biasWidthValid(1536, 512));

    // 3. Hy4 bias distribution with -0.4567 negative outlier (L30) + -INFINITY dropped expert:
    //    q05 anchor ignores outlier & -INFINITY, and packed [2*E] fma(s, mult, eff_bias) matches applyScoreBias.
    const n_exp = 21;
    var base_bias: [n_exp]f32 = undefined;
    var scores: [n_exp]f32 = undefined;
    var cached_map: [n_exp]i32 = undefined;
    for (0..n_exp) |e| {
        base_bias[e] = 0.01 + 0.002 * @as(f32, @floatFromInt(e));
        scores[e] = 0.15 + 0.03 * @as(f32, @floatFromInt(e));
        cached_map[e] = if (e % 3 == 0) @intCast(e) else -1;
    }
    base_bias[0] = -0.4567;
    base_bias[n_exp - 1] = -std.math.inf(f32);
    var scratch: [n_exp]f32 = undefined;
    const b0 = eb_math.biasAnchorQ05(&base_bias, &scratch);
    try testing.expectApproxEqAbs(@as(f32, 0.012), b0, 1e-6);

    var packed_buf: [2 * n_exp]f32 = undefined;
    const delta = eb_preset.CacheBiasScale.unified.resolve(.medium);
    eb_math.fillPackedBias(&cached_map, &base_bias, b0, delta, &packed_buf);
    try testing.expect(std.math.isNegativeInf(packed_buf[n_exp - 1]));
    try testing.expectEqual(@as(f32, 1.0), packed_buf[2 * n_exp - 1]);
    for (0..n_exp) |e| {
        const eff_b = packed_buf[e];
        const mult = packed_buf[n_exp + e];
        const got = @mulAdd(f32, scores[e], mult, eff_b);
        const want = eb_math.applyScoreBias(scores[e], base_bias[e], b0, cached_map[e] >= 0, delta, .positive_score_with_bias);
        if (std.math.isFinite(base_bias[e])) {
            try testing.expectApproxEqAbs(want, got, 1e-6);
        } else {
            try testing.expect(std.math.isNegativeInf(got));
            try testing.expect(std.math.isNegativeInf(want));
        }
    }

    // 4. BiasController.recordSamples (invoked by Engine.biasAutoSampleDelta) with `.positive_score_with_bias`
    //    records exact criticalDeltaGap directly from Hy4 sigmoid scores + outlier bias + -INFINITY dropped expert.
    const eb_ctrl = @import("../expert_bias/controller.zig");
    const delta_gap = eb_math.criticalDeltaGap(&scores, &base_bias, b0, .positive_score_with_bias).?;
    try testing.expect(delta_gap > 0.0 and delta_gap <= eb_math.max_critical_delta);
    var ctrl = eb_ctrl.BiasController.init(testing.allocator, .{
        .layers = 2,
        .experts = n_exp,
        .score_kind = .positive_score_with_bias,
        .target_delta = eb_preset.CacheBiasScale.unified.medium,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer ctrl.deinit();
    ctrl.recordSamples(1, &scores, &base_bias, b0, n_exp);
    try testing.expectEqual(@as(u16, 1), ctrl.calibrator.?.counts[1]);
    try testing.expectApproxEqAbs(delta_gap, ctrl.calibrator.?.samples[1 * eb_auto.samples_per_layer], 1e-6);

    // Warmup suppression (`setWarmup` / `Engine.setBiasWarmup`) blocks synthetic gap samples cleanly.
    ctrl.setWarmup(true);
    ctrl.recordSamples(1, &scores, &base_bias, b0, n_exp);
    try testing.expectEqual(@as(u16, 1), ctrl.calibrator.?.counts[1]);
    ctrl.setWarmup(false);
    ctrl.recordSamples(1, &scores, &base_bias, b0, n_exp);
    try testing.expectEqual(@as(u16, 2), ctrl.calibrator.?.counts[1]);

    // Legacy packDeltaGapRow helper still sanitizes zero/negative/non-finite inputs cleanly to 0.0.
    var gap_row: [n_exp]f32 = undefined;
    hy4_types.packDeltaGapRow(delta_gap, &gap_row);
    var cal = try eb_auto.Calibrator.init(testing.allocator, 2, n_exp);
    defer cal.deinit();
    cal.addGaps(1, &gap_row, n_exp);
    try testing.expectEqual(@as(u16, 1), cal.counts[1]);
    try testing.expectApproxEqAbs(delta_gap, cal.samples[1 * eb_auto.samples_per_layer], 1e-6);
    for ([_]f32{ 0.0, -0.5, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |edge| {
        hy4_types.packDeltaGapRow(edge, &gap_row);
        for (gap_row) |v| try testing.expectEqual(@as(f32, 0.0), v);
    }
}

test "hy4.1 ledger: TP2-aware Engram RowCache scales to 4M/8M on high-RAM hosts while preserving TP1 and explicit overrides" {
    const hy4_ledger = @import("hy4_ledger.zig");
    const flag_value = @import("../flag_value.zig");
    const gib: u64 = 1 << 30;
    const c_bf16 = try hy4_config.parseText(hy4_config.release_config);
    const c_i8 = try parseEdited("\"dtype\": \"bfloat16\",", "\"dtype\": \"bfloat16\", \"engram_tables\": \"sym_i8_row\",");

    // Pure cap function: TP1 invariant (1M >=48 GiB), TP2 scales 1M -> 4M (>=128 GiB) -> 8M (>=192 GiB).
    try testing.expectEqual(@as(u64, 0), hy4_config.engramCacheRowsCapForTpWithEnv(47 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 1 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(0, 2, .{}));
    try testing.expectEqual(@as(u64, 1 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(96 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 4 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(128 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 4 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(191 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 8 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(192 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 8 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(256 * gib, 2, .{}));
    try testing.expectEqual(@as(u64, 1 << 20), hy4_config.engramCacheRowsCapForTpWithEnv(256 * gib, 1, .{}));
    try testing.expectEqual(@as(u64, 512 << 10), hy4_config.engramCacheRowsCapForTpWithEnv(256 * gib, 2, .{ .cache_rows = 512 << 10 }));

    // Ledger integration: TP1 stays 1M; TP2 on 256 GiB (uncapped or 192 GiB ram_budget) gets 8M;
    // TP2 with 128 GiB budget gets 4M; explicit --engram-cache-rows always overrides.
    var cfg: model.ModelConfig = .{
        .model_type = "hy_v4_flash",
        .host_total_mem_bytes = 256 * gib,
    };
    hy4_config.set(&cfg, c_bf16);

    cfg.tp = .{ .rank = 0, .size = 1 };
    try testing.expectEqual(@as(u64, 1 << 20), hy4_ledger.engramCacheRows(&cfg));
    try testing.expectEqual(hy4_config.engramCacheBytesWithCap(c_bf16.engram, 1 << 20), hy4_ledger.engramCacheBytes(&cfg));

    cfg.tp = .{ .rank = 0, .size = 2 };
    try testing.expectEqual(@as(u64, 8 << 20), hy4_ledger.engramCacheRows(&cfg));
    try testing.expectEqual(hy4_config.engramCacheBytesWithCap(c_bf16.engram, 8 << 20), hy4_ledger.engramCacheBytes(&cfg));

    // 192 GiB ram_budget on a 256 GiB studio keeps the 8M TP2 tier.
    cfg.expert_memory_budget_tenths = 1920;
    try testing.expectEqual(@as(u64, 8 << 20), hy4_ledger.engramCacheRows(&cfg));

    // Tighter 128 GiB budget steps down to 4M; 40 GiB budget disables cache cleanly.
    cfg.expert_memory_budget_tenths = 1280;
    try testing.expectEqual(@as(u64, 4 << 20), hy4_ledger.engramCacheRows(&cfg));
    cfg.expert_memory_budget_tenths = 400;
    try testing.expectEqual(@as(u64, 0), hy4_ledger.engramCacheRows(&cfg));

    // Explicit --engram-cache-rows overrides TP2 auto tier, and sym_i8_row bills 98 B/row accurately at 8M.
    cfg.expert_memory_budget_tenths = 0;
    hy4_config.set(&cfg, c_i8);
    try testing.expectEqual(4 * engram_store.RowCache.bytesFor(8 << 20, 98, 0), hy4_ledger.engramCacheBytes(&cfg));
    cfg.overrides.engram_cache_rows = flag_value.EngramRows.parse("256K").?;
    try testing.expectEqual(@as(u64, 256 << 10), hy4_ledger.engramCacheRows(&cfg));
    try testing.expectEqual(4 * engram_store.RowCache.bytesFor(256 << 10, 98, 0), hy4_ledger.engramCacheBytes(&cfg));
}

test "hy4.1 horizontal fronts: HorizontalSpec metadata, HorizontalGridParams math, metallib resolve parity, and env gate" {
    const msl = @import("msl.zig");
    const hy4_metallib = @import("metallib.zig");
    const hy4_row = @import("hy4_row.zig");
    const custom = @import("../tensor/metallib_custom.zig");
    const metal_compose = @import("../metal_compose.zig");

    // 1. Comptime HorizontalSpec contracts for both fused decode fronts.
    try testing.expectEqual(metal_compose.ExecUnit.simd, msl.horiz.gemv_spec.exec_unit);
    try testing.expectEqual(@as(u16, 64), msl.horiz.gemv_spec.threads_per_tg);
    try testing.expectEqual(@as(u32, 0), msl.horiz.gemv_spec.union_tg_bytes);
    try testing.expectEqual(@as(u8, 6), msl.horiz.gemv_spec.total_buffers);
    try testing.expectEqual(@as(u8, 5), msl.horiz.gemv_spec.params_slot);

    try testing.expectEqual(metal_compose.ExecUnit.simd, msl.horiz.wide_spec.exec_unit);
    try testing.expectEqual(@as(u16, 256), msl.horiz.wide_spec.threads_per_tg);
    try testing.expectEqual(@as(u32, 512), msl.horiz.wide_spec.union_tg_bytes);
    try testing.expectEqual(@as(u8, 6), msl.horiz.wide_spec.total_buffers);
    try testing.expectEqual(@as(u8, 5), msl.horiz.wide_spec.params_slot);

    const gemv_hdr = comptime msl.horiz.gemv_spec.mslHeader();
    try testing.expect(std.mem.indexOf(u8, gemv_hdr, "struct HorizontalGridParams") != null);
    try testing.expect(std.mem.indexOf(u8, gemv_hdr, "namespace hz_hy4_gemv_a__hy4_gemv_b") != null);
    try testing.expect(std.mem.indexOf(u8, gemv_hdr, "union TgUnion") != null);

    const wide_hdr = comptime msl.horiz.wide_spec.mslHeader();
    try testing.expect(std.mem.indexOf(u8, wide_hdr, "struct HorizontalGridParams") != null);
    try testing.expect(std.mem.indexOf(u8, wide_hdr, "namespace hz_hy4_wide_a__hy4_wide_b") != null);
    try testing.expect(std.mem.indexOf(u8, wide_hdr, "float tgp[8 * 4 * 4]") != null);
    try testing.expect(std.mem.indexOf(u8, wide_hdr, "static_assert(sizeof(TgUnion) <= 512") != null);

    // 2. HorizontalGridParams 32 B grid math across production Hy4.1-Flash shapes.
    try testing.expectEqual(@as(usize, 32), @sizeOf(metal_compose.HorizontalGridParams));
    const qa_kva = hy4_row.gemvHorizGrid(1024, 576, false);
    try testing.expectEqual(@as(u32, 256), qa_kva.ax);
    try testing.expectEqual(@as(u32, 144), qa_kva.bx);
    try testing.expectEqual(@as(u32, 400), qa_kva.totalThreadgroups());
    try testing.expectEqual(@as(u32, 0), qa_kva.b_first);

    const gate_up = hy4_row.gemvHorizGrid(1536, 1536, true);
    try testing.expectEqual(@as(u32, 384), gate_up.ax);
    try testing.expectEqual(@as(u32, 384), gate_up.bx);
    try testing.expectEqual(@as(u32, 768), gate_up.totalThreadgroups());
    try testing.expectEqual(@as(u32, 1), gate_up.b_first);

    const tk_hw = hy4_row.wideHorizGrid(128, 16, false);
    try testing.expectEqual(@as(u32, 32), tk_hw.ax);
    try testing.expectEqual(@as(u32, 4), tk_hw.bx);
    try testing.expectEqual(@as(u32, 36), tk_hw.totalThreadgroups());

    // 3. Row bucket selection + metallib_custom.resolveSpecs exact fnName & FC-slot parity.
    for ([_]struct { r: c_int, rb: c_int }{
        .{ .r = 1, .rb = 1 },
        .{ .r = 2, .rb = 4 },
        .{ .r = 4, .rb = 4 },
        .{ .r = 5, .rb = 8 },
        .{ .r = 8, .rb = 8 },
    }) |tc| {
        try testing.expectEqual(tc.rb, hy4_row.gemvHorizBucket(tc.r));
        var resolved: custom.Resolved = .{};
        const inputs = [_]custom.RuntimeInput{
            .{ .name = "w_a", .dtype = .bfloat16 },
            .{ .name = "w_b", .dtype = .bfloat16 },
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "hgrid_raw", .dtype = .uint32 },
        };
        const outs = [_]custom.Dtype{ .bfloat16, .bfloat16 };
        const targs = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = tc.rb } },
            .{ .name = "R", .value = .{ .int = tc.r } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = 3072 } },
        };
        try testing.expect(custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_gemv_horiz", &inputs, &outs, &targs, &resolved));
        try testing.expectEqualStrings(hy4_row.gemvHorizFnName(tc.r), resolved.fnName());
        try testing.expectEqual(@as(usize, 4), resolved.n_ints);
        try testing.expectEqual(@as(i32, tc.r), resolved.ints[0].value);
        try testing.expectEqual(@as(i32, @backingInt(custom.Dtype.float32)), resolved.ints[1].value);
        try testing.expectEqual(@as(i32, @backingInt(custom.Dtype.bfloat16)), resolved.ints[2].value);
        try testing.expectEqual(@as(i32, 3072), resolved.ints[3].value);
    }

    for ([_]struct { r: c_int, rb: c_int }{
        .{ .r = 1, .rb = 1 },
        .{ .r = 2, .rb = 4 },
        .{ .r = 4, .rb = 4 },
    }) |tc| {
        try testing.expectEqual(tc.rb, hy4_row.wideHorizBucket(tc.r));
        var resolved: custom.Resolved = .{};
        const inputs = [_]custom.RuntimeInput{
            .{ .name = "w_a", .dtype = .bfloat16 },
            .{ .name = "w_b", .dtype = .bfloat16 },
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "hgrid_raw", .dtype = .uint32 },
        };
        const outs = [_]custom.Dtype{ .float32, .float32 };
        const targs = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = tc.rb } },
            .{ .name = "R", .value = .{ .int = tc.r } },
            .{ .name = "K", .value = .{ .int = 3072 } },
        };
        try testing.expect(custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_row_horiz_wide", &inputs, &outs, &targs, &resolved));
        try testing.expectEqualStrings(hy4_row.wideHorizFnName(tc.r), resolved.fnName());
        try testing.expectEqual(@as(usize, 2), resolved.n_ints);
        try testing.expectEqual(@as(i32, tc.r), resolved.ints[0].value);
        try testing.expectEqual(@as(i32, 3072), resolved.ints[1].value);
    }

    // 3b. fc_filter rejects invalid R (> RB, 0, > max) and non-aligned K.
    {
        var bad_res: custom.Resolved = .{};
        const g_in = [_]custom.RuntimeInput{
            .{ .name = "w_a", .dtype = .bfloat16 },
            .{ .name = "w_b", .dtype = .bfloat16 },
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "hgrid_raw", .dtype = .uint32 },
        };
        const g_out = [_]custom.Dtype{ .bfloat16, .bfloat16 };
        const bad_r_gt_rb = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = 4 } },
            .{ .name = "R", .value = .{ .int = 5 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = 3072 } },
        };
        try testing.expect(!custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_gemv_horiz", &g_in, &g_out, &bad_r_gt_rb, &bad_res));
        const bad_k_gemv = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = 4 } },
            .{ .name = "R", .value = .{ .int = 4 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = 3076 } },
        };
        try testing.expect(!custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_gemv_horiz", &g_in, &g_out, &bad_k_gemv, &bad_res));

        const w_in = [_]custom.RuntimeInput{
            .{ .name = "w_a", .dtype = .bfloat16 },
            .{ .name = "w_b", .dtype = .bfloat16 },
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "hgrid_raw", .dtype = .uint32 },
        };
        const w_out = [_]custom.Dtype{ .float32, .float32 };
        const bad_r_wide = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = 4 } },
            .{ .name = "R", .value = .{ .int = 5 } },
            .{ .name = "K", .value = .{ .int = 3072 } },
        };
        try testing.expect(!custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_row_horiz_wide", &w_in, &w_out, &bad_r_wide, &bad_res));
        const bad_k_wide = [_]custom.RuntimeTarg{
            .{ .name = "RB", .value = .{ .int = 4 } },
            .{ .name = "R", .value = .{ .int = 4 } },
            .{ .name = "K", .value = .{ .int = 3070 } },
        };
        try testing.expect(!custom.resolveSpecs(hy4_metallib.specs, "sushi_hy4_row_horiz_wide", &w_in, &w_out, &bad_k_wide, &bad_res));
    }

    // 4. SUSHI_HY4_HORIZ_FRONT env gate (default ON; 0/false/off/no disables) + Cooler addRecipeEnv digest parity.
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const key: [*:0]const u8 = "SUSHI_HY4_HORIZ_FRONT";
    const saved = if (std.c.getenv(key)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| testing.allocator.free(v);
    defer _ = if (saved) |v| env.setenv(key, v, 1) else env.unsetenv(key);

    _ = env.unsetenv(key);
    try testing.expect(hy4_row.horizFrontOn());
    try testing.expect(cooler_pipelines.hy4HorizFrontOn());
    var d_def: manifest.Digest = .{};
    cooler_pipelines.addRecipeEnv(&d_def);
    const h_def = d_def.hex();

    _ = env.setenv(key, "1", 1);
    try testing.expect(hy4_row.horizFrontOn());
    try testing.expect(cooler_pipelines.hy4HorizFrontOn());
    var d_on: manifest.Digest = .{};
    cooler_pipelines.addRecipeEnv(&d_on);
    try testing.expectEqualStrings(&h_def, &d_on.hex());

    _ = env.setenv(key, "0", 1);
    try testing.expect(!hy4_row.horizFrontOn());
    try testing.expect(!cooler_pipelines.hy4HorizFrontOn());
    var d_off0: manifest.Digest = .{};
    cooler_pipelines.addRecipeEnv(&d_off0);
    const h_off0 = d_off0.hex();
    try testing.expect(!std.mem.eql(u8, &h_def, &h_off0));

    for ([_][*:0]const u8{ "false", "FALSE", "off", "no" }) |off_val| {
        _ = env.setenv(key, off_val, 1);
        try testing.expect(!hy4_row.horizFrontOn());
        try testing.expect(!cooler_pipelines.hy4HorizFrontOn());
        var d_off: manifest.Digest = .{};
        cooler_pipelines.addRecipeEnv(&d_off);
        try testing.expectEqualStrings(&h_off0, &d_off.hex());
    }
}

test "hy4.1 seats: parsePrefixCacheSeats and resolvedSeatCount gate decoupling on byte-budgeted RAM cache" {
    const arch_config = @import("../arch/config.zig");
    const max_seats = @import("../arch/prefix_controller.zig").max;

    // 1. Env parser: unset/empty/invalid -> default 16; <=0 & negative overflow -> 0; positive overflow -> maxInt.
    try testing.expectEqual(@as(usize, 16), hy4_config.parsePrefixCacheSeats(null));
    try testing.expectEqual(@as(usize, 16), hy4_config.parsePrefixCacheSeats(""));
    try testing.expectEqual(@as(usize, 16), hy4_config.parsePrefixCacheSeats("   \t "));
    try testing.expectEqual(@as(usize, 16), hy4_config.parsePrefixCacheSeats("abc"));
    try testing.expectEqual(@as(usize, 16), hy4_config.parsePrefixCacheSeats("-abc"));
    try testing.expectEqual(@as(usize, 0), hy4_config.parsePrefixCacheSeats("0"));
    try testing.expectEqual(@as(usize, 0), hy4_config.parsePrefixCacheSeats("-1"));
    try testing.expectEqual(@as(usize, 0), hy4_config.parsePrefixCacheSeats("-999999999999999999999999999"));
    try testing.expectEqual(@as(usize, 24), hy4_config.parsePrefixCacheSeats(" 24\t"));
    try testing.expectEqual(std.math.maxInt(usize), hy4_config.parsePrefixCacheSeats("999999999999999999999999999"));

    // 2. SSD-only (RAM off) and uncapped RAM (bytes == 0) never decouple past max_concurrent.
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash" };
    try testing.expect(arch_config.decouplesLruSeats(&cfg));
    try testing.expectEqual(@as(u32, 512), arch_config.interleaveChunk(&cfg));
    cfg.prefix_cache.plan.ram = .{ .enabled = false, .bytes = 0, .source = .default };
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, null));
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "32"));
    cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 0, .source = .flag };
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, null));

    // 3. Byte-budgeted RAM (`--prefix-cache-mem > 0`): decouples on single-node multi-slot only.
    cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 4 << 30, .source = .flag };
    try testing.expectEqual(@as(usize, 1), hy4_config.resolvedSeatCount(&cfg, 1, false, max_seats, null));
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, true, max_seats, null));
    try testing.expectEqual(@as(usize, 16), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, null));
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "0"));
    try testing.expectEqual(@as(usize, 4), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "-5"));
    try testing.expectEqual(@as(usize, 8), hy4_config.resolvedSeatCount(&cfg, 8, false, max_seats, "4"));
    try testing.expectEqual(@as(usize, 20), hy4_config.resolvedSeatCount(&cfg, 20, false, max_seats, null));
    try testing.expectEqual(@as(usize, 24), hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "24"));
    try testing.expectEqual(max_seats, hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "999"));
    try testing.expectEqual(max_seats, hy4_config.resolvedSeatCount(&cfg, 4, false, max_seats, "999999999999999999999999999"));
}

test "hy4.1 macro: 4*H*4 poolBytes footprint, chunksWithin headroom, minTail clamp, and macroSpansPoints" {
    const macro_math = @import("../macro_prefill_math.zig");
    const pool_class = @import("../tensor/pool_class.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);
    const mib: u64 = 1 << 20;
    const margin: u64 = 256 * mib;

    // 1. Exact Cooler pool-class pricing of `[W, 4, H] f32` stream + `x` + `post` + `picks`/`weights` rings.
    const footprint = struct {
        fn calc(step: u64, dim: u64, hc: u64, top_k: u64) struct { fixed: u64, per_chunk: u64 } {
            const stream = pool_class.poolBytes(@intCast(step *| hc *| dim *| 4));
            const x_buf = pool_class.poolBytes(@intCast(step *| dim *| 4));
            const post_buf = pool_class.poolBytes(@intCast(step *| hc *| 4));
            const picks_buf = pool_class.poolBytes(@intCast(step *| top_k *| 4));
            const weights_buf = pool_class.poolBytes(@intCast(step *| top_k *| 4));
            return .{ .fixed = stream, .per_chunk = stream +| x_buf +| post_buf +| picks_buf +| weights_buf };
        }
    }.calc;

    const fp_h4096 = footprint(4096, 4096, 4, 16);
    try testing.expect(fp_h4096.fixed >= 4096 * 4 * 4096 * 4); // >= 256 MiB (64 KiB/tok)
    const fp_rel = footprint(4096, c.dim, c.hc_mult, c.top_k);
    try testing.expect(fp_rel.fixed >= 4096 * 4 * 3072 * 4); // >= 192 MiB (48 KiB/tok)

    const ceil: u64 = 64 * 1024 * mib;
    const need4 = fp_rel.fixed + 4 * fp_rel.per_chunk;
    try testing.expectEqual(@as(usize, 4), macro_math.chunksWithinCeiling(margin + need4, ceil, fp_rel.fixed, fp_rel.per_chunk, margin, 4));
    try testing.expectEqual(@as(usize, 3), macro_math.chunksWithinCeiling(margin + need4 - 1, ceil, fp_rel.fixed, fp_rel.per_chunk, margin, 4));
    try testing.expectEqual(@as(usize, 1), macro_math.chunksWithinCeiling(margin, ceil, fp_rel.fixed, fp_rel.per_chunk, margin, 4));
    try testing.expectEqual(@as(usize, 4), macro_math.chunksWithinCeiling(0, 0, fp_rel.fixed, fp_rel.per_chunk, margin, 4));

    // 2. minTail clamping prevents tiny trailing sub-batches from falling below hy4_moe.use_split / window.
    const min_tail_joined: usize = @intCast(@import("hy4_forward_call.zig").fwd.joinedRowsMax());
    const min_tail_win = macro_math.minTailRows(c.window, min_tail_joined);
    try testing.expect(min_tail_joined >= 16);
    try testing.expectEqual(@as(usize, 512), min_tail_win);
    try testing.expectEqual(@as(usize, 8192), macro_math.clampMacroTail(0, 8192 + min_tail_joined, 4096, min_tail_joined));
    try testing.expectEqual(@as(usize, 8192 + min_tail_joined + 1), macro_math.clampMacroTail(0, 8192 + min_tail_joined + 1, 4096, min_tail_joined));
    try testing.expectEqual(@as(usize, 8192), macro_math.clampMacroTail(0, 8192 + 512, 4096, min_tail_win));
    try testing.expectEqual(@as(usize, 8192 + 513), macro_math.clampMacroTail(0, 8192 + 513, 4096, min_tail_win));

    // 3. macroSpansPoints allows Hy4.1-Flash (`macro_captures = true`) to span aligned checkpoint grids.
    try testing.expect(macro_math.macroSpansPoints(true, 16384, 4096, false, true, 4096, 8192, 0));
    try testing.expect(macro_math.macroSpansPoints(true, 16384, 4096, true, true, 4096, 8192, 4096));
    try testing.expect(!macro_math.macroSpansPoints(false, 16384, 4096, false, true, 4096, 8192, 0));
    try testing.expect(!macro_math.macroSpansPoints(true, 16384, 4096, false, true, 4096, 6144, 0));
    try testing.expect(!macro_math.macroSpansPoints(true, 16384, 4096, false, true, 4096, 8192, 1024));
}

test "hy4 BurstArm invariants: envelopeKey, coveringProbes, ledger journal/logits billing, and KvEnv journalRowsCap" {
    const device = @import("sushi_device");
    const hy4_ledger = @import("hy4_ledger.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const hy4_kv = @import("hy4_kv.zig");
    const hy4_weights = @import("hy4_forward_call.zig").weights;
    const manifest = @import("../pipeline_manifest.zig");
    const model_mod = @import("../model.zig");

    const c = try hy4_config.parseText(hy4_config.release_config);

    // 1. EnvelopeKeyInput distinguishes verify_rows_cap=8 vs verify_rows_cap=64 so cached 8-row
    //    wide/sample envelopes can never be restored for a 64-row BurstEdit load.
    const mk: manifest.Key = .{ .scope = "hy4-burst-test01".*, .build = @splat('1') };
    const base_env: hy4_plan.EnvelopeKeyInput = .{
        .manifest_key = mk,
        .reach = 4096,
        .joined = 16,
        .kv = kv_quant.KVQuantConfig.symI8(),
        .verify_rows_cap = hy4_config.verify_rows_max,
    };
    var wide_env = base_env;
    wide_env.verify_rows_cap = hy4_config.burst_verify_rows_max;
    const k8 = hy4_plan.envelopeKey(base_env);
    const k64 = hy4_plan.envelopeKey(wide_env);
    try testing.expect(!std.mem.eql(u8, &k8, &k64));

    // 2. coveringProbesWithBurst covers BurstController cliff widths (16, 32, 33, 40, 64) on `.wide`
    //    + rollback replay widths (15, 31, 39, 63) when burst_verify_cap=64, and omits them when burst_verify_cap=8.
    const specs8 = try hy4_plan.coveringProbesWithBurst(testing.allocator, &c, 4096, 1024, 256, true, true, hy4_config.verify_rows_max);
    defer testing.allocator.free(specs8);
    const specs64 = try hy4_plan.coveringProbesWithBurst(testing.allocator, &c, 4096, 1024, 256, true, true, hy4_config.burst_verify_rows_max);
    defer testing.allocator.free(specs64);
    for ([_]usize{ 16, 32, 33, 40, 64 }) |vr| {
        var found_all_64 = false;
        var found_rep_64 = false;
        for (specs64) |sp| {
            if (sp.rows == vr and sp.readout == .all and sp.phase == .wide) found_all_64 = true;
            if (sp.rows == vr - 1 and sp.readout == .none and sp.phase == .wide) found_rep_64 = true;
        }
        try testing.expect(found_all_64);
        try testing.expect(found_rep_64);
        for (specs8) |sp| {
            try testing.expect(!(sp.rows == vr and sp.readout == .all));
        }
    }

    // 3. hy4_ledger bills expanded journal rings + logits ONLY on resident single-node NAX GPU with DFly2.1,
    //    adding ZERO bytes on streamed (e.g. 32 GB M1 Max), TP, or non-NAX loads.
    var base_cfg: model_mod.ModelConfig = .{
        .model_type = "hy_v4_flash",
        .hidden_size = c.dim,
        .num_hidden_layers = c.layers,
        .vocab_size = c.vocab,
        .expert_streaming = true,
        .expert_resident = false,
        .stream_mtp_head = true,
        .expert_layout = .trellis_k4,
    };
    hy4_config.set(&base_cfg, c);
    var res_cfg = base_cfg;
    res_cfg.expert_resident = true;
    var tp_cfg = res_cfg;
    tp_cfg.tp = .{ .rank = 0, .size = 2 };

    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&res_cfg, true));
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&base_cfg, true));
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&tp_cfg, true));
    }
    {
        const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax.end();
        try testing.expectEqual(@as(u64, hy4_config.burst_verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&res_cfg, true));
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&res_cfg, false));
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&base_cfg, true));
        try testing.expectEqual(@as(u64, hy4_config.verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&tp_cfg, true));
        // Non-streamed resident packs (`expert_streaming == false`) agree with `arch.init` and bill 64 rows.
        var non_stream_cfg = base_cfg;
        non_stream_cfg.expert_streaming = false;
        non_stream_cfg.expert_resident = false;
        try testing.expect(hy4_config.isResidentConfig(&non_stream_cfg));
        try testing.expectEqual(@as(u64, hy4_config.burst_verify_rows_max), hy4_ledger.burstVerifyRowsForConfig(&non_stream_cfg, true));

        const pick8 = hy4_ledger.pickBytesFor(&c, 8);
        const pick64 = hy4_ledger.pickBytesFor(&c, 64);
        const lg16 = hy4_ledger.logitsBytesFor(&c, 16, 8);
        const lg64 = hy4_ledger.logitsBytesFor(&c, 16, 64);
        try testing.expect(pick64 > pick8);
        try testing.expect(lg64 > lg16);

        const res_terms = hy4_ledger.ledgerTerms(&res_cfg, 8, 4096).?;
        const tp_terms = hy4_ledger.ledgerTerms(&tp_cfg, 8, 4096).?;
        const expected_delta = (pick64 - pick8) + (lg64 - lg16) +
            res_terms.per_token * ((hy4_config.burst_verify_rows_max - 1) - (@import("../sampler_draw.zig").max_rows - 1));
        try testing.expectEqual(tp_terms.fixed + expected_delta, res_terms.fixed);
    }

    // 4. hy4_kv.KvEnv.journalRowsCap / journals / keepRowsApplies respect per-model cap without getenv.
    var layers: [hy4_config.max_layers]hy4_weights.Layer = undefined;
    layers[0].indexer = null;
    var tiny_c = c;
    tiny_c.layers = 1; // 1 sliding layer (indexer == null)
    const env8: hy4_kv.KvEnv = .{
        .gpa = testing.allocator,
        .config = tiny_c,
        .s = .{},
        .layers = &layers,
        .head_mix = std.mem.zeroes(@import("hy4_forward_call.zig").fwd.Mix),
        .keep_hidden = true,
        .token_map = &.{},
        .journal_rows_cap = 8,
    };
    var env64 = env8;
    env64.journal_rows_cap = 64;
    try testing.expectEqual(@as(usize, 8), env8.journalRowsCap());
    try testing.expectEqual(@as(usize, 64), env64.journalRowsCap());
    try testing.expect(env8.journals(8));
    try testing.expect(!env8.journals(9));
    try testing.expect(env64.journals(64));
    try testing.expect(!env64.journals(65));

    const states: [hy4_config.max_layers]hy4_kv.LayerState = @splat(.empty);
    const key_j: [hy4_config.max_layers]?@import("../tensor/api.zig").Arr = @splat(null);
    const picks_r: [hy4_config.max_layers][2]?@import("../tensor/api.zig").Arr = @splat(.{ null, null });
    const picks_h: [hy4_config.max_layers]u8 = @splat(0);
    const pt_f: [hy4_kv.point_slots][hy4_config.max_layers][hy4_kv.point_arrays]?@import("../tensor/api.zig").Arr = @splat(@splat(@splat(null)));
    const pt_h: [hy4_kv.point_slots]?@import("../tensor/api.zig").Arr = @splat(null);
    const pt_t: [hy4_kv.point_slots]u32 = @splat(0);
    const dummy_hist: [132]u32 = @splat(0);
    const req_c: hy4_kv.ReqConst = .{
        .state = &states,
        .history = &dummy_hist,
        .pos = 132,
        .kv = kv_quant.KVQuantConfig.symI8(),
        .rows_streams = .{ .ctx = @ptrFromInt(0x1000) },
        .key_journal = &key_j,
        .picks_rows = &picks_r,
        .picks_held = &picks_h,
        .journal_pos = 100,
        .journal_rows = 32,
        .marked = true,
        .epoch = 1,
        .point_fixed = &pt_f,
        .point_hidden = &pt_h,
        .point_take = &pt_t,
    };
    const mark: hy4_kv.Mark = .{ .pos = 100, .epoch = 1, .hidden = true, .span = 32 };
    try testing.expect(!hy4_kv.keepRowsApplies(env8, req_c, &mark, 16));
    try testing.expect(hy4_kv.keepRowsApplies(env64, req_c, &mark, 16));
}

test "hy4flash coolerGap and parseConfig: admit Hy4.1 STQ/BF16 and refuse affine, MXFP4, non-STQ, and legacy Hy4 configs" {
    const cooler_side = @import("../cooler_side.zig");
    const hy4_arch = @import("arch.zig");
    const model_parse = @import("../model_parse.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    // 1. coolerGap admits Hy4.1 STQ (with STQ codebook) and BF16 checkpoints.
    const stq: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .pair1 };
    try testing.expect(cooler_side.formatGap(&stq) == null);
    const stq_spec1: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
    try testing.expect(cooler_side.formatGap(&stq_spec1) == null);
    const stq_std1: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .std1 };
    try testing.expect(cooler_side.formatGap(&stq_std1) == null);
    const bf16: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
    try testing.expect(cooler_side.formatGap(&bf16) == null);

    // 2. coolerGap refuses affine/MXFP4/MXFP8 quantization, per-tensor overrides, non-STQ codebooks, and unsupported layouts.
    const affine4: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .quant_bits = 4 };
    try testing.expect(cooler_side.formatGap(&affine4) != null);
    const mxfp4: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .mxfp4_individual, .quant_bits = 4 };
    try testing.expect(cooler_side.formatGap(&mxfp4) != null);
    const mxfp4_nobits: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .quant_mode = .mxfp4 };
    try testing.expect(cooler_side.formatGap(&mxfp4_nobits) != null);
    const mxfp8_nobits: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .quant_mode = .mxfp8 };
    try testing.expect(cooler_side.formatGap(&mxfp8_nobits) != null);
    const override_only: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .quant_overrides_hash = 1 };
    try testing.expect(cooler_side.formatGap(&override_only) != null);
    const exl3_exp: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .mcg };
    try testing.expect(cooler_side.formatGap(&exl3_exp) != null);
    const exl3_mul1: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .mul1 };
    try testing.expect(cooler_side.formatGap(&exl3_mul1) != null);
    const exl3_alpha: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .alpha };
    try testing.expect(cooler_side.formatGap(&exl3_alpha) != null);
    const exl3_trunk: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .trunk_quant = .{ .codebook = .mcg } };
    try testing.expect(cooler_side.formatGap(&exl3_trunk) != null);
    const indiv_bf16: ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_individual };
    try testing.expect(cooler_side.formatGap(&indiv_bf16) != null);

    // 3. parseConfig admits valid mixed-rate STQ blocks (with tile_order) and refuses non-STQ codebooks,
    //    bad tile_order, HF quantization_config, and legacy Hy4 (non-Hy4.1) configs.
    const parsed_rel = try std.json.parseFromSlice(std.json.Value, testing.allocator, hy4_config.release_config, .{});
    defer parsed_rel.deinit();
    const rel_root = parsed_rel.value.object;
    const rel_text = rel_root.get("text_config").?.object;

    // Valid mixed-rate PAIR1 W16+18 expert_quant (with pair_major tile_order) + SPEC1 trunk_quant succeeds.
    {
        var stq_root = try rel_root.clone(testing.allocator);
        defer stq_root.deinit(testing.allocator);
        const good_eq = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"tile_order\":\"pair_major\",\"format\":\"stq\",\"k\":2.5,\"codebook\":\"pair1\",\"window\":\"16+18\",\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .{});
        defer good_eq.deinit();
        const good_tq = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}", .{});
        defer good_tq.deinit();
        try stq_root.put(testing.allocator, "expert_quant", good_eq.value);
        try stq_root.put(testing.allocator, "trunk_quant", good_tq.value);
        var cfg_ok: ModelConfig = .{};
        try hy4_arch.parseConfig(&cfg_ok, stq_root, rel_text);
        try testing.expect(cooler_side.formatGap(&cfg_ok) == null);
    }

    // Invalid expert_quant tile_order is refused at parseConfig time.
    {
        var bad_to_root = try rel_root.clone(testing.allocator);
        defer bad_to_root.deinit(testing.allocator);
        const bad_to = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"tile_order\":\"pack\",\"format\":\"stq\",\"k\":4,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .{});
        defer bad_to.deinit();
        try bad_to_root.put(testing.allocator, "expert_quant", bad_to.value);
        var cfg_bad_to: ModelConfig = .{};
        try expectError(error.TrellisTileOrderUnsupported, hy4_arch.parseConfig(&cfg_bad_to, bad_to_root, rel_text));
    }

    // Non-STQ expert_quant (EXL3 mcg/mul1/alpha) and trunk_quant are refused at parseConfig time.
    for ([_][]const u8{
        "{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}",
        "{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mul1\",\"window\":16}",
        "{\"format\":\"exl3\",\"k\":2,\"codebook\":\"alpha\",\"window\":15}",
    }) |bad_json| {
        const bad_q = try std.json.parseFromSlice(std.json.Value, testing.allocator, bad_json, .{});
        defer bad_q.deinit();
        var bad_exp_root = try rel_root.clone(testing.allocator);
        defer bad_exp_root.deinit(testing.allocator);
        try bad_exp_root.put(testing.allocator, "expert_quant", bad_q.value);
        var cfg_bad_exp: ModelConfig = .{};
        try expectError(error.UnsupportedHy4Config, hy4_arch.parseConfig(&cfg_bad_exp, bad_exp_root, rel_text));

        var bad_trunk_root = try rel_root.clone(testing.allocator);
        defer bad_trunk_root.deinit(testing.allocator);
        try bad_trunk_root.put(testing.allocator, "trunk_quant", bad_q.value);
        var cfg_bad_trunk: ModelConfig = .{};
        try expectError(error.UnsupportedHy4Config, hy4_arch.parseConfig(&cfg_bad_trunk, bad_trunk_root, rel_text));
    }

    // HF quantization_config (e.g. FP8/MXFP4/AWQ without `quantization`) is refused cleanly by coolerGap.
    {
        var qcfg_root = try rel_root.clone(testing.allocator);
        defer qcfg_root.deinit(testing.allocator);
        const qc = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"quant_method\":\"fp8\"}", .{});
        defer qc.deinit();
        try qcfg_root.put(testing.allocator, "quantization_config", qc.value);
        var cfg_qc: ModelConfig = .{};
        try hy4_arch.parseConfig(&cfg_qc, qcfg_root, rel_text);
        try testing.expect(cooler_side.formatGap(&cfg_qc) != null);
    }

    // Legacy Hy4 v4.0 (missing DFly2.1 / Hy4.1 contract fields) is refused with UnsupportedHy4Config.
    const legacy = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"model_type\":\"hy_v4_flash\",\"vocab_size\":120000,\"hidden_size\":3072,\"num_hidden_layers\":32,\"rms_norm_eps\":1e-5,\"max_position_embeddings\":32768,\"bos_token_id\":0,\"eos_token_id\":1,\"pad_token_id\":2,\"hidden_act\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false}", .{});
    defer legacy.deinit();
    var cfg_legacy: ModelConfig = .{};
    try expectError(error.UnsupportedHy4Config, hy4_arch.parseConfig(&cfg_legacy, legacy.value.object, legacy.value.object));

    // 4. End-to-end TempDir parseConfig + coolerGap: config-only BF16/STQ and sharded BF16/STQ pass,
    //    while sharded bf16_individual, contradictory STQ+BF16, and mode-only MXFP4/8 are refused cleanly.
    const io = testing.io;
    const a = testing.allocator;
    const stq_prefix = "{\"expert_quant\":{\"tile_order\":\"pair_major\",\"format\":\"stq\",\"k\":4,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"},\"trunk_quant\":{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"},";
    const stq_cfg_json = try std.mem.concat(a, u8, &.{ stq_prefix, hy4_config.release_config[1..] });
    defer a.free(stq_cfg_json);

    // 4a. Config-only BF16 & STQ dirs (no index) both pass.
    for ([_][]const u8{ hy4_config.release_config, stq_cfg_json }) |cfg_text| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_text });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        var parsed_cfg = try model_parse.parseConfig(io, a, dir);
        defer parsed_cfg.deinit(a);
        try testing.expect(cooler_side.formatGap(&parsed_cfg) == null);
    }

    // Build complete 41-layer (layers 1..41) sharded indices for BF16 fused, STQ pair-major, and BF16 individual.
    var fused_idx: std.ArrayList(u8) = .empty;
    defer fused_idx.deinit(a);
    var stq_idx: std.ArrayList(u8) = .empty;
    defer stq_idx.deinit(a);
    var indiv_idx: std.ArrayList(u8) = .empty;
    defer indiv_idx.deinit(a);
    try fused_idx.appendSlice(a, "{\"weight_map\":{");
    try stq_idx.appendSlice(a, "{\"weight_map\":{");
    try indiv_idx.appendSlice(a, "{\"weight_map\":{");
    var f_first = true;
    var s_first = true;
    var i_first = true;
    for (1..42) |l| {
        for ([_][]const u8{ "gate_up_proj", "down_proj" }) |part| {
            if (!f_first) try fused_idx.append(a, ',');
            f_first = false;
            try fused_idx.print(a, "\"model.layers.{d}.mlp.experts.{s}\":\"model.safetensors\"", .{ l, part });
        }
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            if (!i_first) try indiv_idx.append(a, ',');
            i_first = false;
            try indiv_idx.print(a, "\"model.layers.{d}.mlp.experts.0.{s}_proj.weight\":\"model.safetensors\"", .{ l, proj });
            for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
                if (!s_first) try stq_idx.append(a, ',');
                s_first = false;
                try stq_idx.print(a, "\"model.layers.{d}.mlp.switch_mlp.{s}_proj.g0.{s}\":\"model.safetensors\"", .{ l, proj, leaf });
            }
        }
    }
    try fused_idx.appendSlice(a, "}}");
    try stq_idx.appendSlice(a, "}}");
    try indiv_idx.appendSlice(a, "}}");

    // 4b. Sharded BF16 fused + release config -> passes; sharded STQ pair_major + STQ config -> passes.
    for ([_]struct { cfg: []const u8, idx: []const u8, want_gap: bool }{
        .{ .cfg = hy4_config.release_config, .idx = fused_idx.items, .want_gap = false },
        .{ .cfg = stq_cfg_json, .idx = stq_idx.items, .want_gap = false },
        // Sharded bf16_individual index -> refused cleanly by coolerGap!
        .{ .cfg = hy4_config.release_config, .idx = indiv_idx.items, .want_gap = true },
        // Contradictory STQ expert_quant over bf16_fused index -> refused cleanly by coolerGap!
        .{ .cfg = stq_cfg_json, .idx = fused_idx.items, .want_gap = true },
    }) |tc| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = tc.cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = tc.idx });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        var parsed_cfg = try model_parse.parseConfig(io, a, dir);
        defer parsed_cfg.deinit(a);
        try testing.expectEqual(tc.want_gap, cooler_side.formatGap(&parsed_cfg) != null);
    }
}

test "hy4 packed prefill: boundedLiveMatchPos covers >1024 and >64K continuations and caps 1M-tok scan work" {
    const packed_prefill = @import("hy4_packed_prefill.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const a = testing.allocator;

    // 1. Envelope key differentiates `packed_prefill = false` vs `true`.
    const mk: manifest.Key = .{ .scope = @splat('b'), .build = @splat('2') };
    const env_off = hy4_plan.envelopeKey(.{ .manifest_key = mk, .reach = 8192, .joined = 16, .kv = kv_quant.KVQuantConfig.symI8(), .packed_prefill = false });
    const env_on = hy4_plan.envelopeKey(.{ .manifest_key = mk, .reach = 8192, .joined = 16, .kv = kv_quant.KVQuantConfig.symI8(), .packed_prefill = true });
    try testing.expect(!std.mem.eql(u8, &env_off, &env_on));

    // 2. 2500-tok continuation over a 2400-tok parked live seat -> exact match at 2400 (delta = 100 <= 1024).
    const p2500 = try a.alloc(u32, 2500);
    defer a.free(p2500);
    for (p2500, 0..) |*t, i| t.* = @intCast(i + 1);
    const hit_2500 = packed_prefill.boundedLiveMatchPos(p2500[0..2400], 2400, &.{ 1024, 2048 }, p2500, 1024, packed_prefill.max_hint_scan_tokens);
    try testing.expectEqual(@as(?usize, 2400), hit_2500.match_pos);
    try testing.expectEqual(@as(usize, 100), p2500.len -| hit_2500.match_pos.?);

    // 3. 70K-tok continuation over a 69_900-tok parked live seat -> match at 69_900 in O(1)+bounded work (<< 70K).
    const p70k = try a.alloc(u32, 70_000);
    defer a.free(p70k);
    for (p70k, 0..) |*t, i| t.* = @intCast((i * 131) ^ 0x55aa);
    const hit_70k = packed_prefill.boundedLiveMatchPos(p70k[0..69_900], 69_900, &.{ 65_536, 69_200 }, p70k, 1024, packed_prefill.max_hint_scan_tokens);
    try testing.expectEqual(@as(?usize, 69_900), hit_70k.match_pos);
    try testing.expect(hit_70k.scanned < 8192);

    // 4. Divergence at 69_500 with rollback point at 69_200 -> falls back to exact rollback point 69_200 (delta 800 <= 1024).
    const p70k_div = try a.dupe(u32, p70k);
    defer a.free(p70k_div);
    p70k_div[69_500] ^= 1;
    const hit_rb = packed_prefill.boundedLiveMatchPos(p70k[0..69_900], 69_900, &.{ 65_536, 69_200 }, p70k_div, 1024, packed_prefill.max_hint_scan_tokens);
    try testing.expectEqual(@as(?usize, 69_200), hit_rb.match_pos);
    try testing.expectEqual(@as(usize, 800), p70k_div.len -| hit_rb.match_pos.?);

    // 5. O(1) fast-reject on 1M-tok mismatched seat (divergent token at `min_pos - 1`) touches <= 6 tokens.
    const p1m = try a.alloc(u32, 1_000_000);
    defer a.free(p1m);
    for (p1m, 0..) |*t, i| t.* = @intCast(i & 0x1ffff);
    const seat_1m = try a.dupe(u32, p1m[0..999_900]);
    defer a.free(seat_1m);
    seat_1m[1_000_000 - 1024 - 1] ^= 0x1;
    const miss_o1 = packed_prefill.boundedLiveMatchPos(seat_1m, 999_900, &.{}, p1m, 1024, packed_prefill.max_hint_scan_tokens);
    try testing.expectEqual(@as(?usize, null), miss_o1.match_pos);
    try testing.expect(miss_o1.scanned <= 8);

    // 6. Adversarial 1M-tok seat matching all probes but differing at `min_pos - 100` stays strictly bounded (< 5K scans).
    seat_1m[1_000_000 - 1024 - 1] ^= 0x1;
    seat_1m[1_000_000 - 1024 - 100] ^= 0x1;
    const miss_adv = packed_prefill.boundedLiveMatchPos(seat_1m, 999_900, &.{}, p1m, 1024, packed_prefill.max_hint_scan_tokens);
    try testing.expectEqual(@as(?usize, null), miss_adv.match_pos);
    try testing.expect(miss_adv.scanned <= 4096);

    // 7. Budget-skip on an oversized seat charges only the O(1) probe checks, preserving budget for later seats,
    //    and `bestLiveSeatDelta` picks the deepest matching seat (smallest delta) instead of stopping at the first match.
    const over_budget = packed_prefill.boundedLiveMatchPos(p2500[0..2400], 2400, &.{}, p2500, 1024, 1000);
    try testing.expectEqual(@as(?usize, null), over_budget.match_pos);
    try testing.expect(over_budget.scanned <= 8);

    const seats_multi = [_]packed_prefill.LiveSeatHint{
        .{ .tokens = p2500[0..1700], .live_pos = 1700, .points = &.{} }, // delta 800
        .{ .tokens = p2500[0..2400], .live_pos = 2400, .points = &.{} }, // delta 100 (deepest)
        .{ .tokens = p2500[0..1800], .live_pos = 1800, .points = &.{} }, // shorter than best -> O(1) skip
    };
    try testing.expectEqual(@as(?usize, 100), packed_prefill.bestLiveSeatDelta(&seats_multi, p2500, 1024, packed_prefill.max_hint_scan_tokens));
    // Budget exhausted while trying to improve on seat 1 still returns seat 0's valid delta (800).
    try testing.expectEqual(@as(?usize, 800), packed_prefill.bestLiveSeatDelta(&seats_multi, p2500, 1024, 2000));

    // 8. `bypass` and `read-only` slots never claim parked live seats, so >limit live-seat hinting is declined.
    const sched_types = @import("../arch/sched_types.zig");
    var kv_stub: @import("../trunk.zig").KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    var moe_off: usize = 0;
    var req_stub: ?sched_types.NativeRequest = null;
    var ctx_stub: @import("../trunk.zig").ForwardCtx = undefined;
    var gen_stub: ?@import("../generate.zig").Generator = null;
    var cancelled_stub = std.atomic.Value(bool).init(false);
    var sv: sched_types.SlotConstView = .{
        .cache = &kv_stub,
        .moe_seq_offset = &moe_off,
        .request = &req_stub,
        .ctx = &ctx_stub,
        .legacy_gen = &gen_stub,
        .full_prompt = p2500,
        .cancelled = &cancelled_stub,
    };
    try testing.expect(packed_prefill.liveSeatHintEligible(&sv));
    sv.no_store_prefix_cache = true;
    try testing.expect(!packed_prefill.liveSeatHintEligible(&sv));
    sv.no_store_prefix_cache = false;
    sv.skip_prefix_cache = true;
    try testing.expect(!packed_prefill.liveSeatHintEligible(&sv));
}

test "hy4 engram: Hash.initWithPrimes and hy4_config.parseText enforce u32 row limit" {
    const engram_types = @import("../engram_types.zig");
    var geo: engram_store.Geometry = .{
        .n = 1,
        .seed = 0,
        .max_ngram = 2,
        .vocab_size = 120832,
        .heads = 2,
        .head_dim = 96,
        .pad_id = 0,
        .compressed_vocab = 120832,
    };
    const max_u32: u64 = std.math.maxInt(u32);
    var primes: [engram_store.max_modules][engram_store.MAX_COLS]u64 = @splat(@splat(0));

    geo.rows[0] = max_u32 + 1;
    primes[0][0] = max_u32 - 16;
    primes[0][1] = 17;
    try expectError(error.EngramTableRows, engram_types.Hash.initWithPrimes(geo, 0, &primes));

    geo.rows[0] = max_u32;
    primes[0][0] = max_u32 - 17;
    primes[0][1] = 17;
    const h = try engram_types.Hash.initWithPrimes(geo, 0, &primes);
    try testing.expectEqual(@as(u64, max_u32 - 17), h.offsets[0][1]);

    const rel = try hy4_config.parseText(hy4_config.release_config);
    const rest = rel.engram.rows[0] - 10312007;
    var ok_buf: [32]u8 = undefined;
    var bad_buf: [32]u8 = undefined;
    const ok_str = try std.fmt.bufPrint(&ok_buf, "{d}", .{max_u32 - rest});
    const bad_str = try std.fmt.bufPrint(&bad_buf, "{d}", .{max_u32 - rest + 1});
    const cfg_ok = try parseEdited("10312007", ok_str);
    try testing.expectEqual(max_u32, cfg_ok.engram.rows[0]);
    try expectError(error.UnsupportedHy4Config, parseEdited("10312007", bad_str));
}

test "hy4 macro: bufferFootprintWithEngram and bufferFootprintWave cover BF16 and sym_i8_row staging" {
    const hy4_macro = @import("hy4_macro.zig");
    const c_bf16 = try hy4_config.parseText(hy4_config.release_config);
    const c_i8 = try parseEdited("\"dtype\": \"bfloat16\",", "\"dtype\": \"bfloat16\", \"engram_tables\": \"sym_i8_row\",");
    try testing.expectEqual(@as(u32, 192), c_bf16.engram.rowBytes());
    try testing.expectEqual(@as(u32, 98), c_i8.engram.rowBytes());

    const step: usize = 4096;
    const cols = c_bf16.engram.primeCount();
    const base = hy4_macro.bufferFootprint(step, c_bf16.dim, c_bf16.hc_mult, c_bf16.top_k);
    const wave_base = hy4_macro.bufferFootprintWave(step, c_bf16.dim, c_bf16.hc_mult, c_bf16.moe_inter, 2, c_bf16.top_k, 0, 0, 0);

    for ([_]u32{ c_bf16.engram.rowBytes(), c_i8.engram.rowBytes() }) |rb| {
        const want_min: u64 = @as(u64, step) * c_bf16.engram.n * cols * (@as(u64, rb) + 4);
        const with_e = hy4_macro.bufferFootprintWithEngram(step, c_bf16.dim, c_bf16.hc_mult, c_bf16.top_k, c_bf16.engram.n, cols, rb);
        const wave_e = hy4_macro.bufferFootprintWave(step, c_bf16.dim, c_bf16.hc_mult, c_bf16.moe_inter, 2, c_bf16.top_k, c_bf16.engram.n, cols, rb);
        try testing.expect(with_e.per_chunk - base.per_chunk >= want_min);
        try testing.expect(wave_e.per_chunk - wave_base.per_chunk >= want_min);
    }
}

test "hy4 load: scanTpSplit deduplicates shadowed tensors across unindexed multi-shard catalogs" {
    const a = testing.allocator;
    const io = testing.io;
    const catalog_mod = @import("../checkpoint_catalog.zig");
    const hy4_load = @import("hy4_load.zig");

    const c = try hy4_config.parseText(hy4_config.release_config);
    const v = c.vision.?;
    var cfg: model.ModelConfig = .{
        .model_type = "hy_v4_flash",
        .has_vision = true,
        .tp = .{ .rank = 0, .size = 2 },
    };
    hy4_config.set(&cfg, c);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    for ([_][]const u8{ "model-00001.safetensors", "model-00002.safetensors" }) |fname| {
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(a);
        try hdr.append(a, '{');
        var off: u64 = 0;
        var first = true;
        try appendSafetensorsEntry(a, &hdr, &off, &first, "model.norm.weight", "BF16", 2, &.{c.dim});
        try appendSafetensorsEntry(a, &hdr, &off, &first, "vit.embeddings.patch_embedding.weight", "BF16", 2, &.{ v.hidden, 3, v.patch, v.patch });
        try hdr.append(a, '}');
        const raw = try a.alloc(u8, 8 + hdr.items.len);
        defer a.free(raw);
        std.mem.writeInt(u64, raw[0..8], hdr.items.len, .little);
        @memcpy(raw[8..], hdr.items);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = raw });
    }

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cat = try catalog_mod.CheckpointCatalog.openWithOptions(a, io, dir_path, .{ .strict_file_bounds = false });
    defer cat.deinit();

    const want_trunk: u64 = @as(u64, c.dim) * 2;
    const want_vision: u64 = @as(u64, v.hidden) * 3 * v.patch * v.patch * 2;
    const split = (try hy4_load.catalogResidentSplit(a, &cat, &cfg, true, true, false, false)).?;
    try testing.expectEqual(want_trunk, split.trunk);
    try testing.expectEqual(want_vision, split.vision);
}

test "hy4 packed prefill: rollbackRows clears appended spans and preserves prior spans" {
    const packed_prefill = @import("hy4_packed_prefill.zig");
    const Row = @import("../model_handle.zig").PrefilledRow;
    var r0: Row = .{ .n_spans = 2, .spans = .{ .{ .len = 4 }, .{ .len = 8 } } };
    var r1: Row = .{ .n_spans = 1, .spans = .{ .{ .len = 5 }, .{} } };
    const rows = [_]*Row{ &r0, &r1 };
    const prev = [_]usize{ 1, 0 };
    packed_prefill.rollbackRows(&rows, &prev);
    try testing.expectEqual(@as(usize, 1), r0.n_spans);
    try testing.expectEqual(@as(usize, 4), r0.spans[0].len);
    try testing.expectEqual(@as(usize, 0), r0.spans[1].len);
    try testing.expectEqual(@as(usize, 0), r1.n_spans);
    try testing.expectEqual(@as(usize, 0), r1.spans[0].len);
}

test "hy4 KV reserve bounds prompt slack and steps past decode boundaries" {
    const kv = @import("hy4_kv.zig");
    try testing.expectEqual(612, kv.initialReserveGoal(100, 1_000_100));
    try testing.expectEqual(100_512, kv.initialReserveGoal(100_000, 1_100_000));
    try testing.expectEqual(124, kv.initialReserveGoal(100, 124));
    try testing.expectEqual(612, kv.initialReserveGoal(100, 1000));
    try testing.expectEqual(0, kv.incrementalReserveGoal(0, 0, 0, 0));
    try testing.expectEqual(0, kv.incrementalReserveGoal(0, 0, 1000, 0));
    try testing.expectEqual(1024, kv.incrementalReserveGoal(64, 1, 0, 64));
    try testing.expectEqual(4096, kv.incrementalReserveGoal(2048, 1, 0, 2048));
    try testing.expectEqual(8192, kv.incrementalReserveGoal(4095, 1, 0, 4095));
    try testing.expectEqual(69_632, kv.incrementalReserveGoal(65_536, 1, 1_000_000, 65_536));
    try testing.expectEqual(4100, kv.incrementalReserveGoal(4096, 1, 4100, 4096));
    try testing.expect(kv.incrementalReserveGoal(4096, 8, 4100, 4096) >= 4104);
    try testing.expectEqual(std.math.maxInt(usize), kv.incrementalReserveGoal(std.math.maxInt(usize), 1, std.math.maxInt(usize), 0));
}

test "hy4 KV rollback cuts stale reach and parked seats keep only live rows" {
    const kv = @import("hy4_kv.zig");
    const hm = @import("hy4_model.zig");
    const store = @import("../row_store.zig");
    const api = @import("../tensor/api.zig");
    var c = try hy4_config.parseText(hy4_config.release_config);
    c.layers = 1;
    var m: hm.Model = .{
        .gpa = testing.allocator,
        .config = c,
        .s = .{ .ctx = null },
        .embed = api.none,
        .lm_head = api.none,
        .final_norm = api.none,
        .head_mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none },
    };
    m.layers[0].indexer = std.mem.zeroes(@import("hy4_forward_types.zig").Indexer);
    try m.setSeats(1);
    defer testing.allocator.free(m.seats);
    var r: hm.Request = .{};
    m.takeSeat(&r, 0);
    m.bind(&r);
    try testing.expect(r.needsReserve(1));
    try testing.expectEqual(1024, m.forwardReserveGoal(&r, 1_000_100, 100));
    // Zero planes exercise real capacity transitions without creating tensors.
    var rows = store.Store.init(&.{}, kv.rows_grow_div);
    rows.cap = 8192;
    rows.used = 512;
    var pooled = rows;
    pooled.used = 128;
    r.state[0] = .{ .sparse = .{ .rows = rows, .pooled = pooled, .open_buf = api.none } };
    r.pos = rows.used;
    r.reach = 8192;
    var history: [512]u32 = @splat(0);
    r.history.items = &history;
    // Missing point_fixed triggers needsReserve and preserves already-allocated reach without shrinking.
    try testing.expect(r.needsReserve(512));
    try testing.expectEqual(8192, m.forwardReserveGoal(&r, 1_000_100, 1));
    for (&r.point_fixed) |*slot| slot[0][4] = api.none;
    try testing.expectEqual(0, m.forwardReserveGoal(&r, 1_000_100, 1));
    // Calling forwardReserveGoal with end_tokens=0 preserves prior end_bound.
    try testing.expectEqual(1_000_100, r.end_bound);
    try testing.expectEqual(0, m.forwardReserveGoal(&r, 0, 1));
    try testing.expectEqual(1_000_100, r.end_bound);
    try testing.expectEqual(8192, kv.minSparseRowCap(r.kvConst(), c.layers, &m.layers));
    r.state[0].sparse.pooled.?.cap = 128;
    try testing.expect(!r.needsReserve(515));
    try testing.expect(r.needsReserve(516));
    try testing.expect(r.needsReserve(8193));
    // When keep_hidden is enabled, missing point_hidden or mark_fixed also triggers needsReserve.
    m.keep_hidden = true;
    r.hidden_fixed = api.none;
    r.rows_streams = api.none;
    r.mark_hidden = api.none;
    r.key_journal[0] = api.none;
    r.picks_fixed[0] = .{ api.none, api.none };
    r.picks_rows[0] = .{ api.none, api.none };
    try testing.expect(r.needsReserve(512));
    for (&r.point_hidden) |*h| h.* = api.none;
    try testing.expect(r.needsReserve(512));
    r.mark_fixed[0][4] = api.none;
    try testing.expect(!r.needsReserve(512));
    r.hidden_fixed = null;
    r.rows_streams = null;
    r.mark_hidden = null;
    r.key_journal[0] = null;
    r.picks_fixed[0] = .{ null, null };
    r.picks_rows[0] = .{ null, null };
    r.point_hidden = @splat(null);
    r.mark_fixed[0][4] = null;
    m.keep_hidden = false;
    r.point_take[0] = 1;
    const point = kv.Point{ .pos = 256, .slot = 0, .take = 1 };
    try m.rollbackPoint(&point, 300);
    try testing.expectEqual(300, r.reach);
    try testing.expect(!m.storesExceed(300));
    try testing.expect(!r.needsReserve(300));
    const prefix = @import("hy4_prefix.zig");
    try prefix.reserveRequest(&m, 300, 1_000_000, 0);
    try testing.expectEqual(812, r.reach);
    try testing.expectEqual(1_000_300, r.end_bound);
    try prefix.reserveRequest(&m, 100, 16, 8);
    try testing.expectEqual(124, r.reach);
    try testing.expectEqual(256, r.pos);
    // Evicting a longer parked seat (pos=5000, cap=capBound(5000)) for a short prompt (500) must NOT
    // grow the evicted seat to 5512; it records goal=1012 on reach so restoreBegin/rollback shrinks cleanly.
    r.pos = 5000;
    r.state[0].sparse.rows.?.used = 5000;
    r.state[0].sparse.rows.?.cap = store.capBound(5000, kv.rows_grow_div);
    r.state[0].sparse.pooled.?.used = 1250;
    r.state[0].sparse.pooled.?.cap = store.capBound(1250, kv.rows_grow_div);
    try prefix.reserveRequest(&m, 500, 1_000_000, 8);
    try testing.expectEqual(1012, r.reach);
    try testing.expectEqual(1_000_508, r.end_bound);
    try testing.expectEqual(store.capBound(5000, kv.rows_grow_div), r.state[0].sparse.rows.?.cap);
    r.pos = 256;
    r.state[0].sparse.rows.?.used = 256;
    r.state[0].sparse.rows.?.cap = 8192;
    r.state[0].sparse.pooled.?.used = 64;
    r.state[0].sparse.pooled.?.cap = 2048;
    r.reach = 8192;
    m.keep_hidden = true;
    r.hidden_fixed = api.none;
    r.rows_streams = api.none;
    r.mark_hidden = api.none;
    r.mark_fixed[0][4] = api.none;
    r.key_journal[0] = api.none;
    r.picks_fixed[0] = .{ api.none, api.none };
    r.picks_rows[0] = .{ api.none, api.none };
    for (&r.point_hidden) |*h| h.* = api.none;
    r.point_take[9] = 7;
    m.parkSeat(&r);
    const parked = &m.seats[0].req;
    try testing.expect(parked.holdsPoint(&point));
    for (parked.point_fixed, parked.point_hidden, 0..) |slot, h, i| {
        try testing.expectEqual(i == 0 or i == 9, slot[0][4] != null);
        try testing.expectEqual(i == 0 or i == 9, h != null);
    }
    parked.releasePoint(&.{ .slot = 9, .take = 7, .pos = 256 });
    m.trimReserve(parked);
    try testing.expect(parked.point_fixed[9][0][4] == null and parked.point_hidden[9] == null);
    try testing.expect(parked.point_fixed[0][0][4] != null);
    try testing.expect(parked.hidden_fixed != null);
    try testing.expect(parked.mark_hidden == null and parked.mark_fixed[0][4] == null);
    try testing.expect(parked.rows_streams == null and parked.key_journal[0] == null);
    try testing.expect(parked.picks_fixed[0][0] == null and parked.picks_rows[0][1] == null);
    try testing.expectEqual(256, parked.reach);
    try testing.expectEqual(store.capBound(256, kv.rows_grow_div), parked.state[0].sparse.rows.?.cap);
    try testing.expectEqual(store.capBound(64, kv.rows_grow_div), parked.state[0].sparse.pooled.?.cap);

    m.takeSeat(&r, 0);
    try testing.expectEqual(@as(usize, 0), r.end_bound);
    try testing.expect(r.needsReserve(256));
    const HostBuffers = struct {
        pub fn like(_: api.Arr, _: api.Stream) !api.Arr {
            return api.none;
        }
        pub fn ring(_: []const c_int, _: api.Dtype, _: api.Stream) !api.Arr {
            return api.none;
        }
    };
    try kv.reserveFixed(HostBuffers, m.kvEnv(), r.kvMut());
    try testing.expect(!r.needsReserve(256));
    try testing.expect(r.holdsPoint(&point));
    r.pos = 3;
    r.state[0].sparse.rows.?.used = 3;
    r.state[0].sparse.pooled.?.used = 0;
    r.marked = true;
    m.trimReserve(&r);
    try testing.expect(r.state[0].sparse.pooled != null);
    r.marked = false;
    try testing.expect(m.parkSeatTrimmed(&r));
    try testing.expect(parked.state[0].sparse.pooled == null);
    m.takeSeat(&r, 0);
    try testing.expect(!m.parkSeatTrimmed(&r));

    const a = testing.allocator;
    parked.history = .empty;
    defer parked.history.deinit(a);
    var live: prefix.Live = .{ .gpa = a };
    defer live.deinit(a);
    try parked.history.append(a, 42);
    try live.tokens.append(a, 42);
    parked.reset();
    live.clear(&m);
    try testing.expect(parked.history.capacity > 0 and live.tokens.capacity > 0);
    try parked.history.ensureTotalCapacity(a, 65536);
    try live.tokens.ensureTotalCapacity(a, 65536);
    m.dropSeat(0);
    live.clear(&m);
    try testing.expectEqual(0, parked.history.capacity);
    try testing.expectEqual(0, live.tokens.capacity);
}

test "hy4 follower drop drains once on the last removal and on bulk cleanup" {
    const State = @import("hy4_state.zig").State;
    const hm = @import("hy4_model.zig");
    const Drain = struct {
        var count: usize = 0;
        fn run(_: ?*hm.Model) void {
            count += 1;
        }
    };
    Drain.count = 0;
    const a = testing.allocator;
    var st: State = .{};
    defer st.follower_reqs.deinit(a);
    defer st.clearFollowerReqs(a);
    for (0..2) |i| {
        const req = try a.create(hm.Request);
        req.* = .{};
        try st.follower_reqs.put(a, i, .{ .req = req });
    }
    st.removeFollowers(a, 1, Drain.run);
    st.removeFollowers(a, 1, Drain.run);
    try testing.expectEqual(0, Drain.count);
    st.removeFollowers(a, 0, Drain.run);
    st.removeFollowers(a, 0, Drain.run);
    try testing.expectEqual(1, Drain.count);
    const req = try a.create(hm.Request);
    req.* = .{};
    try st.follower_reqs.put(a, 2, .{ .req = req });
    st.removeFollowers(a, null, Drain.run);
    try testing.expectEqual(2, Drain.count);
    try testing.expectEqual(0, st.follower_reqs.count());
}
