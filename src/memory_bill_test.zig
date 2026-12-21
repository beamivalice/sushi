//! Architecture-geometry host-tier unit tests for `src/memory_bill.zig`.
//! Kept separate from `src/memory_bill.zig` so the production dry-load module carries zero
//! concrete architecture names or `src/<arch>/*` imports (`memory-bill-arch-seam` lint).
//! Test names stay generic (no arch-specific names) per `scripts/lint/arch_test_scope.zig`.
const std = @import("std");
const memory_bill = @import("memory_bill.zig");
const model_parse = @import("model_parse.zig");
const bills_machine = @import("billing/machine.zig");
const bills_mlx = @import("billing/legacy_mlx.zig");
const cooler_side = @import("cooler_side.zig");
const arch_registry = @import("arch/registry.zig");
const arch_memory_bill = @import("arch/memory_bill.zig");
const expert_plan = @import("expert_plan.zig");
const kv_quant = @import("kv_quant.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const pool_class = @import("tensor/pool_class.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;

const testing = std.testing;
const MiB: u64 = 1 << 20;
const GiB: u64 = 1 << 30;

const MachineProfile = memory_bill.MachineProfile;
const EngineKind = memory_bill.EngineKind;
const ArenaSource = memory_bill.ArenaSource;
const compute = memory_bill.compute;
const writeText = memory_bill.writeText;

fn writeSyntheticSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    header_json: []const u8,
    payload_len: usize,
) !void {
    const total = 8 + header_json.len + payload_len;
    const buf = try allocator.alloc(u8, total);
    defer allocator.free(buf);
    @memset(buf, 0);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    try dir.writeFile(io, .{ .sub_path = name, .data = buf });
}

fn writeSparseSafetensors(
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    header_json: []const u8,
    payload_len: u64,
) !void {
    var f = try dir.createFile(io, name, .{ .truncate = true });
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header_json.len, .little);
    try f.writePositionalAll(io, &len_buf, 0);
    try f.writePositionalAll(io, header_json, 8);
    try f.setLength(io, 8 + header_json.len + payload_len);
}

fn createStaticLedgerFixture(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    // Minimal 2-layer BF16 static-bill Cooler MoE fixture with indexed trunk, fused routed banks, and vision tensor.
    const cfg =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "text_config": {
        \\    "model_type": "qwen4_exp_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 256,
        \\    "hidden_size": 128,
        \\    "moe_intermediate_size": 64,
        \\    "shared_expert_intermediate_size": 64,
        \\    "num_hidden_layers": 2,
        \\    "full_attention_interval": 2,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 32,
        \\    "linear_value_head_dim": 32,
        \\    "linear_conv_kernel_dim": 4,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 32,
        \\    "ple_layer_ids": [1],
        \\    "ple_embed_dim": 128,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 100,
        \\    "make_ngram_vocab_size_divisible_by": 8,
        \\    "split_ngram_parts": 2,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "max_position_embeddings": 16384
        \\  },
        \\  "vision_config": {
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "out_hidden_size": 128,
        \\    "depth": 2,
        \\    "num_heads": 2,
        \\    "patch_size": 16,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "num_position_embeddings": 2304
        \\  }
        \\}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    // Trunk tensor (16 MiB), 2 routed layers (each 4 experts x gate_up [4,128,128] + down [4,128,64] BF16), vision tensor (4 MiB).
    const trunk_bytes: usize = 16 * MiB;
    const vis_bytes: usize = 4 * MiB;
    const gu_bytes: usize = 4 * 128 * 128 * 2; // 128 KiB
    const dn_bytes: usize = 4 * 128 * 64 * 2; // 64 KiB
    const off0: usize = 0;
    const off1: usize = off0 + trunk_bytes;
    const off2: usize = off1 + gu_bytes;
    const off3: usize = off2 + dn_bytes;
    const off4: usize = off3 + gu_bytes;
    const off5: usize = off4 + dn_bytes;
    const off6: usize = off5 + vis_bytes;

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{{" ++
            "\"model.language_model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,64],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,64],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.visual.patch_embed.bias\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ trunk_bytes / 2, off0, off1, off1, off2, off2, off3, off3, off4, off4, off5, vis_bytes / 2, off5, off6 },
    );
    defer allocator.free(hdr);
    try writeSyntheticSafetensors(allocator, io, dir, "model-00001-of-00001.safetensors", hdr, off6);

    const index_json =
        \\{
        \\  "weight_map": {
        \\    "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.0.mlp.experts.down_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.1.mlp.experts.gate_up_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.1.mlp.experts.down_proj": "model-00001-of-00001.safetensors",
        \\    "model.visual.patch_embed.bias": "model-00001-of-00001.safetensors"
        \\  }
        \\}
    ;
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });
}

fn createStreamedMoeFixture(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, include_mtp: bool) !struct {
    trunk_bytes: u64,
    mtp_bytes: u64,
    per_expert_bytes: u64,
    all_expert_bytes: u64,
} {
    // 20-layer affine 4-bit `.quantized_split` MoE fixture (16 experts, top_k=2, 13.5 MiB/expert => 4320 MiB total experts):
    //   - `expertStreamingRequired() == false` -> loads RESIDENT with MTP head when no budget flag is given.
    //   - `streamedMtpHead(.quantized_split) == false` -> streams when `--memory-budget-gb` / `--ssd-budget-gb` is given,
    //     billing `selected_bytes`, dropping default MTP, and refusing explicit `--mtp`.
    const cfg =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "quantization": { "bits": 4, "group_size": 64 },
        \\  "text_config": {
        \\    "model_type": "qwen4_exp_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 256,
        \\    "hidden_size": 4096,
        \\    "moe_intermediate_size": 2048,
        \\    "shared_expert_intermediate_size": 2048,
        \\    "num_hidden_layers": 20,
        \\    "full_attention_interval": 2,
        \\    "layer_types": ["linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention","linear_attention","full_attention"],
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 32,
        \\    "linear_value_head_dim": 32,
        \\    "linear_conv_kernel_dim": 4,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 32,
        \\    "ple_layer_ids": [1],
        \\    "ple_embed_dim": 128,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 100,
        \\    "make_ngram_vocab_size_divisible_by": 8,
        \\    "split_ngram_parts": 2,
        \\    "num_experts": 16,
        \\    "num_experts_per_tok": 2,
        \\    "max_position_embeddings": 16384
        \\  }
        \\}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    const trunk_bytes: u64 = 64 * MiB;
    const mtp_bytes: u64 = if (include_mtp) 128 * MiB else 0;
    const gu_w: u64 = 16 * 2048 * 512 * 4; // 64 MiB (4 MiB/expert)
    const gu_s: u64 = 16 * 2048 * 64 * 2; // 4 MiB (256 KiB/expert)
    const dn_w: u64 = 16 * 4096 * 256 * 4; // 64 MiB (4 MiB/expert)
    const dn_s: u64 = 16 * 4096 * 32 * 2; // 4 MiB (256 KiB/expert)
    const per_layer_experts: u64 = 2 * (gu_w + 2 * gu_s) + (dn_w + 2 * dn_s); // 216 MiB
    const per_expert_bytes: u64 = per_layer_experts / 16; // 13.5 MiB
    const all_expert_bytes: u64 = 20 * per_layer_experts; // 4320 MiB

    var hdr: std.Io.Writer.Allocating = .init(allocator);
    defer hdr.deinit();
    var idx: std.Io.Writer.Allocating = .init(allocator);
    defer idx.deinit();

    var off: u64 = 0;
    try hdr.writer.writeAll("{");
    try idx.writer.writeAll("{\"weight_map\":{");

    try hdr.writer.print("\"language_model.model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ trunk_bytes / 2, off, off + trunk_bytes });
    try idx.writer.writeAll("\"language_model.model.embed_tokens.weight\":\"model-00001-of-00001.safetensors\"");
    off += trunk_bytes;

    for (0..20) |layer| {
        inline for ([_][]const u8{ "gate_proj", "up_proj" }) |proj| {
            try hdr.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.{s}.weight\":{{\"dtype\":\"U32\",\"shape\":[16,2048,512],\"data_offsets\":[{d},{d}]}}", .{ layer, proj, off, off + gu_w });
            try idx.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.{s}.weight\":\"model-00001-of-00001.safetensors\"", .{ layer, proj });
            off += gu_w;
            inline for ([_][]const u8{ "scales", "biases" }) |part| {
                try hdr.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.{s}.{s}\":{{\"dtype\":\"BF16\",\"shape\":[16,2048,64],\"data_offsets\":[{d},{d}]}}", .{ layer, proj, part, off, off + gu_s });
                try idx.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.{s}.{s}\":\"model-00001-of-00001.safetensors\"", .{ layer, proj, part });
                off += gu_s;
            }
        }
        try hdr.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.down_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[16,4096,256],\"data_offsets\":[{d},{d}]}}", .{ layer, off, off + dn_w });
        try idx.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.down_proj.weight\":\"model-00001-of-00001.safetensors\"", .{layer});
        off += dn_w;
        inline for ([_][]const u8{ "scales", "biases" }) |part| {
            try hdr.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.down_proj.{s}\":{{\"dtype\":\"BF16\",\"shape\":[16,4096,32],\"data_offsets\":[{d},{d}]}}", .{ layer, part, off, off + dn_s });
            try idx.writer.print(",\"language_model.model.layers.{d}.mlp.switch_mlp.down_proj.{s}\":\"model-00001-of-00001.safetensors\"", .{ layer, part });
            off += dn_s;
        }
    }
    if (include_mtp) {
        try hdr.writer.print(",\"language_model.mtp.layers.0.fc.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ mtp_bytes / 2, off, off + mtp_bytes });
        try idx.writer.writeAll(",\"language_model.mtp.layers.0.fc.weight\":\"model-00001-of-00001.safetensors\"");
        off += mtp_bytes;
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");

    try writeSparseSafetensors(io, dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });
    return .{
        .trunk_bytes = trunk_bytes,
        .mtp_bytes = mtp_bytes,
        .per_expert_bytes = per_expert_bytes,
        .all_expert_bytes = all_expert_bytes,
    };
}

test "memory-bill: arch-owned CLI flags parse and validate through arch/memory_bill hooks" {
    if (comptime @hasField(arch_registry.Tag, "qwen4")) {
        const ok16 = memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "16", "--qwen-mlx-engine" }).ok;
        try testing.expectEqual(@as(?bool, false), ok16.arch.per_arch.qwen4.gdn_f32);
        try testing.expect(ok16.arch.cooler_off.contains(.qwen4));

        const ok32 = memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "32" }).ok;
        try testing.expectEqual(@as(?bool, true), ok32.arch.per_arch.qwen4.gdn_f32);
        try testing.expect(!ok32.arch.cooler_off.contains(.qwen4));

        try testing.expectEqual(error.MissingValue, memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn" }).err.code);
        try testing.expectEqual(error.BadValue, memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "8" }).err.code);
    }
    if (comptime @hasField(arch_registry.Tag, "dsv41")) {
        const ok = memory_bill.parseArgs(&.{ "/tmp/pack", "--ds41-mlx-engine" }).ok;
        try testing.expect(ok.arch.cooler_off.contains(.dsv41));
    }
}

test "memory-bill: static-bill fixture applies S6 per-GPU margin, vision toggle, tight-budget refusal, and cached D97 plan envelope" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 1. S6 margin propagation: 128 MiB on G17 Ultra (256 GiB) vs 256 MiB on G13 (32 GiB).
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const m_32gb = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, 24 * GiB, null);

    var r_ultra = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = true }, m_ultra);
    defer r_ultra.deinit(a);
    try testing.expect(r_ultra.fits);
    try testing.expectEqual(EngineKind.cooler_static_bill, r_ultra.engine);
    try testing.expectEqual(bills_machine.MEASURED_G17_BILL_MARGIN_BYTES, r_ultra.margin_bytes);
    try testing.expectEqual(bills_machine.BillMarginSource.measured_g17d, r_ultra.margin_source);
    try testing.expectEqual(@as(u64, 16 * MiB), r_ultra.weights_trunk_bytes);
    try testing.expectEqual(@as(u64, 4 * MiB), r_ultra.weights_vision_bytes);
    try testing.expect(r_ultra.admitted_chunk_rows >= 512);

    var r_32gb = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_32gb);
    defer r_32gb.deinit(a);
    try testing.expect(r_32gb.fits);
    try testing.expectEqual(bills_machine.DEFAULT_BILL_MARGIN_BYTES, r_32gb.margin_bytes);
    try testing.expectEqual(bills_machine.BillMarginSource.conservative_tight_ram, r_32gb.margin_source);
    try testing.expectEqual(@as(u64, 0), r_32gb.weights_vision_bytes);

    // 2. Cached `.plan.bin` D97 envelope overrides analytical bound with exact narrow + wide arenas.
    const env_bytes = try pipeline_manifest.encodePlanEnvelope(a, .{
        .arch = "qwen4-v6",
        .key = @splat(0x42),
        .narrow = .{ .scratch = 2 * MiB, .host = 512 << 10 },
        .encode = .{ .scratch = 3 * MiB, .host = 256 << 10 },
        .wide = &.{
            .{ .rows = 512, .need = .{ .scratch = 8 * MiB, .host = 1 * MiB } },
            .{ .rows = 4096, .need = .{ .scratch = 32 * MiB, .host = 2 * MiB } },
        },
    });
    defer a.free(env_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "cached.plan.bin", .data = env_bytes });
    const env_path = try std.fmt.allocPrint(a, "{s}/cached.plan.bin", .{dir_path});
    defer a.free(env_path);

    var r_env = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = true,
        .plan_envelope_path = env_path,
    }, m_ultra);
    defer r_env.deinit(a);
    try testing.expect(r_env.fits);
    try testing.expectEqual(ArenaSource.cached_plan_envelope, r_env.arena_source);
    try testing.expect(r_env.narrow_arena_bytes > 0);
    try testing.expect(r_env.wide_arena_bytes > 0);
    try testing.expectEqual(r_env.narrow_arena_bytes + r_env.wide_arena_bytes, r_env.arena_total_bytes);

    // 3. Explicit --plan-envelope pointing to a missing or corrupt file fails loudly instead of silently falling back.
    const bad_env = try std.fmt.allocPrint(a, "{s}/does-not-exist.plan.bin", .{dir_path});
    defer a.free(bad_env);
    try expectError(error.FileNotFound, compute(a, io, dir_path, .{
        .pack = dir_path,
        .plan_envelope_path = bad_env,
    }, m_ultra));

    // 4. Budget below model bill refuses with exact minimum budget in GiB tenths.
    var r_small = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1, // 0.1 GiB (~102 MiB) < 128 MiB S6 margin + weights
        .vision_flag = false,
    }, m_ultra);
    defer r_small.deinit(a);
    try testing.expect(!r_small.fits);
    try testing.expect(r_small.refusal_reason != null);
    try testing.expect(r_small.min_budget_tenths != null);
}

test "memory-bill: resident BF16 MoE loads resident by default, excludes SSD tables, bills MTP and vision, and streams on explicit budget" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 256,
        \\    "hidden_size": 2048,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "num_hidden_layers": 2,
        \\    "full_attention_interval": 2,
        \\    "layer_types": ["linear_attention", "indexed_attention"],
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 320,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 2048,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 8,
        \\    "ngram_vocab_size_base": 1000,
        \\    "make_ngram_vocab_size_divisible_by": 128,
        \\    "split_ngram_parts": 2,
        \\    "num_experts": 16,
        \\    "num_experts_per_tok": 2,
        \\    "max_position_embeddings": 16384
        \\  },
        \\  "vision_config": {
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "out_hidden_size": 2048,
        \\    "depth": 2,
        \\    "num_heads": 2,
        \\    "patch_size": 16,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "num_position_embeddings": 2304
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    // Pure PLE shard (64 MiB, SSD-only) + mixed weight shard with trunk (16 MiB), 2 routed layers (each 16 experts:
    // gate_up [16,1024,2048] = 64 MiB, down [16,2048,512] = 32 MiB => 96 MiB/layer, 192 MiB total), MTP (8 MiB),
    // vision (4 MiB), and another PLE shard tensor (32 MiB) mixed inside the weight shard.
    const ple_pure_bytes: u64 = 64 * MiB;
    const ple_hdr = try std.fmt.allocPrint(a, "{{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ ple_pure_bytes / 2, ple_pure_bytes });
    defer a.free(ple_hdr);
    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00002.safetensors", ple_hdr, ple_pure_bytes);

    const trunk_bytes: u64 = 16 * MiB;
    const gu_bytes: u64 = 16 * 1024 * 2048 * 2; // 64 MiB
    const dn_bytes: u64 = 16 * 2048 * 512 * 2; // 32 MiB
    const mtp_bytes: u64 = 8 * MiB;
    const vis_bytes: u64 = 4 * MiB;
    const ple_mixed_bytes: u64 = 32 * MiB;
    var off: u64 = 0;
    const o0 = off;
    off += trunk_bytes;
    const o1 = off;
    off += gu_bytes;
    const o2 = off;
    off += dn_bytes;
    const o3 = off;
    off += gu_bytes;
    const o4 = off;
    off += dn_bytes;
    const o5 = off;
    off += mtp_bytes;
    const o6 = off;
    off += vis_bytes;
    const o7 = off;
    off += ple_mixed_bytes;
    const main_hdr = try std.fmt.allocPrint(
        a,
        "{{" ++
            "\"model.language_model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[16,1024,2048],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[16,2048,512],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[16,1024,2048],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[16,2048,512],\"data_offsets\":[{d},{d}]}}," ++
            "\"mtp.fc_hidden.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.visual.patch_embed.bias\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ trunk_bytes / 2, o0, o1, o1, o2, o2, o3, o3, o4, o4, o5, mtp_bytes / 2, o5, o6, vis_bytes / 2, o6, o7, ple_mixed_bytes / 2, o7, off },
    );
    defer a.free(main_hdr);
    try writeSparseSafetensors(io, tmp.dir, "model-00002-of-00002.safetensors", main_hdr, off);
    const index_json =
        \\{"weight_map":{
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":"model-00001-of-00002.safetensors",
        \\"model.language_model.embed_tokens.weight":"model-00002-of-00002.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"model-00002-of-00002.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"model-00002-of-00002.safetensors",
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":"model-00002-of-00002.safetensors",
        \\"model.language_model.layers.1.mlp.experts.down_proj":"model-00002-of-00002.safetensors",
        \\"mtp.fc_hidden.weight":"model-00002-of-00002.safetensors",
        \\"model.visual.patch_embed.bias":"model-00002-of-00002.safetensors",
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":"model-00002-of-00002.safetensors"
        \\}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    // 1. Default (no budget): loads RESIDENT on Cooler with MTP + vision ON and zero PLE bytes billed.
    var res = try compute(a, io, dir_path, .{ .pack = dir_path }, m_ultra);
    defer res.deinit(a);
    try testing.expect(res.fits);
    try testing.expect(res.resident_experts);
    try testing.expect(res.mtp_on);
    try testing.expect(res.vision_on);
    try testing.expectEqual(trunk_bytes, res.weights_trunk_bytes);
    try testing.expectEqual(mtp_bytes, res.weights_mtp_bytes);
    try testing.expectEqual(vis_bytes, res.weights_vision_bytes);
    try testing.expectEqual(2 * (gu_bytes + dn_bytes), res.expert_all_bytes);
    try testing.expectEqual(res.expert_all_bytes, res.expert_cache_bytes);

    // 2. Explicit tight --memory-budget-gb still engages streaming cleanly.
    var streamed = try compute(a, io, dir_path, .{ .pack = dir_path, .memory_budget_tenths = 2 }, m_ultra);
    defer streamed.deinit(a);
    try testing.expect(!streamed.resident_experts);
}

test "memory-bill: streamed MoE bills selected scratch and enforces resident vs streamed MTP rules" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dims = try createStreamedMoeFixture(a, io, tmp.dir, true);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    // 1. Generous budget -> resident load keeps MTP head billed (even though BF16 layout cannot stream MTP).
    var r_res = try compute(a, io, dir_path, .{ .pack = dir_path }, m_ultra);
    defer r_res.deinit(a);
    try testing.expect(r_res.fits);
    try testing.expect(r_res.resident_experts);
    try testing.expect(r_res.mtp_on);
    try testing.expectEqual(dims.mtp_bytes, r_res.weights_mtp_bytes);
    try testing.expectEqual(dims.all_expert_bytes, r_res.expert_cache_bytes);
    try testing.expectEqual(
        r_res.weights_trunk_bytes + r_res.weights_mtp_bytes + r_res.weights_vision_bytes + r_res.weights_extra_bytes,
        r_res.weights_resident_total_bytes,
    );
    try testing.expectEqual(
        r_res.weights_resident_total_bytes + r_res.expert_cache_bytes + r_res.expert_stream_scratch_bytes,
        r_res.weights_and_slots_total_bytes,
    );

    // 2. Tight budget (2.8 GiB < ~4.1 GiB resident) with default MTP -> streams, drops default MTP, bills selected_bytes.
    var r_stream = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 28,
    }, m_ultra);
    defer r_stream.deinit(a);
    try testing.expect(r_stream.fits);
    try testing.expect(!r_stream.resident_experts);
    try testing.expect(!r_stream.mtp_on);
    try testing.expectEqual(@as(u64, 0), r_stream.weights_mtp_bytes);
    try testing.expect(r_stream.expert_slots_per_layer >= 2 and r_stream.expert_slots_per_layer < 16);
    const expected_workspace: u64 = 16 * dims.per_expert_bytes;
    const expected_selected: u64 = 2 * dims.per_expert_bytes;
    try testing.expect(r_stream.expert_stream_scratch_bytes >= expected_workspace + expected_selected + expert_plan.BOUNCE_BYTES);
    try testing.expectEqual(
        r_stream.weights_trunk_bytes + r_stream.weights_mtp_bytes + r_stream.weights_vision_bytes + r_stream.weights_extra_bytes,
        r_stream.weights_resident_total_bytes,
    );
    try testing.expectEqual(
        r_stream.weights_resident_total_bytes + r_stream.expert_cache_bytes + r_stream.expert_stream_scratch_bytes,
        r_stream.weights_and_slots_total_bytes,
    );

    // Text formatter names `selected` in streamed scratch breakdown.
    var txt_out: std.Io.Writer.Allocating = .init(a);
    defer txt_out.deinit();
    try writeText(&r_stream, &txt_out.writer);
    try testing.expect(std.mem.indexOf(u8, txt_out.written(), "workspace + selected + bounce + pool") != null);

    // 3. Same streamed budget with explicit `--mtp` -> refused with MTP_UNSUPPORTED.
    var r_mtp_refuse = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 28,
        .mtp_flag = true,
    }, m_ultra);
    defer r_mtp_refuse.deinit(a);
    try testing.expect(!r_mtp_refuse.fits);
    try testing.expect(r_mtp_refuse.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_mtp_refuse.refusal_reason.?, expert_plan.MTP_UNSUPPORTED) != null);
    try testing.expect(std.mem.indexOf(u8, r_mtp_refuse.refusal_reason.?, "--no-mtp") != null);

    // 4. Legacy `--ssd-budget-gb 2` (2.0 GiB < 3.75 GiB all_bytes) also bills selected_bytes on streamed plan.
    var r_ssd = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 2 * GiB,
    }, m_ultra);
    defer r_ssd.deinit(a);
    try testing.expect(!r_ssd.resident_experts);
    try testing.expect(!r_ssd.mtp_on);
    try testing.expect(r_ssd.expert_stream_scratch_bytes >= expected_workspace + expected_selected + expert_plan.BOUNCE_BYTES);
}

test "memory-bill: long-context-gated Cooler opt-out path honors max_fits == 0 without bogus --ctx-size 0" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp_mlx = testing.tmpDir(.{});
    defer tmp_mlx.cleanup();
    try createStaticLedgerFixture(a, io, tmp_mlx.dir);
    var mlx_buf: [std.fs.max_path_bytes]u8 = undefined;
    const mlx_path = mlx_buf[0..try tmp_mlx.dir.realPath(io, &mlx_buf)];

    const mac_big = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const opt_out = arch_memory_bill.Options.withCoolerOff("qwen4");

    var r_mlx_ref = try compute(a, io, mlx_path, .{
        .pack = mlx_path,
        .arch = opt_out,
        .vision_flag = false,
        .prefill_chunk_max = 512,
        .memory_budget_tenths = 2400,
    }, mac_big);
    defer r_mlx_ref.deinit(a);
    try testing.expectEqual(EngineKind.mlx, r_mlx_ref.engine);
    try testing.expect(r_mlx_ref.fits);

    // Ceiling just above `model_bill_bytes` + 4 MiB so `max_fits_exact > 0` while MLX admission (`memoryContextAtChunk`) fits 0 tokens.
    const tight_mlx_ceil = r_mlx_ref.model_bill_bytes + 4 * MiB;
    const mac_mlx_tight = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, tight_mlx_ceil, null);
    var r_mlx_zero = try compute(a, io, mlx_path, .{
        .pack = mlx_path,
        .arch = opt_out,
        .vision_flag = false,
        .prefill_chunk_max = 512,
        .memory_budget_tenths = 2400,
    }, mac_mlx_tight);
    defer r_mlx_zero.deinit(a);
    try testing.expect(!r_mlx_zero.fits);
    try testing.expect(r_mlx_zero.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_mlx_zero.refusal_reason.?, "--ctx-size 0") == null);
}

test "memory-bill: converted non-source hybrid MoE fixture falls back cleanly to indexed catalog split" {
    if (comptime !@hasField(arch_registry.Tag, "mimo2")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg =
        \\{
        \\  "model_type": "mimo_v2",
        \\  "num_hidden_layers": 2,
        \\  "hidden_size": 128,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 32,
        \\  "v_head_dim": 32,
        \\  "swa_head_dim": 32,
        \\  "swa_v_head_dim": 32,
        \\  "swa_num_attention_heads": 4,
        \\  "swa_num_key_value_heads": 2,
        \\  "hybrid_layer_pattern": [0, 1],
        \\  "moe_layer_freq": [0, 1],
        \\  "n_routed_experts": 4,
        \\  "num_experts_per_tok": 2,
        \\  "moe_intermediate_size": 128,
        \\  "max_position_embeddings": 8192,
        \\  "quantization": { "bits": 4, "group_size": 32, "mode": "mxfp4" }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    const trunk_bytes: u64 = 16 * MiB;
    const sw_w: u64 = 4 * 128 * 16 * 4; // U32 [4, 128, 16] = 32 KiB
    const sw_s: u64 = 4 * 128 * 4;
    var off: u64 = 0;
    const off_t1 = off + trunk_bytes;
    off = off_t1;
    const off_g1 = off + sw_w;
    off = off_g1;
    const off_gs1 = off + sw_s;
    off = off_gs1;
    const off_u1 = off + sw_w;
    off = off_u1;
    const off_us1 = off + sw_s;
    off = off_us1;
    const off_d1 = off + sw_w;
    off = off_d1;
    const off_ds1 = off + sw_s;
    off = off_ds1;

    const hdr = try std.fmt.allocPrint(
        a,
        "{{" ++
            "\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.gate_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[4,128,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.gate_proj.scales\":{{\"dtype\":\"U8\",\"shape\":[4,128,4],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.up_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[4,128,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.up_proj.scales\":{{\"dtype\":\"U8\",\"shape\":[4,128,4],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.down_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[4,128,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.1.mlp.switch_mlp.down_proj.scales\":{{\"dtype\":\"U8\",\"shape\":[4,128,4],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ trunk_bytes / 2, off_t1, off_t1, off_g1, off_g1, off_gs1, off_gs1, off_u1, off_u1, off_us1, off_us1, off_d1, off_d1, off_ds1 },
    );
    defer a.free(hdr);
    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr, off);

    const idx =
        \\{
        \\  "weight_map": {
        \\    "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.gate_proj.weight": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.gate_proj.scales": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.up_proj.weight": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.up_proj.scales": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.down_proj.weight": "model-00001-of-00001.safetensors",
        \\    "model.layers.1.mlp.switch_mlp.down_proj.scales": "model-00001-of-00001.safetensors"
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const mac = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    var rep = try compute(a, io, dir_path, .{ .pack = dir_path }, mac);
    defer rep.deinit(a);
    try testing.expect(rep.fits);
    try testing.expect(rep.resident_experts);
    try testing.expectEqual(trunk_bytes, rep.weights_trunk_bytes);

    // Explicit `--memory-budget-gb` engages the off-ledger streaming solver without touching the live GPU.
    var rep_stream = try compute(a, io, dir_path, .{ .pack = dir_path, .memory_budget_tenths = 200 }, mac);
    defer rep_stream.deinit(a);
    try testing.expect(rep_stream.fits);
    try testing.expectEqual(trunk_bytes, rep_stream.weights_trunk_bytes);
}

test "memory-bill: cached envelope auto-discovery skips visionless envelopes for vision loads and page-aligns arenas" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp_pack = testing.tmpDir(.{});
    defer tmp_pack.cleanup();
    try createStaticLedgerFixture(a, io, tmp_pack.dir);
    var pack_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pack_path = pack_buf[0..try tmp_pack.dir.realPath(io, &pack_buf)];

    var cfg = try model_parse.parseConfig(io, a, pack_path);
    defer cfg.deinit(a);
    const scope = arch_memory_bill.scopeHexForConfig(&cfg).?;

    var tmp_home = testing.tmpDir(.{});
    defer tmp_home.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home_path = home_buf[0..try tmp_home.dir.realPath(io, &home_buf)];

    try pipeline_manifest.setRootFromHome(home_path);
    defer pipeline_manifest.clearRootForTest();

    // Place a `--no-vision` cached envelope (`encode = 0`, unaligned raw sizes) under the matching scope directory.
    const sub_novis = try std.fmt.allocPrint(a, ".sushi/cache/pipelines/{s}-1111111111111111", .{&scope});
    defer a.free(sub_novis);
    try tmp_home.dir.createDirPath(io, sub_novis);
    const novis_bytes = try pipeline_manifest.encodePlanEnvelope(a, .{
        .arch = "qwen4-v6",
        .key = @splat(0x11),
        .narrow = .{ .scratch = 2 * MiB + 333, .host = 512 * 1024 + 17 },
        .encode = .{ .scratch = 0, .host = 0 },
        .wide = &.{
            .{ .rows = 512, .need = .{ .scratch = 8 * MiB + 777, .host = 1 * MiB + 31 } },
            .{ .rows = 4096, .need = .{ .scratch = 32 * MiB + 999, .host = 2 * MiB + 63 } },
        },
    });
    defer a.free(novis_bytes);
    const novis_rel = try std.fmt.allocPrint(a, "{s}/novis{s}", .{ sub_novis, pipeline_manifest.envelope_suffix });
    defer a.free(novis_rel);
    try tmp_home.dir.writeFile(io, .{ .sub_path = novis_rel, .data = novis_bytes });

    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const page: u64 = @max(pool_class.page_bytes, std.heap.pageSize());

    // 1. Vision ON auto-discovery must skip the visionless (`encode.scratch == 0`) envelope -> analytical fallback.
    var r_vis_skip = try compute(a, io, pack_path, .{ .pack = pack_path, .vision_flag = true }, m_ultra);
    defer r_vis_skip.deinit(a);
    try testing.expect(r_vis_skip.fits);
    try testing.expectEqual(ArenaSource.analytical_preload_bound, r_vis_skip.arena_source);
    try testing.expect(!r_vis_skip.vision_encode_covered_by_arena);

    // 2. Vision OFF auto-discovery loads the visionless envelope and page-aligns narrow & wide arenas.
    var r_novis_hit = try compute(a, io, pack_path, .{ .pack = pack_path, .vision_flag = false }, m_ultra);
    defer r_novis_hit.deinit(a);
    try testing.expect(r_novis_hit.fits);
    try testing.expectEqual(ArenaSource.cached_plan_envelope, r_novis_hit.arena_source);
    try testing.expect(r_novis_hit.narrow_arena_bytes > 0 and r_novis_hit.narrow_arena_bytes % page == 0);
    try testing.expect(r_novis_hit.wide_arena_bytes > 0 and r_novis_hit.wide_arena_bytes % page == 0);

    // 3. Explicit `--plan-envelope` with `encode.scratch == 0` under `--vision` keeps `vision_encode_covered_by_arena = false`
    //    and prints "transient peak" instead of falsely claiming "covered by shared wide arena".
    const novis_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ home_path, novis_rel });
    defer a.free(novis_abs);
    var r_exp_novis = try compute(a, io, pack_path, .{
        .pack = pack_path,
        .vision_flag = true,
        .plan_envelope_path = novis_abs,
    }, m_ultra);
    defer r_exp_novis.deinit(a);
    try testing.expect(r_exp_novis.fits);
    try testing.expectEqual(ArenaSource.cached_plan_envelope, r_exp_novis.arena_source);
    try testing.expect(!r_exp_novis.vision_encode_covered_by_arena);
    var txt_novis: std.Io.Writer.Allocating = .init(a);
    defer txt_novis.deinit();
    try writeText(&r_exp_novis, &txt_novis.writer);
    try testing.expect(std.mem.indexOf(u8, txt_novis.written(), "transient peak") != null);
    try testing.expect(std.mem.indexOf(u8, txt_novis.written(), "covered by shared wide arena") == null);

    // 4. Adding a vision-enabled envelope allows `--vision` auto-discovery to bind it and mark encode covered + page-aligned.
    const sub_vis = try std.fmt.allocPrint(a, ".sushi/cache/pipelines/{s}-2222222222222222", .{&scope});
    defer a.free(sub_vis);
    try tmp_home.dir.createDirPath(io, sub_vis);
    const vis_bytes = try pipeline_manifest.encodePlanEnvelope(a, .{
        .arch = "qwen4-v6",
        .key = @splat(0x22),
        .narrow = .{ .scratch = 2 * MiB + 111, .host = 512 * 1024 },
        .encode = .{ .scratch = 3 * MiB + 555, .host = 256 * 1024 },
        .wide = &.{
            .{ .rows = 512, .need = .{ .scratch = 8 * MiB + 333, .host = 1 * MiB } },
            .{ .rows = 4096, .need = .{ .scratch = 32 * MiB + 444, .host = 2 * MiB } },
        },
    });
    defer a.free(vis_bytes);
    const vis_rel = try std.fmt.allocPrint(a, "{s}/vis{s}", .{ sub_vis, pipeline_manifest.envelope_suffix });
    defer a.free(vis_rel);
    try tmp_home.dir.writeFile(io, .{ .sub_path = vis_rel, .data = vis_bytes });

    var r_vis_hit = try compute(a, io, pack_path, .{ .pack = pack_path, .vision_flag = true }, m_ultra);
    defer r_vis_hit.deinit(a);
    try testing.expect(r_vis_hit.fits);
    try testing.expectEqual(ArenaSource.cached_plan_envelope, r_vis_hit.arena_source);
    try testing.expect(r_vis_hit.vision_encode_covered_by_arena);
    try testing.expect(r_vis_hit.vision_encode_bytes > 0 and r_vis_hit.vision_encode_bytes % page == 0);
    var txt_vis: std.Io.Writer.Allocating = .init(a);
    defer txt_vis.deinit();
    try writeText(&r_vis_hit, &txt_vis.writer);
    try testing.expect(std.mem.indexOf(u8, txt_vis.written(), "covered by shared wide arena") != null);
}

test "memory-bill: streamed Hy4 fills slabs in place so analytical wide_arena_bytes matches resident at the same chunk" {
    if (comptime !@hasField(arch_registry.Tag, "hy4flash")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const hy4_cfg_json = @import("hy4flash/hy4_config.zig").release_config;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = hy4_cfg_json });

    const trunk_bytes: u64 = 64 * MiB;
    const vision_bytes: u64 = 16 * MiB;
    const dfly_bytes: u64 = 8 * MiB;
    // BF16 fused routed experts for Hy4 release: 41 MoE layers (1..41), 512 experts, moe_inter=1536, latent=1536.
    // gate_up_proj: [512, 3072, 1536] BF16, down_proj: [512, 1536, 1536] BF16 -> 14,155,776 B/expert.
    const gu_bytes: u64 = 512 * 3072 * 1536 * 2;
    const dn_bytes: u64 = 512 * 1536 * 1536 * 2;
    const per_expert_bytes: u64 = (gu_bytes + dn_bytes) / 512;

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
    try hdr.writer.print(",\"vit.embeddings.patch_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ vision_bytes / 2, off, off + vision_bytes });
    try idx.writer.writeAll(",\"vit.embeddings.patch_embedding.weight\":\"model-00001-of-00001.safetensors\"");
    off += vision_bytes;
    try hdr.writer.print(",\"model.dfly_layers.0.input_layernorm.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ dfly_bytes / 2, off, off + dfly_bytes });
    try idx.writer.writeAll(",\"model.dfly_layers.0.input_layernorm.weight\":\"model-00001-of-00001.safetensors\"");
    off += dfly_bytes;
    for (1..42) |layer| {
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,3072,1536],\"data_offsets\":[{d},{d}]}}", .{ layer, off, off + gu_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\"", .{layer});
        off += gu_bytes;
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,1536,1536],\"data_offsets\":[{d},{d}]}}", .{ layer, off, off + dn_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"", .{layer});
        off += dn_bytes;
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");

    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    // 1. Streamed text-only (--no-vision) at chunk 512: zero expert_fill_peak_bytes so streamed == resident.
    var r_stream = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 20 * GiB,
        .prefill_chunk_max = 512,
        .ctx_size = 4096,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_ultra);
    defer r_stream.deinit(a);
    try testing.expect(r_stream.fits);
    try testing.expect(!r_stream.resident_experts);
    try testing.expect(r_stream.expert_slots_per_layer >= 20);
    try testing.expectEqual(ArenaSource.analytical_preload_bound, r_stream.arena_source);

    // Compare against the same Hy4 config's resident warmChunkPeakBytes at chunk 512 (zero expert_fill_peak_bytes).
    var cfg_res = try model_parse.parseConfigText(io, a, "", hy4_cfg_json);
    defer cfg_res.deinit(a);
    cooler_side.forTest(&cfg_res, true);
    const saved_kv = server_state.configured_kv_quant;
    defer server_state.configured_kv_quant = saved_kv;
    server_state.configured_kv_quant = kv_quant.KVQuantConfig.engine_default;
    const expected_wide = bills_mlx.warmChunkPeakBytes(&cfg_res, 8, 512);
    try testing.expectEqual(expected_wide, r_stream.wide_arena_bytes);
    try testing.expectEqual(16 * per_expert_bytes + expert_plan.BOUNCE_BYTES, r_stream.expert_stream_scratch_bytes);

    // 2. Streamed with vision=on at chunk 512: analytical wide_arena_bytes honestly covers the D97 vision encode
    //    arena (~2.74 GiB measured on release at 9,216 patches) and still matches resident with keeps_tower=true.
    var r_vis = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 20 * GiB,
        .prefill_chunk_max = 512,
        .ctx_size = 4096,
        .vision_flag = true,
        .mtp_flag = false,
    }, m_ultra);
    defer r_vis.deinit(a);
    try testing.expect(r_vis.fits);
    try testing.expect(r_vis.vision_on);
    try testing.expectEqual(ArenaSource.analytical_preload_bound, r_vis.arena_source);
    try testing.expect(r_vis.wide_arena_bytes >= 2_792 * MiB);
    try testing.expect(r_vis.wide_arena_bytes < 3_100 * MiB);
    var cfg_res_vis = cfg_res;
    cfg_res_vis.keeps_tower = true;
    try testing.expectEqual(bills_mlx.warmChunkPeakBytes(&cfg_res_vis, 8, 512), r_vis.wide_arena_bytes);

    // 3. Streamed Hy4-Flash: `--max-concurrent 2` must survive `applyStreamingPlan` -> `resolveConcurrency`
    //    (not get clobbered to 1 by stale/null `server_state.max_concurrent_flag`), and `--max-concurrent 4`
    //    must clamp to 2 (`streamedRowsCap == 2` at ~125 slots/layer), matching live `sushi serve`.
    const saved_hy4_flag = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved_hy4_flag;
    server_state.max_concurrent_flag = 1;
    var r_conc2 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 70 * GiB,
        .prefill_chunk_max = 512,
        .ctx_size = 4096,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_ultra);
    defer r_conc2.deinit(a);
    try testing.expectEqual(@as(u32, 2), r_conc2.max_concurrent);
    try testing.expectEqual(2 * r_stream.kv_total_bytes, r_conc2.kv_total_bytes);

    var r_clamped = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 70 * GiB,
        .prefill_chunk_max = 512,
        .ctx_size = 4096,
        .max_concurrent = 4,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_ultra);
    defer r_clamped.deinit(a);
    try testing.expectEqual(@as(u32, 2), r_clamped.max_concurrent);
    try testing.expectEqual(2 * r_stream.kv_total_bytes, r_clamped.kv_total_bytes);
    try testing.expectEqual(@as(?u32, 1), server_state.max_concurrent_flag);
}

test "memory-bill: --max-concurrent resolves via server_state flag, scales host restore points, and restores globals" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const saved_flag = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved_flag;
    server_state.max_concurrent_flag = 1;

    // 1. Resident Cooler Qwen4 (no forced streaming): `--max-concurrent 4` stays 4 and scales `heldPointsBill` 3x
    //    (9 vs 3 held points) without being clobbered by a prior `server_state.max_concurrent_flag = 1`.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg =
            \\{
            \\  "model_type": "qwen4_exp",
            \\  "text_config": {
            \\    "model_type": "qwen4_exp_text",
            \\    "dtype": "bfloat16",
            \\    "vocab_size": 256,
            \\    "hidden_size": 128,
            \\    "moe_intermediate_size": 64,
            \\    "shared_expert_intermediate_size": 64,
            \\    "num_hidden_layers": 2,
            \\    "full_attention_interval": 2,
            \\    "layer_types": ["linear_attention", "full_attention"],
            \\    "num_attention_heads": 4,
            \\    "num_key_value_heads": 2,
            \\    "head_dim": 64,
            \\    "linear_num_key_heads": 2,
            \\    "linear_num_value_heads": 4,
            \\    "linear_key_head_dim": 32,
            \\    "linear_value_head_dim": 32,
            \\    "linear_conv_kernel_dim": 4,
            \\    "hc_count": 4,
            \\    "hc_lowrank": 32,
            \\    "ple_layer_ids": [1],
            \\    "ple_embed_dim": 128,
            \\    "ple_conv_kernel_size": 4,
            \\    "ngram_size": 3,
            \\    "heads_per_ngram": 2,
            \\    "ngram_vocab_size_base": 100,
            \\    "make_ngram_vocab_size_divisible_by": 8,
            \\    "split_ngram_parts": 2,
            \\    "num_experts": 4,
            \\    "num_experts_per_tok": 2,
            \\    "max_position_embeddings": 16384
            \\  }
            \\}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        const trunk_bytes: usize = 16 * MiB;
        const hdr = try std.fmt.allocPrint(a, "{{\"model.language_model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ trunk_bytes / 2, trunk_bytes });
        defer a.free(hdr);
        try writeSparseSafetensors(io, tmp.dir, "model.safetensors", hdr, trunk_bytes);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

        var r1 = try compute(a, io, dir_path, .{ .pack = dir_path, .max_concurrent = 1 }, m_ultra);
        defer r1.deinit(a);
        try testing.expectEqual(EngineKind.cooler_static_bill, r1.engine);
        try testing.expectEqual(true, r1.fits);
        try testing.expectEqual(@as(u32, 1), r1.max_concurrent);
        try testing.expect(r1.host_restore_points_bytes > 0);

        var r4 = try compute(a, io, dir_path, .{ .pack = dir_path, .max_concurrent = 4 }, m_ultra);
        defer r4.deinit(a);
        try testing.expectEqual(EngineKind.cooler_static_bill, r4.engine);
        try testing.expectEqual(true, r4.fits);
        try testing.expectEqual(@as(u32, 4), r4.max_concurrent);
        // heldPointsBill = (max_concurrent * HELD_POINTS_PER_REQUEST + 1) * heldPointBytes: 9x vs 3x = 3x.
        try testing.expectEqual(3 * r1.host_restore_points_bytes, r4.host_restore_points_bytes);
    }

    // 2. BF16 Qwen4 Cooler: resident by default (`--max-concurrent 4` stays 4), while streamed (`--memory-budget-gb`,
    //    `coolerRows == 1`) clamps `--max-concurrent 4` -> 1 so `report.max_concurrent`, `kv_total_bytes`, and
    //    `host_restore_points_bytes` stay consistent with `sushi serve`.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try createStaticLedgerFixture(a, io, tmp.dir);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

        var r_res4 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .max_concurrent = 4 }, m_ultra);
        defer r_res4.deinit(a);
        try testing.expect(r_res4.resident_experts);
        try testing.expectEqual(@as(u32, 4), r_res4.max_concurrent);

        var r1 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .memory_budget_tenths = 20, .max_concurrent = 1 }, m_ultra);
        defer r1.deinit(a);
        var r4 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .memory_budget_tenths = 20, .max_concurrent = 4 }, m_ultra);
        defer r4.deinit(a);
        try testing.expectEqual(@as(u32, 1), r4.max_concurrent);
        try testing.expectEqual(r1.host_restore_points_bytes, r4.host_restore_points_bytes);
        try testing.expectEqual(r1.kv_total_bytes, r4.kv_total_bytes);
    }

    // Global flag must be restored after compute().
    try testing.expectEqual(@as(?u32, 1), server_state.max_concurrent_flag);
}

test "memory-bill: --prefix-cache-disk off and --prefix-cache-mem drop host restore points and restore globals" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const saved_disk = server_state.prefix_cache_disk_flag;
    const saved_mem = server_state.prefix_cache_mem_flag;
    defer {
        server_state.prefix_cache_disk_flag = saved_disk;
        server_state.prefix_cache_mem_flag = saved_mem;
    }

    var r_default = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_default.deinit(a);
    try testing.expect(r_default.host_restore_points_bytes > 0);

    var r_disk_off = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .prefix_cache_disk = .{ .mode = .off, .bytes = 0, .source = .flag },
    }, m_ultra);
    defer r_disk_off.deinit(a);
    try testing.expectEqual(@as(u64, 0), r_disk_off.host_restore_points_bytes);
    try testing.expect(r_disk_off.model_bill_bytes < r_default.model_bill_bytes);

    var r_ram_only = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .prefix_cache_disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .prefix_cache_mem = .{ .enabled = true, .bytes = 4 * GiB, .source = .flag },
    }, m_ultra);
    defer r_ram_only.deinit(a);
    try testing.expectEqual(@as(u64, 0), r_ram_only.host_restore_points_bytes);

    try testing.expectEqual(saved_disk, server_state.prefix_cache_disk_flag);
    try testing.expectEqual(saved_mem, server_state.prefix_cache_mem_flag);
}

test "memory-bill: ambient serverDiskCacheGb and serverRamCacheTenths do not leak into dry-load compute and are restored" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const m_mlx_tight = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, 4 * GiB, null);
    const opt_out = arch_memory_bill.Options.withCoolerOff("qwen4");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const saved_disk_flag = server_state.prefix_cache_disk_flag;
    const saved_mem_flag = server_state.prefix_cache_mem_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    const saved_srv_mem = server_state.serverRamCacheTenths();
    defer {
        server_state.prefix_cache_disk_flag = saved_disk_flag;
        server_state.prefix_cache_mem_flag = saved_mem_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
        server_state.setServerRamCacheTenths(saved_srv_mem);
    }

    // Baselines with clean server globals.
    server_state.prefix_cache_disk_flag = null;
    server_state.prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);
    var r_clean = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_clean.deinit(a);
    try testing.expect(r_clean.host_restore_points_bytes > 0);

    var r_mlx_clean = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .arch = opt_out,
        .vision_flag = false,
        .prefill_chunk_max = 512,
    }, m_mlx_tight);
    defer r_mlx_clean.deinit(a);
    try testing.expect(r_mlx_clean.fits);

    // 1. Ambient serverDiskCacheGb=0 must NOT leak into default dry-load compute() and must be restored.
    server_state.setServerDiskCacheGb(0);
    server_state.setServerRamCacheTenths(null);
    var r_disk_dirty = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_disk_dirty.deinit(a);
    try testing.expectEqual(r_clean.host_restore_points_bytes, r_disk_dirty.host_restore_points_bytes);
    try testing.expectEqual(r_clean.model_bill_bytes, r_disk_dirty.model_bill_bytes);
    try testing.expectEqual(@as(?u32, 0), server_state.serverDiskCacheGb());
    try testing.expectEqual(@as(?u32, null), server_state.serverRamCacheTenths());

    // 2. Ambient serverRamCacheTenths=40 (4.0 GiB) must NOT leak into default dry-load compute() and must be restored.
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(40);
    var r_ram_dirty = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .arch = opt_out,
        .vision_flag = false,
        .prefill_chunk_max = 512,
    }, m_mlx_tight);
    defer r_ram_dirty.deinit(a);
    try testing.expectEqual(r_mlx_clean.fits, r_ram_dirty.fits);
    try testing.expectEqual(r_mlx_clean.effective_context_tokens, r_ram_dirty.effective_context_tokens);
    try testing.expectEqual(r_mlx_clean.max_fitting_context_tokens, r_ram_dirty.max_fitting_context_tokens);
    try testing.expectEqual(r_mlx_clean.model_bill_bytes, r_ram_dirty.model_bill_bytes);
    try testing.expectEqual(@as(?u32, null), server_state.serverDiskCacheGb());
    try testing.expectEqual(@as(?u32, 40), server_state.serverRamCacheTenths());
}

test "L-78: memory-bill --drop-expert returns built refusal in Report instead of error.ExpertDropListMissing" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var report = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .drop_expert = 1,
    }, m_ultra);
    defer report.deinit(a);
    try testing.expect(!report.fits);
    const reason = report.refusal_reason orelse return error.TestExpectedRefusal;
    try testing.expect(reason.len > 0);
}

test "R5B-02: resident memory-bill with MTP head bills drafter per-request state and resident concurrency" {
    if (comptime !@hasField(arch_registry.Tag, "step5")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal 8-layer + 3-MTP-layer resident static-bill fixture (no streaming expert banks -> streaming_layout == null).
    const cfg =
        \\{"model_type":"step5_vl","image_token_id":250,"image_token_len":4,"patch_token_len":1,"projector_bias":false,"vision_select_layer":-1,
        \\ "text_config":{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":8,"num_nextn_predict_layers":3,
        \\  "rms_norm_eps":1e-5,"fp32_residual_connection":true,"max_position_embeddings":4096,"bos_token_id":0,"eos_token_id":2,
        \\  "num_attention_heads":16,"num_attention_groups":4,"head_dim":192,"sliding_window":512,"use_head_wise_attn_gate":true,
        \\  "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention"],
        \\  "rope_theta":[10000.0,10000.0,10000.0,10000000.0,10000.0,10000.0,10000.0,10000000.0,10000.0,10000.0,10000.0],
        \\  "partial_rotary_factors":[1.0,1.0,1.0,0.3333333333333333,1.0,1.0,1.0,0.3333333333333333,1.0,1.0,1.0],
        \\  "swiglu_limits":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],"swiglu_limits_shared":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],
        \\  "rope_scaling":{"rope_type":"llama3","factor":1.0,"original_max_position_embeddings":4096,"low_freq_factor":1.0,"high_freq_factor":32.0},
        \\  "yarn_only_types":["full_attention"],
        \\  "use_moe":true,"moe_layer_list":[3,4,5,6],"moe_num_experts":8,"moe_top_k":2,"moe_intermediate_size":64,"share_expert_dim":64,
        \\  "moe_router_scaling_factor":3.0,"norm_expert_weight":true,"use_moe_router_bias":true,"need_fp32_gate":true,
        \\  "sparse_config":{"enabled":true,"proxy_dim":64,"sparse_indexer_rope_dim":32,"sparse_indexer_use_rope":true,"sparse_indexer_num_heads":16,
        \\   "sparse_indexer_num_k_heads":1,"num_provider_groups":4,"topk":4,"region_block_size":8,"apply_to_layer_types":["full_attention"]}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    const trunk_bytes: usize = 8 * MiB;
    const mtp_bytes: usize = 4 * MiB;
    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"model.layers.8.input_layernorm.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ trunk_bytes / 2, trunk_bytes, mtp_bytes / 2, trunk_bytes, trunk_bytes + mtp_bytes },
    );
    defer a.free(hdr);
    try writeSyntheticSafetensors(a, io, tmp.dir, "model-00001-of-00001.safetensors", hdr, trunk_bytes + mtp_bytes);
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00001.safetensors\",\"model.layers.8.input_layernorm.weight\":\"model-00001-of-00001.safetensors\"}}",
    });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var r_on = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .mtp_flag = true, .max_concurrent = 4 }, m_ultra);
    defer r_on.deinit(a);
    var r_off = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .mtp_flag = false, .max_concurrent = 4 }, m_ultra);
    defer r_off.deinit(a);

    try testing.expect(r_on.resident_experts);
    try testing.expect(r_on.mtp_on and r_on.weights_mtp_bytes == mtp_bytes);
    try testing.expect(!r_off.mtp_on and r_off.weights_mtp_bytes == 0);
    try testing.expect(r_on.request_fixed_bytes > r_off.request_fixed_bytes);
    try testing.expectEqual(@as(u32, 4), r_on.max_concurrent);
    try testing.expectEqual(@as(u32, 4), r_off.max_concurrent);
}

test "memory-bill: --memory-budget-gb with --max-concurrent > 1 trims expert cache slots so concurrent slots fit at explicit and auto context and under --prefill-chunk-min" {
    if (comptime !@hasField(arch_registry.Tag, "hy4flash")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json = @import("hy4flash/hy4_config.zig").release_config;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const trunk_bytes: u64 = 64 * MiB;
    const vision_bytes: u64 = 16 * MiB;
    const dfly_bytes: u64 = 8 * MiB;
    // 41 MoE layers x 512 experts, 14.16 MiB/expert (~580 MiB/slot/layer across 41 layers).
    const gu_bytes: u64 = 512 * 3072 * 1536 * 2;
    const dn_bytes: u64 = 512 * 1536 * 1536 * 2;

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
    try hdr.writer.print(",\"vit.embeddings.patch_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ vision_bytes / 2, off, off + vision_bytes });
    try idx.writer.writeAll(",\"vit.embeddings.patch_embedding.weight\":\"model-00001-of-00001.safetensors\"");
    off += vision_bytes;
    try hdr.writer.print(",\"model.dfly_layers.0.input_layernorm.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ dfly_bytes / 2, off, off + dfly_bytes });
    try idx.writer.writeAll(",\"model.dfly_layers.0.input_layernorm.weight\":\"model-00001-of-00001.safetensors\"");
    off += dfly_bytes;
    for (1..42) |layer| {
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,3072,1536],\"data_offsets\":[{d},{d}]}}", .{ layer, off, off + gu_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\"", .{layer});
        off += gu_bytes;
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,1536,1536],\"data_offsets\":[{d},{d}]}}", .{ layer, off, off + dn_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"", .{layer});
        off += dn_bytes;
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");

    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const m_128 = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, 121 * GiB, 121 * GiB);

    // 1. Explicit --ctx-size 262144 with --memory-budget-gb 108: both 1 slot and 3 slots must FIT, with 3 slots
    //    trimming routed expert cache slots so total <= 108 GiB.
    var r1 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 262_144,
        .max_concurrent = 1,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r1.deinit(a);
    try testing.expect(r1.fits);
    try testing.expectEqual(@as(u32, 1), r1.max_concurrent);
    try testing.expect(!r1.resident_experts);

    var r3 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 262_144,
        .max_concurrent = 3,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3.deinit(a);
    try testing.expect(r3.fits);
    try testing.expectEqual(@as(u32, 3), r3.max_concurrent);
    try testing.expect(r3.expert_slots_per_layer < r1.expert_slots_per_layer);
    try testing.expect(r3.total_need_bytes <= 108 * GiB);
    try testing.expect(r3.admitted_chunk_rows >= 512);
    try testing.expectEqual(@as(u32, 262_144), r3.effective_context_tokens);

    // 2. Auto context (--ctx-size omitted) with --memory-budget-gb 108 --max-concurrent 3: also FITS with >= 65536 ctx
    //    and admits the reserved wide prefill chunk (>= 2048), matching live `chooseLedgerPrefillChunk` (#1156);
    //    explicit --prefill-chunk-min 512 opts out to bare floor.
    var r3_auto = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 0,
        .max_concurrent = 3,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3_auto.deinit(a);
    try testing.expect(r3_auto.fits);
    try testing.expectEqual(@as(u32, 3), r3_auto.max_concurrent);
    try testing.expect(r3_auto.admitted_chunk_rows >= 2048);
    try testing.expect(r3_auto.effective_context_tokens >= 65_536);
    try testing.expect(r3_auto.effective_context_tokens <= r3_auto.max_fitting_context_tokens);
    try testing.expect(r3_auto.total_need_bytes <= 108 * GiB);

    var r3_auto_512 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 0,
        .max_concurrent = 3,
        .prefill_chunk_min = 512,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3_auto_512.deinit(a);
    try testing.expect(r3_auto_512.fits);
    try testing.expectEqual(@as(u32, 512), r3_auto_512.admitted_chunk_rows);
    try testing.expect(r3_auto_512.expert_slots_per_layer > r3_auto.expert_slots_per_layer);

    // 3. Explicit --prefill-chunk-min 2048 vs 512 with --memory-budget-gb 108 --max-concurrent 3:
    //    explicit --prefill-chunk-min pins the exact pre-load arena floor (2048 trims slots vs explicit 512),
    //    while unpinned `r3` already reserves a wide streamed chunk (>= 2048) instead of starving to 512 (#1156).
    try testing.expect(r3.admitted_chunk_rows >= 2048);
    var r3_512 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 262_144,
        .max_concurrent = 3,
        .prefill_chunk_min = 512,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3_512.deinit(a);
    try testing.expect(r3_512.fits);
    var r3_2048 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 1080,
        .ctx_size = 262_144,
        .max_concurrent = 3,
        .prefill_chunk_min = 2048,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3_2048.deinit(a);
    try testing.expect(r3_2048.fits);
    try testing.expectEqual(@as(u32, 3), r3_2048.max_concurrent);
    try testing.expectEqual(@as(u32, 2048), r3_2048.admitted_chunk_rows);
    try testing.expect(r3_2048.expert_slots_per_layer < r3_512.expert_slots_per_layer);
    try testing.expect(r3_2048.total_need_bytes <= 108 * GiB);

    // 4. Legacy --ssd-budget-gb compatibility: weights stay fixed while 3 concurrent slots fit under machine ceiling.
    var r3_ssd = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 92 * GiB,
        .ctx_size = 262_144,
        .max_concurrent = 3,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r3_ssd.deinit(a);
    try testing.expect(r3_ssd.fits);
    try testing.expectEqual(@as(u32, 3), r3_ssd.max_concurrent);

    // 5. Budget below minimum refuses cleanly and names min_budget_tenths.
    var r_tiny = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .memory_budget_tenths = 20, // 2.0 GiB
        .ctx_size = 262_144,
        .max_concurrent = 3,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_128);
    defer r_tiny.deinit(a);
    try testing.expect(!r_tiny.fits);
    try testing.expect(r_tiny.min_budget_tenths != null);
}

test "memory-bill: static-bill model with serve_defaults.context below window defaults to serve_defaults, admits explicit --ctx-size up to window, and refuses past window" {
    if (comptime !@hasField(arch_registry.Tag, "dsv41")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Release DeepSeek-V4.1 STQ geometry: max_position_embeddings = 1,048,576, serve_defaults.context = 1,000,000.
    const base_cfg = @import("dsv41/dsv41_config.zig").release_config;
    const dsv_cfg = try std.fmt.allocPrint(
        a,
        "{{\"expert_quant\":{{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}}," ++
            "\"trunk_quant\":{{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}},{s}",
        .{base_cfg[1..]},
    );
    defer a.free(dsv_cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dsv_cfg });

    const trunk_bytes: u64 = 512 * MiB;
    const vis_bytes: u64 = 64 * MiB;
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
    try hdr.writer.print(",\"vision.patch_embed.proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ vis_bytes / 2, off, off + vis_bytes });
    try idx.writer.writeAll(",\"vision.patch_embed.proj.weight\":\"model-00001-of-00001.safetensors\"");
    off += vis_bytes;
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");
    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const m_128 = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, 121 * GiB, 121 * GiB);

    // 1. Omitted --ctx-size defaults to serve_defaults.context (1,000,000) while reporting the true 1,048,576 window.
    var r_def = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_128);
    defer r_def.deinit(a);
    try testing.expect(r_def.fits);
    try testing.expectEqual(EngineKind.cooler_static_bill, r_def.engine);
    try testing.expectEqual(@as(u32, 1_000_000), r_def.effective_context_tokens);
    try testing.expectEqual(@as(u32, 1_048_576), r_def.window_tokens);

    // 2. Explicit --ctx-size 1,048,576 (between serve_defaults.context and max_position_embeddings) FITS and bills 1,048,576.
    var r_full = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 1_048_576, .vision_flag = false }, m_128);
    defer r_full.deinit(a);
    try testing.expect(r_full.fits);
    try testing.expectEqual(@as(u32, 1_048_576), r_full.effective_context_tokens);
    try testing.expectEqual(@as(u32, 1_048_576), r_full.window_tokens);
    try testing.expect(r_full.kv_per_request_bytes > r_def.kv_per_request_bytes);
    try testing.expect(r_full.refusal_reason == null);

    // 3. Explicit --ctx-size 1,048,576 with --max-concurrent 3 fits and scales KV across all 3 slots.
    var r_c3 = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 1_048_576, .max_concurrent = 3, .vision_flag = false }, m_128);
    defer r_c3.deinit(a);
    try testing.expect(r_c3.fits);
    try testing.expectEqual(@as(u32, 3), r_c3.max_concurrent);
    try testing.expectEqual(@as(u32, 1_048_576), r_c3.effective_context_tokens);
    try testing.expectEqual(3 * r_full.kv_per_request_bytes, r_c3.kv_total_bytes);

    // 4. Tight ceiling that holds 1,000,000 tokens at chunk 512 but not 1,048,576 refuses 1,048,576 on memory (not window).
    var r_def_512 = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512, .vision_flag = false }, m_128);
    defer r_def_512.deinit(a);
    const m_tight = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, r_def_512.total_need_bytes, null);
    var r_tight_def = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512, .vision_flag = false }, m_tight);
    defer r_tight_def.deinit(a);
    try testing.expect(r_tight_def.fits);
    try testing.expectEqual(@as(u32, 1_000_000), r_tight_def.effective_context_tokens);

    var r_tight_full = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512, .ctx_size = 1_048_576, .vision_flag = false }, m_tight);
    defer r_tight_full.deinit(a);
    try testing.expect(!r_tight_full.fits);
    try testing.expect(r_tight_full.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_tight_full.refusal_reason.?, "max fitting context: 1000000") != null);

    // 5. Explicit --ctx-size above max_position_embeddings (1,048,577) refuses cleanly naming the 1,048,576-token window.
    var r_over = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 1_048_577, .vision_flag = false }, m_128);
    defer r_over.deinit(a);
    try testing.expect(!r_over.fits);
    try testing.expect(r_over.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_over.refusal_reason.?, "1048576") != null);

    // 6. Auto-context conc=2 across the unaliased 8192 threshold: offline `memory-bill` matches live
    //    `chooseLedgerPrefillChunk` by pricing 8192 via `autoChunkReqNeed` (`max(t(auto_window), 2*t(65536))`)
    //    rather than requiring `2 * t(auto_window)` simultaneously (#1345 parity).
    var r_c2_8k = try compute(a, io, dir_path, .{ .pack = dir_path, .max_concurrent = 2, .vision_flag = false }, m_128);
    defer r_c2_8k.deinit(a);
    try testing.expect(r_c2_8k.fits);
    try testing.expectEqual(@as(u32, 8192), r_c2_8k.admitted_chunk_rows);
    // Construct a ceiling that fits `model_bill(8192) + 1 * t(1_000_000)` (+64 MiB slack) but NOT `2 * t(1_000_000)`.
    const one_full = r_c2_8k.kv_per_request_bytes;
    const mid_ceil = r_c2_8k.model_bill_bytes +| one_full +| (64 * MiB);
    try testing.expect(mid_ceil < r_c2_8k.model_bill_bytes +| (2 * one_full));
    const m_mid = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, mid_ceil, null);
    var r_c2_mid = try compute(a, io, dir_path, .{ .pack = dir_path, .max_concurrent = 2, .vision_flag = false }, m_mid);
    defer r_c2_mid.deinit(a);
    try testing.expect(r_c2_mid.fits);
    try testing.expectEqual(@as(u32, 8192), r_c2_mid.admitted_chunk_rows);
    try testing.expect(r_c2_mid.effective_context_tokens < 1_000_000);
    try testing.expect(r_c2_mid.total_need_bytes <= r_c2_mid.effective_budget_bytes);
    // Stepping just below `model_bill(8192) + 1 * t(1_000_000)` drops cleanly from 8192 to 4096.
    const low_ceil = r_c2_8k.model_bill_bytes +| one_full -| (64 * MiB);
    const m_low = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, low_ceil, null);
    var r_c2_low = try compute(a, io, dir_path, .{ .pack = dir_path, .max_concurrent = 2, .vision_flag = false }, m_low);
    defer r_c2_low.deinit(a);
    try testing.expect(r_c2_low.fits);
    try testing.expectEqual(@as(u32, 4096), r_c2_low.admitted_chunk_rows);
}

test "memory-bill: streamed DSv4.1 STQ with --prefill-chunk-min 8192 and conc=2 does not overcredit tail-aliasing when unaliased 8192 fits autoChunkReqNeed" {
    if (comptime !@hasField(arch_registry.Tag, "dsv41")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_cfg = @import("dsv41/dsv41_config.zig").release_config;
    const dsv_cfg = try std.fmt.allocPrint(
        a,
        "{{\"expert_quant\":{{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}}," ++
            "\"trunk_quant\":{{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}},{s}",
        .{base_cfg[1..]},
    );
    defer a.free(dsv_cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dsv_cfg });

    // Synthetic streamed DSv4.1 STQ pack (40 MoE layers, k=2.5 pair1 trellis tiles) + 5 GiB trunk.
    const dsv_c = try @import("dsv41/dsv41_config.zig").parseText(base_cfg);
    const trunk_bytes: u64 = 5 * GiB;
    const packed_n: u64 = 40; // k = 2.5 bpw (40 u16s per 16x16 tile)
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    var idx: std.Io.Writer.Allocating = .init(a);
    defer idx.deinit();
    var off: u64 = 0;
    try hdr.writer.writeAll("{");
    try idx.writer.writeAll("{\"weight_map\":{");
    try hdr.writer.print("\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[1024,{d}],\"data_offsets\":[{d},{d}]}}", .{ trunk_bytes / 2 / 1024, off, off + trunk_bytes });
    try idx.writer.writeAll("\"model.embed_tokens.weight\":\"model-00001-of-00001.safetensors\"");
    off += trunk_bytes;
    for (0..dsv_c.layers) |layer| {
        for ([_]struct { name: []const u8, in_d: u64, out_d: u64 }{
            .{ .name = "gate_proj", .in_d = dsv_c.dim, .out_d = dsv_c.moe_inter },
            .{ .name = "up_proj", .in_d = dsv_c.dim, .out_d = dsv_c.moe_inter },
            .{ .name = "down_proj", .in_d = dsv_c.moe_inter, .out_d = dsv_c.dim },
        }) |p| {
            const t_bytes = @as(u64, dsv_c.experts) * (p.in_d / 16) * (p.out_d / 16) * packed_n * 2;
            const suh_bytes = @as(u64, dsv_c.experts) * p.in_d * 2;
            const svh_bytes = @as(u64, dsv_c.experts) * p.out_d * 2;
            try hdr.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[{d},{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, dsv_c.experts, p.in_d / 16, p.out_d / 16, packed_n, off, off + t_bytes });
            try idx.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.trellis\":\"model-00001-of-00001.safetensors\"", .{ layer, p.name });
            off += t_bytes;
            try hdr.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, dsv_c.experts, p.in_d, off, off + suh_bytes });
            try idx.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.suh\":\"model-00001-of-00001.safetensors\"", .{ layer, p.name });
            off += suh_bytes;
            try hdr.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, dsv_c.experts, p.out_d, off, off + svh_bytes });
            try idx.writer.print(",\"model.layers.{d}.mlp.switch_mlp.{s}.svh\":\"model-00001-of-00001.safetensors\"", .{ layer, p.name });
            off += svh_bytes;
        }
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");
    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // Reference roomy ceiling so unaliased 8192 fits 2 * 1,000,000 tokens cleanly.
    const m_roomy = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, 110 * GiB, 110 * GiB);
    var r_ref = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 60 * GiB,
        .prefill_chunk_min = 8192,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_roomy);
    defer r_ref.deinit(a);
    try testing.expect(r_ref.fits);
    try testing.expect(!r_ref.resident_experts);
    try testing.expectEqual(@as(u32, 8192), r_ref.admitted_chunk_rows);
    try testing.expectEqual(@as(u32, 1_000_000), r_ref.effective_context_tokens);

    // Boundary ceiling: holds unaliased 8192 + 1 * t(1,000,000) (+64 MiB), which satisfies live `autoChunkReqNeed`
    // (`max(t(1_000_000), 2 * t(65_536))`), while NOT holding `2 * t(1,000,000)`. Offline `memory-bill` must
    // keep the UNALIASED 8192 arena (matching `r_ref.arena_total_bytes`) rather than claiming tail-alias credit.
    const one_full = r_ref.kv_per_request_bytes;
    const mid_ceil = r_ref.model_bill_bytes +| one_full +| (64 * MiB);
    try testing.expect(mid_ceil < r_ref.model_bill_bytes +| (2 * one_full));
    const m_mid = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, mid_ceil, null);
    var r_mid = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 60 * GiB,
        .prefill_chunk_min = 8192,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_mid);
    defer r_mid.deinit(a);
    try testing.expect(r_mid.fits);
    try testing.expectEqual(@as(u32, 8192), r_mid.admitted_chunk_rows);
    try testing.expectEqual(r_ref.arena_total_bytes, r_mid.arena_total_bytes);
    try testing.expect(r_mid.effective_context_tokens < 1_000_000);
    try testing.expect(r_mid.total_need_bytes <= r_mid.effective_budget_bytes);

    // Stepping below `unaliased_8192 + one_full` engages tail-aliasing credit cleanly at `--prefill-chunk-min 8192`.
    const low_ceil = r_ref.model_bill_bytes +| one_full -| (128 * MiB);
    const m_low = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, low_ceil, null);
    var r_low = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 60 * GiB,
        .prefill_chunk_min = 8192,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_low);
    defer r_low.deinit(a);
    try testing.expect(r_low.fits);
    try testing.expectEqual(@as(u32, 8192), r_low.admitted_chunk_rows);
    try testing.expect(r_low.arena_total_bytes < r_ref.arena_total_bytes);

    // Tight boundary at `model_bill + 2 * (fixed + points)`: 1 slot fits tokens (`fallback_auto > 0`) while
    // 2 concurrent slots leave 0 tokens (`target_ctx == 0`) with `total_need_bytes <= effective_budget_bytes`.
    // Only the `target_ctx == 0` guard refuses admission (`fits == false`, `effective_context_tokens == 0`).
    var r_min_ref = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 60 * GiB,
        .prefill_chunk_max = 512,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_roomy);
    defer r_min_ref.deinit(a);
    const single_slot_base = r_min_ref.request_fixed_bytes +| r_min_ref.request_points_bytes;
    const tight_ceil = r_min_ref.model_bill_bytes +| (2 * single_slot_base);
    const m_tight_c2 = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, tight_ceil, null);
    var r_tight_c2 = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .ssd_budget_bytes = 60 * GiB,
        .prefill_chunk_max = 512,
        .max_concurrent = 2,
        .vision_flag = false,
        .mtp_flag = false,
    }, m_tight_c2);
    defer r_tight_c2.deinit(a);
    try testing.expect(!r_tight_c2.fits);
    try testing.expectEqual(@as(u32, 0), r_tight_c2.effective_context_tokens);
    try testing.expect(r_tight_c2.total_need_bytes <= r_tight_c2.effective_budget_bytes);
    try testing.expect(r_tight_c2.refusal_reason != null);
}

test "issue #483: memory_bill parseArgs handles --loop before or after pack with trailing flags" {
    const parseArgs = @import("memory_bill.zig").parseArgs;
    // 1. `--loop <pack> --json` must NOT swallow `<pack>` into `opts.loop.dir`.
    {
        const r = parseArgs(&.{ "--loop", "/models/pack", "--json" });
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("/models/pack", r.ok.pack);
        try testing.expect(r.ok.loop.enabled);
        try testing.expect(r.ok.loop.dir == null);
        try testing.expect(r.ok.json);
    }
    // 2. `--loop <pack> --memory-budget-gb 24` keeps `<pack>` as pack (not loop dir).
    {
        const r = parseArgs(&.{ "--loop", "/models/pack", "--memory-budget-gb", "24" });
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("/models/pack", r.ok.pack);
        try testing.expect(r.ok.loop.enabled);
        try testing.expect(r.ok.loop.dir == null);
        try testing.expectEqual(@as(u32, 240), r.ok.memory_budget_tenths);
    }
    // 3. `--loop <adapter> <pack>` and `--loop <adapter> --json <pack>` bind both adapter and pack.
    {
        const r1 = parseArgs(&.{ "--loop", "/loops/v4", "/models/pack" });
        try testing.expect(r1 == .ok);
        try testing.expectEqualStrings("/models/pack", r1.ok.pack);
        try testing.expect(r1.ok.loop.enabled);
        try testing.expectEqualStrings("/loops/v4", r1.ok.loop.dir.?);

        const r2 = parseArgs(&.{ "--loop", "/loops/v4", "--json", "/models/pack" });
        try testing.expect(r2 == .ok);
        try testing.expectEqualStrings("/models/pack", r2.ok.pack);
        try testing.expect(r2.ok.loop.enabled);
        try testing.expectEqualStrings("/loops/v4", r2.ok.loop.dir.?);
        try testing.expect(r2.ok.json);
    }
    // 4. `<pack> --loop` and `<pack> --loop <adapter>` both parse cleanly.
    {
        const r1 = parseArgs(&.{ "/models/pack", "--loop" });
        try testing.expect(r1 == .ok);
        try testing.expectEqualStrings("/models/pack", r1.ok.pack);
        try testing.expect(r1.ok.loop.enabled);
        try testing.expect(r1.ok.loop.dir == null);

        const r2 = parseArgs(&.{ "/models/pack", "--loop", "/loops/v4" });
        try testing.expect(r2 == .ok);
        try testing.expectEqualStrings("/models/pack", r2.ok.pack);
        try testing.expect(r2.ok.loop.enabled);
        try testing.expectEqualStrings("/loops/v4", r2.ok.loop.dir.?);
    }
    // 5. `--loop off <pack>` and `--loop-depth 3 <pack>`.
    {
        const r_off = parseArgs(&.{ "--loop", "off", "/models/pack" });
        try testing.expect(r_off == .ok);
        try testing.expectEqualStrings("/models/pack", r_off.ok.pack);
        try testing.expect(r_off.ok.loop.no_loop);
        try testing.expect(!r_off.ok.loop.enabled);

        const r_d3 = parseArgs(&.{ "--loop", "/models/pack", "--loop-depth", "3" });
        try testing.expect(r_d3 == .ok);
        try testing.expectEqualStrings("/models/pack", r_d3.ok.pack);
        try testing.expect(r_d3.ok.loop.enabled);
        try testing.expect(r_d3.ok.loop.dir == null);
        try testing.expectEqual(@as(?u32, 3), r_d3.ok.loop.depth);
    }
}

test "memory-bill: explicit --memory-budget-gb gates host-resident table cache extra bytes identically to runtime" {
    if (comptime !@hasField(arch_registry.Tag, "hy4flash")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json = @import("hy4flash/hy4_config.zig").release_config;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const trunk_bytes: u64 = 16 * MiB;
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
    try writeSparseSafetensors(io, tmp.dir, "model-00001-of-00001.safetensors", hdr.written(), off);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const m_256 = MachineProfile.fromSynthetic("applegpu_g17s", 256 * GiB, 240 * GiB, 240 * GiB);
    const m_128 = MachineProfile.fromSynthetic("applegpu_g17s", 128 * GiB, 121 * GiB, 121 * GiB);

    const owners = 4 * @sizeOf(@import("engram_store.zig").RowCache);
    // Auto bills four 1M caches including their doorkeepers.
    var r_256_def = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .mtp_flag = false }, m_256);
    defer r_256_def.deinit(a);
    try testing.expectEqual(@as(u64, 802 * MiB) + owners, r_256_def.weights_extra_bytes);

    const forced = memory_bill.parseArgs(&.{ dir_path, "--engram-cache-rows", "8M", "--no-vision", "--no-mtp" }).ok;
    var r_forced = try compute(a, io, dir_path, forced, m_256);
    defer r_forced.deinit(a);
    try testing.expectEqual(@as(u64, 6416 * MiB) + owners, r_forced.weights_extra_bytes);

    // 256 GiB with --memory-budget-gb 32 -> tight budget disables RowCache (0 B, matching runtime).
    var r_256_32 = try compute(a, io, dir_path, .{ .pack = dir_path, .memory_budget_tenths = 320, .vision_flag = false, .mtp_flag = false }, m_256);
    defer r_256_32.deinit(a);
    try testing.expectEqual(@as(u64, 0), r_256_32.weights_extra_bytes);

    var r_128_def = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false, .mtp_flag = false }, m_128);
    defer r_128_def.deinit(a);
    try testing.expectEqual(@as(u64, 802 * MiB) + owners, r_128_def.weights_extra_bytes);

    var r_128_108 = try compute(a, io, dir_path, .{ .pack = dir_path, .memory_budget_tenths = 1080, .vision_flag = false, .mtp_flag = false }, m_128);
    defer r_128_108.deinit(a);
    try testing.expectEqual(@as(u64, 802 * MiB) + owners, r_128_108.weights_extra_bytes);
}

test "memory_bill: dual --memory-budget-gb + --weight-budget-gb parse, validate W <= M, and reject duplicate weight flags" {
    const dual = memory_bill.parseArgs(&.{ "/pack", "--memory-budget-gb", "53", "--weight-budget-gb", "42" });
    try testing.expect(dual == .ok);
    try testing.expectEqual(@as(u32, 530), dual.ok.memory_budget_tenths);
    try testing.expectEqual(@as(u32, 420), dual.ok.weight_budget_tenths);

    const alias = memory_bill.parseArgs(&.{ "/pack", "--memory-budget-gb", "53", "--ssd-budget-gb", "42" });
    try testing.expect(alias == .ok);
    try testing.expectEqual(@as(u32, 530), alias.ok.memory_budget_tenths);
    try testing.expectEqual(@as(u64, 42) * GiB, alias.ok.ssd_budget_bytes);

    const dup = memory_bill.parseArgs(&.{ "/pack", "--weight-budget-gb", "42", "--ssd-budget-gb", "42" });
    try testing.expect(dup == .err);
    try testing.expectEqual(memory_bill.ParseError.ConflictingFlags, dup.err.code);

    const over = memory_bill.parseArgs(&.{ "/pack", "--memory-budget-gb", "48", "--weight-budget-gb", "50" });
    try testing.expect(over == .err);
    try testing.expectEqual(memory_bill.ParseError.ConflictingFlags, over.err.code);

    const over_alias = memory_bill.parseArgs(&.{ "/pack", "--memory-budget-gb", "48", "--ssd-budget-gb", "50" });
    try testing.expect(over_alias == .err);
    try testing.expectEqual(memory_bill.ParseError.ConflictingFlags, over_alias.err.code);
}
