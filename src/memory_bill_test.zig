//! Architecture-geometry host-tier unit tests for `src/memory_bill.zig`.
//! Kept separate from `src/memory_bill.zig` so the production dry-load module carries zero
//! concrete architecture names or `src/<arch>/*` imports (`memory-bill-arch-seam` lint).
//! Test names stay generic (no arch-specific names) per `scripts/lint/arch_test_scope.zig`.
const std = @import("std");
const memory_bill = @import("memory_bill.zig");
const model_parse = @import("model_parse.zig");
const bills_machine = @import("billing/machine.zig");
const arch_registry = @import("arch/registry.zig");
const arch_memory_bill = @import("arch/memory_bill.zig");
const expert_plan = @import("expert_plan.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const pool_class = @import("tensor/pool_class.zig");
const server_state = @import("runtime_state.zig");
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
            "\"model.visual.patch_embed.proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}" ++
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
        \\    "model.visual.patch_embed.proj.weight": "model-00001-of-00001.safetensors"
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
        const QwenBillOpts = arch_registry.Mod(.qwen4).memory_bill.OptionState;
        const qwen_idx = @backingInt(arch_registry.Tag.qwen4);
        const ok16 = memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "16" }).ok;
        try testing.expectEqual(@as(?bool, false), ok16.arch.per_arch[qwen_idx].get(QwenBillOpts).?.gdn_f32);

        const ok32 = memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "32" }).ok;
        try testing.expectEqual(@as(?bool, true), ok32.arch.per_arch[qwen_idx].get(QwenBillOpts).?.gdn_f32);

        try testing.expectEqual(error.MissingValue, memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn" }).err.code);
        try testing.expectEqual(error.BadValue, memory_bill.parseArgs(&.{ "/tmp/pack", "--qwen-gdn", "8" }).err.code);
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

    // 5. Qwen4 --lora <dir>: valid adapter bills resident LoRA weight bytes; missing/invalid --lora fails closed (!fits).
    var lora_sub = try tmp.dir.createDirPathOpen(io, "valid_lora", .{});
    defer lora_sub.close(io);
    const lora_hdr =
        "{" ++
        "\"blocks.0.mlp.gate.lora_a\":{\"dtype\":\"BF16\",\"shape\":[128,8],\"data_offsets\":[0,2048]}," ++
        "\"blocks.0.mlp.gate.lora_b\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[2048,2112]}" ++
        "}";
    try writeSyntheticSafetensors(a, io, lora_sub, "adapter.safetensors", lora_hdr, 2112);
    const sf_raw = try lora_sub.readFileAlloc(io, "adapter.safetensors", a, .limited(64 * 1024));
    defer a.free(sf_raw);
    var sf_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sf_raw, &sf_digest, .{});
    const sf_hex = std.fmt.bytesToHex(sf_digest, .lower);
    const lora_cfg_json = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"sushi-qwen4-lora-v1\",\"rank\":8,\"scale\":2.0,\"weight_dtype\":\"bfloat16\",\"adapter_sha256\":\"{s}\"}}",
        .{&sf_hex},
    );
    defer a.free(lora_cfg_json);
    try lora_sub.writeFile(io, .{ .sub_path = "adapter_config.json", .data = lora_cfg_json });
    const lora_dir_path = try std.fmt.allocPrint(a, "{s}/valid_lora", .{dir_path});
    defer a.free(lora_dir_path);

    var r_stock = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_stock.deinit(a);
    try testing.expect(r_stock.fits);

    var r_lora = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .lora = .{ .dir = lora_dir_path },
    }, m_ultra);
    defer r_lora.deinit(a);
    try testing.expect(r_lora.fits);
    try testing.expectEqual(r_stock.weights_extra_bytes + 2112, r_lora.weights_extra_bytes);
    try testing.expectEqual(r_stock.weights_resident_total_bytes + 2112, r_lora.weights_resident_total_bytes);
    try testing.expect(r_lora.wide_arena_bytes >= r_stock.wide_arena_bytes);
    try testing.expect(r_lora.model_bill_bytes >= r_stock.model_bill_bytes + 2112);
    try testing.expect(r_lora.total_need_bytes >= r_stock.total_need_bytes + 2112);

    const missing_lora_path = try std.fmt.allocPrint(a, "{s}/missing_lora", .{dir_path});
    defer a.free(missing_lora_path);
    var r_bad_lora = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .lora = .{ .dir = missing_lora_path },
    }, m_ultra);
    defer r_bad_lora.deinit(a);
    try testing.expect(!r_bad_lora.fits);
    try testing.expect(r_bad_lora.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_bad_lora.refusal_reason.?, "cannot load --lora") != null);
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
            "\"model.visual.patch_embed.proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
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
        \\"model.visual.patch_embed.proj.weight":"model-00002-of-00002.safetensors",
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

test "memory-bill: --max-concurrent resolves via server_state flag, scales host restore points, and restores globals" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const saved_flag = server_state.shared().max_concurrent_flag;
    defer server_state.shared().max_concurrent_flag = saved_flag;
    server_state.shared().max_concurrent_flag = 1;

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
    try testing.expectEqual(@as(?u32, 1), server_state.shared().max_concurrent_flag);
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

    const saved_disk = server_state.shared().prefix_cache_disk_flag;
    const saved_mem = server_state.shared().prefix_cache_mem_flag;
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk;
        server_state.shared().prefix_cache_mem_flag = saved_mem;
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

    try testing.expectEqual(saved_disk, server_state.shared().prefix_cache_disk_flag);
    try testing.expectEqual(saved_mem, server_state.shared().prefix_cache_mem_flag);
}

test "memory-bill: ambient serverDiskCacheGb and serverRamCacheTenths do not leak into dry-load compute and are restored" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const m_ultra = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_mem_flag = server_state.shared().prefix_cache_mem_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    const saved_srv_mem = server_state.serverRamCacheTenths();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.shared().prefix_cache_mem_flag = saved_mem_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
        server_state.setServerRamCacheTenths(saved_srv_mem);
    }

    // Baselines with clean server globals.
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.shared().prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);
    var r_clean = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_clean.deinit(a);
    try testing.expect(r_clean.host_restore_points_bytes > 0);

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
    var r_ram_dirty = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_ultra);
    defer r_ram_dirty.deinit(a);
    try testing.expectEqual(r_clean.fits, r_ram_dirty.fits);
    try testing.expectEqual(r_clean.effective_context_tokens, r_ram_dirty.effective_context_tokens);
    try testing.expectEqual(r_clean.max_fitting_context_tokens, r_ram_dirty.max_fitting_context_tokens);
    try testing.expectEqual(r_clean.model_bill_bytes, r_ram_dirty.model_bill_bytes);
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

test "memory-bill: static-bill model with serve_defaults.context below window defaults to serve_defaults, admits explicit --ctx-size up to window, and refuses past window" {
    if (comptime !@hasField(arch_registry.Tag, "dsv41")) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Release DeepSeek-V4.1 STQ geometry: max_position_embeddings = 1,048,576, serve_defaults.context = 1,000,000.
    // Inline fixture JSON so `memory_bill_test.zig` stays arch-drop isolated (zero `src/dsv41/` imports).
    const base_cfg =
        \\{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
        \\ "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": 129264,
        \\ "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        \\ "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 129280, "hidden_size": 5120,
        \\  "moe_intermediate_size": 2304, "num_hidden_layers": 40, "num_attention_heads": 64,
        \\  "num_key_value_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 1280,
        \\  "o_lora_rank": 1024, "o_groups": 8, "hidden_act": "silu", "swiglu_limit": 10.0,
        \\  "rms_norm_eps": 1e-20, "attention_bias": false, "tie_word_embeddings": false,
        \\  "max_position_embeddings": 1048576, "rope_theta": 10000,
        \\  "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536},
        \\  "n_routed_experts": 384, "n_shared_experts": 1, "num_experts_per_tok": 6,
        \\  "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": true,
        \\  "routed_scaling_factor": 1.5, "sliding_window": 128,
        \\  "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        \\  "compress_rope_theta": 160000, "kv_source_layer_ids": [2, 8, 14, 20],
        \\  "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36], "index_n_heads": 32, "index_head_dim": 128,
        \\  "index_topk": 512, "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8,
        \\  "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06, "engram_layer_ids": [1, 14],
        \\  "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4, "engram_vocab_size": 16000000,
        \\  "engram_n_heads": 8, "engram_head_dim": 256, "engram_pad_token_id": 2, "engram_compressed_vocab_size": 99092,
        \\  "num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_noise_token_id": 128799,
        \\  "dspark_target_layer_ids": [37, 38, 39], "dspark_markov_rank": 256, "dspark_n_routed_experts": 128,
        \\  "dspark_num_experts_per_tok": 3},
        \\ "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 32, "hidden_size": 1024,
        \\  "num_attention_heads": 16, "intermediate_size": 2816, "patch_size": 14, "rope_theta": 10000, "downsample_ratio": 3,
        \\  "max_image_tokens": 1024, "min_pixels": 295936, "max_wh_ratio": null}}
    ;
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

    // 7. Simulated >= 256 GiB host keeps 8k default prefill chunk and bills Auto Engram 4M + resident scales
    //    (+delta over < 256 GiB 1M + disk scales), while explicit --engram-cache-rows 1M --engram-resident-scales off
    //    returns to the 1M + disk resident bill.
    const m_256 = MachineProfile.fromSynthetic("applegpu_g17s", 256 * GiB, 224 * GiB, 224 * GiB);
    var r_256 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = false }, m_256);
    defer r_256.deinit(a);
    try testing.expect(r_256.fits);
    try testing.expectEqual(@as(u32, 8192), r_256.admitted_chunk_rows);
    const engram_store = @import("engram_store_types.zig");
    const eng_geo: engram_store.Geometry = .{ .n = 2, .rows = .{ 384_006_168, 384_016_682, 0, 0 }, .head_dim = 256 };
    const low_engram = engram_store.hostPlanForTotalMem(eng_geo, 128 * GiB, .{}).totalBytes();
    const high_engram = engram_store.hostPlanForTotalMem(eng_geo, 256 * GiB, .{}).totalBytes();
    try testing.expectEqual(low_engram, r_def.weights_extra_bytes);
    try testing.expectEqual(high_engram, r_256.weights_extra_bytes);
    try testing.expectEqual(r_def.weights_resident_total_bytes + (high_engram - low_engram), r_256.weights_resident_total_bytes);

    var r_256_off = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .vision_flag = false,
        .table_cache = .{ .rows = .@"1M", .scales = .off },
    }, m_256);
    defer r_256_off.deinit(a);
    try testing.expect(r_256_off.fits);
    try testing.expectEqual(low_engram, r_256_off.weights_extra_bytes);
    try testing.expectEqual(r_def.weights_resident_total_bytes, r_256_off.weights_resident_total_bytes);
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

test "splithunt_slice2: S1-1 buildHost preserves pure-CPU StateVTable, OfflineVTable, and SchedVTable hooks" {
    const model_mod = @import("model.zig");
    const arch_meta = @import("arch/meta.zig");
    const arch_vtable = @import("arch/vtable.zig");
    const arch_handle = @import("arch/handle.zig");
    const arch_offline = @import("arch/offline.zig");
    const trunk_types = @import("trunk_types.zig");

    if (comptime @hasField(arch_meta.Tag, "mistral5")) {
        const m5_cfg: model_mod.ModelConfig = .{ .model_type = "mistral5" };
        try testing.expectEqual(@as(?usize, 8), arch_handle.verifyRowsMax(&m5_cfg));
        try testing.expect(arch_handle.keepsRequest(.mistral5));
        const st = arch_vtable.get(.mistral5).state;
        const sr_ops = st.slot_request orelse return error.TestUnexpectedResult;
        try testing.expect(sr_ops.init_request != null);
    }
    if (comptime @hasField(arch_meta.Tag, "dsv41")) {
        const dsv_cfg: model_mod.ModelConfig = .{ .model_type = "deepseek_v41" };
        try testing.expect(arch_handle.keepsRequest(.dsv41));
        const st = arch_vtable.get(.dsv41).state;
        const sr_ops = st.slot_request orelse return error.TestUnexpectedResult;
        const init_req = sr_ops.init_request orelse return error.TestUnexpectedResult;
        try testing.expect(sr_ops.request_ablated != null);
        try testing.expect(sr_ops.stamp_request != null);

        // OOM on SlotRequest.createHost must not leak; success path round-trips ctx_for_slot/request_of_ctx/ablation.
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        try expectError(error.OutOfMemory, init_req(failing.allocator(), &dsv_cfg).unwrap());

        var sr = (try init_req(testing.allocator, &dsv_cfg).unwrap()) orelse return error.TestUnexpectedResult;
        defer sr.deinit();
        try testing.expectEqual(@as(u64, 0), sr.residentBytes());
        var fwd_ctx: trunk_types.ForwardCtx = undefined;
        fwd_ctx.arch_ctx = arch_handle.ctxForSlot(&sr);
        const req_ref = arch_handle.requestOf(&fwd_ctx) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(arch_meta.Tag.dsv41, req_ref.arch());
        try testing.expectEqual(@as(usize, 0), req_ref.position());
        try testing.expect(!sr_ops.request_ablated.?(sr.ptr));
        sr_ops.stamp_request.?(sr.ptr, .{ .direction = &.{1.0}, .strength = 0.5, .profile_idx = 0, .hash = 1 }, @splat(0xab));
        try testing.expect(sr_ops.request_ablated.?(sr.ptr));

        const cancel_cp = arch_vtable.get(.dsv41).sched.cancelled_needs_checkpoints orelse return error.TestUnexpectedResult;
        try testing.expect(cancel_cp());
    }
    if (comptime @hasField(arch_meta.Tag, "qwen4")) {
        const q4_cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .hidden_size = 2560, .hc_count = 4 };
        try testing.expectEqual(@as(usize, 10240), arch_offline.hiddenCaptureWidth(&q4_cfg));
        const naming = arch_offline.imatrixNaming("qwen4_exp") orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("model.language_model.layers.", naming.layer_prefix);

        const pos = [_]i32{ 0, 1, 2, 0, 1, 2, 0, 1, 2 };
        var ctx: arch_handle.Ctx = .{};
        arch_handle.setMrope(&q4_cfg, &ctx, &pos, 3, -4);
        const mpos = arch_handle.mropeOf(&ctx) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 3), mpos.total);
        try testing.expectEqual(@as(i32, -4), mpos.delta);
        arch_handle.setVerifyRows(&q4_cfg, &ctx, true);
        arch_handle.setLayerCapture(&q4_cfg, &ctx, null, true);
    }
}

test "splithunt_slice2: S1-4 vtable_builder.validateContracts does not gate Cooler checks on removed Mod.cooler decl" {
    const src = @embedFile("arch/vtable_builder.zig");
    try testing.expect(std.mem.indexOf(u8, src, "@hasDecl(Mod, \"cooler\")") == null);
    try testing.expect(std.mem.indexOf(u8, src, "@hasDecl(Mod, \"cooler_contract\")") != null);
    try testing.expect(std.mem.indexOf(u8, src, "@hasDecl(Mod.sched, \"coolerRows\")") != null);
}

test "splithunt_slice2: S1-5 arch cross-unit callback fields in sched_types, kv_offload, and handles use callconv(.c)" {
    const sched_types = @import("arch/sched_types.zig");
    const arch_kv = @import("arch/kv_offload.zig");
    const arch_handles = @import("arch/handles.zig");
    const arch_meta = @import("arch/meta.zig");
    const generate = @import("generate.zig");

    const Check = struct {
        fn isCabiValue(comptime T: type) bool {
            if (T == std.mem.Allocator) return false;
            return switch (@typeInfo(T)) {
                .error_set, .error_union => false,
                .pointer => |p| p.size != .slice,
                .optional => |o| @typeInfo(o.child) == .pointer and @typeInfo(o.child).pointer.size != .slice,
                else => true,
            };
        }

        fn isCabiFnPtr(comptime T: type) bool {
            const inner = switch (@typeInfo(T)) {
                .optional => |o| o.child,
                else => T,
            };
            const p = @typeInfo(inner);
            if (p != .pointer) return true;
            const c = @typeInfo(p.pointer.child);
            if (c != .@"fn") return true;
            if (!c.@"fn".attrs.@"callconv".eql(.c)) return false;
            if (c.@"fn".return_type) |rt| {
                if (!isCabiValue(rt)) return false;
            }
            inline for (c.@"fn".param_types) |pt_opt| {
                if (pt_opt) |pt| {
                    if (!isCabiValue(pt)) return false;
                }
            }
            return true;
        }

        fn checkStruct(comptime S: type) usize {
            var bad: usize = 0;
            inline for (@typeInfo(S).@"struct".field_types) |ftype| {
                if (!isCabiFnPtr(ftype)) bad += 1;
            }
            return bad;
        }
    };

    var violations: usize = 0;
    violations += Check.checkStruct(sched_types.BatchCtx);
    violations += Check.checkStruct(sched_types.LoadedView);
    violations += Check.checkStruct(sched_types.SlotView);
    violations += Check.checkStruct(arch_kv.KvpPinGuard);
    violations += Check.checkStruct(arch_handles.RequestRef);
    violations += Check.checkStruct(arch_handles.SlotRequest);
    violations += Check.checkStruct(arch_handles.PrefixCacheState);

    try testing.expectEqual(@as(usize, 0), violations);

    // Runtime C-ABI callback round-trip for SlotView.setFusedSample, LoadedView.syncParked, and BatchCtx.publishSpeculativeBlock.
    var synced: usize = 0;
    var fused: ?i32 = -1;
    var pub_sum: u64 = 0;
    var pub_len: usize = 0;
    const Callbacks = struct {
        fn sync(raw: *anyopaque) callconv(.c) void {
            const p: *usize = @ptrCast(@alignCast(raw));
            p.* += 1;
        }
        fn setFused(raw: *anyopaque, has: bool, tok: i32) callconv(.c) void {
            const p: *?i32 = @ptrCast(@alignCast(raw));
            p.* = if (has) tok else null;
        }
        fn publish(sch_raw: *anyopaque, slot_raw: *anyopaque, _: *generate.Generator, ptr: [*]const u32, len: usize) callconv(.c) void {
            const sum_p: *u64 = @ptrCast(@alignCast(sch_raw));
            const len_p: *usize = @ptrCast(@alignCast(slot_raw));
            len_p.* = len;
            for (ptr[0..len]) |t| sum_p.* += t;
        }
    };
    const lv: sched_types.LoadedView = .{ .raw = @ptrCast(&synced), .sync_parked_fn = Callbacks.sync };
    lv.syncParked();
    try testing.expectEqual(@as(usize, 1), synced);

    var sv: sched_types.SlotView = undefined;
    sv.raw = @ptrCast(&fused);
    sv.set_fused_sample_fn = Callbacks.setFused;
    sv.setFusedSample(42);
    try testing.expectEqual(@as(?i32, 42), fused);
    sv.setFusedSample(null);
    try testing.expectEqual(@as(?i32, null), fused);

    sv.raw = @ptrCast(&pub_len);
    const bc: sched_types.BatchCtx = .{ .io = testing.io, .sch_raw = @ptrCast(&pub_sum), .publish_spec_block_fn = Callbacks.publish };
    var dummy_gen: generate.Generator = undefined;
    bc.publishSpeculativeBlock(&sv, &dummy_gen, &.{ 7, 11, 13 });
    try testing.expectEqual(@as(usize, 3), pub_len);
    try testing.expectEqual(@as(u64, 31), pub_sum);

    // SlotRequest / RequestRef / PrefixCacheState round-trip.
    const tags = comptime std.meta.tags(arch_meta.Tag);
    if (comptime tags.len > 0) {
        const DummyReq = struct {
            offset: usize = 19,
            resets: usize = 0,
            pub fn deinit(_: *@This()) void {}
            pub fn reset(self: *@This()) void {
                self.resets += 1;
            }
            pub fn residentBytes(_: *const @This()) u64 {
                return 4096;
            }
        };
        var sr = try arch_handles.SlotRequest.create(tags[0], testing.allocator, DummyReq{});
        defer sr.deinit();
        try testing.expectEqual(@as(usize, 19), sr.ref().position());
        try testing.expectEqual(@as(u64, 4096), sr.residentBytes());
        sr.reset();
        try testing.expectEqual(@as(usize, 1), sr.as(tags[0], DummyReq).?.resets);
    }
}

test "splithunt_slice2: S2-1a kv_cache_io and prefix_cache cross-unit callbacks use callconv(.c) and CResult" {
    const err_name = @import("err_name.zig");
    const kv_call = @import("kv_cache_io_call.zig");
    const kv_disk_client = @import("kv_disk_client.zig");
    const kv_disk_restore = @import("kv_disk_restore.zig");
    const kv_disk_types = @import("kv_disk_types.zig");
    const pc_types = @import("prefix_cache_types.zig");
    const safetensors = @import("safetensors.zig");

    comptime kv_disk_client.assertIdenticalLayout(kv_call.PointSink, kv_disk_restore.PointSink);

    const Check = struct {
        fn isCabiValue(comptime T: type) bool {
            if (T == std.mem.Allocator) return false;
            return switch (@typeInfo(T)) {
                .error_set, .error_union => false,
                .pointer => |p| p.size != .slice,
                .optional => |o| @typeInfo(o.child) == .pointer and @typeInfo(o.child).pointer.size != .slice,
                else => true,
            };
        }

        fn isCabiFnPtr(comptime T: type) bool {
            const inner = switch (@typeInfo(T)) {
                .optional => |o| o.child,
                else => T,
            };
            const p = @typeInfo(inner);
            if (p != .pointer) return true;
            const c = @typeInfo(p.pointer.child);
            if (c != .@"fn") return true;
            if (!c.@"fn".attrs.@"callconv".eql(.c)) return false;
            inline for (c.@"fn".param_types) |pt_opt| {
                if (pt_opt) |pt| {
                    if (!isCabiValue(pt)) return false;
                }
            }
            return true;
        }

        fn hasValidCabiReturn(comptime T: type) bool {
            const inner = switch (@typeInfo(T)) {
                .optional => |o| o.child,
                else => T,
            };
            const p = @typeInfo(inner);
            if (p != .pointer) return true;
            const c = @typeInfo(p.pointer.child);
            if (c != .@"fn") return true;
            const rt = c.@"fn".return_type orelse return false;
            return rt == err_name.CResult or rt == bool;
        }

        fn checkStruct(comptime S: type) usize {
            var bad: usize = 0;
            inline for (@typeInfo(S).@"struct".field_types) |ftype| {
                if (!isCabiFnPtr(ftype)) bad += 1;
                if (!hasValidCabiReturn(ftype)) bad += 1;
            }
            return bad;
        }
    };

    var violations: usize = 0;
    violations += Check.checkStruct(kv_call.PointSink);
    violations += Check.checkStruct(kv_disk_restore.PointSink);
    violations += Check.checkStruct(kv_call.AbiSpeller);
    violations += Check.checkStruct(pc_types.PendingRestore);
    violations += Check.checkStruct(kv_disk_types.MediaLimits.Rule);

    try testing.expectEqual(@as(usize, 0), violations);

    // Runtime round-trips for PointSink, PendingRestore, and MediaLimits.Rule.
    var buf = [_]u8{ 1, 2, 3, 4 };
    const SinkCtx = struct {
        slice: []u8,
        meta_layers: usize = 0,
        fn dest(ctx: *anyopaque, li: usize, field: u8, _: usize, _: *const safetensors.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) err_name.CResult {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (li == 99) return .fail(error.DiskCacheCorruptSsm);
            if (field == 1) {
                out_ptr.* = null;
                out_len.* = 0;
                return .success();
            }
            out_ptr.* = s.slice.ptr;
            out_len.* = s.slice.len;
            return .success();
        }
        fn onMeta(ctx: *anyopaque, file_layers: usize) callconv(.c) err_name.CResult {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.meta_layers = file_layers;
            return .success();
        }
    };
    var sctx: SinkCtx = .{ .slice = &buf };
    const sink: kv_call.PointSink = .{ .ctx = &sctx, .dest = SinkCtx.dest, .on_meta = SinkCtx.onMeta };
    const named: safetensors.Named = .{ .key = "l0.conv", .dtype = .uint8, .shape = &.{4} };
    try sink.callOnMeta(12);
    try testing.expectEqual(@as(usize, 12), sctx.meta_layers);
    try testing.expectEqual(@as(usize, 4), (try sink.callDest(0, 0, 0, named)).?.len);
    try testing.expectEqual(@as(?[]u8, null), try sink.callDest(0, 1, 0, named));
    try expectError(error.DiskCacheCorruptSsm, sink.callDest(99, 0, 0, named));
    try expectError(error.DiskCacheCorruptSsm, sink.callAuxDest(0, named));

    const PrCtx = struct {
        steps: usize = 0,
        fn step(ctx: *anyopaque, _: u64, more_out: *bool) callconv(.c) err_name.CResult {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.steps += 1;
            if (s.steps == 3) return .fail(error.ReadCorrupt);
            more_out.* = s.steps == 1;
            return .success();
        }
        fn finish(_: *anyopaque, failed: err_name.CResult, out: *pc_types.LookupResult) callconv(.c) bool {
            if (!failed.ok) return false;
            out.* = .{ .matched = 512, .full_match = true };
            return true;
        }
    };
    var pctx: PrCtx = .{};
    const pr: pc_types.PendingRestore = .{ .ctx = &pctx, .step = PrCtx.step, .finish = PrCtx.finish };
    try testing.expect(try pr.callStep(1024));
    try testing.expect(!(try pr.callStep(1024)));
    try expectError(error.ReadCorrupt, pr.callStep(1024));
    try testing.expectEqual(@as(usize, 512), pr.callFinish(null).?.matched);
    try testing.expectEqual(@as(?pc_types.LookupResult, null), pr.callFinish(error.Cancelled));

    const RuleCtx = struct {
        fn limitFor(_: *const anyopaque, _: u64, has_start: bool, start: u32, out: *u32) callconv(.c) bool {
            if (!has_start) return false;
            out.* = start;
            return true;
        }
    };
    var rdummy: u8 = 0;
    const limits: kv_disk_types.MediaLimits = .{ .rule = .{ .ctx = &rdummy, .limitFor = RuleCtx.limitFor } };
    try testing.expectEqual(@as(usize, 0), limits.ceilingFor(1, null));
    try testing.expectEqual(@as(usize, 128), limits.ceilingFor(1, 128));
}

test "splithunt_slice2: S2-4 disk_placement_client, prefix_cache_client, and decode_tick preserve latched EngineFailed names" {
    const err_name = @import("err_name.zig");
    const mlx = @import("tensor.zig");
    const disk_placement_client = @import("disk_placement_client.zig");

    const dp_src = @embedFile("disk_placement_client.zig");
    const pc_src = @embedFile("prefix_cache_client.zig");
    const dt_src = @embedFile("scheduler/decode_tick.zig");

    try testing.expect(std.mem.indexOf(u8, dp_src, "@errorName(") == null);
    try testing.expect(std.mem.indexOf(u8, pc_src, "@errorName(") == null);
    try testing.expect(std.mem.indexOf(u8, dt_src, "@errorName(") == null);

    // Runtime verification: unmapped cross-unit error latched behind `error.EngineFailed` survives
    // `err_name.format`, `mlx.settledErrorName`, and `disk_placement_client.kvOffloadInitError`.
    err_name.clearLast();
    defer err_name.clearLast();
    const unmapped = err_name.toError("CustomCrossUnitDecodeFault");
    try testing.expectEqual(error.EngineFailed, unmapped);
    try testing.expectEqualStrings("CustomCrossUnitDecodeFault", err_name.format(unmapped));
    try testing.expectEqualStrings("CustomCrossUnitDecodeFault", mlx.settledErrorName(unmapped));

    const passthrough = disk_placement_client.kvOffloadInitError("/tmp/nonexistent", unmapped);
    try testing.expectEqual(error.EngineFailed, passthrough);
    try testing.expectEqualStrings("CustomCrossUnitDecodeFault", err_name.format(passthrough));

    try testing.expectEqual(error.KvOffloadDirInvalid, disk_placement_client.kvOffloadInitError("/tmp/nonexistent", error.DirInvalid));
    try testing.expectEqualStrings("NoValidProtocolToken", err_name.format(error.NoValidProtocolToken));
    try testing.expectEqualStrings("OutOfMemory", err_name.format(error.OutOfMemory));
}

test "billing ledger: decide waits on pending media release and Reservation.give releases state and media atomically" {
    const ledger_mod = @import("billing/ledger.zig");

    // 1. Media-only running bytes (state == 0, media > 0) must return .wait when freeing running bytes makes room.
    {
        var l: ledger_mod.Ledger = .{};
        l.setBudget(1000);
        try l.reserve(.weights, 600, null);
        try l.reserve(.media, 300, null);

        const snap = l.snapshot();
        try testing.expectEqual(@as(u64, 0), snap.of(.state));
        try testing.expectEqual(@as(u64, 300), snap.of(.media));
        try testing.expectEqual(ledger_mod.Verdict.admit, ledger_mod.decide(snap, 100));
        try testing.expectEqual(ledger_mod.Verdict.wait, ledger_mod.decide(snap, 400));
        try testing.expectEqual(ledger_mod.Verdict.refuse, ledger_mod.decide(snap, 401));
    }

    // 2. releaseMany clamps underflows, drops live_seen, and updates total atomically.
    {
        var l: ledger_mod.Ledger = .{};
        l.setBudget(2000);
        try l.reserveMany(&.{ .{ .state, 400 }, .{ .media, 250 } }, null);
        l.setLiveSeen(350);
        l.releaseMany(&.{ .{ .state, 500 }, .{ .media, 250 } });
        const snap = l.snapshot();
        try testing.expectEqual(@as(u64, 0), snap.of(.state));
        try testing.expectEqual(@as(u64, 0), snap.of(.media));
        try testing.expectEqual(@as(u64, 0), snap.committed);
        try testing.expectEqual(@as(u64, 0), l.liveSeen());
        try testing.expectEqual(@as(u64, 1), l.releaseUnderflows());
    }

    // 3. Concurrent Reservation.take/give vs snapshot() never exposes a torn state/media pair or false .refuse.
    {
        var l: ledger_mod.Ledger = .{};
        l.setBudget(1000);
        try l.reserve(.weights, 500, null);
        const r: ledger_mod.Reservation = .{ .reach = 200, .media = 250 };

        var done = std.atomic.Value(bool).init(false);
        var torn = std.atomic.Value(u64).init(0);
        var false_refuse = std.atomic.Value(u64).init(0);

        const reader = try std.Thread.spawn(.{}, struct {
            fn run(lp: *const ledger_mod.Ledger, stop: *const std.atomic.Value(bool), torn_cnt: *std.atomic.Value(u64), refuse_cnt: *std.atomic.Value(u64)) void {
                while (!stop.load(.acquire)) {
                    const s = lp.snapshot();
                    const has_state = s.of(.state) != 0;
                    const has_media = s.of(.media) != 0;
                    if (has_state != has_media) _ = torn_cnt.fetchAdd(1, .monotonic);
                    const v = ledger_mod.decide(s, 450);
                    if (v == .refuse) _ = refuse_cnt.fetchAdd(1, .monotonic);
                }
            }
        }.run, .{ &l, &done, &torn, &false_refuse });

        var why: ledger_mod.Refusal = undefined;
        for (0..20_000) |_| {
            try r.take(&l, &why);
            r.give(&l);
        }
        done.store(true, .release);
        reader.join();

        try testing.expectEqual(@as(u64, 0), torn.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), false_refuse.load(.monotonic));
        try testing.expectEqual(@as(u64, 500), l.committed());
    }
}

test "memory-bill: static-ledger compute honors explicit vision_bf16 and BillingEnv under poisoned globals" {
    if (comptime !@hasField(arch_registry.Tag, "qwen4")) return error.SkipZigTest;
    const vision_common = @import("vision_common_types.zig");
    const trunk_mod = @import("trunk.zig");
    const kv_quant = @import("kv_quant.zig");
    const settings_resolve = @import("settings_resolve.zig");
    const status = @import("status.zig");
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, io, tmp.dir);
    // Replace shard + index with a 2D BF16 vision linear matrix (`model.visual.blocks.0.attn.qkv.weight`)
    // plus an MTP tensor so `vision_bf16`, `mtp_flag`, and `mtp_head_kv_quant` all visibly change the bill.
    const trunk_bytes: usize = 16 * MiB;
    const gu_bytes: usize = 4 * 128 * 128 * 2;
    const dn_bytes: usize = 4 * 128 * 64 * 2;
    const vis_patch_bytes: usize = 64 * 1024;
    const vis_2d_bytes: usize = 1024 * 1024 * 2; // 2 MiB BF16 -> ~1 MiB quantized when vision_bf16=false
    const mtp_bytes: usize = 2 * MiB;
    const o0: usize = 0;
    const o1: usize = o0 + trunk_bytes;
    const o2: usize = o1 + gu_bytes;
    const o3: usize = o2 + dn_bytes;
    const o4: usize = o3 + gu_bytes;
    const o5: usize = o4 + dn_bytes;
    const o6: usize = o5 + vis_patch_bytes;
    const o7: usize = o6 + vis_2d_bytes;
    const o8: usize = o7 + mtp_bytes;
    const hdr = try std.fmt.allocPrint(
        a,
        "{{" ++
            "\"model.language_model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.0.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,64],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.language_model.layers.1.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[4,128,64],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.visual.patch_embed.proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.visual.blocks.0.attn.qkv.weight\":{{\"dtype\":\"BF16\",\"shape\":[1024,1024],\"data_offsets\":[{d},{d}]}}," ++
            "\"language_model.mtp.layers.0.fc.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ trunk_bytes / 2, o0, o1, o1, o2, o2, o3, o3, o4, o4, o5, vis_patch_bytes / 2, o5, o6, o6, o7, mtp_bytes / 2, o7, o8 },
    );
    defer a.free(hdr);
    try writeSyntheticSafetensors(a, io, tmp.dir, "model-00001-of-00001.safetensors", hdr, o8);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{
        \\  "weight_map": {
        \\    "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.0.mlp.experts.down_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.1.mlp.experts.gate_up_proj": "model-00001-of-00001.safetensors",
        \\    "model.language_model.layers.1.mlp.experts.down_proj": "model-00001-of-00001.safetensors",
        \\    "model.visual.patch_embed.proj.weight": "model-00001-of-00001.safetensors",
        \\    "model.visual.blocks.0.attn.qkv.weight": "model-00001-of-00001.safetensors",
        \\    "language_model.mtp.layers.0.fc.weight": "model-00001-of-00001.safetensors"
        \\  }
        \\}
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const mac = MachineProfile.fromSynthetic("applegpu_g17d", 128 * GiB, 96 * GiB, 96 * GiB);

    // Explicit vision_bf16 must change resident vision bytes purely via opts (not process globals).
    var clean_q8 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = true, .vision_dynamic_flag = false, .vision_bf16 = false, .mtp_flag = true, .mtp_head_kv_quant = false }, mac);
    defer clean_q8.deinit(a);
    var clean_bf16 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = true, .vision_dynamic_flag = false, .vision_bf16 = true, .mtp_flag = true, .mtp_head_kv_quant = true, .kv_quant_flag = kv_quant.KVQuantConfig.affine(4) }, mac);
    defer clean_bf16.deinit(a);
    try testing.expect(clean_bf16.weights_vision_bytes > clean_q8.weights_vision_bytes);
    try testing.expect(clean_bf16.kv_bytes_per_token < clean_q8.kv_bytes_per_token);

    // Poison process globals opposite to opts and confirm bit-identical results with zero mutation.
    const saved_vbf16 = vision_common.shared().vision_bf16;
    const saved_mtp_kv = trunk_mod.Trunk.mtpHeadKvQuantFlag().*;
    const saved_mtp = server_state.shared().configured_mtp;
    const saved_kv = server_state.shared().configured_kv_quant;
    const saved_ctx = server_state.shared().server_config.max_context_size;
    const saved_cmax = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_cmin = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_margin = bills_machine.billMarginOverride().*;
    const saved_total = status.shared().total_mem_override;
    defer {
        vision_common.shared().vision_bf16 = saved_vbf16;
        trunk_mod.Trunk.mtpHeadKvQuantFlag().* = saved_mtp_kv;
        server_state.shared().configured_mtp = saved_mtp;
        server_state.shared().configured_kv_quant = saved_kv;
        server_state.shared().server_config.max_context_size = saved_ctx;
        settings_resolve.shared().launch.prefill_chunk_max = saved_cmax;
        settings_resolve.shared().launch.prefill_chunk_min = saved_cmin;
        bills_machine.billMarginOverride().* = saved_margin;
        status.shared().total_mem_override = saved_total;
    }

    vision_common.shared().vision_bf16 = true;
    trunk_mod.Trunk.mtpHeadKvQuantFlag().* = true;
    server_state.shared().configured_mtp = false;
    server_state.shared().configured_kv_quant = kv_quant.KVQuantConfig.affine(4);
    server_state.shared().server_config.max_context_size = 2048;
    settings_resolve.shared().launch.prefill_chunk_max = 512;
    settings_resolve.shared().launch.prefill_chunk_min = 512;
    bills_machine.billMarginOverride().* = 777 * MiB;
    status.shared().total_mem_override = 512 * GiB;

    var dirty_q8 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = true, .vision_dynamic_flag = false, .vision_bf16 = false, .mtp_flag = true, .mtp_head_kv_quant = false }, mac);
    defer dirty_q8.deinit(a);
    try testing.expectEqual(clean_q8.weights_vision_bytes, dirty_q8.weights_vision_bytes);
    try testing.expectEqual(clean_q8.kv_bytes_per_token, dirty_q8.kv_bytes_per_token);
    try testing.expectEqual(clean_q8.admitted_chunk_rows, dirty_q8.admitted_chunk_rows);
    try testing.expectEqual(clean_q8.effective_context_tokens, dirty_q8.effective_context_tokens);
    try testing.expectEqual(clean_q8.model_bill_bytes, dirty_q8.model_bill_bytes);
    try testing.expectEqual(clean_q8.total_need_bytes, dirty_q8.total_need_bytes);
    try testing.expectEqual(true, vision_common.shared().vision_bf16);
    try testing.expectEqual(true, trunk_mod.Trunk.mtpHeadKvQuantFlag().*);
    try testing.expectEqual(@as(?bool, false), server_state.shared().configured_mtp);
    try testing.expectEqual(@as(?u64, 512 * GiB), status.shared().total_mem_override);

    vision_common.shared().vision_bf16 = false;
    trunk_mod.Trunk.mtpHeadKvQuantFlag().* = false;
    server_state.shared().configured_mtp = false;
    var dirty_bf16 = try compute(a, io, dir_path, .{ .pack = dir_path, .vision_flag = true, .vision_dynamic_flag = false, .vision_bf16 = true, .mtp_flag = true, .mtp_head_kv_quant = true, .kv_quant_flag = kv_quant.KVQuantConfig.affine(4) }, mac);
    defer dirty_bf16.deinit(a);
    try testing.expectEqual(clean_bf16.weights_vision_bytes, dirty_bf16.weights_vision_bytes);
    try testing.expectEqual(clean_bf16.kv_bytes_per_token, dirty_bf16.kv_bytes_per_token);
    try testing.expectEqual(clean_bf16.model_bill_bytes, dirty_bf16.model_bill_bytes);
    try testing.expectEqual(clean_bf16.total_need_bytes, dirty_bf16.total_need_bytes);
}

test "memory-bill: compute ignores the ambient server ssm_checkpoint_stride" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createStaticLedgerFixture(a, testing.io, tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const m = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const stride = &server_state.shared().ssm_checkpoint_stride;
    const saved = stride.*;
    defer stride.* = saved;
    stride.* = 8192;
    var x = try compute(a, testing.io, dir, .{ .pack = dir, .vision_flag = false }, m);
    defer x.deinit(a);
    try testing.expect(x.host_restore_points_bytes > 0);
    stride.* = 0;
    var y = try compute(a, testing.io, dir, .{ .pack = dir, .vision_flag = false }, m);
    defer y.deinit(a);
    try testing.expectEqual(x.host_restore_points_bytes, y.host_restore_points_bytes);
    try testing.expectEqual(x.model_bill_bytes, y.model_bill_bytes);
}
