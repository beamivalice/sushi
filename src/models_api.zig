const std = @import("std");
const cache_stats = @import("cache_stats.zig");
const test_note = @import("test_note.zig");
const sched_policy = @import("sched_policy.zig");
const request_parse = @import("request_parse.zig");
const http = @import("http.zig");
const gpu_mem = @import("gpu_mem.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const spec_types = @import("spec_types.zig");
const mtp_depth_bounds = @import("mtp_depth_bounds.zig");
const chat_mod = @import("chat.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights = @import("model_weights.zig");
const expert_quant = @import("expert_quant.zig");
const effort_mod = @import("effort.zig");
const log = @import("log.zig");
const scheduler_mod = @import("scheduler.zig");
const slot_admission = @import("slot_admission.zig");
const model_load = @import("model_load.zig");
const model_registry_mod = @import("model_registry.zig");
const model_discovery = @import("model_discovery.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_machine = @import("billing/machine.zig");
const bills_mlx = @import("billing/legacy_mlx.zig");
const bills_policy = @import("billing/policy.zig");
const bills_refusal = @import("billing/refusal.zig");
const streaming_budget = @import("billing/budget.zig");
const model_settings = @import("model_settings.zig");
const loop_spec = @import("loop_spec.zig");
const loop_download = @import("loop_download.zig");
const metrics = @import("status.zig");
const arch_chat = @import("arch/chat.zig");
const arch_config = @import("arch/config.zig");
const arch_flags = @import("arch/flags.zig");
const arch_kv_offload = @import("arch/kv_offload.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const arch_serve = @import("arch/handle.zig");
const cooler_side = @import("cooler_side.zig");
const residency_policy = @import("billing/residency.zig");
const update_mod = @import("update.zig");
const pack_update = @import("pack_update.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const io_util = @import("io_util.zig");
const version_mod = @import("version.zig");
const fast_model = @import("fast_model.zig");
const flag_value = @import("flag_value.zig");
const nowSecs = io_util.nowSecs;
const testing = std.testing;
const server_state = @import("server_state.zig");
const json_text = @import("text/json_text.zig");
const disk_placement = @import("disk_placement.zig");
const http_conn = @import("http_conn.zig");
const request_policy = @import("request_policy.zig");
const request_admission = @import("request_admission.zig");
const Conn = http_conn.Conn;

pub fn modelQuantizationLabel(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) ![]u8 {
    if (config.expert_layout == .exl3_k4) {
        var rate_buf: [8]u8 = undefined;
        var trunk_buf: [40]u8 = undefined;
        const k = config.expert_quant_rate.kText(&rate_buf);
        const dense = if (config.fp8_block128_trunk)
            "raw FP8 E4M3FN block128 trunk"
        else if (config.trunk_quant_rate) |r| blk: {
            var k_buf: [8]u8 = undefined;
            break :blk try std.fmt.bufPrint(&trunk_buf, "{s}-bit STQ trunk", .{r.kText(&k_buf)});
        } else try std.fmt.bufPrint(&trunk_buf, "{d}-bit dense", .{config.quant_bits});
        // An STQ pack's config `k` is the highest rate its rate-grouped layers hold, not their mean.
        if (config.expert_quant_codebook.hasTable()) return std.fmt.allocPrint(allocator, "STQ experts up to {s}bpw, {s}", .{ k, dense });
        return std.fmt.allocPrint(allocator, "EXL3 {s}bpw experts, {s}", .{ k, dense });
    }
    return std.fmt.allocPrint(allocator, "{d}-bit", .{config.quant_bits});
}

pub fn streamingStubMarker(architecture: []const u8, geometry_ok: bool, index_complete: bool) bool {
    return expert_quant.isExpertStreamingArch(architecture) and geometry_ok and index_complete;
}

/// Unquantized checkpoints on archs without a resident BF16 arm (`!Facts.resident_bf16`)
/// must stream their experts; quantized packs and resident-BF16 archs stream only when a
/// budget asks them to. An EXL3 pack names no config-wide width, so `quantized_experts`
/// reads the pack's own `expert_quant` block.
pub fn streamingRequiredMarker(architecture: []const u8, quant_bits: u32, quantized_experts: bool, geometry_ok: bool, index_complete: bool) bool {
    const facts = arch_config.factsOfType(architecture) orelse arch_config.Facts{};
    return streamingStubMarker(architecture, geometry_ok, index_complete) and quant_bits == 0 and !quantized_experts and !facts.resident_bf16;
}

/// `,"bytes_total":N` for a row that knows the size of everything its folder holds, else nothing.
fn bytesTotalPart(allocator: std.mem.Allocator, total: ?u64) ![]u8 {
    if (total) |n| return std.fmt.allocPrint(allocator, ",\"bytes_total\":{d}", .{n});
    return allocator.dupe(u8, "");
}

pub fn streamingRowPart(buf: []u8, candidate: bool, required: bool, ssd_budget_gb: u32) []const u8 {
    return streamingRowPartWith(buf, candidate, required, 0, 0, ssd_budget_gb);
}

pub fn streamingRowPartWith(buf: []u8, candidate: bool, required: bool, memory_budget_tenths: u32, weight_budget_tenths: u32, ssd_budget_gb: u32) []const u8 {
    if (!candidate) return "";
    const head = if (required) ",\"streaming\":true,\"streaming_required\":true" else ",\"streaming\":true";
    var w = std.Io.Writer.fixed(buf);
    w.writeAll(head) catch return head;
    if (memory_budget_tenths > 0) {
        var mbuf: [16]u8 = undefined;
        w.print(",\"memory_budget_gb\":{s}", .{bills_refusal.formatTenthsGb(&mbuf, memory_budget_tenths)}) catch return head;
    }
    if (weight_budget_tenths > 0) {
        var wbuf: [16]u8 = undefined;
        w.print(",\"weight_budget_gb\":{s}", .{bills_refusal.formatTenthsGb(&wbuf, weight_budget_tenths)}) catch return head;
    }
    if (ssd_budget_gb > 0) {
        w.print(",\"ssd_budget_gb\":{d}", .{ssd_budget_gb}) catch return head;
    }
    return w.buffered();
}

/// Compute the maximum safe context length based on the GPU working-set
/// ceiling, the model's per-token footprint, and the hot prefix cache budget.
/// Linear in seq (per_tok × seq ≤ budget) — no seq² term, MLX's fused SDPA
/// tiles over seq and never materializes [heads, seq, seq]. See
/// `safeContextForBudget` for the steady-state reservation rationale.
/// `computeMemoryContext` capped by the checkpoint's `max_position_embeddings`.
/// This is the raw "largest context that fits" figure — reported in logs and
/// `/props` for diagnostics. The context we actually SERVE is `autoContextFor`,
/// which reserves headroom below it.
fn computeMaxSafeContext(config: *const model_mod.ModelConfig) u32 {
    const memory_ctx = bills_mlx.computeMemoryContext(config);
    const max_pos = config.contextCap();
    return if (max_pos > 0) @min(memory_ctx, max_pos) else memory_ctx;
}

test "bf16 streaming marker is a property of the checkpoint, not of the launch flags" {
    try test_note.needArchs(&.{"qwen4"});
    try std.testing.expect(streamingStubMarker("qwen4_exp", true, true));
    try std.testing.expect(streamingStubMarker("qwen4_exp", true, true));
    try std.testing.expect(!streamingStubMarker("qwen4_exp", false, true));
    try std.testing.expect(!streamingStubMarker("qwen4_exp", true, false));
    try std.testing.expect(!streamingStubMarker("not_a_served_arch", true, true));
}

test "a quantized or resident-bf16 pack is streaming capable without requiring streaming, while stream-only archs still require it" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    try std.testing.expect(streamingStubMarker("qwen4_exp", true, true));
    try std.testing.expect(streamingStubMarker("qwen4_moe", true, true));
    try std.testing.expect(!streamingRequiredMarker("qwen4_exp", 0, false, true, true));
    try std.testing.expect(!streamingRequiredMarker("qwen4_moe", 0, false, true, true));
    try std.testing.expect(!streamingRequiredMarker("qwen4_exp", 4, false, true, true));
    try std.testing.expect(!streamingRequiredMarker("qwen4_exp", 8, false, true, true));
    try std.testing.expect(!streamingRequiredMarker("not_a_served_arch", 0, false, true, true));
    // A pack with no `quantization` block names no config-wide width, so the
    // width alone cannot tell it from a dense checkpoint.
    try std.testing.expect(streamingRequiredMarker("mimo_v2", 0, false, true, true));
    try std.testing.expect(!streamingRequiredMarker("mimo_v2", 0, true, true, true));
    try std.testing.expect(streamingStubMarker("mimo_v2", true, true));
}

test "the streaming markers read the ONE arch gate: no other arch carries them" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    var buf: [96]u8 = undefined;
    for ([_][]const u8{ "qwen4_exp_text", "not_a_served_arch", "gguf", "" }) |arch| {
        try t.expect(!streamingStubMarker(arch, true, true));
        try t.expect(!streamingRequiredMarker(arch, 0, false, true, true));
        try t.expectEqualStrings("", streamingRowPart(&buf, streamingStubMarker(arch, true, true), false, 60));
    }
    try t.expect(streamingStubMarker("qwen4_exp", true, true));
    try t.expectEqualStrings(",\"streaming\":true,\"ssd_budget_gb\":60", streamingRowPart(&buf, streamingStubMarker("qwen4_exp", true, true), false, 60));
}

test "an unloaded qwen4 stub is text-only only when the checkpoint must stream" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..path_len];
    const geometry = "\"hidden_size\":2560,\"num_hidden_layers\":48,\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640,\"max_position_embeddings\":262144";
    const quantized = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"qwen4_exp\",\"quantization\":{{\"bits\":4,\"group_size\":64}},\"vision_config\":{{\"hidden_size\":1152}},{s}}}", .{geometry});
    defer t.allocator.free(quantized);
    const dense_exp = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"qwen4_exp\",\"vision_config\":{{\"hidden_size\":1152}},{s}}}", .{geometry});
    defer t.allocator.free(dense_exp);
    const dense_moe = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"qwen4_moe\",\"vision_config\":{{\"hidden_size\":1152}},{s}}}", .{geometry});
    defer t.allocator.free(dense_moe);
    const dense_mimo = "{\"model_type\":\"mimo_v2\",\"vision_config\":{\"hidden_size\":1152},\"hidden_size\":2560,\"num_hidden_layers\":2,\"moe_layer_freq\":[0,1],\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640,\"max_position_embeddings\":262144}";

    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "stub",
        .path = path,
        .bytes_on_disk = 0,
        .arch_hint = .static("qwen4_exp"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
        .streaming_index_complete = true,
    };

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = quantized });
    const quant_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(quant_row);
    try t.expect(std.mem.indexOf(u8, quant_row, "\"streaming\":true") != null);
    try t.expect(std.mem.indexOf(u8, quant_row, "\"streaming_required\":true") == null);
    try t.expect(std.mem.indexOf(u8, quant_row, "\"vision\"") != null);
    try t.expect(std.mem.indexOf(u8, quant_row, "\"image\"") != null);

    // Unquantized BF16 qwen4_exp and qwen4_moe load resident by default: streaming-capable, not required, vision kept.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dense_exp });
    const dense_exp_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(dense_exp_row);
    try t.expect(std.mem.indexOf(u8, dense_exp_row, "\"streaming\":true") != null);
    try t.expect(std.mem.indexOf(u8, dense_exp_row, "\"streaming_required\":true") == null);
    try t.expect(std.mem.indexOf(u8, dense_exp_row, "\"vision\"") != null);
    try t.expect(std.mem.indexOf(u8, dense_exp_row, "\"image\"") != null);

    entry.arch_hint = .static("qwen4_moe");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dense_moe });
    const dense_moe_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(dense_moe_row);
    try t.expect(std.mem.indexOf(u8, dense_moe_row, "\"streaming\":true") != null);
    try t.expect(std.mem.indexOf(u8, dense_moe_row, "\"streaming_required\":true") == null);
    try t.expect(std.mem.indexOf(u8, dense_moe_row, "\"vision\"") != null);
    try t.expect(std.mem.indexOf(u8, dense_moe_row, "\"image\"") != null);

    // Stream-required arch without `vision_on_streamed` still sets `streaming_required` and strips vision.
    entry.arch_hint = .static("mimo_v2");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dense_mimo });
    const mimo_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(mimo_row);
    try t.expect(std.mem.indexOf(u8, mimo_row, "\"streaming_required\":true") != null);
    try t.expect(std.mem.indexOf(u8, mimo_row, "\"vision\"") == null);
    try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, mimo_row, "\"image\""));
}

test "a model row carries bytes_linked and bytes_total beside bytes_on_disk, loaded or not" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "m",
        .path = path_buf[0..path_len],
        .bytes_on_disk = 100,
        .bytes_linked = 40,
        .bytes_total = 150,
        .arch_hint = .static("qwen4_exp"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const stub_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(stub_row);
    try t.expect(std.mem.indexOf(u8, stub_row, "\"bytes_on_disk\":100,\"bytes_linked\":40,\"bytes_total\":150") != null);

    entry.config = &cfg;
    entry.chat_config = &chat_cfg;
    entry.state = .ready;
    const ready_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(ready_row);
    try t.expect(std.mem.indexOf(u8, ready_row, "\"bytes_on_disk\":100,\"bytes_linked\":40,\"bytes_total\":150") != null);
}

test "a quantized pack loaded resident advertises no streaming, the same pack streamed does" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);

    var cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .quant_bits = 4,
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
        .max_position_embeddings = 262144,
    };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = t.allocator,
    };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "resident",
        .path = path_buf[0..path_len],
        .bytes_on_disk = 0,
        .arch_hint = .static("example_arch"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const resident_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(resident_row);
    try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, resident_row, "\"streaming\":true"));

    cfg.expert_streaming = true;
    const streamed_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(streamed_row);
    try t.expect(std.mem.indexOf(u8, streamed_row, "\"streaming\":true") != null);
    try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, streamed_row, "\"streaming_required\":true"));

    // A ready row names the load's KV scheme and where it came from.
    const saved_kv = server_state.configured_kv_quant;
    defer server_state.configured_kv_quant = saved_kv;
    server_state.configured_kv_quant = null;
    const default_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(default_row);
    try t.expect(std.mem.indexOf(u8, default_row, "\"kv_quant\":\"8\",\"kv_cache\":{\"scheme\":\"kv8\",\"source\":\"default\"}") != null);
    cfg.overrides.kv_quant = trunk.KVQuantConfig.dense;
    const setting_row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(setting_row);
    try t.expect(std.mem.indexOf(u8, setting_row, "\"kv_quant\":\"off\",\"kv_cache\":{\"scheme\":\"off\",\"source\":\"model-settings.json\"}") != null);
}

test "a streaming row carries the marker and its ssd budget at top level" {
    var buf: [96]u8 = undefined;
    try std.testing.expectEqualStrings("", streamingRowPart(&buf, false, false, 0));
    try std.testing.expectEqualStrings("", streamingRowPart(&buf, false, false, 60));
    try std.testing.expectEqualStrings(",\"streaming\":true", streamingRowPart(&buf, true, false, 0));
    try std.testing.expectEqualStrings(",\"streaming\":true,\"ssd_budget_gb\":60", streamingRowPart(&buf, true, false, 60));
    try std.testing.expectEqualStrings(",\"streaming\":true,\"ssd_budget_gb\":4294967295", streamingRowPart(&buf, true, false, std.math.maxInt(u32)));
    try std.testing.expectEqualStrings(",\"streaming\":true,\"streaming_required\":true", streamingRowPart(&buf, true, true, 0));
    try std.testing.expectEqualStrings(",\"streaming\":true,\"streaming_required\":true,\"ssd_budget_gb\":60", streamingRowPart(&buf, true, true, 60));
}

test "v2 deprecation: /v1/models rows mark retiring archs and MLX-only formats while leaving kept Cooler models unmarked" {
    const t = std.testing;
    const io = t.io;
    const reg = @import("arch/registry.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };

    inline for (comptime std.meta.tags(reg.Tag)) |tag| {
        const mt = reg.Mod(tag).model_types[0];
        var sub = try tmp.dir.createDirPathOpen(io, mt, .{});
        defer sub.close(io);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try sub.realPath(io, &path_buf);
        const path = path_buf[0..path_len];
        const stq_json = try std.fmt.allocPrint(
            t.allocator,
            "{{\"model_type\":\"{s}\",\"expert_quant\":{{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}}}}",
            .{mt},
        );
        defer t.allocator.free(stq_json);
        try sub.writeFile(io, .{ .sub_path = "config.json", .data = stq_json });

        var entry = model_registry_mod.LoadedModel{
            .allocator = t.allocator,
            .id = mt,
            .path = path,
            .bytes_on_disk = 0,
            .arch_hint = .static(mt),
            .config = null,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .unloaded,
            .error_name = null,
        };
        const stub_row = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(stub_row);
        const want_dep = comptime reg.deprecatedInV2(tag);
        try t.expectEqual(want_dep, std.mem.indexOf(u8, stub_row, "\"deprecated_in_v2\":true") != null);
        if (want_dep) try t.expect(std.mem.indexOf(u8, stub_row, "sushi@1") != null);

        var cfg: model_mod.ModelConfig = .{ .model_type = mt, .expert_layout = .exl3_k4, .expert_quant_codebook = .spec1, .cooler = .{ .for_test = true } };
        entry.config = &cfg;
        entry.chat_config = &chat_cfg;
        entry.state = .ready;
        const ready_row = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(ready_row);
        try t.expectEqual(want_dep, std.mem.indexOf(u8, ready_row, "\"deprecated_in_v2\":true") != null);

        if (comptime !want_dep and arch_config.coolerOptOut(tag) != null) {
            cfg.cooler.ask = .flag;
            const flag_row = try renderModelEntry(t.allocator, io, &entry);
            defer t.allocator.free(flag_row);
            try t.expect(std.mem.indexOf(u8, flag_row, "\"deprecated_in_v2\":true") != null);
            try t.expect(std.mem.indexOf(u8, flag_row, "sushi@1") != null);

            cfg.cooler.ask = .none;
            cfg.expert_layout = .quantized_split;
            cfg.quant_bits = 4;
            if (reg.Mod(tag).coolerGap(&cfg) != null) {
                const gap_ready = try renderModelEntry(t.allocator, io, &entry);
                defer t.allocator.free(gap_ready);
                try t.expect(std.mem.indexOf(u8, gap_ready, "\"deprecated_in_v2\":true") != null);

                const affine_sub_name = mt ++ "_affine";
                var affine_sub = try tmp.dir.createDirPathOpen(io, affine_sub_name, .{});
                defer affine_sub.close(io);
                var affine_path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const affine_path_len = try affine_sub.realPath(io, &affine_path_buf);
                const affine_json = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"{s}\",\"quantization\":{{\"bits\":4,\"group_size\":64}}}}", .{mt});
                defer t.allocator.free(affine_json);
                try affine_sub.writeFile(io, .{ .sub_path = "config.json", .data = affine_json });
                entry.path = affine_path_buf[0..affine_path_len];
                entry.config = null;
                entry.chat_config = null;
                entry.state = .unloaded;
                const gap_stub = try renderModelEntry(t.allocator, io, &entry);
                defer t.allocator.free(gap_stub);
                try t.expect(std.mem.indexOf(u8, gap_stub, "\"deprecated_in_v2\":true") != null);
            }
        }
    }
}

/// Render the JSON metadata fragment for one entry. For `.ready` entries
/// Capability flags for a READY registry entry, kept as plain booleans so the
/// JSON assembly below is hermetically testable without a LoadedModel.
const ReadyCaps = struct {
    has_chat: bool = false,
    has_vision: bool = false,
    has_audio: bool = false,
    has_reasoning: bool = false,
};

/// `capabilities` JSON array for a ready model. Caller deinits.
fn readyCapsJson(allocator: std.mem.Allocator, c: ReadyCaps) !std.ArrayList(u8) {
    var caps = std.ArrayList(u8).empty;
    errdefer caps.deinit(allocator);
    try caps.append(allocator, '[');
    var n_caps: usize = 0;
    const append_cap = struct {
        fn call(a: std.mem.Allocator, b: *std.ArrayList(u8), n: *usize, name: []const u8) !void {
            if (n.* > 0) try b.append(a, ',');
            try b.append(a, '"');
            try b.appendSlice(a, name);
            try b.append(a, '"');
            n.* += 1;
        }
    }.call;
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "chat");
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "tool_use");
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "streaming");
    if (c.has_vision) try append_cap(allocator, &caps, &n_caps, "vision");
    if (c.has_audio) try append_cap(allocator, &caps, &n_caps, "audio");
    if (c.has_reasoning) try append_cap(allocator, &caps, &n_caps, "reasoning");
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "json_schema");
    try caps.append(allocator, ']');
    return caps;
}

/// pulls full capabilities/dimensions off the resident config/chat_config;
/// Pure in-memory snapshot of a `LoadedModel` captured under `registry.mutex` (no `std.Io`, so disk I/O is
/// structurally impossible while the registry lock is held). Rendered outside the lock by `renderModelSnapshot`.
const ModelRowSnapshot = union(enum) {
    ready: Ready,
    stub: Stub,

    const Ready = struct {
        path: []const u8,
        model_id: []const u8,
        model_type: []const u8,
        engine: []const u8,
        quantization: []const u8,
        ctx_str: []const u8,
        caps: []const u8,
        efforts_part: []const u8,
        mods: []const u8,
        drafter_loaded: bool,
        drafter_path_json: []const u8,
        mtp_loaded: bool,
        bytes_resident: u64,
        bytes_on_disk_str: []const u8,
        linked_part: []const u8,
        streaming_part: []const u8,
        batched_decode: bool,
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        max_position_embeddings: usize,
        is_moe: bool,
        kv_wire: []const u8,
        kv_label: []const u8,
        kv_source: []const u8,
        gen_temp_str: []const u8,
        gen_top_p_str: []const u8,
        gen_top_k_str: []const u8,
        defaults_str: []const u8,
        pack_revision_str: []const u8,
        from_hf_cache: bool = false,
        deprecation_notice: ?[]const u8 = null,
        loop_props: LoopProps = .{},
    };

    const Stub = struct {
        id: []const u8,
        path: []const u8,
        arch_hint: []const u8,
        error_name: ?[]const u8,
        state: model_registry_mod.LoadState,
        bytes_on_disk: ?u64,
        bytes_total: ?u64,
        bytes_linked: u64,
        streaming_index_complete: bool,
        from_hf_cache: bool = false,
    };

    /// Captures everything needed to render `entry` using memory only (`arena` owns every copy).
    /// Caller holds `registry.mutex`.
    fn capture(arena: std.mem.Allocator, entry: *LoadedModel) !ModelRowSnapshot {
        const tp = @import("tp.zig");
        const tp_lost = tp.isLost() and !tp.leaving();
        if (!tp_lost and entry.state == .ready and entry.config != null and entry.chat_config != null) {
            const config = entry.config.?;
            const chat_config = entry.chat_config.?;
            const quantization = try modelQuantizationLabel(arena, config);
            const ctx_len = bills_mlx.getEffectiveContextLength(config);
            const ctx_str = if (ctx_len > 0)
                try std.fmt.allocPrint(arena, "{d}", .{ctx_len})
            else
                try arena.dupe(u8, "null");

            const has_chat = chat_config.chat_template.len > 0;
            const has_vision = entry.vision_encoder != null;
            var caps = try readyCapsJson(arena, .{
                .has_chat = has_chat,
                .has_vision = has_vision,
                .has_reasoning = has_chat and chat_mod.templateSupportsThinking(chat_config),
            });

            var mods = std.ArrayList(u8).empty;
            try mods.appendSlice(arena, "[\"text\"");
            if (has_vision) try mods.appendSlice(arena, ",\"image\"");
            if (has_vision and config.video_token_id != 0) try mods.appendSlice(arena, ",\"video\"");
            try mods.append(arena, ']');

            const model_id = try arena.dupe(u8, if (entry.id.len > 0) entry.id else config.model_type);
            const efforts_part = try request_policy.reasoningEffortsJson(arena, config);
            const drafter_loaded = entry.dflash != null;
            const mtp_loaded = entry.mtp != null;
            const drafter_path_json = if (drafter_loaded)
                try json_text.jsonEscape(arena, entry.drafter_path)
            else
                try arena.dupe(u8, "null");
            const bytes_on_disk_str = if (entry.bytes_on_disk) |b|
                try std.fmt.allocPrint(arena, "{d}", .{b})
            else
                try arena.dupe(u8, "null");
            const total_part = try bytesTotalPart(arena, entry.bytes_total);
            const linked_part = try std.fmt.allocPrint(arena, "{d}{s}", .{ entry.bytes_linked, total_part });

            const gen_temp_str = try request_policy.optSamplingRecJson(arena, f32, config.gen_temperature);
            const gen_top_p_str = try request_policy.optSamplingRecJson(arena, f32, config.gen_top_p);
            const gen_top_k_str = try request_policy.optSamplingRecJson(arena, u32, config.gen_top_k);
            const defaults_str = try std.fmt.allocPrint(arena, "\"default_max_tokens\":{d},\"default_temperature\":{d},\"default_top_p\":{d},\"default_top_k\":{d}", .{
                request_policy.filledMaxTokens(config),
                request_policy.samplingTemperature(config, null),
                request_policy.samplingTopP(config, null),
                request_policy.samplingTopK(config, null),
            });
            const pack_revision_str = try packRevisionJson(arena, config);

            var streaming_buf: [160]u8 = undefined;
            const row_memory_tenths: u32 = if (config.expert_memory_budget_tenths > 0) config.expert_memory_budget_tenths else config.overrides.memory_budget_tenths;
            const row_weight_tenths: u32 = if (config.expert_weight_budget_tenths > 0) config.expert_weight_budget_tenths else config.overrides.weight_budget_tenths;
            const streaming_part = try arena.dupe(u8, streamingRowPartWith(
                &streaming_buf,
                config.expert_streaming or config.expertStreamingRequired(),
                config.expertStreamingRequired(),
                row_memory_tenths,
                row_weight_tenths,
                if (row_memory_tenths > 0 or row_weight_tenths > 0) 0 else streaming_budget.rowSsdBudgetGb(config.expert_ssd_budget_bytes, config.overrides.ssd_budget_gb),
            ));
            const kv_info = bills_policy.kvCacheFor(config);
            var dep_buf: [384]u8 = undefined;
            const deprecation_notice: ?[]const u8 = if (cooler_side.v2DeprecationNotice(&dep_buf, config)) |msg|
                try arena.dupe(u8, msg)
            else
                null;
            return .{ .ready = .{
                .path = try arena.dupe(u8, entry.path),
                .model_id = model_id,
                .model_type = try arena.dupe(u8, config.model_type),
                .engine = if (@import("arch/handle.zig").onEngine(entry.handle, config)) "cooler" else "mlx",
                .quantization = quantization,
                .ctx_str = ctx_str,
                .caps = try caps.toOwnedSlice(arena),
                .efforts_part = efforts_part,
                .mods = try mods.toOwnedSlice(arena),
                .drafter_loaded = drafter_loaded,
                .drafter_path_json = drafter_path_json,
                .mtp_loaded = mtp_loaded,
                .bytes_resident = entry.bytes_resident,
                .bytes_on_disk_str = bytes_on_disk_str,
                .linked_part = linked_part,
                .streaming_part = streaming_part,
                .batched_decode = request_admission.batchVerdictFor(entry) == .ok,
                .vocab_size = config.vocab_size,
                .hidden_size = config.hidden_size,
                .num_hidden_layers = config.num_hidden_layers,
                .max_position_embeddings = config.max_position_embeddings,
                .is_moe = config.isMoe(),
                .kv_wire = kv_info.config.wireName(),
                .kv_label = kv_info.label(),
                .kv_source = kv_info.sourceName(),
                .gen_temp_str = gen_temp_str,
                .gen_top_p_str = gen_top_p_str,
                .gen_top_k_str = gen_top_k_str,
                .defaults_str = defaults_str,
                .pack_revision_str = pack_revision_str,
                .from_hf_cache = entry.from_hf_cache,
                .deprecation_notice = deprecation_notice,
                .loop_props = loopPropsFor(config),
            } };
        }
        const degraded_ready = tp_lost and entry.state == .ready;
        const stub_id = if (entry.id.len > 0) entry.id else if (entry.config) |c| c.model_type else "";
        const stub_arch = if (entry.archHint().len > 0) entry.archHint() else if (entry.config) |c| c.model_type else "";
        return .{ .stub = .{
            .id = try arena.dupe(u8, stub_id),
            .path = try arena.dupe(u8, entry.path),
            .arch_hint = try arena.dupe(u8, stub_arch),
            .error_name = if (degraded_ready)
                try arena.dupe(u8, "TpLost")
            else if (entry.error_name) |n|
                try arena.dupe(u8, n)
            else
                null,
            .state = if (degraded_ready) .error_state else entry.state,
            .bytes_on_disk = entry.bytes_on_disk,
            .bytes_total = entry.bytes_total,
            .bytes_linked = entry.bytes_linked,
            .streaming_index_complete = entry.streaming_index_complete,
            .from_hf_cache = entry.from_hf_cache,
        } };
    }
};

/// Renders a captured `ModelRowSnapshot` OUTSIDE `registry.mutex` (performs all disk I/O:
/// `readStubMetaCached` — stats only on a memo hit —, `pack_update.rowFragment`, and `model-settings.json` lookup).
fn renderModelSnapshot(
    allocator: std.mem.Allocator,
    io: std.Io,
    snap: *const ModelRowSnapshot,
    shared_settings: ?*const model_settings.Settings,
) ![]u8 {
    switch (snap.*) {
        .ready => |s| {
            const pack_update_part = try pack_update.rowFragment(io, allocator, s.path);
            defer allocator.free(pack_update_part);
            var ready_loop = s.loop_props;
            if (ready_loop.supported) {
                if (!ready_loop.baked_available) ready_loop.baked_available = loop_spec.hasBakedAdapter(io, s.path);
                loop_download.populateLoopProps(
                    allocator,
                    io,
                    &ready_loop,
                    s.model_type,
                    std.math.cast(u32, s.num_hidden_layers) orelse 0,
                    std.math.cast(u32, s.hidden_size) orelse 0,
                    s.path,
                    s.from_hf_cache,
                );
            }
            const loop_json = try loopPropsJson(allocator, ready_loop);
            defer allocator.free(loop_json);
            // Only a row that has not loaded its MTP head asks the disk whether the pack ships one.
            const pack_tail = try std.fmt.allocPrint(allocator, "{s},{s}{s},\"loop\":{s}", .{ s.pack_revision_str, s.defaults_str, pack_update_part, loop_json });
            defer allocator.free(pack_tail);
            const streaming_dep_part: []const u8 = if (s.deprecation_notice) |msg|
                try std.fmt.allocPrint(allocator, "{s},\"deprecated_in_v2\":true,\"deprecation_notice\":{f}", .{ s.streaming_part, json_text.Str{ .s = msg } })
            else
                s.streaming_part;
            defer if (s.deprecation_notice != null) allocator.free(streaming_dep_part);
            return std.fmt.allocPrint(allocator,
                \\{{"id":{f},"object":"model","created":{d},"owned_by":"sushi","loaded":true,"state":"ready","bytes_resident":{d},"bytes_on_disk":{s},"bytes_linked":{s},"context_length":{s},"max_model_len":{s}{s},"batched_decode":{s},"capabilities":{s}{s},"input_modalities":{s},"meta":{{"architecture":{f},"engine":"{s}","vocab_size":{d},"hidden_size":{d},"num_layers":{d},"quantization":{f},"context_length":{s},"model_max_tokens":{d},"is_moe":{s},"drafter_loaded":{s},"drafter_path":{s},"mtp_loaded":{s},"mtp_available":{s},"kv_quant":"{s}","kv_cache":{{"scheme":"{s}","source":"{s}"}},"gen_temperature":{s},"gen_top_p":{s},"gen_top_k":{s},"pack_revision":{s}}}}}
            , .{
                json_text.Str{ .s = s.model_id },
                nowSecs(io),
                s.bytes_resident,
                s.bytes_on_disk_str,
                s.linked_part,
                s.ctx_str,
                s.ctx_str,
                streaming_dep_part,
                if (s.batched_decode) "true" else "false",
                s.caps,
                s.efforts_part,
                s.mods,
                json_text.Str{ .s = s.model_type },
                s.engine,
                s.vocab_size,
                s.hidden_size,
                s.num_hidden_layers,
                json_text.Str{ .s = s.quantization },
                s.ctx_str,
                s.max_position_embeddings,
                if (s.is_moe) "true" else "false",
                if (s.drafter_loaded) "true" else "false",
                s.drafter_path_json,
                if (s.mtp_loaded) "true" else "false",
                if (s.mtp_loaded or model_discovery.readStubMetaCached(io, allocator, s.path).has_mtp) "true" else "false",
                s.kv_wire,
                s.kv_label,
                s.kv_source,
                s.gen_temp_str,
                s.gen_top_p_str,
                s.gen_top_k_str,
                pack_tail,
            });
        },
        .stub => |s| {
            const state_str = switch (s.state) {
                .unloaded => "unloaded",
                .loading => "loading",
                .ready => "ready",
                .error_state => "error",
                .evicting => "evicting",
            };
            const bytes_on_disk_str = if (s.bytes_on_disk) |b|
                try std.fmt.allocPrint(allocator, "{d}", .{b})
            else
                try allocator.dupe(u8, "null");
            defer allocator.free(bytes_on_disk_str);
            const bytes_total_part = try bytesTotalPart(allocator, s.bytes_total);
            defer allocator.free(bytes_total_part);
            const err_part: []const u8 = if (s.error_name) |name| blk: {
                break :blk try std.fmt.allocPrint(allocator, ",\"error\":{f}", .{json_text.Str{ .s = name }});
            } else &[_]u8{};
            defer if (err_part.len > 0) allocator.free(err_part);

            const sm = model_discovery.readStubMetaCached(io, allocator, s.path);
            const streaming_geometry = sm.found and sm.hidden_size > 0 and sm.num_hidden_layers > 0 and
                sm.num_experts > 0 and sm.num_experts_per_tok > 0 and sm.moe_intermediate_size > 0;
            const streaming_precheck = expert_quant.isExpertStreamingArch(s.arch_hint) and streaming_geometry;
            const streaming_candidate = streamingStubMarker(
                s.arch_hint,
                streaming_geometry,
                streaming_precheck and s.streaming_index_complete,
            );
            const streaming_required = streamingRequiredMarker(
                s.arch_hint,
                sm.quant_bits,
                sm.quantized_experts,
                streaming_geometry,
                streaming_precheck and s.streaming_index_complete,
            );
            var streaming_buf: [160]u8 = undefined;
            const effective_arch = if (s.arch_hint.len > 0) s.arch_hint else sm.modelType();
            const stub_override: model_settings.Override = if (shared_settings) |settings|
                settings.lookup(s.path)
            else if (streaming_candidate or arch_flags.archDeclaresLoop(effective_arch) or arch_config.hasCoolerOptOutType(effective_arch)) blk: {
                var path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const settings_path = if (server_state.global_registry) |r| r.settings_path orelse model_settings.defaultPath(&path_buf) else model_settings.defaultPath(&path_buf);
                var settings = model_settings.load(allocator, io, settings_path);
                defer settings.deinit();
                break :blk settings.lookup(s.path);
            } else .{};
            const stub_budgets: struct { mem_tenths: u32 = 0, weight_tenths: u32 = 0, ssd_gb: u32 = 0 } = if (streaming_candidate)
                .{
                    .mem_tenths = stub_override.memory_budget_gb orelse 0,
                    .weight_tenths = stub_override.weight_budget_gb orelse 0,
                    .ssd_gb = stub_override.ssd_budget_gb orelse 0,
                }
            else
                .{};
            const streaming_part = streamingRowPartWith(&streaming_buf, streaming_candidate, streaming_required, stub_budgets.mem_tenths, stub_budgets.weight_tenths, stub_budgets.ssd_gb);

            const strip_vision = streaming_required and !(arch_config.factsOfType(s.arch_hint) orelse arch_config.Facts{}).vision_on_streamed;
            const caps_part: []const u8 = blk: {
                if (!sm.found or !(sm.has_chat or (sm.has_vision and !strip_vision))) break :blk try allocator.dupe(u8, "");
                var b = std.ArrayList(u8).empty;
                errdefer b.deinit(allocator);
                try b.appendSlice(allocator, ",\"capabilities\":[");
                var n: usize = 0;
                const add = struct {
                    fn call(a: std.mem.Allocator, list: *std.ArrayList(u8), cnt: *usize, name: []const u8) !void {
                        if (cnt.* > 0) try list.append(a, ',');
                        try list.append(a, '"');
                        try list.appendSlice(a, name);
                        try list.append(a, '"');
                        cnt.* += 1;
                    }
                }.call;
                if (sm.has_chat) {
                    try add(allocator, &b, &n, "chat");
                    try add(allocator, &b, &n, "tool_use");
                    try add(allocator, &b, &n, "streaming");
                    try add(allocator, &b, &n, "json_schema");
                }
                if (sm.has_vision and !strip_vision) try add(allocator, &b, &n, "vision");
                try b.append(allocator, ']');
                break :blk try b.toOwnedSlice(allocator);
            };
            defer allocator.free(caps_part);
            const efforts_part = try request_policy.reasoningEffortsJson(allocator, &.{ .model_type = s.arch_hint, .gen_enable_thinking = sm.enable_thinking });
            defer allocator.free(efforts_part);

            const mods_part: []const u8 = if (strip_vision)
                ",\"input_modalities\":[\"text\"]"
            else if (sm.found and sm.has_vision and sm.has_video)
                ",\"input_modalities\":[\"text\",\"image\",\"video\"]"
            else if (sm.found and sm.has_vision)
                ",\"input_modalities\":[\"text\",\"image\"]"
            else if (sm.found and sm.has_chat)
                ",\"input_modalities\":[\"text\"]"
            else
                "";

            const arch_part: []const u8 = if (s.arch_hint.len > 0) blk: {
                break :blk try std.fmt.allocPrint(allocator, "\"architecture\":{f},", .{json_text.Str{ .s = s.arch_hint }});
            } else &[_]u8{};
            defer if (arch_part.len > 0) allocator.free(arch_part);

            const engine_part = "";

            const top_ctx_part: []const u8 = if (sm.found) blk: {
                break :blk try std.fmt.allocPrint(allocator, ",\"context_length\":{d},\"max_model_len\":{d}", .{
                    sm.max_position_embeddings,
                    sm.max_position_embeddings,
                });
            } else &[_]u8{};
            defer if (top_ctx_part.len > 0) allocator.free(top_ctx_part);

            const dims_part: []const u8 = if (sm.found) blk: {
                const quantization = try modelQuantizationLabel(allocator, &.{
                    .quant_bits = sm.quant_bits,
                    .expert_layout = if (sm.expert_quant_rate != null) .exl3_k4 else .bf16_fused,
                    .expert_quant_rate = sm.expert_quant_rate orelse .{ .n = 64 },
                    .expert_quant_codebook = sm.expert_quant_codebook orelse .mul1,
                    .trunk_quant_rate = sm.trunk_quant_rate,
                });
                defer allocator.free(quantization);
                break :blk try std.fmt.allocPrint(allocator, "\"vocab_size\":{d},\"hidden_size\":{d},\"num_layers\":{d},\"quantization\":{f},\"context_length\":{d},\"model_max_tokens\":{d},\"is_moe\":{s},\"mtp_available\":{s},", .{
                    sm.vocab_size,
                    sm.hidden_size,
                    sm.num_hidden_layers,
                    json_text.Str{ .s = quantization },
                    sm.max_position_embeddings,
                    sm.max_position_embeddings,
                    if (sm.is_moe) "true" else "false",
                    if (sm.has_mtp) "true" else "false",
                });
            } else &[_]u8{};
            defer if (dims_part.len > 0) allocator.free(dims_part);

            var stub_loop = stubLoopPropsFor(io, effective_arch, &sm, stub_override, s.path);
            if (stub_loop.supported) {
                loop_download.populateLoopProps(
                    allocator,
                    io,
                    &stub_loop,
                    effective_arch,
                    sm.num_hidden_layers,
                    sm.hidden_size,
                    s.path,
                    s.from_hf_cache,
                );
            }
            const stub_loop_json = try loopPropsJson(allocator, stub_loop);
            defer allocator.free(stub_loop_json);

            const stub_cooler_off: bool = blk: {
                const stub_cfg: model_mod.ModelConfig = .{ .model_type = effective_arch };
                break :blk arch_flags.coolerSettingOf(&stub_cfg, stub_override) == false;
            };
            var stub_dep_buf: [384]u8 = undefined;
            const stub_dep_part: []const u8 = if (cooler_side.stubV2DeprecationNotice(&stub_dep_buf, effective_arch, .{
                .found = sm.found,
                .quant_bits = sm.quant_bits,
                .expert_quant_present = sm.expert_quant_present,
                .expert_quant_codebook = sm.expert_quant_codebook,
                .trunk_quant_present = sm.trunk_quant_present,
                .trunk_quant_codebook = sm.trunk_quant_codebook,
                .mtp_quant_present = sm.mtp_quant_present,
                .mtp_quant_codebook = sm.mtp_quant_codebook,
                .cooler_setting_off = stub_cooler_off,
            })) |msg|
                try std.fmt.allocPrint(allocator, ",\"deprecated_in_v2\":true,\"deprecation_notice\":{f}", .{json_text.Str{ .s = msg }})
            else
                &[_]u8{};
            defer if (stub_dep_part.len > 0) allocator.free(stub_dep_part);

            return std.fmt.allocPrint(allocator,
                \\{{"id":{f},"object":"model","created":0,"owned_by":"sushi","loaded":false,"state":"{s}","bytes_resident":0,"bytes_on_disk":{s},"bytes_linked":{d}{s}{s}{s}{s}{s}{s}{s}{s},"meta":{{{s}{s}{s}"bytes_on_disk":{s},"loop":{s}}}}}
            , .{ json_text.Str{ .s = s.id }, state_str, bytes_on_disk_str, s.bytes_linked, bytes_total_part, streaming_part, stub_dep_part, err_part, top_ctx_part, caps_part, efforts_part, mods_part, arch_part, engine_part, dims_part, bytes_on_disk_str, stub_loop_json });
        },
    }
}

/// Renders one `/v1/models` row for `entry` (used by unit tests calling directly with a single entry).
pub fn renderModelEntry(
    allocator: std.mem.Allocator,
    io: std.Io,
    entry: *LoadedModel,
) ![]u8 {
    var snap_arena = std.heap.ArenaAllocator.init(allocator);
    defer snap_arena.deinit();
    const snap = try ModelRowSnapshot.capture(snap_arena.allocator(), entry);
    return renderModelSnapshot(allocator, io, &snap, null);
}

pub fn handleModels(allocator: std.mem.Allocator, stream: *Conn) !void {
    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    _ = registry.pruneVanishedOnDisk(false);

    var snap_arena = std.heap.ArenaAllocator.init(allocator);
    defer snap_arena.deinit();
    const arena = snap_arena.allocator();

    // Snapshot entry metadata in memory under the registry lock, then release before any disk I/O
    // (`readStubMetaCached`, `pack_update.rowFragment`, `model-settings.json`) so polls never stall the registry.
    var snaps = std.ArrayList(ModelRowSnapshot).empty;
    var has_stub = false;
    {
        registry.mutex.lockUncancelable(stream.io);
        defer registry.mutex.unlock(stream.io);
        var ordered = std.ArrayList(*LoadedModel).empty;
        try ordered.ensureTotalCapacity(arena, registry.entries.count());
        var it = registry.entries.valueIterator();
        while (it.next()) |entry_ptr| ordered.appendAssumeCapacity(entry_ptr.*);
        const default_id = registry.default_id;
        const Cmp = struct {
            fn lt(ctx: []const u8, a: *LoadedModel, b: *LoadedModel) bool {
                const a_def = std.mem.eql(u8, a.id, ctx);
                const b_def = std.mem.eql(u8, b.id, ctx);
                if (a_def != b_def) return a_def;
                return a.last_used_ns > b.last_used_ns;
            }
        };
        std.sort.pdq(*LoadedModel, ordered.items, default_id, Cmp.lt);

        try snaps.ensureTotalCapacity(arena, ordered.items.len);
        for (ordered.items) |entry| {
            const snap = try ModelRowSnapshot.capture(arena, entry);
            if (snap == .stub) has_stub = true;
            snaps.appendAssumeCapacity(snap);
        }
    }

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var loaded_settings: ?model_settings.Settings = if (has_stub)
        model_settings.load(allocator, stream.io, registry.settings_path orelse model_settings.defaultPath(&path_buf))
    else
        null;
    defer if (loaded_settings) |*s| s.deinit();
    const settings_ptr: ?*const model_settings.Settings = if (loaded_settings) |*s| s else null;

    var entries_buf = std.ArrayList(u8).empty;
    defer entries_buf.deinit(allocator);
    for (snaps.items) |*snap| {
        if (entries_buf.items.len > 0) try entries_buf.append(allocator, ',');
        const json = try renderModelSnapshot(allocator, stream.io, snap, settings_ptr);
        defer allocator.free(json);
        try entries_buf.appendSlice(allocator, json);
    }

    const body = try std.fmt.allocPrint(allocator,
        \\{{"object":"list","data":[{s}]}}
    , .{entries_buf.items});
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

/// `GET /v1/models/{id}` (OpenAI's retrieve): the one registry row `handleModels` lists, or a 404.
pub fn handleModelGet(allocator: std.mem.Allocator, stream: *Conn, raw_id: []const u8) !void {
    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    _ = registry.pruneVanishedOnDisk(false);
    var id_buf: [3 * flag_value.MAX_ALIAS_BYTES]u8 = undefined;
    const id = if (raw_id.len <= id_buf.len) blk: {
        @memcpy(id_buf[0..raw_id.len], raw_id);
        break :blk std.Uri.percentDecodeInPlace(id_buf[0..raw_id.len]);
    } else raw_id;

    var snap_arena = std.heap.ArenaAllocator.init(allocator);
    defer snap_arena.deinit();
    var snap_opt: ?ModelRowSnapshot = null;
    {
        registry.mutex.lockUncancelable(stream.io);
        defer registry.mutex.unlock(stream.io);
        if (registry.peekLocked(id)) |entry| snap_opt = try ModelRowSnapshot.capture(snap_arena.allocator(), entry);
    }
    if (snap_opt) |*snap| {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var loaded_settings: ?model_settings.Settings = if (snap.* == .stub)
            model_settings.load(allocator, stream.io, registry.settings_path orelse model_settings.defaultPath(&path_buf))
        else
            null;
        defer if (loaded_settings) |*s| s.deinit();
        const settings_ptr: ?*const model_settings.Settings = if (loaded_settings) |*s| s else null;
        const row = try renderModelSnapshot(allocator, stream.io, snap, settings_ptr);
        defer allocator.free(row);
        try http_conn.sendResponse(stream, "200 OK", "application/json", row);
        return;
    }
    try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
}

/// `POST /v1/models/rescan`: re-walk the boot roots, register stubs for new dirs, drop entries whose folder is gone and
/// clear failed loads (`ModelRegistry.rescan`). Answers `{"added":N,"removed":M}`.
pub fn handleModelsRescan(allocator: std.mem.Allocator, stream: *Conn) !void {
    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    const r = registry.rescan() catch |err| {
        log.warn("/v1/models/rescan failed: {s}\n", .{@errorName(err)});
        try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Model rescan failed", 500);
        return;
    };
    // A rescan means the user changed what is on disk: never serve a memoized stub from before it.
    model_discovery.clearStubMetaCache(stream.io);
    if (r.added > 0) log.info("[registry] rescan added {d} model(s)\n", .{r.added});
    const body = try std.fmt.allocPrint(allocator, "{{\"added\":{d},\"removed\":{d}}}", .{ r.added, r.removed });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

const PreviewEstimate = struct {
    estimate_bytes: u64,
    on_ledger: bool,
    kv_offload_ssd: ?kv_offload_types.SsdSpillBill = null,
    auto_capped: bool = false,
};

/// Lightweight pre-load estimate for dry-run preview (`GET /v1/models/load-preview`): reads only the tiny
/// `config.json` stub metadata (and, when needed on opt-out unquantized packs, `model.safetensors.index.json`)
/// plus saved `model-settings.json` overrides outside `registry.mutex`, never mapping weights or touching GPU state.
fn estimateForPreview(
    allocator: std.mem.Allocator,
    io: std.Io,
    settings: *const model_settings.Settings,
    path: []const u8,
    bytes_on_disk: ?u64,
    arch_hint: []const u8,
    streaming_index_complete: bool,
) PreviewEstimate {
    const sm = model_discovery.readStubMetaCached(io, allocator, path);
    const effective_arch = if (arch_hint.len > 0) arch_hint else sm.modelType();
    const o = settings.lookup(path);
    var probe_cfg = model_mod.ModelConfig{
        .model_type = effective_arch,
        .quant_bits = sm.quant_bits,
    };
    applyStubQuantFields(&probe_cfg, &sm);
    const arch_tag = arch_config.tagOf(&probe_cfg);
    probe_cfg.cooler.flag = if (arch_tag) |t| (if (model_mod.cooler_off.contains(t)) false else null) else null;
    const has_cooler_opt_out = if (arch_tag) |tag| switch (tag) {
        inline else => |t| arch_config.coolerOptOut(t) != null,
    } else false;
    if (has_cooler_opt_out and !sm.expert_quant_present and sm.quant_bits == 0 and !sm.trunk_quant_present and !sm.mtp_quant_present) {
        // `ModelConfig.expert_layout` defaults to `.bf16_fused`; probe `model.safetensors.index.json`
        // so non-BF16/missing-index opt-out packs do not inherit `.bf16_fused` by default.
        const probed: ?expert_quant.Layout = if (std.math.cast(u16, sm.num_hidden_layers)) |layers| blk: {
            if (layers == 0) break :blk null;
            const first_moe: u16 = std.math.cast(u16, sm.first_moe_layer) orelse 0;
            break :blk expert_quant.layoutOfDirWithFirstMoe(allocator, io, effective_arch, path, layers, first_moe);
        } else null;
        probe_cfg.expert_layout = probed orelse .quantized_split;
    }
    if (comptime @import("builtin").is_test) {
        const test_on_cooler: ?bool = if (server_state.global_scheduler) |sch| sch.test_on_cooler else server_state.server_config.test_on_cooler;
        if (test_on_cooler) |on| cooler_side.forTest(&probe_cfg, on);
    }
    probe_cfg.overrides.cooler = arch_flags.coolerSettingOf(&probe_cfg, o);
    probe_cfg.stampCooler();
    const on_ledger = bills_ledger.ledgerArch(&probe_cfg);

    const sch_mem_tenths: u32 = if (server_state.global_scheduler) |sch| sch.memory_budget_tenths else 0;
    const sch_weight_tenths: u32 = if (server_state.global_scheduler) |sch| sch.weight_budget_tenths else 0;
    const sch_ssd_bytes: u64 = if (server_state.global_scheduler) |sch| sch.ssd_budget_bytes else 0;
    const supports_streaming = expert_quant.isExpertStreamingArch(effective_arch) and streaming_index_complete;
    const budget = streaming_budget.resolveBudgetDual(
        sch_mem_tenths,
        sch_weight_tenths,
        sch_ssd_bytes,
        o.memory_budget_gb orelse 0,
        o.weight_budget_gb orelse 0,
        o.ssd_budget_gb orelse 0,
        supports_streaming,
    ) catch streaming_budget.SsdBudgetChoice{ .bytes = 0, .origin = .none, .setting_ignored = false };
    var parsed_cfg_opt: ?model_mod.ModelConfig = null;
    defer if (parsed_cfg_opt) |*c| c.deinit(allocator);
    const kv_offload_check = server_state.activeKvOffloadMode().value == .on and arch_kv_offload.archDeclared(effective_arch);
    if ((supports_streaming and budget.bytes == 0) or kv_offload_check) {
        if (model_parse.parseConfig(io, allocator, path)) |parsed_val| {
            parsed_cfg_opt = parsed_val;
        } else |_| {}
    }
    const estimate_bytes: u64 = if (budget.bytes > 0 and supports_streaming)
        budget.bytes
    else blk: {
        const disk_est = model_load.gateEstimateBytes(bytes_on_disk, sm.num_hidden_layers, sm.hidden_size);
        if (supports_streaming) {
            if (parsed_cfg_opt) |*cfg_ref| {
                if (streaming_budget.ramDefaultTierFor(cfg_ref)) |tier| {
                    const limits = bills_machine.defaultBudgetLimitsFor(on_ledger);
                    const plan_cap = @min(limits.ceiling -| limits.margin, limits.wireCap());
                    const tier_cap: u64 = switch (tier) {
                        .gb96 => 80 << 30,
                        .gb128 => if (limits.wired_limit >= 120_000 << 20) 108 << 30 else 96 << 30,
                        else => plan_cap,
                    };
                    const cap = @min(tier_cap, plan_cap);
                    if (cap > 0) break :blk @min(disk_est, cap);
                }
            }
        }
        break :blk disk_est;
    };
    var estimate = PreviewEstimate{ .estimate_bytes = estimate_bytes, .on_ledger = on_ledger };
    if (kv_offload_check) {
        if (parsed_cfg_opt) |*cfg| {
            cfg.overrides.ctx = o.ctx_size orelse 0;
            cfg.overrides.kv_quant = o.kv_quant;
            cfg.overrides.max_concurrent = o.max_concurrent;
            cfg.overrides.max_kv_tokens = o.max_kv_tokens;
            cfg.overrides.yarn_factor = o.yarn_factor;
            cfg.overrides.mtp = o.mtp;
            cfg.cooler = probe_cfg.cooler;
            cfg.overrides.cooler = probe_cfg.overrides.cooler;
            @import("settings_resolve.zig").resolveConcurrencyWith(cfg, .{
                .max_concurrent_flag = server_state.max_concurrent_flag,
                .server_max_concurrent = model_settings.server(settings).max_concurrent,
            });
            const conc = @max(cfg.max_concurrent, 1);
            const mtp_choice = model_settings.MtpChoice.resolve(if (server_state.global_scheduler) |sch| sch.mtp else null, o.mtp, model_settings.default_mtp);
            const is_streamed_preview = @import("expert_plan.zig").expertStreamingEngaged(supports_streaming, cfg.expertStreamingRequired(), budget.bytes);
            cfg.stream_mtp_head = if (mtp_choice.on) blk_mtp: {
                const ships = arch_serve.shipsHead(io, allocator, cfg, path) orelse sm.has_mtp;
                if (!ships) break :blk_mtp false;
                if (is_streamed_preview) {
                    const geometry = cfg.expertGeometry();
                    const layout = @import("expert_plan.zig").quant.streamingLayoutOfDirRange(allocator, io, cfg.model_type, path, geometry.layers, geometry.first_moe_layer, geometry.last_moe_layer_excl) catch break :blk_mtp false;
                    if (!@import("model_load/settings.zig").headLayoutSupported(cfg, layout)) break :blk_mtp false;
                }
                break :blk_mtp true;
            } else false;
            const kv_flag = if (server_state.global_scheduler) |sch| sch.kv_quant else null;
            const kv_launch = bills_policy.kvCacheForLaunch(cfg, kv_flag);
            const kv_bits: u8 = if (kv_launch.config.isQuant()) kv_launch.config.bits else 16;
            const total_room: u64 = blk: {
                const ceiling = (if (on_ledger) bills_machine.ceilingNowStatic() else bills_machine.ceilingNow()).planning();
                break :blk if (ceiling > 0) ceiling else metrics.getTotalMemBytes();
            };
            const avail_room: u64 = if (supports_streaming)
                @min(total_room, if (budget.bytes > 0) budget.bytes else estimate_bytes) / 4
            else
                total_room -| (bytes_on_disk orelse 0);
            arch_kv_offload.planOnConfig(cfg, .{ .mode = .on }, kv_bits, avail_room, server_state.kvOffloadRamOverrideBytes());
            if (cfg.kv_offload_active) {
                var ovr_buf: [std.fs.max_path_bytes]u8 = undefined;
                var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
                const offload_dir = disk_placement.kvOffloadDir(server_state.activeKvOffloadDir(io, &ovr_buf), &dir_buf);
                const free_bytes: ?u64 = if (disk_placement.volumeSpaceNear(offload_dir)) |v| v.free else null;
                const ctx_flag: u32 = if (server_state.global_scheduler) |sch| sch.ctx_size_flag else 0;
                const load_ctx = model_settings.contextPick(ctx_flag, cfg.overrides.ctx);
                const target_ctx: u32 = if (load_ctx.value > 0) load_ctx.value else @min(cfg.contextCap(), bills_ledger.ledgerAutoWindow(cfg));
                const bill = arch_kv_offload.loadSpillBill(cfg, kv_bits, target_ctx, conc, free_bytes, load_ctx.value == 0);
                estimate.kv_offload_ssd = bill;
                estimate.auto_capped = bill.context_tokens < target_ctx;
            }
        }
    }
    return estimate;
}

fn writePreviewCapsJson(w: *std.Io.Writer, policy: residency_policy.Policy) !void {
    try w.print(
        "{{\"max_resident_models\":{d},\"max_resident_mem\":{d},\"static_ceiling_bytes\":{d},\"mem_cap_binds_alone\":{}}}",
        .{
            policy.effectiveMaxModels(),
            policy.max_resident_mem,
            policy.effectiveStaticCeiling(),
            policy.mem_cap_binds_alone,
        },
    );
}

fn renderLoadPreviewEntry(
    allocator: std.mem.Allocator,
    entry: *const LoadedModel,
    est: PreviewEstimate,
    preview: model_registry_mod.ModelRegistry.LoadPreview,
    unloads: []const *LoadedModel,
    cedes: []const model_registry_mod.ModelRegistry.PreviewDonor,
    pinned: []const *LoadedModel,
    include_caps: bool,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    const skip_pf: bool = scheduler_mod.skipMemPreflight();
    const disk_blocked = !preview.already_loaded and !preview.in_transition and !skip_pf and if (est.kv_offload_ssd) |b| !b.fits else false;
    const eff_fits = preview.fits and !disk_blocked;
    try w.print(
        "{{\"model\":{f},\"state\":\"{s}\",\"already_loaded\":{},\"in_transition\":{},\"other_loading\":{},\"fits\":{},\"loads_alone\":{},\"reason\":",
        .{
            json_text.Str{ .s = entry.id },
            model_registry_mod.ModelStatus.stateName(entry.state),
            preview.already_loaded,
            preview.in_transition,
            preview.other_loading,
            eff_fits,
            preview.loads_alone and !disk_blocked,
        },
    );
    if (preview.refusal_reason) |reason| {
        try w.print("\"{s}\"", .{@tagName(reason)});
    } else if (disk_blocked) {
        try w.writeAll("\"insufficient_disk_space\"");
    } else {
        try w.writeAll("null");
    }
    try w.print(",\"estimated_bytes\":{d},\"on_ledger\":{},\"unload\":[", .{ est.estimate_bytes, est.on_ledger });
    for (unloads, 0..) |v, i| {
        if (i > 0) try w.writeByte(',');
        const v_ledger = if (v.config) |c| c.static_ledger != null else false;
        try w.print(
            "{{\"id\":{f},\"bytes_resident\":{d},\"is_ledger\":{}}}",
            .{ json_text.Str{ .s = v.id }, v.bytes_resident, v_ledger },
        );
    }
    try w.writeAll("],\"cede\":[");
    for (cedes, 0..) |c, i| {
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"id\":{f},\"bytes\":{d},\"idle_bytes\":{d},\"parked_bytes\":{d},\"flushes_parked\":{},\"budget_before\":{d},\"budget_after\":{d},\"floor_bytes\":{d}}}",
            .{
                json_text.Str{ .s = c.entry.id },
                c.total_bytes,
                c.idle_bytes,
                c.parked_bytes,
                c.parked_bytes > 0,
                c.budget_before,
                c.budget_after,
                c.floor_bytes,
            },
        );
    }
    try w.writeAll("],\"pinned\":[");
    for (pinned, 0..) |p, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{f}", .{json_text.Str{ .s = p.id }});
    }
    try w.writeByte(']');
    if (!preview.fits and preview.refusal_reason != null) {
        try w.print(",\"bounds\":{{\"cap\":{d},\"held\":{d}}}", .{ preview.bounds.cap, preview.bounds.held });
    }
    if (est.kv_offload_ssd) |b| {
        try w.print(
            ",\"kv_offload_ssd\":{{\"per_request_bytes\":{d},\"total_bytes\":{d},\"live_spill_bytes\":{d},\"slab_pool_bytes\":{d},\"context_tokens\":{d},\"max_concurrent\":{d},\"max_fitting_context\":{d},\"fits\":{}",
            .{ b.per_request_bytes, b.total_bytes, b.live_spill_bytes, b.slab_pool_bytes, b.context_tokens, b.max_concurrent, b.max_fitting_context, b.fits },
        );
        if (est.auto_capped) try w.writeAll(",\"auto_capped\":true");
        if (b.avail_bytes) |a| {
            try w.print(",\"avail_bytes\":{d}}}", .{a});
        } else {
            try w.writeAll(",\"avail_bytes\":null}");
        }
    }
    if (include_caps) {
        try w.writeAll(",\"caps\":");
        try writePreviewCapsJson(w, preview.policy);
    }
    try w.writeByte('}');
    return out.toOwnedSlice();
}

/// `GET /v1/models/load-preview[?model=<id>]`: read-only dry-run showing which idle resident models would be
/// unloaded or would cede static-ledger headroom (idle vs D86 parked flush) before loading a target model, or which
/// pinned active models prevent admission. Never mutates registry state, refcounts, reservations, or donor ledgers.
pub fn handleModelsLoadPreview(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) !void {
    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };

    const TargetSnap = struct {
        id: []u8,
        path: []u8,
        bytes_on_disk: ?u64,
        arch_hint: []const u8,
        streaming_index_complete: bool,
        state: model_registry_mod.LoadState,
        last_used_ns: i64,
        is_default: bool,
        est: PreviewEstimate = .{ .estimate_bytes = 0, .on_ledger = false },
    };

    var qbuf: [512]u8 = undefined;
    const single_query: ?[]const u8 = switch (request_parse.queryModel(&qbuf, raw_path)) {
        .absent => null,
        .ok => |m| m,
        .too_long => {
            log.warn("GET /v1/models/load-preview -> 400 (query model parameter too long)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_parse.QUERY_MODEL_TOO_LONG, 400);
            return;
        },
    };

    var targets: std.ArrayList(TargetSnap) = .empty;
    defer {
        for (targets.items) |t| {
            allocator.free(t.id);
            allocator.free(t.path);
        }
        targets.deinit(allocator);
    }

    // Lock #1: copy lightweight target metadata (never perform disk I/O while holding registry.mutex).
    var not_found = false;
    {
        registry.mutex.lockUncancelable(stream.io);
        defer registry.mutex.unlock(stream.io);
        const default_id = registry.default_id;
        if (single_query) |raw_id| {
            const resolved_id = if (std.mem.eql(u8, raw_id, "sushi")) default_id else raw_id;
            if (resolved_id.len == 0) {
                not_found = true;
            } else if (registry.peekLocked(resolved_id)) |entry| {
                const id_copy = try allocator.dupe(u8, entry.id);
                errdefer allocator.free(id_copy);
                const path_copy = try allocator.dupe(u8, entry.path);
                errdefer allocator.free(path_copy);
                try targets.append(allocator, .{
                    .id = id_copy,
                    .path = path_copy,
                    .bytes_on_disk = entry.bytes_on_disk,
                    .arch_hint = entry.archHint(),
                    .streaming_index_complete = entry.streaming_index_complete,
                    .state = entry.state,
                    .last_used_ns = entry.last_used_ns,
                    .is_default = std.mem.eql(u8, entry.id, default_id),
                });
            } else {
                not_found = true;
            }
        } else {
            try targets.ensureTotalCapacity(allocator, registry.entries.count());
            var it = registry.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const entry = entry_ptr.*;
                const id_copy = try allocator.dupe(u8, entry.id);
                errdefer allocator.free(id_copy);
                const path_copy = try allocator.dupe(u8, entry.path);
                errdefer allocator.free(path_copy);
                targets.appendAssumeCapacity(.{
                    .id = id_copy,
                    .path = path_copy,
                    .bytes_on_disk = entry.bytes_on_disk,
                    .arch_hint = entry.archHint(),
                    .streaming_index_complete = entry.streaming_index_complete,
                    .state = entry.state,
                    .last_used_ns = entry.last_used_ns,
                    .is_default = std.mem.eql(u8, entry.id, default_id),
                });
            }
        }
    }

    if (not_found) {
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
        return;
    }

    // Sort batch targets deterministically (default first, then last_used_ns desc, then id asc).
    if (single_query == null and targets.items.len > 1) {
        std.sort.pdq(TargetSnap, targets.items, {}, struct {
            fn lt(_: void, a: TargetSnap, b: TargetSnap) bool {
                if (a.is_default != b.is_default) return a.is_default;
                if (a.last_used_ns != b.last_used_ns) return a.last_used_ns > b.last_used_ns;
                return std.mem.lessThan(u8, a.id, b.id);
            }
        }.lt);
    }

    // Outside lock: read settings ONCE and compute stub estimates for all targets (including `.ready`
    // entries so a concurrent `.ready -> .unloaded` transition between Lock #1 and Lock #2 never sees 0 bytes).
    var settings_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = registry.settings_path orelse model_settings.defaultPath(&settings_path_buf);
    var settings = model_settings.load(allocator, stream.io, settings_path);
    defer settings.deinit();
    for (targets.items) |*t| {
        t.est = estimateForPreview(allocator, stream.io, &settings, t.path, t.bytes_on_disk, t.arch_hint, t.streaming_index_complete);
    }
    const fallback_ceiling = bills_machine.ceilingNowStatic().planning();

    // Lock #2: evaluate live residency plan atomically without mutating anything, and serialize JSON.
    var body: ?[]u8 = null;
    defer if (body) |b| allocator.free(b);
    {
        registry.mutex.lockUncancelable(stream.io);
        defer registry.mutex.unlock(stream.io);

        var unload_buf: [16]*LoadedModel = undefined;
        var cede_buf: [16]model_registry_mod.ModelRegistry.PreviewDonor = undefined;
        var pinned_buf: [16]*LoadedModel = undefined;

        if (single_query != null) {
            const t = targets.items[0];
            if (registry.peekLocked(t.id)) |entry| {
                const est: PreviewEstimate = if (entry.state == .ready)
                    .{ .estimate_bytes = entry.bytes_resident, .on_ledger = if (entry.config) |c| c.static_ledger != null else false }
                else
                    t.est;
                const preview = registry.previewLoadLocked(entry, est.estimate_bytes, est.on_ledger, fallback_ceiling, &unload_buf, &cede_buf, &pinned_buf);
                body = try renderLoadPreviewEntry(
                    allocator,
                    entry,
                    est,
                    preview,
                    unload_buf[0..preview.unload_len],
                    cede_buf[0..preview.cede_len],
                    pinned_buf[0..preview.pinned_len],
                    true,
                );
            } else {
                not_found = true;
            }
        } else {
            var out: std.Io.Writer.Allocating = .init(allocator);
            errdefer out.deinit();
            const w = &out.writer;
            try w.writeAll("{\"object\":\"list\",\"caps\":");
            try writePreviewCapsJson(w, registry.residencyPolicyLocked());
            try w.writeAll(",\"data\":[");
            var emitted: usize = 0;
            for (targets.items) |t| {
                const entry = registry.peekLocked(t.id) orelse continue;
                const est: PreviewEstimate = if (entry.state == .ready)
                    .{ .estimate_bytes = entry.bytes_resident, .on_ledger = if (entry.config) |c| c.static_ledger != null else false }
                else
                    t.est;
                const preview = registry.previewLoadLocked(entry, est.estimate_bytes, est.on_ledger, fallback_ceiling, &unload_buf, &cede_buf, &pinned_buf);
                const row = try renderLoadPreviewEntry(
                    allocator,
                    entry,
                    est,
                    preview,
                    unload_buf[0..preview.unload_len],
                    cede_buf[0..preview.cede_len],
                    pinned_buf[0..preview.pinned_len],
                    false,
                );
                defer allocator.free(row);
                if (emitted > 0) try w.writeByte(',');
                try w.writeAll(row);
                emitted += 1;
            }
            try w.writeAll("]}");
            body = try out.toOwnedSlice();
        }
    }

    if (not_found or body == null) {
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
        return;
    }
    try http_conn.sendResponse(stream, "200 OK", "application/json", body.?);
}

/// Pure body-builder for `GET /props`. Split out from `handleProps` so it
/// can be unit-tested without standing up a real `LoadedModel`. Caller owns
/// the returned slice.
///
/// Note: the `chat_template` field that upstream llama-server exposes here
/// is intentionally omitted. Our Swift app never read it, and stock chat
/// templates are 10–100 KB of Jinja — that turned every /props poll into
/// wasted bandwidth. Capabilities still come from `/v1/models` per entry;
/// clients that genuinely need the template can still get it from the
/// model's `config.json` / `chat_template.jinja` on disk, or by rendering
/// through `/v1/chat/completions` server-side.
fn resolvedTotalSlots(config: ?*const model_mod.ModelConfig) u32 {
    if (config) |c| return @max(c.max_concurrent, 1);
    return @max(server_state.max_concurrent_flag orelse server_state.maxConcurrentFile() orelse server_state.max_concurrent, 1);
}

const ProcessMemory = struct {
    active: usize = 0,
    peak: usize = 0,
    metal: u64 = 0,
};

fn renderPropsBody(
    allocator: std.mem.Allocator,
    config: *const model_mod.ModelConfig,
    model_id: []const u8,
    ctx_str: []const u8,
    active_mem: usize,
    peak_mem: usize,
    available_mem: u64,
    safe_ctx: u32,
    cache_mem: usize,
    /// KV of the hot prefix caches + live slots.
    kv_cache_mem: u64,
    process: ProcessMemory,
    /// Leading-comma JSON fragments spliced before the `memory` object's close (`ledger`).
    memory_json: []const u8,
    /// Leading-comma JSON fragments spliced before the root close (the
    /// qwen4 n-gram warm object, ...). Concatenated by the handler.
    extra_json: []const u8,
) ![]u8 {
    const memory = try renderMemoryObject(allocator, active_mem, peak_mem, available_mem, safe_ctx, cache_mem, kv_cache_mem, process, memory_json);
    defer allocator.free(memory);
    const displayed_model = if (model_id.len > 0) model_id else config.model_type;
    return std.fmt.allocPrint(allocator,
        \\{{"default_generation_settings":{{"model":{f},"n_ctx":{s}}},"total_slots":{d},"model_info":{{"vocab_size":{d},"hidden_size":{d},"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"quantization_bits":{d},"quantization_group_size":{d},"max_position_embeddings":{d}}},"memory":{s}{s}}}
    , .{
        json_text.Str{ .s = displayed_model }, ctx_str,
        resolvedTotalSlots(config),            config.vocab_size,
        config.hidden_size,                    config.num_hidden_layers,
        config.num_attention_heads,            config.num_key_value_heads,
        config.head_dim,                       config.quant_bits,
        config.quant_group_size,               config.max_position_embeddings,
        memory,                                extra_json,
    });
}

/// The `/props` `memory` object, built here for the body with a model and the one without so their keys cannot drift.
///
/// `available_bytes` is free SYSTEM RAM, computed with the SAME formula the model-load pre-flight uses
/// (`metrics.getAvailableMemBytes`), so the tray's "Free RAM" line can never drift from the number that gates a load.
/// `cache_bytes` is the allocator's reclaimable pool: memory the process HOLDS but is not using, a third axis beside
/// `active_bytes` (the allocators' footprint) and the process's resident size.
/// `process_*_bytes` are always process-wide readings across all loaded models, even when `active_bytes`/`peak_bytes`
/// reflect a single model's static ledger.
fn renderMemoryObject(
    allocator: std.mem.Allocator,
    active_mem: usize,
    peak_mem: usize,
    available_mem: u64,
    safe_ctx: u32,
    cache_mem: usize,
    kv_cache_mem: u64,
    process: ProcessMemory,
    /// Leading-comma JSON fragments spliced before the object's close (`ledger`).
    memory_json: []const u8,
) ![]u8 {
    return std.fmt.allocPrint(allocator,
        \\{{"active_bytes":{d},"peak_bytes":{d},"available_bytes":{d},"total_bytes":{d},"max_safe_context":{d},"cache_bytes":{d},"kv_cache_bytes":{d},"owned_bytes":{d},"process_active_bytes":{d},"process_peak_bytes":{d},"process_metal_bytes":{d}{s}}}
    , .{ active_mem, peak_mem, available_mem, metrics.getTotalMemBytes(), safe_ctx, cache_mem, kv_cache_mem, model_weights.ownedBytesTotal(), process.active, process.peak, process.metal, memory_json });
}

/// KV of the hot prefix caches and the live slots; 0 before a scheduler exists.
fn processKvCacheBytes() u64 {
    const sch = server_state.global_scheduler orelse return 0;
    return cache_stats.process.hot_bytes.load(.monotonic) + sch.resident_live_kv_bytes.load(.monotonic);
}

/// The /props "batching" object: whether the loaded model rides the batched
/// decode kernel, and why not when it does not.
fn batchingPropsJson(allocator: std.mem.Allocator, why: sched_policy.BatchVerdict, max_group: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"batching\":{{\"supported\":{s},\"reason\":\"{s}\",\"max_group\":{d}}}", .{
        if (why == .ok) "true" else "false",
        @tagName(why),
        max_group,
    });
}

/// The /props "template_fallbacks" count: renders where the model's own chat template raised and the
/// generic format answered instead. Above zero the prompts are degraded, never a normal state.
fn templateFallbacksPropsJson(allocator: std.mem.Allocator, count: u64) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"template_fallbacks\":{d}", .{count});
}

/// The /props "ngram_warm" object; absent when no table is warming.
fn ngramWarmPropsJson(allocator: std.mem.Allocator, bytes: u64, total: u64) ![]u8 {
    if (total == 0) return allocator.dupe(u8, "");
    return std.fmt.allocPrint(allocator, ",\"ngram_warm\":{{\"bytes\":{d},\"total\":{d}}}", .{ bytes, total });
}

/// Arch-neutral looped-decoder metadata exposed in `/props` `settings.loop`, `/v1/models` `meta.loop`, and `/v1/settings`.
pub const LoopProps = struct {
    supported: bool = false,
    exit_supported: bool = false,
    baked_available: bool = false,
    active: bool = false,
    depth: u32 = 1,
    trained_passes: u32 = 1,
    default_depth: u32 = 0,
    cd_omega: f32 = 0,
    default_cd_omega: f32 = 0,
    cd_ref: loop_spec.CdRef = .prev,
    exit_cos: f32 = loop_spec.default_exit_cos,
    source: model_mod.LoopConfig.Source = .default,
    download_repo: ?[]const u8 = null,
    download_bytes: u64 = 0,
    download_blocked_reason: ?[]const u8 = null,
    download_state: loop_spec.DownloadState = .idle,
    download_bytes_done: u64 = 0,
    download_error: loop_spec.SmallText(256) = .{},
    installed_version: loop_spec.SmallText(64) = .{},
    installed_fingerprint: loop_spec.SmallText(64) = .{},
    latest_version: loop_spec.SmallText(64) = .{},
    latest_fingerprint: loop_spec.SmallText(64) = .{},
    update_available: bool = false,
};

/// Copies parsed `expert_quant`, `trunk_quant`, and `mtp_quant` facts from `StubMeta` onto a probe `ModelConfig`,
/// failing closed whenever any of those blocks was present in `config.json` but invalid/legacy so format-gated
/// Cooler probes (`estimateForPreview`, `stubProbeConfig`) match `qwen4_cooler.formatOf`.
fn applyStubQuantFields(cfg: *model_mod.ModelConfig, sm: *const model_discovery.StubMeta) void {
    if (sm.expert_quant_present) {
        if (sm.expert_quant_codebook) |cb| {
            cfg.expert_layout = .exl3_k4;
            cfg.expert_quant_codebook = cb;
        } else {
            cfg.expert_layout = .quantized_split;
        }
    }
    if (sm.trunk_quant_present) {
        if (sm.trunk_quant_codebook) |cb| {
            cfg.trunk_quant = .{ .codebook = cb };
            cfg.trunk_quant_rate = sm.trunk_quant_rate;
        } else {
            cfg.trunk_quant = .{ .codebook = .alpha };
            cfg.expert_layout = .quantized_split;
        }
    }
    if (sm.mtp_quant_present) {
        if (sm.mtp_quant_codebook) |cb| {
            cfg.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = cb };
        } else {
            cfg.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .alpha };
            cfg.expert_layout = .quantized_split;
        }
    }
}

/// Builds a lightweight `ModelConfig` probe from `StubMeta` and per-model settings for unloaded-stub
/// capability checks (`/v1/models` `meta.loop` and `/v1/settings` `stubFitFrom`) so Cooler format gaps,
/// launch opt-outs, and saved `*_cooler: false` settings gate features identically before and after load.
pub fn stubProbeConfig(arch: []const u8, sm: *const model_discovery.StubMeta, override: model_settings.Override) model_mod.ModelConfig {
    var cfg = model_mod.ModelConfig{
        .model_type = arch,
        .quant_bits = sm.quant_bits,
    };
    if (!sm.expert_quant_present) {
        if (arch_config.factsOfType(arch)) |f| {
            if (f.expert_source == .mxfp4_w123) {
                cfg.expert_layout = .mxfp4_w123;
            } else if (!sm.found) {
                // Missing or unreadable config.json: fail closed for format-gated Cooler archs (e.g. qwen4_exp).
                cfg.expert_layout = .quantized_split;
            }
        } else if (!sm.found) {
            cfg.expert_layout = .quantized_split;
        }
    }
    applyStubQuantFields(&cfg, sm);
    if (arch_config.tagOf(&cfg)) |t| {
        if (model_mod.cooler_off.contains(t)) cfg.cooler.flag = false;
    }
    cfg.overrides.cooler = arch_flags.coolerSettingOf(&cfg, override);
    cfg.stampCooler();
    return cfg;
}

pub fn loopPropsFor(config: *const model_mod.ModelConfig) LoopProps {
    const supported = arch_flags.supportsLoop(config);
    return .{
        .supported = supported,
        .exit_supported = arch_flags.supportsLoopExit(config),
        .baked_available = supported and config.loop.baked_available,
        .active = config.loop.active,
        .depth = config.loop.depth,
        .trained_passes = config.loop.trained_passes,
        .default_depth = arch_flags.defaultLoopDepth(config),
        .cd_omega = config.loop.cd_omega,
        .default_cd_omega = arch_flags.defaultLoopCdOmega(config),
        .cd_ref = config.loop.cd_ref,
        .exit_cos = config.loop.exit_cos,
        .source = config.loop.source,
    };
}

pub fn stubLoopPropsFor(io: std.Io, arch: []const u8, sm: *const model_discovery.StubMeta, override: model_settings.Override, model_dir: []const u8) LoopProps {
    const probe = stubProbeConfig(arch, sm, override);
    const supported = arch_flags.supportsLoop(&probe);
    return .{
        .supported = supported,
        .exit_supported = arch_flags.supportsLoopExit(&probe),
        .baked_available = if (supported) loop_spec.hasBakedAdapter(io, model_dir) else false,
        .default_depth = arch_flags.defaultLoopDepth(&probe),
        .default_cd_omega = arch_flags.defaultLoopCdOmega(&probe),
    };
}

pub fn stubLoopProps(io: std.Io, arch: []const u8, model_dir: []const u8) LoopProps {
    const empty: model_discovery.StubMeta = .{};
    return stubLoopPropsFor(io, arch, &empty, .{}, model_dir);
}

pub fn writeLoopPropsJson(w: *std.Io.Writer, lp: LoopProps) !void {
    try w.print(
        "{{\"supported\":{},\"exit_supported\":{},\"baked_available\":{},\"active\":{},\"depth\":{d},\"trained_passes\":{d},\"default_depth\":{d},\"cd_omega\":{d},\"default_cd_omega\":{d},\"cd_ref\":\"{s}\",\"exit_cos\":{d},\"source\":\"{s}\"",
        .{ lp.supported, lp.exit_supported, lp.baked_available, lp.active, lp.depth, lp.trained_passes, lp.default_depth, lp.cd_omega, lp.default_cd_omega, @tagName(lp.cd_ref), lp.exit_cos, @tagName(lp.source) },
    );
    if (lp.supported) {
        try w.writeAll(",\"download_repo\":");
        try std.json.Stringify.value(lp.download_repo, .{}, w);
        try w.print(",\"download_bytes\":{d},\"download_blocked_reason\":", .{lp.download_bytes});
        try std.json.Stringify.value(lp.download_blocked_reason, .{}, w);
        try w.print(",\"download_state\":\"{s}\",\"download_bytes_done\":{d},\"download_error\":", .{
            @tagName(lp.download_state),
            lp.download_bytes_done,
        });
        try std.json.Stringify.value(lp.download_error.slice(), .{}, w);
        try w.writeAll(",\"installed_version\":");
        try std.json.Stringify.value(lp.installed_version.slice(), .{}, w);
        try w.writeAll(",\"installed_fingerprint\":");
        try std.json.Stringify.value(lp.installed_fingerprint.slice(), .{}, w);
        try w.writeAll(",\"latest_version\":");
        try std.json.Stringify.value(lp.latest_version.slice(), .{}, w);
        try w.writeAll(",\"latest_fingerprint\":");
        try std.json.Stringify.value(lp.latest_fingerprint.slice(), .{}, w);
        try w.print(",\"update_available\":{}", .{lp.update_available});
    }
    try w.writeByte('}');
}

pub fn loopPropsJson(allocator: std.mem.Allocator, lp: LoopProps) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try writeLoopPropsJson(&out.writer, lp);
    return out.toOwnedSlice();
}

/// Effective per-model serving settings, resolved the way a request that sends no overrides sees them.
const PropsSettings = struct {
    engine: []const u8,
    kv_quant: []const u8,
    kv_cache: trunk.KvCacheChoice = .{ .config = trunk.KVQuantConfig.engine_default, .source = .default },
    prefill_chunk: usize,
    prefill_decode_share: f32 = 0,
    mtp_loaded: bool,
    mtp_default_on: bool,
    mtp_choice: model_settings.MtpChoice = .{ .on = true, .source = .default },
    /// 0 = auto.
    mtp_depth: u32,
    /// The launch flags when they bound the depth.
    mtp_depth_source: []const u8 = "default",
    /// False while `--mtp-min-depth` and `--mtp-max-depth` pin one depth.
    mtp_adaptive: bool,
    /// 0 = no ceiling.
    max_mtp_ctx: u32,
    drafter: []const u8,
    max_concurrent: u32,
    /// The model's KV token cap; 0 = no cap.
    max_kv_tokens: u64 = 0,
    /// Live reservations plus retained prefix entries' tokens.
    reserved_tokens: u64 = 0,
    prefix_cache_mem_bytes: u64,
    prefix_cache_disk_bytes: u64,
    /// The SSD tier's bytes in use and entry count, as the inference thread last published them.
    prefix_cache_disk_used_bytes: u64 = 0,
    prefix_cache_disk_entries: u64 = 0,
    /// Bytes the tier has written since its model loaded.
    prefix_cache_disk_written_bytes: u64 = 0,
    prefix_cache_volume_json: []const u8 = "",
    prefix_cache_ram_enabled: bool = true,
    /// The byte figures are a streamed load's (0 resident or off).
    vision: struct { loaded: bool = false, source: []const u8 = "default", tower_bytes: u64 = 0, encode_bytes: u64 = 0 } = .{},
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    loop: LoopProps = .{},
};

pub fn propsSettingsFor(lm: *LoadedModel) PropsSettings {
    return mlxPropsSettings(lm);
}

fn mlxPropsSettings(lm: *LoadedModel) PropsSettings {
    const config = lm.config.?;
    const kv_cache = bills_policy.kvCacheFor(config);
    const kv = kv_cache.config;
    // This model's own tier, the four numbers from one publish.
    const disk = lm.disk_stats.snapshot();
    return .{
        .engine = if (@import("arch/handle.zig").onEngine(lm.handle, config)) "sushi-cooler" else "mlx",
        .kv_quant = kv.wireName(),
        .kv_cache = kv_cache,
        // A static-bill load runs the chunk it fixed (D4).
        .prefill_chunk = if (config.static_prefill_chunk != 0) config.static_prefill_chunk else @as(usize, bills_ledger.checkpointStrideBase(config)),
        .prefill_decode_share = scheduler_mod.prefillDecodeShare(),
        .mtp_loaded = request_admission.mtpCapable(lm),
        .mtp_default_on = (if (lm.mtp) |head| head.isLookupOnly() else false) or request_admission.defaultEnableMtpForStreaming(lm.mtp != null, config.isMoe(), bills_policy.forceMtpFor(config), request_admission.nativeMeasuredMoeHead(lm), model_mod.isServedArch(config.model_type), config.expert_streaming and !config.stream_mtp_head),
        .mtp_choice = bills_policy.mtpChoiceFor(config),
        .mtp_depth = lm.mtp_depth,
        .mtp_depth_source = if (mtp_depth_bounds.active.explicit()) "--mtp-min-depth/--mtp-max-depth" else "default",
        .mtp_adaptive = mtp_depth_bounds.active.adaptive(spec_types.mtpAdaptiveEnabled()),
        .max_mtp_ctx = generate_mod.max_mtp_ctx,
        .drafter = drafterPropsName(if (lm.mtp) |head| head.kind() else null, lm.dflash != null),
        .max_concurrent = config.max_concurrent,
        .max_kv_tokens = config.max_kv_tokens,
        .reserved_tokens = lm.reserved_tokens.load(.monotonic),
        .prefix_cache_mem_bytes = bills_policy.resolvedPrefixCacheMemFor(config),
        .prefix_cache_ram_enabled = config.prefix_cache.isRamActive(),
        .prefix_cache_disk_bytes = disk.budget,
        .prefix_cache_disk_used_bytes = disk.used,
        .prefix_cache_disk_entries = disk.entries,
        .prefix_cache_disk_written_bytes = disk.written,
        .vision = .{
            .loaded = lm.vision_encoder != null,
            .source = model_load.visionChoiceFor(config, config.expert_streaming).sourceName(),
            .tower_bytes = config.expert_vision_tower_bytes,
            .encode_bytes = config.expert_vision_encode_bytes,
        },
        .memory_budget_tenths = if (config.expert_memory_budget_tenths > 0) config.expert_memory_budget_tenths else config.overrides.memory_budget_tenths,
        .weight_budget_tenths = if (config.expert_weight_budget_tenths > 0) config.expert_weight_budget_tenths else config.overrides.weight_budget_tenths,
        .loop = loopPropsFor(config),
    };
}

/// `/props` `settings.drafter`: the arch's own drafter when the loaded head is one (`dspark`, `dfly2`, `dflash2`),
/// `dflash` for a loaded DFlash drafter, else `none`. An MTP head is `settings.mtp`'s to describe.
fn drafterPropsName(head: ?@import("spec_types.zig").Kind, dflash: bool) []const u8 {
    if (head) |kind| if (kind != .mtp) return @tagName(kind);
    return if (dflash) "dflash" else "none";
}

test "/props names the drafter a load drafts with: the arch's own for a DSpark or DFly2 head, none for an MTP head" {
    try testing.expectEqualStrings("dfly2", drafterPropsName(.dfly2, false));
    try testing.expectEqualStrings("dspark", drafterPropsName(.dspark, false));
    try testing.expectEqualStrings("none", drafterPropsName(.mtp, false));
    try testing.expectEqualStrings("dflash", drafterPropsName(null, true));
    try testing.expectEqualStrings("none", drafterPropsName(null, false));
}

fn js(s: []const u8) json_text.Str {
    return .{ .s = s };
}

/// The /props "settings" object: leading-comma fragment spliced before the props root close.
pub fn settingsPropsJson(allocator: std.mem.Allocator, st: PropsSettings) ![]u8 {
    const vision = try std.fmt.allocPrint(allocator, "{{\"loaded\":{},\"source\":{f},\"streamed_tower_bytes\":{d},\"streamed_encode_bytes\":{d}}}", .{ st.vision.loaded, json_text.Str{ .s = st.vision.source }, st.vision.tower_bytes, st.vision.encode_bytes });
    defer allocator.free(vision);
    const loop_json = try loopPropsJson(allocator, st.loop);
    defer allocator.free(loop_json);
    var budget_buf: [80]u8 = undefined;
    var bw = std.Io.Writer.fixed(&budget_buf);
    if (st.memory_budget_tenths > 0) {
        var mbuf: [16]u8 = undefined;
        bw.print(",\"memory_budget_gb\":{s}", .{bills_refusal.formatTenthsGb(&mbuf, st.memory_budget_tenths)}) catch {};
    }
    if (st.weight_budget_tenths > 0) {
        var wbuf: [16]u8 = undefined;
        bw.print(",\"weight_budget_gb\":{s}", .{bills_refusal.formatTenthsGb(&wbuf, st.weight_budget_tenths)}) catch {};
    }
    return std.fmt.allocPrint(allocator, ",\"settings\":{{\"version\":{f},\"engine\":{f},\"kv_quant\":{f},\"kv_cache\":{{\"scheme\":{f},\"source\":{f}}},\"prefill_chunk\":{d},\"mtp\":{{\"loaded\":{},\"default_on\":{},\"source\":{f},\"depth\":{d},\"depth_source\":{f},\"adaptive\":{},\"max_ctx\":{d}}},\"drafter\":{f},\"max_concurrent\":{d},\"max_kv_tokens\":{d},\"reserved_tokens\":{d},\"prefill_decode_share\":{d},\"prefix_cache\":{{\"ram_enabled\":{},\"mem_bytes\":{d},\"disk_bytes\":{d},\"disk_used_bytes\":{d},\"disk_written_bytes\":{d},\"disk_entries\":{d}{s}}},\"vision\":{s},\"loop\":{s}{s}}}", .{
        js(version_mod.current),            js(st.engine),
        js(st.kv_quant),                    js(st.kv_cache.label()),
        js(st.kv_cache.sourceName()),       st.prefill_chunk,
        st.mtp_loaded,                      st.mtp_default_on,
        js(st.mtp_choice.sourceName()),     st.mtp_depth,
        js(st.mtp_depth_source),            st.mtp_adaptive,
        st.max_mtp_ctx,                     js(st.drafter),
        st.max_concurrent,                  st.max_kv_tokens,
        st.reserved_tokens,                 st.prefill_decode_share,
        st.prefix_cache_ram_enabled,        st.prefix_cache_mem_bytes,
        st.prefix_cache_disk_bytes,         st.prefix_cache_disk_used_bytes,
        st.prefix_cache_disk_written_bytes, st.prefix_cache_disk_entries,
        st.prefix_cache_volume_json,        vision,
        loop_json,                          bw.buffered(),
    });
}

/// The pack's revision as a JSON value: its id, or null for a legacy pack that names none.
fn packRevisionJson(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) ![]u8 {
    const rev = config.pack_revision orelse return allocator.dupe(u8, "null");
    return std.fmt.allocPrint(allocator, "{f}", .{json_text.Str{ .s = rev.id }});
}

test "packRevisionJson is the id, or null for a legacy pack" {
    const fx = arch_chat.Fixtures("qwen4");
    if (!@hasDecl(fx, "yarn")) return error.SkipZigTest;
    const stamped_json = try std.mem.concat(testing.allocator, u8, &.{ "{\"pack_revision\":{\"id\":\"2.0\"},", fx.yarn[1..] });
    defer testing.allocator.free(stamped_json);
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, stamped_json);
    defer cfg.deinit(testing.allocator);
    const stamped = try packRevisionJson(testing.allocator, &cfg);
    defer testing.allocator.free(stamped);
    try testing.expectEqualStrings("\"2.0\"", stamped);
    const legacy_cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    const legacy = try packRevisionJson(testing.allocator, &legacy_cfg);
    defer testing.allocator.free(legacy);
    try testing.expectEqualStrings("null", legacy);
}

/// `,"volume":{name,path,free_bytes,total_bytes}` for `/props settings.prefix_cache`; null fields when unavailable.
fn volumePropsJson(allocator: std.mem.Allocator, volume: disk_placement.CacheVolume) ![]u8 {
    var name_buf: [96]u8 = undefined;
    const name_json = if (volume.name) |name| try std.fmt.allocPrint(allocator, "{f}", .{js(name)}) else try allocator.dupe(u8, "null");
    defer allocator.free(name_json);
    const space_json = if (volume.space) |space|
        std.fmt.bufPrint(&name_buf, "\"free_bytes\":{d},\"total_bytes\":{d}", .{ space.free, space.total }) catch unreachable
    else
        "\"free_bytes\":null,\"total_bytes\":null";
    return std.fmt.allocPrint(allocator, ",\"volume\":{{\"name\":{s},\"path\":{f},{s}}}", .{ name_json, js(volume.path), space_json });
}

fn resolvePropsFastModel(io: std.Io, primary_id: ?[]const u8, cfg_buf: *[flag_value.MAX_FAST_MODEL_BYTES]u8) fast_model.FastModelResolution {
    const configured = server_state.configuredFastModel(io, cfg_buf);
    if (server_state.global_registry) |reg| {
        return reg.resolveFastModelWithProbe(configured, primary_id, .{ .log_fallback = false });
    }
    if (configured) |c| {
        return .{ .configured = c, .active = primary_id, .mode = .fallback_not_found };
    }
    return .{ .configured = null, .active = primary_id, .mode = .default_primary };
}

fn transferProps(a: std.mem.Allocator, identity: ?@import("cache_transfer.zig").Identity) ![]u8 {
    const adaptive = @import("adaptive_serving.zig");
    const rt = adaptive.current orelse return a.dupe(u8, "");
    const svc = adaptive.service(rt);
    const obj = try svc.renderPropsFor(a, rt.controller.cache_rdma, identity);
    defer a.free(obj);
    return std.fmt.allocPrint(a, ",{s}", .{obj[1 .. obj.len - 1]});
}

pub fn handleProps(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) !void {
    const config = lm.config.?;
    const ctx_len = bills_mlx.getEffectiveContextLength(config);
    const ctx_str = if (ctx_len > 0) blk: {
        break :blk try std.fmt.allocPrint(allocator, "{d}", .{ctx_len});
    } else try std.fmt.allocPrint(allocator, "0", .{});
    defer allocator.free(ctx_str);

    const safe_ctx = computeMaxSafeContext(config);

    // The allocators' counters (MLX's and the engine's), their reclaimable pools and their peaks.
    const cache_mem = gpu_mem.cacheBytes();
    const memory = try memoryLedger(allocator, config);
    defer allocator.free(memory.json);
    const process: ProcessMemory = .{
        .active = gpu_mem.activeBytes(),
        .peak = gpu_mem.peakBytes(),
        .metal = gpu_mem.metalAllocatedBytes(),
    };
    const active_mem = memory.active orelse process.active;
    const peak_mem = memory.peak orelse process.peak;

    // Free system RAM — same calc as the model-load pre-flight, so the app's
    // "Free RAM" line stays in lockstep with what gates a load.
    const available_mem = metrics.getAvailableMemBytes();

    // qwen4 n-gram table warm (F8) — the two module-level atomics are zero
    // whenever no table is warming, so the object is absent off qwen4_exp.
    const ngram_json = try ngramWarmPropsJson(allocator, arch_serve.warmBytes(.acquire), arch_serve.warmTotal(.acquire));
    defer allocator.free(ngram_json);
    const batching_json = try batchingPropsJson(allocator, request_admission.batchVerdictFor(lm), if (lm.config) |c| slot_admission.batchGroupCap(c) else sched_policy.MAX_BATCH_GROUP);
    defer allocator.free(batching_json);
    const volume = try disk_placement.cacheVolume(allocator);
    defer volume.deinit(allocator);
    const volume_json = try volumePropsJson(allocator, volume);
    defer allocator.free(volume_json);
    var settings = propsSettingsFor(lm);
    if (settings.loop.supported) {
        if (!settings.loop.baked_available) settings.loop.baked_available = loop_spec.hasBakedAdapter(stream.io, lm.path);
        loop_download.populateLoopProps(
            allocator,
            stream.io,
            &settings.loop,
            config.model_type,
            std.math.cast(u32, config.num_hidden_layers) orelse 0,
            std.math.cast(u32, config.hidden_size) orelse 0,
            lm.path,
            lm.from_hf_cache,
        );
    }
    settings.prefix_cache_volume_json = volume_json;
    const settings_json = try settingsPropsJson(allocator, settings);
    defer allocator.free(settings_json);
    const update_json = try update_mod.propsJson(allocator);
    defer allocator.free(update_json);
    const fallbacks_json = try templateFallbacksPropsJson(allocator, chat_mod.template_fallbacks.load(.monotonic));
    defer allocator.free(fallbacks_json);
    const revision_json = try packRevisionJson(allocator, config);
    defer allocator.free(revision_json);
    const transfer_json = try transferProps(allocator, config.cache_identity);
    defer allocator.free(transfer_json);
    var fast_cfg_buf: [flag_value.MAX_FAST_MODEL_BYTES]u8 = undefined;
    const fast_model_json = try fast_model.fastModelPropsJson(allocator, resolvePropsFastModel(stream.io, lm.id, &fast_cfg_buf));
    defer allocator.free(fast_model_json);
    const extra_json = try std.fmt.allocPrint(allocator, "{s}{s}{s}{s}{s}{s}{s},\"pack_revision\":{s}", .{ transfer_json, ngram_json, batching_json, settings_json, update_json, fallbacks_json, fast_model_json, revision_json });
    defer allocator.free(extra_json);

    const body = try renderPropsBody(allocator, config, request_policy.servedModelId(lm, config), ctx_str, active_mem, peak_mem, available_mem, safe_ctx, cache_mem, processKvCacheBytes(), process, memory.json, extra_json);
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

/// A load on the ledger's `memory.ledger` fragment, its `active_bytes` (the ledger's sum) and its `peak_bytes` (the
/// most that sum has been): one quantity. Empty and null for any other load, whose two are the allocators' readings.
fn memoryLedger(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) !struct { json: []u8, active: ?u64, peak: ?u64 } {
    const l = config.static_ledger orelse return .{ .json = try allocator.dupe(u8, ""), .active = null, .peak = null };
    const s = l.snapshot();
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try out.writer.writeAll(",\"ledger\":");
    try @import("billing/ledger.zig").writeJson(s, &out.writer);
    // Read after the snapshot, so never under its sum.
    return .{ .json = try out.toOwnedSlice(), .active = s.committed, .peak = l.peak() };
}

test "a load on the ledger's /props shows each line, the budget and what is committed, and its active_bytes is their sum" {
    const ledger = @import("billing/ledger.zig");
    var l: ledger.Ledger = .{};
    l.setBudget(10_000);
    try (ledger.ModelBill{ .weights = 6000, .static = 300, .arena = 700, .margin = 256 }).reserveOn(&l, null);
    try l.reserve(.parked, 900, null);
    var config = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    config.static_ledger = &l;
    const memory = try memoryLedger(testing.allocator, &config);
    defer testing.allocator.free(memory.json);
    try testing.expectEqual(@as(?u64, 8156), memory.active);
    try testing.expectEqual(@as(?u64, 8156), memory.peak);
    // A request's state came and went: the peak is the most the lines summed to, never the allocators' reading
    // beside the ledger's sum.
    try l.reserve(.state, 1500, null);
    l.release(.state, 1500);
    const after = try memoryLedger(testing.allocator, &config);
    defer testing.allocator.free(after.json);
    try testing.expectEqual(@as(?u64, 8156), after.active);
    try testing.expectEqual(@as(?u64, 9656), after.peak);
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", memory.active.?, after.peak.?, 0, 0, 0, 0, .{ .active = 99_000, .peak = 120_000, .metal = 105_000 }, memory.json, "");
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const mem = parsed.value.object.get("memory").?.object;
    try testing.expectEqual(@as(i64, 8156), mem.get("active_bytes").?.integer);
    try testing.expectEqual(@as(i64, 9656), mem.get("peak_bytes").?.integer);
    try testing.expectEqual(@as(i64, 99_000), mem.get("process_active_bytes").?.integer);
    try testing.expectEqual(@as(i64, 120_000), mem.get("process_peak_bytes").?.integer);
    try testing.expectEqual(@as(i64, 105_000), mem.get("process_metal_bytes").?.integer);
    const led = mem.get("ledger").?.object;
    try testing.expectEqual(@as(i64, 10_000), led.get("budget").?.integer);
    try testing.expectEqual(@as(i64, 8156), led.get("committed").?.integer);
    const lines = led.get("lines").?.object;
    try testing.expectEqual(@as(i64, 6000), lines.get("weights").?.integer);
    try testing.expectEqual(@as(i64, 700), lines.get("arena").?.integer);
    try testing.expectEqual(@as(i64, 900), lines.get("parked").?.integer);
    try testing.expectEqual(@as(i64, 256), lines.get("margin").?.integer);
    // Any other load shows no ledger and reads its allocators.
    config.static_ledger = null;
    const none = try memoryLedger(testing.allocator, &config);
    defer testing.allocator.free(none.json);
    try testing.expectEqualStrings("", none.json);
    try testing.expectEqual(@as(?u64, null), none.active);
    try testing.expectEqual(@as(?u64, null), none.peak);
}

test "/props total_slots is the rows the load serves at once" {
    var config = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    for ([_]u32{ 1, 4 }) |rows| {
        config.max_concurrent = rows;
        const body = try renderPropsBody(testing.allocator, &config, "", "4096", 0, 0, 0, 0, 0, 0, .{}, "", "");
        defer testing.allocator.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(i64, rows), parsed.value.object.get("total_slots").?.integer);
    }
}

/// Memory-only `/props` for a boot with no default chat model (headless
/// media-gen serving). Same `memory` object shape as `renderPropsBody` —
/// `MemoryInfo.parse` client-side reads only that key — with the model
/// fields omitted (there is no model config to describe).
pub fn handlePropsNoModel(allocator: std.mem.Allocator, stream: *Conn) !void {
    const process: ProcessMemory = .{
        .active = gpu_mem.activeBytes(),
        .peak = gpu_mem.peakBytes(),
        .metal = gpu_mem.metalAllocatedBytes(),
    };
    const available_mem = metrics.getAvailableMemBytes();
    const memory = try renderMemoryObject(allocator, process.active, process.peak, available_mem, 0, gpu_mem.cacheBytes(), processKvCacheBytes(), process, "");
    defer allocator.free(memory);
    const update_json = try update_mod.propsJson(allocator);
    defer allocator.free(update_json);
    const transfer_json = try transferProps(allocator, null);
    defer allocator.free(transfer_json);
    var fast_cfg_buf: [flag_value.MAX_FAST_MODEL_BYTES]u8 = undefined;
    const fast_model_json = try fast_model.fastModelPropsJson(allocator, resolvePropsFastModel(stream.io, null, &fast_cfg_buf));
    defer allocator.free(fast_model_json);
    const body = try std.fmt.allocPrint(allocator,
        \\{{"total_slots":{d},"memory":{s},"batching":{{"supported":false,"reason":"no_model","max_group":{d}}}{s}{s}{s}}}
    , .{ resolvedTotalSlots(null), memory, sched_policy.MAX_BATCH_GROUP, update_json, transfer_json, fast_model_json });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

test "a video-capable vision model advertises video beside image, loaded or not" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    const Case = struct { config_json: []const u8, video_token_id: u32, want: []const u8 };
    for ([_]Case{
        .{ .config_json = "{\"model_type\":\"qwen4_exp\",\"vision_config\":{},\"video_token_id\":151656}", .video_token_id = 151656, .want = "\"input_modalities\":[\"text\",\"image\",\"video\"]" },
        .{ .config_json = "{\"model_type\":\"qwen4_exp\",\"vision_config\":{}}", .video_token_id = 0, .want = "\"input_modalities\":[\"text\",\"image\"]" },
    }) |c| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = c.config_json });
        var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .video_token_id = c.video_token_id };
        var entry = model_registry_mod.LoadedModel{
            .allocator = t.allocator,
            .id = "m",
            .path = path,
            .bytes_on_disk = 0,
            .arch_hint = .static("qwen4_exp"),
            .config = &cfg,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = &chat_cfg,
            .vision_encoder = @ptrFromInt(0x1000),
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .ready,
            .error_name = null,
        };
        const loaded = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(loaded);
        try t.expect(std.mem.indexOf(u8, loaded, c.want) != null);
        entry.state = .unloaded;
        entry.config = null;
        entry.chat_config = null;
        entry.vision_encoder = null;
        const stub = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(stub);
        try t.expect(std.mem.indexOf(u8, stub, c.want) != null);
    }
}

// --- /props payload regression ------------------------------------------------
//
// The `chat_template` field used to be emitted by /props for llama.cpp
// server-compat clients. Our own Swift app never read it, and stock chat
// templates are 10–100 KB of Jinja — that's wasted bandwidth on every poll.
// `renderPropsBody` is the pure body-builder behind `handleProps`; these
// tests pin the schema so a future "let's add it back" can't slip through
// without flipping these assertions intentionally.

test "renderPropsBody omits chat_template" {
    var config = model_mod.ModelConfig{};
    config.vocab_size = 32000;
    config.hidden_size = 4096;
    config.num_hidden_layers = 32;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    config.quant_bits = 4;
    config.quant_group_size = 64;
    config.max_position_embeddings = 8192;
    config.model_type = "not_a_served_arch";

    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 0, .{}, "", "");
    defer testing.allocator.free(body);

    try testing.expect(std.mem.indexOf(u8, body, "\"chat_template\"") == null);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    parsed.deinit();
}

test "queryModel: GET /props?model=<id> routes to that model, percent-decoded, and flags oversized" {
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings("mlx-community/Qwen3.5-0.8B", request_parse.queryModel(&buf, "/props?x=1&model=mlx-community%2FQwen3.5-0.8B").ok);
    try testing.expect(request_parse.queryModel(&buf, "/props") == .absent);
    try testing.expect(request_parse.queryModel(&buf, "/props?models=a") == .absent);
    var long_path: [13 + 513]u8 = undefined;
    @memcpy(long_path[0..13], "/props?model=");
    @memset(long_path[13..], 'x');
    try testing.expect(request_parse.queryModel(&buf, &long_path) == .too_long);
}

test "settingsPropsJson: /props names the vision choice and a streamed tower's bill" {
    const frag = try settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "8", .prefill_chunk = 2048, .mtp_loaded = false, .mtp_default_on = false, .mtp_depth = 0, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "none", .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 0, .vision = .{ .loaded = true, .source = "--vision", .tower_bytes = 493_389_824, .encode_bytes = 5_000_000_000 } });
    defer testing.allocator.free(frag);
    var config = model_mod.ModelConfig{};
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1, 2, 3, 4, 5, 0, .{}, "", frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const vision = parsed.value.object.get("settings").?.object.get("vision").?.object;
    try testing.expect(vision.get("loaded").?.bool);
    try testing.expectEqualStrings("--vision", vision.get("source").?.string);
    try testing.expectEqual(@as(i64, 493_389_824), vision.get("streamed_tower_bytes").?.integer);
    try testing.expectEqual(@as(i64, 5_000_000_000), vision.get("streamed_encode_bytes").?.integer);
}

test "settingsPropsJson: prefix_cache.volume names the cache volume, or nulls when it is unavailable" {
    const a = testing.allocator;
    const Case = struct { volume: disk_placement.CacheVolume, name: ?[]const u8, free: ?i64 };
    var path_a = "/Volumes/Ext \"SSD\"/kv-cache".*;
    var name_a = "Ext \"SSD\"".*;
    var path_b = "/Volumes/Gone/kv-cache".*;
    for ([_]Case{
        .{ .volume = .{ .path = &path_a, .name = &name_a, .space = .{ .free = 7 << 30, .total = 10 << 30 } }, .name = "Ext \"SSD\"", .free = 7 << 30 },
        .{ .volume = .{ .path = &path_b }, .name = null, .free = null },
    }) |c| {
        const vol = try volumePropsJson(a, c.volume);
        defer a.free(vol);
        const frag = try settingsPropsJson(a, .{ .engine = "mlx", .kv_quant = "8", .prefill_chunk = 1, .mtp_loaded = false, .mtp_default_on = false, .mtp_depth = 0, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "none", .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 1, .prefix_cache_volume_json = vol });
        defer a.free(frag);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, frag[",\"settings\":".len..], .{});
        defer parsed.deinit();
        const v = parsed.value.object.get("prefix_cache").?.object.get("volume").?.object;
        try testing.expectEqualStrings(c.volume.path, v.get("path").?.string);
        if (c.name) |n| try testing.expectEqualStrings(n, v.get("name").?.string) else try testing.expect(v.get("name").? == .null);
        if (c.free) |f| {
            try testing.expectEqual(f, v.get("free_bytes").?.integer);
            try testing.expectEqual(@as(i64, 10 << 30), v.get("total_bytes").?.integer);
        } else {
            try testing.expect(v.get("free_bytes").? == .null and v.get("total_bytes").? == .null);
        }
    }
}

test "volumePropsJson formats maxInt(u64) free_bytes and total_bytes without overflowing" {
    const a = testing.allocator;
    var path = "/Volumes/Huge".*;
    var name = "Huge".*;
    const vol = try volumePropsJson(a, .{
        .path = &path,
        .name = &name,
        .space = .{ .free = std.math.maxInt(u64), .total = std.math.maxInt(u64) },
    });
    defer a.free(vol);
    try testing.expectEqualStrings(
        ",\"volume\":{\"name\":\"Huge\",\"path\":\"/Volumes/Huge\",\"free_bytes\":18446744073709551615,\"total_bytes\":18446744073709551615}",
        vol,
    );
}

test "settingsPropsJson: /props names the effective serving settings a benchmark ran under" {
    const frag = try settingsPropsJson(testing.allocator, .{
        .engine = "mlx",
        .kv_quant = "4",
        .kv_cache = trunk.KvCacheChoice.resolve(null, trunk.KVQuantConfig.affine(4)),
        .prefill_chunk = 8192,
        .mtp_loaded = true,
        .mtp_default_on = true,
        .mtp_choice = model_settings.MtpChoice.resolve(true, false, true),
        .mtp_depth = 3,
        .mtp_depth_source = "--mtp-min-depth/--mtp-max-depth",
        .mtp_adaptive = false,
        .max_mtp_ctx = 32768,
        .drafter = "none",
        .max_concurrent = 4,
        .prefix_cache_mem_bytes = 2048,
        .prefix_cache_disk_bytes = 0,
    });
    defer testing.allocator.free(frag);
    var config = model_mod.ModelConfig{};
    config.model_type = "not_a_served_arch";
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1, 2, 3, 4, 5, 0, .{}, "", frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const st = (parsed.value.object.get("settings") orelse return error.MissingSettings).object;
    try testing.expectEqualStrings(version_mod.current, st.get("version").?.string);
    try testing.expectEqualStrings("4", st.get("kv_quant").?.string);
    const kv_cache = st.get("kv_cache").?.object;
    try testing.expectEqualStrings("kv4", kv_cache.get("scheme").?.string);
    try testing.expectEqualStrings("model-settings.json", kv_cache.get("source").?.string);
    try testing.expect(st.get("kv_attn_mode") == null);
    try testing.expect(st.get("decode_attn_quant") == null);
    const mtp = st.get("mtp").?.object;
    try testing.expect(mtp.get("default_on").?.bool);
    try testing.expectEqualStrings("--mtp", mtp.get("source").?.string);
    try testing.expect(mtp.get("acceptance") == null);
    try testing.expectEqual(@as(i64, 32768), mtp.get("max_ctx").?.integer);
    try testing.expectEqual(@as(i64, 3), mtp.get("depth").?.integer);
    try testing.expectEqualStrings("--mtp-min-depth/--mtp-max-depth", mtp.get("depth_source").?.string);
    try testing.expect(!mtp.get("adaptive").?.bool);
    try testing.expect(st.get("pld") == null);
    try testing.expectEqual(@as(i64, 4), st.get("max_concurrent").?.integer);
    try testing.expect(st.get("prefix_cache").?.object.get("ram_enabled").?.bool);

    const used = try settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "8", .prefill_chunk = 4096, .mtp_loaded = false, .mtp_default_on = false, .mtp_depth = 0, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "none", .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 20 << 30, .prefix_cache_disk_used_bytes = 3 << 30, .prefix_cache_disk_written_bytes = 7 << 30, .prefix_cache_disk_entries = 5, .prefix_cache_ram_enabled = false });
    defer testing.allocator.free(used);
    var up = try std.json.parseFromSlice(std.json.Value, testing.allocator, used[",\"settings\":".len..], .{});
    defer up.deinit();
    const pc = up.value.object.get("prefix_cache").?.object;
    try testing.expectEqual(@as(i64, 20 << 30), pc.get("disk_bytes").?.integer);
    try testing.expectEqual(@as(i64, 3 << 30), pc.get("disk_used_bytes").?.integer);
    try testing.expectEqual(@as(i64, 7 << 30), pc.get("disk_written_bytes").?.integer);
    try testing.expectEqual(@as(i64, 5), pc.get("disk_entries").?.integer);

    const exact = try settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "q4", .prefill_chunk = 4096, .mtp_loaded = false, .mtp_default_on = false, .mtp_depth = 3, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "dflash", .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 4096, .prefix_cache_ram_enabled = false });
    defer testing.allocator.free(exact);
    var ep = try std.json.parseFromSlice(std.json.Value, testing.allocator, exact[",\"settings\":".len..], .{});
    defer ep.deinit();
    try testing.expect(!ep.value.object.get("prefix_cache").?.object.get("ram_enabled").?.bool);
    try testing.expectEqual(@as(i64, 0), ep.value.object.get("prefix_cache").?.object.get("mem_bytes").?.integer);
}

test "templateFallbacksPropsJson: /props counts renders that fell back to the generic format" {
    const frag = try templateFallbacksPropsJson(testing.allocator, 3);
    defer testing.allocator.free(frag);
    var config = model_mod.ModelConfig{};
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1, 2, 3, 4, 5, 0, .{}, "", frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 3), parsed.value.object.get("template_fallbacks").?.integer);
}

test "ngramWarmPropsJson: /props names how far the qwen4 ngram warm has got" {
    const none = try ngramWarmPropsJson(testing.allocator, 0, 0);
    defer testing.allocator.free(none);
    try testing.expectEqualStrings("", none);

    const frag = try ngramWarmPropsJson(testing.allocator, 17_179_869_184, 54_975_581_388);
    defer testing.allocator.free(frag);
    try testing.expectEqualStrings(",\"ngram_warm\":{\"bytes\":17179869184,\"total\":54975581388}", frag);

    var config = model_mod.ModelConfig{};
    config.model_type = "qwen4_exp";
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1, 2, 3, 4, 5, 0, .{}, "", frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const w = (parsed.value.object.get("ngram_warm") orelse return error.MissingNgramWarm).object;
    try testing.expectEqual(@as(i64, 17_179_869_184), w.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, 54_975_581_388), w.get("total").?.integer);
}

test "renderPropsBody keeps fields the Swift app + integration tests rely on" {
    var config = model_mod.ModelConfig{};
    config.model_type = "not_a_served_arch";
    config.vocab_size = 32000;
    config.hidden_size = 4096;
    config.num_hidden_layers = 32;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    config.quant_bits = 4;
    config.quant_group_size = 64;
    config.max_position_embeddings = 8192;

    const proc: ProcessMemory = .{ .active = 77_000, .peak = 88_000, .metal = 99_000 };
    const body = try renderPropsBody(testing.allocator, &config, "", "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 8888, proc, "", "");
    defer testing.allocator.free(body);

    // Hit every field a known consumer reads.
    try testing.expect(std.mem.indexOf(u8, body, "\"n_ctx\":4096") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"total_slots\":1") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"model_info\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"active_bytes\":1234") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"peak_bytes\":5678") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"available_bytes\":9000000000") != null); // Swift fetchProps (Free RAM line)
    try testing.expect(std.mem.indexOf(u8, body, "\"max_safe_context\":16384") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"total_bytes\":") != null); // the web page's memory ceiling
    // #110: the panel showed 19.6 GB (active) while the process held 81 GB.
    // The missing 61 GB was MLX's reclaimable buffer pool, which nothing we
    // expose reported — so the bug was invisible from every surface.
    try testing.expect(std.mem.indexOf(u8, body, "\"cache_bytes\":4321") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"kv_cache_bytes\":8888") != null); // llmtop
    try testing.expect(std.mem.indexOf(u8, body, "\"owned_bytes\":") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"process_active_bytes\":77000") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"process_peak_bytes\":88000") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"process_metal_bytes\":99000") != null);

    // Headless renderMemoryObject carries the exact same process-wide keys.
    const headless = try renderMemoryObject(testing.allocator, 77_000, 88_000, 9_000_000_000, 0, 4321, 8888, proc, "");
    defer testing.allocator.free(headless);
    var parsed_headless = try std.json.parseFromSlice(std.json.Value, testing.allocator, headless, .{});
    defer parsed_headless.deinit();
    const hm = parsed_headless.value.object;
    try testing.expectEqual(@as(i64, 77_000), hm.get("active_bytes").?.integer);
    try testing.expectEqual(@as(i64, 77_000), hm.get("process_active_bytes").?.integer);
    try testing.expectEqual(@as(i64, 88_000), hm.get("process_peak_bytes").?.integer);
    try testing.expectEqual(@as(i64, 99_000), hm.get("process_metal_bytes").?.integer);

    // total_slots reflects resolved config.max_concurrent (clamped >= 1), and no-model falls back to server max_concurrent/1.
    config.max_concurrent = 4;
    const body4 = try renderPropsBody(testing.allocator, &config, "", "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 8888, proc, "", "");
    defer testing.allocator.free(body4);
    try testing.expect(std.mem.indexOf(u8, body4, "\"total_slots\":4") != null);

    config.max_concurrent = 0;
    const body0 = try renderPropsBody(testing.allocator, &config, "", "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 8888, proc, "", "");
    defer testing.allocator.free(body0);
    try testing.expect(std.mem.indexOf(u8, body0, "\"total_slots\":1") != null);

    const saved_flag = server_state.max_concurrent_flag;
    const saved_file = server_state.maxConcurrentFile();
    const saved_val = server_state.max_concurrent;
    defer {
        server_state.max_concurrent_flag = saved_flag;
        server_state.setMaxConcurrentFile(saved_file);
        server_state.max_concurrent = saved_val;
    }
    server_state.max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);
    server_state.max_concurrent = 1;
    try testing.expectEqual(@as(u32, 1), resolvedTotalSlots(null));
    server_state.setMaxConcurrentFile(3);
    try testing.expectEqual(@as(u32, 3), resolvedTotalSlots(null));
    server_state.max_concurrent_flag = 6;
    try testing.expectEqual(@as(u32, 6), resolvedTotalSlots(null));
}

test "/v1/models rows, loaded or not, name each model's effort words and the one a silent request runs at" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    const t = std.testing;
    const io = t.io;
    const saved = effort_mod.think_effort_flag;
    defer effort_mod.think_effort_flag = saved;
    effort_mod.think_effort_flag = null;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    const Case = struct { arch: []const u8, gen: []const u8, want: []const u8 };
    inline for ([_]Case{
        .{ .arch = "qwen4_exp", .gen = "{}", .want = ",\"reasoning_efforts\":[\"off\",\"low\",\"medium\",\"xhigh\"],\"reasoning_effort_budgets\":{\"low\":2048,\"medium\":8192},\"reasoning_effort_values\":{\"low\":\"low\",\"medium\":\"medium\",\"xhigh\":\"xhigh\"},\"default_reasoning_effort\":\"medium\"" },
        .{ .arch = "qwen4_exp", .gen = "{\"default_chat_template_kwargs\":{\"enable_thinking\":true}}", .want = ",\"default_reasoning_effort\":\"medium\"" },
        .{ .arch = "qwen4_exp", .gen = "{\"default_chat_template_kwargs\":{\"enable_thinking\":false}}", .want = ",\"default_reasoning_effort\":\"off\"" },
        .{ .arch = "mimo_v2", .gen = "{}", .want = ",\"reasoning_efforts\":[\"off\",\"on\"],\"reasoning_effort_budgets\":{},\"reasoning_effort_values\":{},\"default_reasoning_effort\":\"on\"" },
        .{ .arch = "glm5_next", .gen = "{}", .want = ",\"reasoning_efforts\":[\"low\",\"high\",\"max\"],\"reasoning_effort_budgets\":{},\"reasoning_effort_values\":{\"low\":\"low\",\"high\":\"high\",\"max\":\"max\"},\"default_reasoning_effort\":\"high\"" },
        .{ .arch = "deepseek_v41", .gen = "{}", .want = ",\"reasoning_efforts\":[\"off\",\"low\",\"medium\",\"high\",\"xhigh\",\"max\"],\"reasoning_effort_budgets\":{},\"reasoning_effort_values\":{\"low\":50,\"medium\":62,\"high\":75,\"xhigh\":87,\"max\":100},\"default_reasoning_effort\":\"high\"" },
    }) |c| {
        const config_json = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"{s}\"}}", .{c.arch});
        defer t.allocator.free(config_json);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
        try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = c.gen });
        var cfg = model_mod.ModelConfig{ .model_type = c.arch, .gen_enable_thinking = (try model_parse.parseGenerationDefaultsFromJson(c.gen)).enable_thinking };
        var entry = model_registry_mod.LoadedModel{
            .allocator = t.allocator,
            .id = "m",
            .path = path,
            .bytes_on_disk = 0,
            .arch_hint = .static(c.arch),
            .config = &cfg,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = &chat_cfg,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .ready,
            .error_name = null,
        };
        const loaded = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(loaded);
        try t.expect(std.mem.indexOf(u8, loaded, c.want) != null);
        entry.state = .unloaded;
        entry.config = null;
        entry.chat_config = null;
        const stub = try renderModelEntry(t.allocator, io, &entry);
        defer t.allocator.free(stub);
        try t.expect(std.mem.indexOf(u8, stub, c.want) != null);
    }
}

test "/v1/models rows stay valid JSON for a model id and error name with a quote, a backslash and a control character" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    const hostile = "q\"b\\c\x01d";
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = hostile,
        .path = path,
        .bytes_on_disk = 0,
        .arch_hint = .static("example_arch"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const loaded = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(loaded);
    const row = try std.json.parseFromSlice(std.json.Value, t.allocator, loaded, .{});
    defer row.deinit();
    try t.expectEqualStrings(hostile, row.value.object.get("id").?.string);

    entry.state = .error_state;
    entry.config = null;
    entry.chat_config = null;
    entry.error_name = "bad\"name\\\n";
    const stub = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(stub);
    const stub_row = try std.json.parseFromSlice(std.json.Value, t.allocator, stub, .{});
    defer stub_row.deinit();
    try t.expectEqualStrings(hostile, stub_row.value.object.get("id").?.string);
    try t.expectEqualStrings("bad\"name\\\n", stub_row.value.object.get("error").?.string);
}

test "/props stays valid JSON when a settings label carries a quote, a backslash and a control character" {
    const t = std.testing;
    const hostile = "--x \"a\\b\x01\"";
    const json = try settingsPropsJson(t.allocator, .{
        .engine = "mlx",
        .kv_quant = "8",
        .prefill_chunk = 1,
        .mtp_loaded = false,
        .mtp_default_on = false,
        .mtp_depth = 0,
        .mtp_depth_source = hostile,
        .mtp_adaptive = false,
        .max_mtp_ctx = 0,
        .drafter = "none",
        .max_concurrent = 1,
        .prefix_cache_mem_bytes = 0,
        .prefix_cache_disk_bytes = 0,
        .vision = .{ .source = hostile },
    });
    defer t.allocator.free(json);
    const doc = try std.fmt.allocPrint(t.allocator, "{{{s}}}", .{json[1..]});
    defer t.allocator.free(doc);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, doc, .{});
    defer parsed.deinit();
    const settings = parsed.value.object.get("settings").?.object;
    try t.expectEqualStrings(hostile, settings.get("mtp").?.object.get("depth_source").?.string);
    try t.expectEqualStrings(hostile, settings.get("vision").?.object.get("source").?.string);
}

fn testQuantizationModelRow(comptime model_type: []const u8, k: ?u8, expected: []const u8, loaded: bool) !void {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..path_len];
    const expert = if (k) |rate| try std.fmt.allocPrint(t.allocator, ",\"expert_quant\":{{\"format\":\"exl3\",\"codebook\":\"mcg\",\"k\":{d}}}", .{rate}) else try t.allocator.dupe(u8, "");
    defer t.allocator.free(expert);
    const raw = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"{s}\",\"quantization\":{{\"bits\":8,\"group_size\":64}}{s}}}", .{ model_type, expert });
    defer t.allocator.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = raw });
    const cfg = model_mod.ModelConfig{ .model_type = model_type, .quant_bits = 8, .expert_layout = if (k != null) .exl3_k4 else .quantized_split, .expert_quant_rate = .{ .n = if (k) |rate| rate * 16 else 64 } };
    if (loaded) {
        const label = try modelQuantizationLabel(t.allocator, &cfg);
        defer t.allocator.free(label);
        try t.expectEqualStrings(expected, label);
        return;
    }
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "test-pack",
        .path = path,
        .bytes_on_disk = 0,
        .arch_hint = .static(model_type),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, row, .{});
    defer parsed.deinit();
    try t.expectEqualStrings(expected, parsed.value.object.get("meta").?.object.get("quantization").?.string);
}

test "model quantization label K3 loaded and unloaded" {
    try testQuantizationModelRow("qwen4_exp", 3, "EXL3 3bpw experts, 8-bit dense", true);
    try testQuantizationModelRow("qwen4_exp", 3, "EXL3 3bpw experts, 8-bit dense", false);
}

test "model quantization label K4 loaded and unloaded" {
    try testQuantizationModelRow("qwen4_exp", 4, "EXL3 4bpw experts, 8-bit dense", true);
    try testQuantizationModelRow("qwen4_exp", 4, "EXL3 4bpw experts, 8-bit dense", false);
}

fn testStqLabel(trunk_k: ?u8, expected: []const u8) !void {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const block = "{{\"format\":\"stq\",\"k\":{d},\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}}";
    const trunk_part = if (trunk_k) |k| try std.fmt.allocPrint(t.allocator, ",\"trunk_quant\":" ++ block, .{k}) else try t.allocator.dupe(u8, "");
    defer t.allocator.free(trunk_part);
    const raw = try std.fmt.allocPrint(t.allocator, "{{\"model_type\":\"qwen4_exp\",\"quantization\":{{\"bits\":8,\"group_size\":64}},\"expert_quant\":" ++ block ++ "{s}}}", .{ @as(u8, 5), trunk_part });
    defer t.allocator.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = raw });
    const cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .quant_bits = 8,
        .expert_layout = .exl3_k4,
        .expert_quant_rate = .{ .n = 80 },
        .expert_quant_codebook = .spec1,
        .trunk_quant_rate = if (trunk_k) |k| .{ .n = @as(u32, k) * 16 } else null,
    };
    const label = try modelQuantizationLabel(t.allocator, &cfg);
    defer t.allocator.free(label);
    try t.expectEqualStrings(expected, label);
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "test-pack",
        .path = path,
        .bytes_on_disk = 0,
        .arch_hint = .static("qwen4_exp"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const row = try renderModelEntry(t.allocator, io, &entry);
    defer t.allocator.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, row, .{});
    defer parsed.deinit();
    try t.expectEqualStrings(expected, parsed.value.object.get("meta").?.object.get("quantization").?.string);
}

test "model quantization label: an STQ pack names its format, its highest expert rate and its trellis trunk, loaded and unloaded" {
    try testStqLabel(6, "STQ experts up to 5bpw, 6-bit STQ trunk");
    try testStqLabel(null, "STQ experts up to 5bpw, 8-bit dense");
}

test "model quantization label affine unchanged" {
    try testQuantizationModelRow("qwen4_exp", null, "8-bit", true);
    try testQuantizationModelRow("qwen4_exp", null, "8-bit", false);
}

test "models row: meta.pack_update appears only for a pack with a newer published revision" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .model_type = "example_arch", .quant_bits = 8 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = t.allocator };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "test-pack",
        .path = "/pack-update-test/ready-row",
        .bytes_on_disk = 0,
        .arch_hint = .static("example_arch"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const bare = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(bare);
    try t.expect(std.mem.indexOf(u8, bare, "pack_update") == null);

    pack_update.record(t.io, entry.path, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull example-pack" } });
    const row = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, row, .{});
    defer parsed.deinit();
    const up = parsed.value.object.get("meta").?.object.get("pack_update").?.object;
    try t.expectEqualStrings("1.0", up.get("current").?.string);
    try t.expectEqualStrings("2.0", up.get("latest").?.string);
    try t.expectEqualStrings("sushi pull example-pack", up.get("command").?.string);

    pack_update.record(t.io, entry.path, .current);
    const after = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(after);
    try t.expect(std.mem.indexOf(u8, after, "pack_update") == null);
}

test "models_api: streamingRowPartWith emits memory_budget_gb and weight_budget_gb cleanly" {
    const t = std.testing;
    var buf: [160]u8 = undefined;
    try t.expectEqualStrings(
        ",\"streaming\":true,\"memory_budget_gb\":45.5,\"weight_budget_gb\":40.5,\"ssd_budget_gb\":40",
        streamingRowPartWith(&buf, true, false, 455, 405, 40),
    );
    try t.expectEqualStrings(
        ",\"streaming\":true,\"streaming_required\":true,\"memory_budget_gb\":46,\"weight_budget_gb\":40",
        streamingRowPartWith(&buf, true, true, 460, 400, 0),
    );
    try t.expectEqualStrings(
        ",\"streaming\":true,\"ssd_budget_gb\":41",
        streamingRowPartWith(&buf, true, false, 0, 0, 41),
    );
    const props = try settingsPropsJson(t.allocator, .{
        .engine = "sushi-cooler",
        .kv_quant = "8",
        .prefill_chunk = 2048,
        .mtp_loaded = false,
        .mtp_default_on = false,
        .mtp_depth = 0,
        .mtp_adaptive = false,
        .max_mtp_ctx = 0,
        .drafter = "none",
        .max_concurrent = 1,
        .prefix_cache_mem_bytes = 0,
        .prefix_cache_disk_bytes = 0,
        .memory_budget_tenths = 530,
        .weight_budget_tenths = 405,
    });
    defer t.allocator.free(props);
    try t.expect(std.mem.indexOf(u8, props, ",\"memory_budget_gb\":53,\"weight_budget_gb\":40.5}") != null);

    // P2-1: ready model loaded with --memory-budget-gb 53 only (solved expert_ssd_budget_bytes > 0) must NOT emit "ssd_budget_gb".
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    cfg.expert_streaming = true;
    cfg.expert_memory_budget_tenths = 530;
    cfg.expert_weight_budget_tenths = 0;
    cfg.expert_ssd_budget_bytes = 42 << 30;
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = t.allocator,
    };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "qwen-mem-only",
        .path = "/tmp/qwen-mem-only",
        .bytes_on_disk = 96 << 30,
        .arch_hint = .static("qwen4_exp"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 42 << 30,
        .state = .ready,
        .error_name = null,
    };
    const row_json = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(row_json);
    try t.expect(std.mem.indexOf(u8, row_json, "\"memory_budget_gb\":53") != null);
    try t.expect(std.mem.indexOf(u8, row_json, "\"ssd_budget_gb\"") == null);
    try t.expect(std.mem.indexOf(u8, row_json, "\"weight_budget_gb\"") == null);
}

test "models_api: renderLoadPreviewEntry emits valid JSON for donor cede, unload, and pinned refusal" {
    const t = std.testing;
    var donor_entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "donor\"a",
        .path = "/preview/donor",
        .bytes_on_disk = 55,
        .arch_hint = .static("example_arch"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 1,
        .bytes_resident = 55,
        .state = .ready,
        .error_name = null,
    };
    var target_entry = donor_entry;
    target_entry.id = "target-b";
    target_entry.state = .unloaded;
    target_entry.bytes_resident = 0;

    const pol: residency_policy.Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220,
    };
    const cede = [_]model_registry_mod.ModelRegistry.PreviewDonor{.{
        .entry = &donor_entry,
        .idle_bytes = 140,
        .parked_bytes = 5,
        .total_bytes = 145,
        .budget_before = 215,
        .budget_after = 70,
        .floor_bytes = 65,
    }};
    const cede_json = try renderLoadPreviewEntry(
        t.allocator,
        &target_entry,
        .{ .estimate_bytes = 150, .on_ledger = true, .kv_offload_ssd = .{ .fits = true, .context_tokens = 4096 }, .auto_capped = true },
        .{ .policy = pol, .fits = true, .cede_len = 1, .total_cede_bytes = 145, .idle_cede_bytes = 140, .parked_cede_bytes = 5 },
        &.{},
        &cede,
        &.{},
        true,
    );
    defer t.allocator.free(cede_json);
    var parsed_cede = try std.json.parseFromSlice(std.json.Value, t.allocator, cede_json, .{});
    defer parsed_cede.deinit();
    const co = parsed_cede.value.object;
    try t.expectEqualStrings("target-b", co.get("model").?.string);
    try t.expect(co.get("fits").?.bool);
    try t.expect(co.get("kv_offload_ssd").?.object.get("auto_capped").?.bool);
    try t.expect(co.get("reason").? == .null);
    try t.expectEqual(@as(usize, 0), co.get("unload").?.array.items.len);
    try t.expectEqual(@as(usize, 1), co.get("cede").?.array.items.len);
    const c0 = co.get("cede").?.array.items[0].object;
    try t.expectEqualStrings("donor\"a", c0.get("id").?.string);
    try t.expectEqual(@as(i64, 145), c0.get("bytes").?.integer);
    try t.expectEqual(@as(i64, 140), c0.get("idle_bytes").?.integer);
    try t.expectEqual(@as(i64, 5), c0.get("parked_bytes").?.integer);
    try t.expect(c0.get("flushes_parked").?.bool);
    try t.expectEqual(@as(i64, 220), co.get("caps").?.object.get("static_ceiling_bytes").?.integer);

    // Pinned refusal renders reason, pinned list, and bounds.
    const pinned = [_]*LoadedModel{&donor_entry};
    const refuse_json = try renderLoadPreviewEntry(
        t.allocator,
        &target_entry,
        .{ .estimate_bytes = 160, .on_ledger = true },
        .{ .policy = pol, .fits = false, .refusal_reason = .memory_cap, .bounds = .{ .cap = 220, .held = 65 }, .pinned_len = 1 },
        &.{},
        &.{},
        &pinned,
        false,
    );
    defer t.allocator.free(refuse_json);
    var parsed_ref = try std.json.parseFromSlice(std.json.Value, t.allocator, refuse_json, .{});
    defer parsed_ref.deinit();
    const ro = parsed_ref.value.object;
    try t.expect(!ro.get("fits").?.bool);
    try t.expectEqualStrings("memory_cap", ro.get("reason").?.string);
    try t.expectEqualStrings("donor\"a", ro.get("pinned").?.array.items[0].string);
    try t.expectEqual(@as(i64, 220), ro.get("bounds").?.object.get("cap").?.integer);
    try t.expect(ro.get("caps") == null);
}

test "models_api: estimateForPreview classifies ledger eligibility across quantized, unquantized, cooler opt-out, and empty arch_hint stubs" {
    const t = std.testing;
    const io = t.io;
    const arch_reg = @import("arch/registry.zig");

    const saved_test_cooler = server_state.server_config.test_on_cooler;
    const saved_global_sch = server_state.global_scheduler;
    const saved_cooler_off = model_mod.cooler_off;
    defer {
        server_state.server_config.test_on_cooler = saved_test_cooler;
        server_state.global_scheduler = saved_global_sch;
        model_mod.cooler_off = saved_cooler_off;
    }
    server_state.global_scheduler = null;
    server_state.server_config.test_on_cooler = true;
    model_mod.cooler_off = .empty;

    var empty_settings = try model_settings.parse(t.allocator, "{}");
    defer empty_settings.deinit();

    const spec1_eq = "{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}";
    const spec1_tq = "{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}";
    const mcg_eq = "{\"format\":\"exl3\",\"k\":2.5,\"codebook\":\"mcg\"}";
    const mcg_tq = "{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\"}";

    const Helper = struct {
        fn makePack(
            dir_name: []const u8,
            parent: std.Io.Dir,
            cfg_json: []const u8,
            index_json: ?[]const u8,
            path_buf: *[std.fs.max_path_bytes]u8,
        ) ![]const u8 {
            try parent.createDir(io, dir_name, .default_dir);
            var sub = try parent.openDir(io, dir_name, .{});
            defer sub.close(io);
            try sub.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
            if (index_json) |idx| {
                try sub.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
            }
            const len = try sub.realPath(io, path_buf);
            return path_buf[0..len];
        }
    };

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    var case_name: []const u8 = "init";
    errdefer std.debug.print("estimateForPreview failed at case={s}\n", .{case_name});

    if (comptime @hasField(arch_reg.Tag, "qwen4")) {
        // 1. qwen4_exp STQ spec1 (with and without trunk_quant spec1) -> on_ledger = true.
        case_name = "q-stq-full";
        const stq_full = try Helper.makePack("q-stq-full", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":" ++ spec1_eq ++ ",\"trunk_quant\":" ++ spec1_tq ++ "}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, stq_full, 1 << 30, "qwen4_exp", true).on_ledger);
        // Empty arch_hint (as from registerLaunchFolder / --model) falls back to sm.modelType().
        case_name = "q-stq-empty-hint";
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, stq_full, 1 << 30, "", true).on_ledger);

        case_name = "q-stq-notq";
        const stq_notq = try Helper.makePack("q-stq-notq", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"quantization\":{\"bits\":8,\"group_size\":64},\"expert_quant\":" ++ spec1_eq ++ "}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, stq_notq, 1 << 30, "qwen4_exp", true).on_ledger);

        // 2. qwen4_exp EXL3 mcg/mul1 experts with affine trunk -> on_ledger = true; non-STQ mcg trunk -> on_ledger = false.
        case_name = "q-mcg-exp";
        const mcg_exp = try Helper.makePack("q-mcg-exp", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"quantization\":{\"bits\":8,\"group_size\":64},\"expert_quant\":" ++ mcg_eq ++ "}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, mcg_exp, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-mul1-exp";
        const mul1_exp = try Helper.makePack("q-mul1-exp", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"quantization\":{\"bits\":8,\"group_size\":64},\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mul1\"}}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, mul1_exp, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-mcg-trunk";
        const mcg_trunk = try Helper.makePack("q-mcg-trunk", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":" ++ spec1_eq ++ ",\"trunk_quant\":" ++ mcg_tq ++ "}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, mcg_trunk, 1 << 30, "qwen4_exp", true).on_ledger);

        // 2b. Legacy/invalid expert_quant, invalid trunk_quant, and .alpha/invalid mtp_quant must fail closed (on_ledger = false).
        case_name = "q-legacy-exs";
        const exs_exp = try Helper.makePack("q-legacy-exs", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":{\"format\":\"exs\",\"k\":2.5,\"codebook\":\"spec1\"}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, exs_exp, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-alpha-exp";
        const alpha_exp = try Helper.makePack("q-alpha-exp", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"alpha\"}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, alpha_exp, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-bad-trunk";
        const bad_trunk = try Helper.makePack("q-bad-trunk", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":" ++ spec1_eq ++ ",\"trunk_quant\":{\"format\":\"stq\"}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, bad_trunk, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-alpha-mtp";
        const alpha_mtp = try Helper.makePack("q-alpha-mtp", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":" ++ mcg_eq ++ ",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, alpha_mtp, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-bad-mtp";
        const bad_mtp = try Helper.makePack("q-bad-mtp", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"expert_quant\":" ++ mcg_eq ++ ",\"mtp_quant\":{\"format\":\"stq\"}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, bad_mtp, 1 << 30, "qwen4_exp", true).on_ledger);

        // 3. qwen4_exp affine 4-bit -> on_ledger = false.
        case_name = "q-aff4";
        const affine4 = try Helper.makePack("q-aff4", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256,\"quantization\":{\"bits\":4,\"group_size\":64}}", null, &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, affine4, 1 << 30, "qwen4_exp", false).on_ledger);

        // 4. qwen4_exp unquantized BF16 fused index -> on_ledger = true; without BF16 keys -> on_ledger = false.
        case_name = "q-bf16";
        const bf16_idx =
            \\{"weight_map":{
            \\  "model.language_model.layers.0.mlp.experts.gate_up_proj":"s0.safetensors",
            \\  "model.language_model.layers.0.mlp.experts.down_proj":"s0.safetensors",
            \\  "model.language_model.layers.1.mlp.experts.gate_up_proj":"s0.safetensors",
            \\  "model.language_model.layers.1.mlp.experts.down_proj":"s0.safetensors"
            \\}}
        ;
        const bf16_pack = try Helper.makePack("q-bf16", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256}", bf16_idx, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, bf16_pack, 1 << 30, "qwen4_exp", true).on_ledger);

        case_name = "q-nobf16";
        const no_bf16_pack = try Helper.makePack("q-nobf16", tmp.dir, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":2,\"hidden_size\":256}", "{\"weight_map\":{}}", &pbuf);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, no_bf16_pack, 1 << 30, "qwen4_exp", false).on_ledger);
    }

    if (comptime @hasField(arch_reg.Tag, "dsv41")) {
        // 5. deepseek_v41: on_ledger = true by default, false when CLI cooler_off flag or model-settings opt-out is set.
        case_name = "ds-default";
        const ds_pack = try Helper.makePack("ds-pack", tmp.dir, "{\"model_type\":\"deepseek_v41\",\"num_hidden_layers\":2,\"hidden_size\":256}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, ds_pack, 1 << 30, "deepseek_v41", true).on_ledger);

        case_name = "ds-flag-off";
        model_mod.cooler_off.insert(.dsv41);
        try t.expect(!estimateForPreview(t.allocator, io, &empty_settings, ds_pack, 1 << 30, "deepseek_v41", true).on_ledger);
        model_mod.cooler_off = .empty;

        case_name = "ds-setting-off";
        const ds_settings_json = try std.fmt.allocPrint(t.allocator, "{{{f}:{{\"ds41_cooler\":false}}}}", .{json_text.Str{ .s = ds_pack }});
        defer t.allocator.free(ds_settings_json);
        var ds_settings = try model_settings.parse(t.allocator, ds_settings_json);
        defer ds_settings.deinit();
        try t.expect(!estimateForPreview(t.allocator, io, &ds_settings, ds_pack, 1 << 30, "deepseek_v41", true).on_ledger);
    }

    if (comptime @hasField(arch_reg.Tag, "hy4flash")) {
        // 6. hy_v4_flash: always on_ledger = true, including with empty arch_hint fallback.
        case_name = "hy-default";
        const hy_pack = try Helper.makePack("hy-pack", tmp.dir, "{\"model_type\":\"hy_v4_flash\",\"num_hidden_layers\":2,\"hidden_size\":256}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, hy_pack, 1 << 30, "hy_v4_flash", true).on_ledger);
        case_name = "hy-empty-hint";
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, hy_pack, 1 << 30, "", true).on_ledger);
    }

    if (comptime @hasField(arch_reg.Tag, "step5")) {
        // 7. step5_vl: always on_ledger = true, including with empty arch_hint fallback.
        case_name = "step5-default";
        const s5_pack = try Helper.makePack("s5-pack", tmp.dir, "{\"model_type\":\"step5_vl\",\"text_config\":{\"num_hidden_layers\":2,\"hidden_size\":256}}", null, &pbuf);
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, s5_pack, 1 << 30, "step5_vl", true).on_ledger);
        case_name = "step5-empty-hint";
        try t.expect(estimateForPreview(t.allocator, io, &empty_settings, s5_pack, 1 << 30, "", true).on_ledger);
    }
}

test "models_api: unloaded streaming stub preserves vision when vision_on_streamed is set" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "step5")) {
        test_note.notePartSkipped("step5: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(t.io, "step5");
    try tmp.dir.writeFile(t.io, .{
        .sub_path = "step5/config.json",
        .data =
        \\{"model_type":"step5_vl","vision_config":{},"text_config":{
        \\  "vocab_size":512,"hidden_size":256,"num_hidden_layers":8,
        \\  "max_position_embeddings":2048,"moe_num_experts":8,"moe_top_k":2,"moe_intermediate_size":128
        \\}}
        ,
    });
    try tmp.dir.createDirPath(t.io, "qwen4");
    try tmp.dir.writeFile(t.io, .{
        .sub_path = "qwen4/config.json",
        .data =
        \\{"model_type":"qwen4_exp","vision_config":{},
        \\  "vocab_size":512,"hidden_size":256,"num_hidden_layers":8,
        \\  "max_position_embeddings":2048,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":128
        \\}
        ,
    });

    const root_abs = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root_abs);
    const step5_path = try std.fmt.allocPrint(t.allocator, "{s}/step5", .{root_abs});
    defer t.allocator.free(step5_path);
    const qwen4_path = try std.fmt.allocPrint(t.allocator, "{s}/qwen4", .{root_abs});
    defer t.allocator.free(qwen4_path);

    var step5_entry: LoadedModel = .{
        .allocator = t.allocator,
        .id = "step5-bf16",
        .path = step5_path,
        .bytes_on_disk = 1 << 30,
        .arch_hint = .static("step5_vl"),
        .streaming_index_complete = true,
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const step5_row = try renderModelEntry(t.allocator, t.io, &step5_entry);
    defer t.allocator.free(step5_row);
    try t.expect(std.mem.indexOf(u8, step5_row, "\"streaming_required\":true") != null);
    try t.expect(std.mem.indexOf(u8, step5_row, "\"vision\"") != null);
    try t.expect(std.mem.indexOf(u8, step5_row, "\"input_modalities\":[\"text\",\"image\"]") != null);

    var qwen4_entry = step5_entry;
    qwen4_entry.id = "qwen4-bf16";
    qwen4_entry.path = qwen4_path;
    qwen4_entry.arch_hint = .static("qwen4_exp");
    const qwen4_row = try renderModelEntry(t.allocator, t.io, &qwen4_entry);
    defer t.allocator.free(qwen4_row);
    try t.expect(std.mem.indexOf(u8, qwen4_row, "\"streaming\":true") != null);
    try t.expect(std.mem.indexOf(u8, qwen4_row, "\"streaming_required\":true") == null);
    try t.expect(std.mem.indexOf(u8, qwen4_row, "\"vision\"") != null);
    try t.expect(std.mem.indexOf(u8, qwen4_row, "\"input_modalities\":[\"text\",\"image\"]") != null);
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "models_api: a stub row reuses its memoized StubMeta and re-reads it when config.json changes" {
    const a = testing.allocator;
    const io = testing.io;
    defer model_discovery.clearStubMetaCache(io);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    // Two configs of the SAME size, so only the mtime can tell them apart.
    const cfg_64 = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":64}";
    const cfg_99 = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":99}";
    try testing.expectEqual(cfg_64.len, cfg_99.len);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = cfg_64 });
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const model_path = try std.fmt.allocPrint(a, "{s}/m", .{root_abs});
    defer a.free(model_path);

    const entry = try a.create(LoadedModel);
    defer a.destroy(entry);
    entry.* = .{
        .allocator = a,
        .id = try a.dupe(u8, "m"),
        .path = try a.dupe(u8, model_path),
        .bytes_on_disk = 1 << 20,
        .arch_hint = .static("qwen4_exp"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    defer {
        a.free(entry.id);
        a.free(entry.path);
    }

    const first = try renderModelEntry(a, io, entry);
    defer a.free(first);
    try testing.expect(std.mem.indexOf(u8, first, "\"hidden_size\":64") != null);

    // Same size, same mtime: the poll must serve the memo (a re-read would say 99).
    const before = try tmp.dir.statFile(io, "m/config.json", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = cfg_99 });
    try tmp.dir.setTimestamps(io, "m/config.json", .{ .modify_timestamp = .{ .new = before.mtime } });
    const memo_hit = try renderModelEntry(a, io, entry);
    defer a.free(memo_hit);
    try testing.expect(std.mem.indexOf(u8, memo_hit, "\"hidden_size\":64") != null);

    // A real edit invalidates the entry, so the next poll reports the new dims.
    try tmp.dir.setTimestamps(io, "m/config.json", .{ .modify_timestamp = .{ .new = .{ .nanoseconds = before.mtime.nanoseconds + std.time.ns_per_s } } });
    const after_edit = try renderModelEntry(a, io, entry);
    defer a.free(after_edit);
    try testing.expect(std.mem.indexOf(u8, after_edit, "\"hidden_size\":99") != null);
}

test "models_api: GET /v1/models and /v1/models/{id} release registry mutex before disk I/O (M-19)" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "slow-model");
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const model_path = try std.fmt.allocPrint(a, "{s}/slow-model", .{root_abs});
    defer a.free(model_path);
    const fifo_z = try std.fmt.allocPrintSentinel(a, "{s}/slow-model/config.json", .{root_abs}, 0);
    defer a.free(fifo_z);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o600));

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, 0);
    defer reg.deinit();
    const entry = try a.create(LoadedModel);
    entry.* = .{
        .allocator = a,
        .id = try a.dupe(u8, "slow-model"),
        .path = try a.dupe(u8, model_path),
        .bytes_on_disk = 1 << 30,
        .arch_hint = .static("qwen4_exp"),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    try reg.entries.put(entry.id, entry);

    const prev_reg = server_state.global_registry;
    server_state.global_registry = reg;
    defer server_state.global_registry = prev_reg;

    const Mode = enum { list, single };
    inline for ([_]Mode{ .list, .single }) |mode| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expectEqual(@as(c_int, 0), std.c.socketpair(1, 1, 0, &sv));
        defer _ = std.c.close(sv[1]);

        const Worker = struct {
            alloc: std.mem.Allocator,
            io: std.Io,
            fd: std.posix.fd_t,
            err: ?anyerror = null,
            fn run(self: *@This()) void {
                var conn: Conn = undefined;
                Conn.init(&conn, .{ .socket = .{ .handle = self.fd, .address = .{ .ip4 = .loopback(0) } } }, self.io);
                const r = switch (mode) {
                    .list => handleModels(self.alloc, &conn),
                    .single => handleModelGet(self.alloc, &conn, "slow-model"),
                };
                if (r) |_| {} else |e| self.err = e;
                _ = std.c.close(self.fd);
            }
        };
        var worker: Worker = .{ .alloc = a, .io = io, .fd = sv[0] };
        const th = try std.Thread.spawn(.{}, Worker.run, .{&worker});

        // Open FIFO write-end non-blocking: succeeds only once `readStubMeta` has entered open(config.json, O_RDONLY).
        var wfd: c_int = -1;
        var spins: usize = 0;
        while (spins < 500) : (spins += 1) {
            wfd = std.c.open(fifo_z.ptr, .{ .ACCMODE = .WRONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
            if (wfd >= 0) break;
            std.Io.sleep(io, .fromMilliseconds(5), .real) catch {};
        }
        try testing.expect(wfd >= 0);

        // Deterministically while the handler is blocked inside `config.json` disk I/O, the registry mutex MUST be free.
        const mutex_free_during_io = reg.mutex.tryLock();
        if (mutex_free_during_io) reg.mutex.unlock(io);

        // Unblock the handler by feeding config.json and closing the FIFO write-end before joining.
        const cfg = "{\"model_type\":\"qwen4_exp\",\"vocab_size\":100,\"hidden_size\":64,\"num_hidden_layers\":2,\"max_position_embeddings\":4096}";
        _ = std.c.write(wfd, cfg.ptr, cfg.len);
        _ = std.c.close(wfd);

        var resp = std.ArrayList(u8).empty;
        defer resp.deinit(a);
        var rbuf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &rbuf, rbuf.len);
            if (n <= 0) break;
            try resp.appendSlice(a, rbuf[0..@intCast(n)]);
        }
        th.join();
        try testing.expect(worker.err == null);
        try testing.expect(std.mem.indexOf(u8, resp.items, "200 OK") != null);
        try testing.expect(std.mem.indexOf(u8, resp.items, "slow-model") != null);
        try testing.expect(mutex_free_during_io);
    }
}

test "models_api: /props settings.loop and /v1/models meta.loop expose loop status for supported and unsupported arches" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\",\"vocab_size\":100,\"hidden_size\":64,\"num_hidden_layers\":2,\"max_position_embeddings\":4096}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 1. `/props` settings.loop carries all 8 required fields.
    const frag = try settingsPropsJson(a, .{
        .engine = "sushi-cooler",
        .kv_quant = "8",
        .prefill_chunk = 2048,
        .mtp_loaded = false,
        .mtp_default_on = false,
        .mtp_depth = 0,
        .mtp_adaptive = false,
        .max_mtp_ctx = 0,
        .drafter = "none",
        .max_concurrent = 1,
        .prefix_cache_mem_bytes = 0,
        .prefix_cache_disk_bytes = 0,
        .loop = .{
            .supported = true,
            .exit_supported = true,
            .baked_available = true,
            .active = true,
            .depth = 3,
            .trained_passes = 4,
            .cd_omega = 0.25,
            .cd_ref = .first,
            .exit_cos = 0.98,
            .source = .model,
        },
    });
    defer a.free(frag);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, frag[",\"settings\":".len..], .{});
    defer parsed.deinit();
    const lp = parsed.value.object.get("loop").?.object;
    try testing.expect(lp.get("supported").?.bool);
    try testing.expect(lp.get("exit_supported").?.bool);
    try testing.expect(lp.get("baked_available").?.bool);
    try testing.expect(lp.get("active").?.bool);
    try testing.expectEqual(@as(i64, 3), lp.get("depth").?.integer);
    try testing.expectEqual(@as(i64, 4), lp.get("trained_passes").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 0.25), lp.get("cd_omega").?.float, 1e-6);
    try testing.expectEqualStrings("first", lp.get("cd_ref").?.string);
    try testing.expectApproxEqAbs(@as(f64, 0.98), lp.get("exit_cos").?.float, 1e-6);
    try testing.expectEqualStrings("model", lp.get("source").?.string);

    // 2. `/v1/models` stub and ready rows expose `meta.loop` cleanly without colliding with `/v1/settings`.
    if (@import("arch/registry.zig").ofModelType("deepseek_v41") != null) {
        var entry = model_registry_mod.LoadedModel{
            .allocator = a,
            .id = "ds-loop",
            .path = path,
            .bytes_on_disk = 0,
            .arch_hint = .static("deepseek_v41"),
            .config = null,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .unloaded,
            .error_name = null,
        };
        const stub_row = try renderModelEntry(a, io, &entry);
        defer a.free(stub_row);
        var sp = try std.json.parseFromSlice(std.json.Value, a, stub_row, .{});
        defer sp.deinit();
        const sl = sp.value.object.get("meta").?.object.get("loop").?.object;
        try testing.expect(sl.get("supported").?.bool);
        try testing.expect(sl.get("exit_supported").?.bool);
        try testing.expect(sl.get("baked_available").?.bool);
        try testing.expect(!sl.get("active").?.bool);
        try testing.expectEqual(@as(i64, 1), sl.get("exit_cos").?.integer);
        try testing.expectEqualStrings("default", sl.get("source").?.string);

        var cfg = model_mod.ModelConfig{
            .model_type = "deepseek_v41",
            .loop = .{
                .baked_available = true,
                .active = true,
                .depth = 4,
                .trained_passes = 4,
                .cd_omega = 0.5,
                .cd_ref = .prev,
                .exit_cos = 0.95,
                .source = .flag,
            },
        };
        var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
        entry.config = &cfg;
        entry.chat_config = &chat_cfg;
        entry.state = .ready;
        const ready_row = try renderModelEntry(a, io, &entry);
        defer a.free(ready_row);
        var rp = try std.json.parseFromSlice(std.json.Value, a, ready_row, .{});
        defer rp.deinit();
        const rl = rp.value.object.get("meta").?.object.get("loop").?.object;
        try testing.expect(rl.get("supported").?.bool);
        try testing.expect(rl.get("exit_supported").?.bool);
        try testing.expect(rl.get("baked_available").?.bool);
        try testing.expect(rl.get("active").?.bool);
        try testing.expectEqual(@as(i64, 4), rl.get("depth").?.integer);
        try testing.expectEqual(@as(i64, 4), rl.get("trained_passes").?.integer);
        try testing.expectEqualStrings("prev", rl.get("cd_ref").?.string);
        try testing.expectApproxEqAbs(@as(f64, 0.95), rl.get("exit_cos").?.float, 1e-6);
        try testing.expectEqualStrings("flag", rl.get("source").?.string);
    }

    // 3. Non-loop arch never claims `baked_available` or `exit_supported` even when a `loop/loop.json` folder sits in its dir.
    const unsup = stubLoopProps(io, "glm5_next", path);
    try testing.expect(!unsup.supported and !unsup.exit_supported and !unsup.baked_available and !unsup.active);

    // 4. Pure affine Qwen3.8 pack (legacy MLX) never claims `supported` or `baked_available` even when `loop/` is present,
    //    whereas Qwen3.8 EXL3 (`.mcg`) and STQ (`.spec1`) packs expose `supported: true, baked_available: true` on both stub and ready rows.
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") != null) {
        var q_aff = testing.tmpDir(.{});
        defer q_aff.cleanup();
        try q_aff.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}}",
        });
        try q_aff.dir.createDirPath(io, "loop");
        try q_aff.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var aff_buf: [std.fs.max_path_bytes]u8 = undefined;
        const aff_path = aff_buf[0..try q_aff.dir.realPath(io, &aff_buf)];

        var aff_entry = model_registry_mod.LoadedModel{
            .allocator = a,
            .id = "qwen-affine",
            .path = aff_path,
            .bytes_on_disk = 0,
            .arch_hint = .static("qwen4_exp"),
            .config = null,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .unloaded,
            .error_name = null,
        };
        const aff_stub = try renderModelEntry(a, io, &aff_entry);
        defer a.free(aff_stub);
        var ap = try std.json.parseFromSlice(std.json.Value, a, aff_stub, .{});
        defer ap.deinit();
        const al = ap.value.object.get("meta").?.object.get("loop").?.object;
        try testing.expect(!al.get("supported").?.bool);
        try testing.expect(!al.get("baked_available").?.bool);
        try testing.expect(!al.get("active").?.bool);

        var aff_cfg = model_mod.ModelConfig{
            .model_type = "qwen4_exp",
            .quant_bits = 8,
            .expert_layout = .quantized_split,
            .loop = .{ .baked_available = true },
        };
        const aff_lp = loopPropsFor(&aff_cfg);
        try testing.expect(!aff_lp.supported and !aff_lp.baked_available);

        // EXL3 (.mcg) pack with affine trunk runs on Cooler and exposes supported=true, baked_available=true.
        var q_exl3 = testing.tmpDir(.{});
        defer q_exl3.cleanup();
        try q_exl3.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15}}",
        });
        try q_exl3.dir.createDirPath(io, "loop");
        try q_exl3.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var exl3_buf: [std.fs.max_path_bytes]u8 = undefined;
        const exl3_path = exl3_buf[0..try q_exl3.dir.realPath(io, &exl3_buf)];

        aff_entry.id = "qwen-exl3";
        aff_entry.path = exl3_path;
        const exl3_stub = try renderModelEntry(a, io, &aff_entry);
        defer a.free(exl3_stub);
        var ep = try std.json.parseFromSlice(std.json.Value, a, exl3_stub, .{});
        defer ep.deinit();
        const el = ep.value.object.get("meta").?.object.get("loop").?.object;
        try testing.expect(el.get("supported").?.bool);
        try testing.expect(el.get("baked_available").?.bool);
        try testing.expect(!el.get("active").?.bool);

        var exl3_cfg = model_mod.ModelConfig{
            .model_type = "qwen4_exp",
            .quant_bits = 8,
            .expert_layout = .exl3_k4,
            .expert_quant_codebook = .mcg,
            .loop = .{ .baked_available = true },
        };
        const exl3_lp = loopPropsFor(&exl3_cfg);
        try testing.expect(exl3_lp.supported and exl3_lp.baked_available);

        // Legacy/invalid `expert_quant`, invalid `trunk_quant`, and `.alpha` `mtp_quant` fail closed on stubs (`supported=false`, `baked_available=false`).
        for ([_][]const u8{
            "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exs\",\"k\":2.5,\"codebook\":\"spec1\"}}",
            "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"alpha\"}}",
            "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15},\"trunk_quant\":{\"format\":\"stq\"}}",
            "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15},\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}}",
        }) |bad_cfg| {
            const sm_bad = model_discovery.parseStubMeta(a, bad_cfg, true);
            const bad_lp = stubLoopPropsFor(io, "qwen4_exp", &sm_bad, .{}, exl3_path);
            try testing.expect(!bad_lp.supported and !bad_lp.baked_available);
        }

        var q_stq = testing.tmpDir(.{});
        defer q_stq.cleanup();
        try q_stq.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},\"expert_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}}",
        });
        try q_stq.dir.createDirPath(io, "loop");
        try q_stq.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var stq_buf: [std.fs.max_path_bytes]u8 = undefined;
        const stq_path = stq_buf[0..try q_stq.dir.realPath(io, &stq_buf)];

        aff_entry.id = "qwen-stq";
        aff_entry.path = stq_path;
        const stq_stub = try renderModelEntry(a, io, &aff_entry);
        defer a.free(stq_stub);
        var stqp = try std.json.parseFromSlice(std.json.Value, a, stq_stub, .{});
        defer stqp.deinit();
        const stql = stqp.value.object.get("meta").?.object.get("loop").?.object;
        try testing.expect(stql.get("supported").?.bool);
        try testing.expect(!stql.get("exit_supported").?.bool);
        try testing.expect(stql.get("baked_available").?.bool);
        try testing.expect(!stql.get("active").?.bool);

        // Missing/unparseable config.json (`sm.found == false`) fails closed on qwen4_exp instead of inheriting `.bf16_fused`.
        const missing_cfg = stubLoopProps(io, "qwen4_exp", stq_path);
        try testing.expect(!missing_cfg.supported and !missing_cfg.baked_available and !missing_cfg.active);

        // Launch `--qwen-mlx-engine` (`model_mod.cooler_off`) gates unloaded STQ stub off in `/v1/models`.
        {
            const saved_off = model_mod.cooler_off;
            defer model_mod.cooler_off = saved_off;
            model_mod.cooler_off.insert(.qwen4);
            const off_stub = try renderModelEntry(a, io, &aff_entry);
            defer a.free(off_stub);
            var op = try std.json.parseFromSlice(std.json.Value, a, off_stub, .{});
            defer op.deinit();
            const ol = op.value.object.get("meta").?.object.get("loop").?.object;
            try testing.expect(!ol.get("supported").?.bool);
            try testing.expect(!ol.get("baked_available").?.bool);
        }

        // Per-model `qwen_cooler: false` in `model-settings.json` gates unloaded STQ stub off via `shared_settings`.
        {
            const sdoc = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"qwen_cooler\":false}}}}", .{stq_path});
            defer a.free(sdoc);
            var ms = try model_settings.parse(a, sdoc);
            defer ms.deinit();
            var snap_arena = std.heap.ArenaAllocator.init(a);
            defer snap_arena.deinit();
            const snap = try ModelRowSnapshot.capture(snap_arena.allocator(), &aff_entry);
            const off_stub = try renderModelSnapshot(a, io, &snap, &ms);
            defer a.free(off_stub);
            var op = try std.json.parseFromSlice(std.json.Value, a, off_stub, .{});
            defer op.deinit();
            const ol = op.value.object.get("meta").?.object.get("loop").?.object;
            try testing.expect(!ol.get("supported").?.bool);
            try testing.expect(!ol.get("baked_available").?.bool);
        }
    }

    // 5. DeepSeek-V4.1 unloaded stub respects both `ds41_cooler: false` and `--ds41-mlx-engine` (`model_mod.cooler_off`).
    if (@import("arch/registry.zig").ofModelType("deepseek_v41") != null) {
        const empty: model_discovery.StubMeta = .{};
        const ds_off_setting = stubLoopPropsFor(io, "deepseek_v41", &empty, .{ .ds41_cooler = false }, path);
        try testing.expect(!ds_off_setting.supported and !ds_off_setting.exit_supported and !ds_off_setting.baked_available);

        const saved_off = model_mod.cooler_off;
        defer model_mod.cooler_off = saved_off;
        model_mod.cooler_off.insert(.dsv41);
        const ds_off_flag = stubLoopPropsFor(io, "deepseek_v41", &empty, .{}, path);
        try testing.expect(!ds_off_flag.supported and !ds_off_flag.exit_supported and !ds_off_flag.baked_available);
    }
}

test "L-51: /v1/models meta.engine reports cooler for Cooler-served models and mlx otherwise" {
    const a = testing.allocator;
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var entry = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "ds-engine",
        .path = path,
        .bytes_on_disk = 0,
        .arch_hint = .static("deepseek_v41"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };

    cooler_side.forTest(&cfg, true);
    const cooler_row = try renderModelEntry(a, io, &entry);
    defer a.free(cooler_row);
    var p_cooler = try std.json.parseFromSlice(std.json.Value, a, cooler_row, .{});
    defer p_cooler.deinit();
    try testing.expectEqualStrings("cooler", p_cooler.value.object.get("meta").?.object.get("engine").?.string);

    cooler_side.forTest(&cfg, false);
    const mlx_row = try renderModelEntry(a, io, &entry);
    defer a.free(mlx_row);
    var p_mlx = try std.json.parseFromSlice(std.json.Value, a, mlx_row, .{});
    defer p_mlx.deinit();
    try testing.expectEqualStrings("mlx", p_mlx.value.object.get("meta").?.object.get("engine").?.string);
}

test "/props fast_model object reflects configured/active/mode and launch-flag precedence" {
    const a = testing.allocator;
    const io = testing.io;
    const saved_reg = server_state.global_registry;
    const saved_flag = server_state.fast_model_flag;
    defer {
        server_state.global_registry = saved_reg;
        server_state.fast_model_flag = saved_flag;
        server_state.applyBoardSettings(io, .{});
    }

    var reg = try model_registry_mod.ModelRegistry.init(a, io, null, 3, 200, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;
    server_state.global_registry = reg;
    server_state.fast_model_flag = null;
    server_state.applyBoardSettings(io, .{});

    const primary = try reg.registerStub("primary-m", "/tmp/primary-m", 100);
    const small = try reg.registerStub("small-m", "/tmp/small-m", 40);
    const huge = try reg.registerStub("huge-m", "/tmp/huge-m", 150);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markReadyLocked(primary, 100);
    }

    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    var fast_buf: [flag_value.MAX_FAST_MODEL_BYTES]u8 = undefined;

    // 1. default_primary when unset
    {
        const frag = try fast_model.fastModelPropsJson(a, resolvePropsFastModel(io, primary.id, &fast_buf));
        defer a.free(frag);
        const body = try renderPropsBody(a, &cfg, primary.id, "4096", 0, 0, 0, 0, 0, 0, .{}, "", frag);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const fm = parsed.value.object.get("fast_model").?.object;
        try testing.expect(fm.get("configured").? == .null);
        try testing.expectEqualStrings("primary-m", fm.get("active").?.string);
        try testing.expectEqualStrings("default_primary", fm.get("mode").?.string);
    }

    // 2. server.board.fast_model selects small-m (explicit_autoloaded: 100 + 44 <= 200)
    server_state.setBoardFastModelFile(io, "small-m");
    {
        const res = resolvePropsFastModel(io, primary.id, &fast_buf);
        try testing.expectEqualStrings("small-m", res.configured.?);
        try testing.expectEqualStrings("small-m", res.active.?);
        try testing.expectEqual(fast_model.FastModelMode.explicit_autoloaded, res.mode);
    }

    // 3. --fast-model launch flag outranks server.board.fast_model -> huge-m hits fallback_no_headroom
    server_state.fast_model_flag = "huge-m";
    {
        const frag = try fast_model.fastModelPropsJson(a, resolvePropsFastModel(io, primary.id, &fast_buf));
        defer a.free(frag);
        const body = try renderPropsBody(a, &cfg, primary.id, "4096", 0, 0, 0, 0, 0, 0, .{}, "", frag);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const fm = parsed.value.object.get("fast_model").?.object;
        try testing.expectEqualStrings("huge-m", fm.get("configured").?.string);
        try testing.expectEqualStrings("primary-m", fm.get("active").?.string);
        try testing.expectEqualStrings("fallback_no_headroom", fm.get("mode").?.string);
    }

    // 4. Once small-m is ready, clearing launch flag yields explicit_loaded.
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markReadyLocked(small, 40);
    }
    server_state.fast_model_flag = null;
    {
        const res = resolvePropsFastModel(io, primary.id, &fast_buf);
        try testing.expectEqual(fast_model.FastModelMode.explicit_loaded, res.mode);
        try testing.expectEqualStrings("small-m", res.active.?);
    }
    _ = huge;
}

test "issue #1155: /v1/models, /v1/models/{id}, and /props expose the aliased served model ID" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw");
    try tmp.dir.writeFile(io, .{
        .sub_path = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw/config.json",
        .data = "{\"model_type\":\"qwen4_exp\",\"max_position_embeddings\":32768}",
    });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_path = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const model_dir = try std.fmt.allocPrint(a, "{s}/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .{root_path});
    defer a.free(model_dir);

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerLaunchFolderWithAlias(model_dir, "openai/gpt-4o");
    try reg.setDefault(entry.id);

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 32768 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    entry.config = &cfg;
    entry.chat_config = &chat_cfg;
    entry.state = .ready;
    defer {
        entry.config = null;
        entry.chat_config = null;
        entry.state = .unloaded;
    }

    const prev_reg = server_state.global_registry;
    server_state.global_registry = reg;
    defer server_state.global_registry = prev_reg;

    // 1. GET /v1/models lists the alias as id (and not the original folder basename).
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        try handleModels(a, &wire.conn);
        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw[split + 4 ..], .{});
        defer parsed.deinit();
        const data = parsed.value.object.get("data").?.array.items;
        try testing.expectEqual(@as(usize, 1), data.len);
        try testing.expectEqualStrings("openai/gpt-4o", data[0].object.get("id").?.string);
    }

    // 2. GET /v1/models/{alias} (both verbatim and %2F-encoded) retrieves the aliased model; original name 404s.
    for ([_][]const u8{ "openai/gpt-4o", "openai%2Fgpt-4o" }) |req_id| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        try handleModelGet(a, &wire.conn, req_id);
        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw[split + 4 ..], .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("openai/gpt-4o", parsed.value.object.get("id").?.string);
    }
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        try handleModelGet(a, &wire.conn, "Qwen3.8-Flash-Next-Sushi-STQ-4bpw");
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 404 "));
    }

    // 3. /props exposes the alias in default_generation_settings.model (falling back to model_type only when empty).
    {
        const body = try renderPropsBody(a, &cfg, request_policy.servedModelId(entry, &cfg), "32768", 0, 0, 0, 0, 0, 0, .{}, "", "");
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const dgs = parsed.value.object.get("default_generation_settings").?.object;
        try testing.expectEqualStrings("openai/gpt-4o", dgs.get("model").?.string);
    }
    {
        const body = try renderPropsBody(a, &cfg, "", "32768", 0, 0, 0, 0, 0, 0, .{}, "", "");
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const dgs = parsed.value.object.get("default_generation_settings").?.object;
        try testing.expectEqualStrings("qwen4_exp", dgs.get("model").?.string);
    }

    // 4. Special JSON characters (e.g. quotes) escape cleanly across /v1/models, /v1/models/{id}, and /props,
    //    and fully percent-encoded max-length aliases (>512 encoded bytes) still decode on GET /v1/models/{id}.
    {
        const quoted_alias = "org/model\"quoted";
        _ = try reg.registerLaunchFolderWithAlias(model_dir, quoted_alias);
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        try handleModelGet(a, &wire.conn, "org%2Fmodel%22quoted");
        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw[split + 4 ..], .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(quoted_alias, parsed.value.object.get("id").?.string);

        const props_body = try renderPropsBody(a, &cfg, request_policy.servedModelId(entry, &cfg), "32768", 0, 0, 0, 0, 0, 0, .{}, "", "");
        defer a.free(props_body);
        var props_parsed = try std.json.parseFromSlice(std.json.Value, a, props_body, .{});
        defer props_parsed.deinit();
        try testing.expectEqualStrings(quoted_alias, props_parsed.value.object.get("default_generation_settings").?.object.get("model").?.string);
    }
    {
        var max_alias: [flag_value.MAX_ALIAS_BYTES]u8 = @splat('a');
        var enc_max: [3 * flag_value.MAX_ALIAS_BYTES]u8 = undefined;
        for (0..flag_value.MAX_ALIAS_BYTES) |idx| {
            enc_max[idx * 3 + 0] = '%';
            enc_max[idx * 3 + 1] = '6';
            enc_max[idx * 3 + 2] = '1';
        }
        _ = try reg.registerLaunchFolderWithAlias(model_dir, &max_alias);
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        try handleModelGet(a, &wire.conn, &enc_max);
        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw[split + 4 ..], .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(&max_alias, parsed.value.object.get("id").?.string);
    }
}

test "renderModelEntry reports state error TpLost instead of ready when tp.isLost() is true" {
    const t = std.testing;
    const tp = @import("tp.zig");
    const prev_hook = tp.swapOnLostHook(null);
    defer tp.setOnLostHook(prev_hook);
    defer tp.deinit();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = t.allocator,
    };
    var entry = model_registry_mod.LoadedModel{
        .allocator = t.allocator,
        .id = "tp-model",
        .path = path,
        .bytes_on_disk = 100,
        .arch_hint = .static("qwen4_exp"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = &chat_cfg,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };

    const ok_row = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(ok_row);
    try t.expect(std.mem.indexOf(u8, ok_row, "\"loaded\":true,\"state\":\"ready\"") != null);

    tp.size = 2;
    tp.rank = 0;
    tp.markLost();
    const lost_row = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(lost_row);
    try t.expect(std.mem.indexOf(u8, lost_row, "\"loaded\":false,\"state\":\"error\"") != null);
    try t.expect(std.mem.indexOf(u8, lost_row, "\"error\":\"TpLost\"") != null);
    try t.expect(std.mem.indexOf(u8, lost_row, "\"state\":\"ready\"") == null);

    // Planned adaptive leave (`tp.leaving() == true`) keeps model ready during TP1 teardown.
    tp.cancelLink();
    const leaving_row = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(leaving_row);
    try t.expect(std.mem.indexOf(u8, leaving_row, "\"loaded\":true,\"state\":\"ready\"") != null);
    try t.expect(std.mem.indexOf(u8, leaving_row, "\"error\":\"TpLost\"") == null);

    tp.deinit();
    const recovered_row = try renderModelEntry(t.allocator, t.io, &entry);
    defer t.allocator.free(recovered_row);
    try t.expect(std.mem.indexOf(u8, recovered_row, "\"loaded\":true,\"state\":\"ready\"") != null);
}
