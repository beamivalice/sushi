//! Static D97 pipeline scope and envelope sizing helpers for Muse-Glimmer-1.5.
//! Strictly MLX-free / host-tier safe so `arch.zig` can compute `coolerPipelineScope` in both host and runtime builds.
const std = @import("std");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const cfg = @import("glimmer_config.zig");
const bill = @import("glimmer_bill.zig");
const types = @import("glimmer_types.zig");

pub const Config = cfg.Config;

/// Deterministic 16-hex pipeline scope digest for Cooler's manifest cache.
pub fn coolerPipelineScope(config: *const ModelConfig) [16]u8 {
    const c = Config.ofPtr(config) orelse return @splat('0');
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16;
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "layers", c.num_hidden_layers },
        .{ "sliding", c.num_sliding_layers },
        .{ "full", c.num_full_layers },
        .{ "hidden", c.hidden_size },
        .{ "inter", c.intermediate_size },
        .{ "vocab", c.vocab_size },
        .{ "heads", c.num_attention_heads },
        .{ "kv heads", c.num_key_value_heads },
        .{ "head dim", c.head_dim },
        .{ "window", c.sliding_window },
        .{ "kv mode", @intFromEnum(kv_mode) },
        .{ "rms eps", @as(u32, @bitCast(c.rms_norm_eps)) },
        .{ "post eps", @as(u32, @bitCast(c.post_norm_eps)) },
        .{ "qk scale", @as(u32, @bitCast(c.qk_scale_factor)) },
        .{ "out mult", @as(u32, @bitCast(c.output_multiplier)) },
        .{ "softcap", @as(u32, @bitCast(c.final_logit_softcapping)) },
        .{ "rope theta", @as(u32, @bitCast(c.rope_theta)) },
        .{ "start width", config.prefillStartWidth() },
    }) |f| d.addInt(f[0], f[1]);
    for (0..c.num_hidden_layers) |i| {
        const tag: u64 = @as(u64, @intFromEnum(c.layer_types[i])) |
            (@as(u64, @as(u32, @bitCast(c.layer_rope_theta[i]))) << 8);
        d.addInt("layer", tag);
    }
    cooler_pipelines.addQuantConfigDigest(&d, config);
    cooler_pipelines.addRecipeEnv(&d);
    return d.hex();
}

/// Exact D97 static arena bytes needed for a prefill/decode chunk width `rows`.
pub fn plannedArenaBytes(config: *const ModelConfig, rows: u32) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    return bill.prefillScratchBytesFor(c, @max(@as(u64, rows), 1)) +| bill.logitsBytes(c, 1);
}

test "glimmer_plan: coolerPipelineScope separates kv_mode and geometry" {
    const fixtures = @import("glimmer_fixtures.zig");
    const c = try Config.parseJsonText(std.testing.allocator, fixtures.config);
    var mc: ModelConfig = .{};
    c.applyToModelConfig(&mc);
    mc.overrides.kv_quant = .engine_default;
    const s_i8 = coolerPipelineScope(&mc);
    try std.testing.expectEqualSlices(u8, &s_i8, &coolerPipelineScope(&mc));

    mc.overrides.kv_quant = .dense;
    const s_bf16 = coolerPipelineScope(&mc);
    try std.testing.expect(!std.mem.eql(u8, &s_i8, &s_bf16));
}
