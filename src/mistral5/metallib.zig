//! The same kernel descriptors drive offline compilation and runtime binding.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const KernelSpec = custom.KernelSpec;
const modules = .{
    @import("mistral5_wide_res.zig"),
    @import("mistral5_gdp.zig"),
    @import("mistral5_attn.zig"),
    @import("mistral5_index.zig"),
    @import("mistral5_mlp.zig"),
    @import("mistral5_moe.zig"),
    @import("mistral5_mxfp4_nax.zig"),
};

pub const specs: []const KernelSpec = blk: {
    var out: []const KernelSpec = &.{};
    for (modules) |mod| out = out ++ mod.specs[0..];
    break :blk out ++ &[_]KernelSpec{head};
};

const mlp = @import("mistral5_mlp.zig");

/// Preserve FP32 logits without widening the entire BF16 vocabulary table.
pub const head: KernelSpec = .{
    .name = "sushi_m5_lm_head",
    .inputs = &.{ mlp.input("x", .bfloat16), mlp.input("w", .bfloat16) },
    .outputs = &.{mlp.output("logits", .float32)},
    .params = &.{ .{ .name = "D", .kind = .fc_int }, .{ .name = "V", .kind = .fc_int } },
    .source =
    \\const uint lane = thread_index_in_simdgroup;
    \\const size_t token = size_t(threadgroup_position_in_grid.x);
    \\const size_t row = size_t(threadgroup_position_in_grid.y);
    \\const size_t d = size_t(D);
    \\const size_t v = size_t(V);
    \\float acc = 0.f;
    \\for (uint i = lane; i < uint(D); i += 32)
    \\    acc = fma(float(x[row * d + i]), float(w[token * d + i]), acc);
    \\const float score = simd_sum(acc);
    \\if (lane == 0) logits[row * v + token] = score;
    ,
};

test "mistral5 metallib catalog resolves all 19 Nano and Flash kernel specs" {
    try std.testing.expectEqual(@as(usize, 19), specs.len);
    const Case = struct {
        name: []const u8,
        ins: []const custom.RuntimeInput,
        outs: []const custom.Dtype,
        targs: []const custom.RuntimeTarg,
    };
    const cases = [_]Case{
        .{
            .name = "sushi_mistral5_wide_write",
            .ins = &.{ .{ .name = "update", .dtype = .bfloat16 }, .{ .name = "extra", .dtype = .bfloat16 }, .{ .name = "wr", .dtype = .float32 }, .{ .name = "ret", .dtype = .float32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "D", .value = .{ .int = 5632 } }, .{ .name = "MAX_FORGET", .value = .{ .int = @bitCast(@as(f32, 0.1)) } }, .{ .name = "EXTRA", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_wide_read",
            .ins = &.{ .{ .name = "streams", .dtype = .float32 }, .{ .name = "logits", .dtype = .float32 }, .{ .name = "weight", .dtype = .bfloat16 }, .{ .name = "logits2", .dtype = .float32 }, .{ .name = "weight2", .dtype = .bfloat16 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "D", .value = .{ .int = 5632 } }, .{ .name = "ROWS", .value = .{ .int = 4 } }, .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } }, .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } }, .{ .name = "DUAL", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_conv",
            .ins = &.{ .{ .name = "qkv_gate", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "ROWS", .value = .{ .int = 1 } }, .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "gates", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "ROWS", .value = .{ .int = 1 } }, .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = false } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } } },
        },
        .{
            .name = "sushi_mistral5_gdp_gate",
            .ins = &.{ .{ .name = "result", .dtype = .float32 }, .{ .name = "qkv_gate", .dtype = .bfloat16 }, .{ .name = "weight", .dtype = .bfloat16 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "BEFORE", .value = .{ .boolean = false } }, .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } } },
        },
        .{
            .name = "sushi_m5_kv_write",
            .ins = &.{ .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.uint8},
            .targs = &.{.{ .name = "FP8", .value = .{ .boolean = false } }},
        },
        .{
            .name = "sushi_m5_sparse_mqa",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 32 } }, .{ .name = "FP8", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_layer_norm",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 }, .{ .name = "bias", .dtype = .bfloat16 } },
            .outs = &.{.bfloat16},
            .targs = &.{.{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-6)) } }},
        },
        .{
            .name = "sushi_m5_quant",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.uint8},
            .targs = &.{},
        },
        .{
            .name = "sushi_m5_score",
            .ins = &.{ .{ .name = "q", .dtype = .uint8 }, .{ .name = "keys", .dtype = .uint8 }, .{ .name = "weights", .dtype = .bfloat16 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 8 } }, .{ .name = "WSCALE", .value = .{ .int = @bitCast(@as(f32, 0.03125)) } } },
        },
        .{
            .name = "sushi_m5_relu2",
            .ins = &.{.{ .name = "x", .dtype = .bfloat16 }},
            .outs = &.{.bfloat16},
            .targs = &.{.{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }},
        },
        .{
            .name = "sushi_m5_router",
            .ins = &.{ .{ .name = "logits", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .uint32, .float32 },
            .targs = &.{ .{ .name = "NUM_EXPERTS", .value = .{ .int = 512 } }, .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "ROUTED_SCALE", .value = .{ .int = @bitCast(@as(f32, 3.16)) } }, .{ .name = "BIAS_ON_LOGITS", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_expert",
            .ins = &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 }, .{ .name = "ids", .dtype = .uint32 }, .{ .name = "order", .dtype = .uint32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "UP", .value = .{ .boolean = true } }, .{ .name = "PREFILL", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_mix_norm",
            .ins = &.{ .{ .name = "values", .dtype = .float32 }, .{ .name = "weights", .dtype = .float32 }, .{ .name = "norm", .dtype = .bfloat16 }, .{ .name = "eps", .dtype = .float32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "D", .value = .{ .int = 1536 } }, .{ .name = "TOPK", .value = .{ .int = 10 } } },
        },
        .{
            .name = "sushi_m5_lm_head",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "D", .value = .{ .int = 5632 } }, .{ .name = "V", .value = .{ .int = 262144 } } },
        },
        .{
            .name = "m5_mxfp4_quant_act_i8",
            .ins = &.{.{ .name = "x", .dtype = .bfloat16 }},
            .outs = &.{ .int8, .float32 },
            .targs = &.{},
        },
        .{
            .name = "m5_mxfp4_sort_routes",
            .ins = &.{.{ .name = "ids", .dtype = .uint32 }},
            .outs = &.{ .uint32, .uint32 },
            .targs = &.{.{ .name = "EXPERTS", .value = .{ .int = 512 } }},
        },
        .{
            .name = "m5_mxfp4_nax_i8_gemm",
            .ins = &.{ .{ .name = "x", .dtype = .int8 }, .{ .name = "xs", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "ws", .dtype = .uint8 }, .{ .name = "slots", .dtype = .uint32 }, .{ .name = "windows", .dtype = .uint32 } },
            .outs = &.{ .int8, .float32, .float32 },
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "FUSE_ACT", .value = .{ .boolean = true } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } } },
        },
        .{
            .name = "m5_mxfp4_mix",
            .ins = &.{ .{ .name = "pairs", .dtype = .float32 }, .{ .name = "weights", .dtype = .float32 } },
            .outs = &.{.float32},
            .targs = &.{.{ .name = "TOPK", .value = .{ .int = 10 } }},
        },
    };
    for (cases) |c| {
        var resolved: custom.Resolved = .{};
        try std.testing.expect(custom.resolveSpecs(specs, c.name, c.ins, c.outs, c.targs, &resolved));
    }
}
