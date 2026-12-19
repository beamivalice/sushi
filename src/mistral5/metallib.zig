//! The same kernel descriptors drive offline compilation and runtime binding.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const KernelSpec = custom.KernelSpec;
const ragged = @import("mistral5_lossless_kernels.zig");
const pair1 = @import("mistral5_pair1_moe.zig");
const modules = .{
    ragged,
    pair1,
    @import("mistral5_shortlist.zig"),
    @import("mistral5_wide_res.zig"),
    @import("mistral5_gdp.zig"),
    @import("mistral5_gdp_prefill.zig"),
    @import("mistral5_gdp_trace.zig"),
    @import("mistral5_attn.zig"),
    @import("mistral5_index.zig"),
    @import("mistral5_mlp.zig"),
    @import("mistral5_moe.zig"),
    @import("mistral5_mxfp4_nax.zig"),
};

pub const specs: []const KernelSpec = blk: {
    var out: []const KernelSpec = &.{};
    for (modules) |mod| out = out ++ mod.specs[0..];
    break :blk out ++ &[_]KernelSpec{ head, head_rows };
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

/// `head` for GPUs without NAX (`mistral5_mlp.linear_rows_source` with FP32 logits): up to
/// `mlp.rows_max` rows read the table once, each row's logits independent of the others.
pub const head_rows: KernelSpec = .{
    .name = "sushi_m5_lm_head_rows",
    .inputs = &.{ mlp.input("x", .bfloat16), mlp.input("w", .bfloat16) },
    .outputs = &.{mlp.output("out", .float32)},
    .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
    .source = mlp.linear_rows_f32_source,
};

test "mistral5 metallib catalog resolves all 77 Nano and Flash kernel specs" {
    try std.testing.expectEqual(@as(usize, 77), specs.len);
    const Case = struct {
        name: []const u8,
        ins: []const custom.RuntimeInput,
        outs: []const custom.Dtype,
        targs: []const custom.RuntimeTarg,
    };
    const bank = [_]custom.RuntimeInput{
        .{ .name = "expert_h", .dtype = .uint32 }, .{ .name = "w", .dtype = .uint8 },
        .{ .name = "offs16", .dtype = .uint32 },   .{ .name = "bases", .dtype = .uint32 },
        .{ .name = "raw", .dtype = .uint8 },       .{ .name = "codes", .dtype = .uint8 },
        .{ .name = "modes", .dtype = .uint8 },     .{ .name = "lut", .dtype = .uint8 },
        .{ .name = "row_base", .dtype = .uint8 },  .{ .name = "row_off", .dtype = .uint32 },
        .{ .name = "esc_off", .dtype = .uint32 },  .{ .name = "esc_idx", .dtype = .uint32 },
        .{ .name = "esc_val", .dtype = .uint8 },
    };
    const sorted = [_]custom.RuntimeInput{ .{ .name = "slots", .dtype = .uint32 }, .{ .name = "windows", .dtype = .uint32 } };
    const projection = [_]custom.RuntimeTarg{
        .{ .name = "TOPK", .value = .{ .int = 10 } },                        .{ .name = "FUSE_ACT", .value = .{ .boolean = true } },
        .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "L", .value = .{ .int = 768 } },
        .{ .name = "PITCH", .value = .{ .int = 4096 } },
    };
    const cases = [_]Case{
        .{ .name = "sushi_m5_build_coarse2_g1", .ins = &.{ .{ .name = "w", .dtype = .int32 }, .{ .name = "sc", .dtype = .float32 } }, .outs = &.{ .uint32, .float16 }, .targs = &.{.{ .name = "G", .value = .{ .int = 44 } }} },
        .{ .name = "sushi_m5_build_coarse2", .ins = &.{ .{ .name = "w", .dtype = .int8 }, .{ .name = "sc", .dtype = .float16 } }, .outs = &.{ .uint32, .float16 }, .targs = &.{} },
        .{ .name = "sushi_m5_coarse2_topk", .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "codes", .dtype = .uint32 }, .{ .name = "scales", .dtype = .float16 } }, .outs = &.{.uint32}, .targs = &.{} },
        .{ .name = "sushi_m5_fast8_rerank", .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .int8 }, .{ .name = "sc", .dtype = .float16 }, .{ .name = "ids", .dtype = .uint32 } }, .outs = &.{.float32}, .targs = &.{} },
        .{ .name = "sushi_m5_draft_pick", .ins = &.{ .{ .name = "scores", .dtype = .float32 }, .{ .name = "ids", .dtype = .uint32 } }, .outs = &.{ .uint32, .float32 }, .targs = &.{.{ .name = "MAPPED", .value = .{ .boolean = true } }} },
        .{ .name = "sushi_m5_coarse2_topk_batch", .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "codes", .dtype = .uint32 }, .{ .name = "scales", .dtype = .float16 } }, .outs = &.{.uint32}, .targs = &.{ .{ .name = "CAP", .value = .{ .int = 4 } }, .{ .name = "WIDTH", .value = .{ .int = 44 } }, .{ .name = "ROWS", .value = .{ .int = 4 } } } },
        .{ .name = "sushi_m5_fast8_rerank_batch", .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .int8 }, .{ .name = "sc", .dtype = .float16 }, .{ .name = "ids", .dtype = .uint32 } }, .outs = &.{.float32}, .targs = &.{} },
        .{ .name = "sushi_m5_draft_pick_batch", .ins = &.{ .{ .name = "scores", .dtype = .float32 }, .{ .name = "ids", .dtype = .uint32 } }, .outs = &.{ .uint32, .float32 }, .targs = &.{.{ .name = "MAPPED", .value = .{ .boolean = true } }} },
        .{ .name = "sushi_m5_build_coarse2_bf16", .ins = &.{.{ .name = "w", .dtype = .bfloat16 }}, .outs = &.{ .uint32, .float16 }, .targs = &.{} },
        .{ .name = "sushi_m5_bf16_rerank", .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 }, .{ .name = "ids", .dtype = .uint32 } }, .outs = &.{.float32}, .targs = &.{} },

        .{
            .name = "m5_mxfp4_ragged_decode",
            .ins = &(bank ++ [_]custom.RuntimeInput{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "ids", .dtype = .uint32 } }),
            .outs = &.{.float32},
            .targs = &projection,
        },
        .{
            .name = "m5_mxfp4_ragged_decode_grouped",
            .ins = &(bank ++ [_]custom.RuntimeInput{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "groups", .dtype = .uint32 } }),
            .outs = &.{.float32},
            .targs = &projection,
        },
        .{
            .name = "m5_mxfp4_group_small",
            .ins = &.{.{ .name = "ids", .dtype = .uint32 }},
            .outs = &.{.uint32},
            .targs = &.{.{ .name = "COUNT", .value = .{ .int = 30 } }},
        },
        .{
            .name = "m5_mxfp4_ragged_smat_gemm",
            .ins = &(bank ++ [_]custom.RuntimeInput{.{ .name = "x", .dtype = .float32 }} ++ sorted),
            .outs = &.{.float32},
            .targs = &projection,
        },
        .{
            .name = "m5_mxfp4_ragged_nax_i8_gemm",
            .ins = &(bank ++ [_]custom.RuntimeInput{ .{ .name = "x", .dtype = .int8 }, .{ .name = "xs", .dtype = .float32 } } ++ sorted),
            .outs = &.{ .int8, .float32, .float32 },
            .targs = &projection,
        },
        .{
            .name = "m5_mxfp4_ragged_quant_act_i8",
            .ins = &.{.{ .name = "x", .dtype = .bfloat16 }},
            .outs = &.{ .int8, .float32 },
            .targs = &.{},
        },
        .{
            .name = "m5_mxfp4_ragged_sort_routes",
            .ins = &.{.{ .name = "ids", .dtype = .uint32 }},
            .outs = &.{ .uint32, .uint32 },
            .targs = &.{.{ .name = "EXPERTS", .value = .{ .int = 512 } }},
        },
        .{
            .name = "m5_mxfp4_ragged_mix",
            .ins = &.{ .{ .name = "pairs", .dtype = .float32 }, .{ .name = "weights", .dtype = .float32 } },
            .outs = &.{.float32},
            .targs = projection[0..1],
        },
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
            .targs = &.{ .{ .name = "ROTATE0", .value = .{ .boolean = true } }, .{ .name = "ROTATE1", .value = .{ .boolean = true } }, .{ .name = "D", .value = .{ .int = 5632 } }, .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } }, .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } }, .{ .name = "DUAL", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_conv",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = true } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "decay", .dtype = .bfloat16 }, .{ .name = "beta", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = false } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_gdp_step1",
            .ins = &.{ .{ .name = "packed_in", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 }, .{ .name = "hist", .dtype = .float32 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 }, .{ .name = "weight", .dtype = .bfloat16 } },
            .outs = &.{ .float32, .bfloat16, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 24 } }, .{ .name = "COLD", .value = .{ .boolean = false } }, .{ .name = "BOUNDED", .value = .{ .boolean = false } }, .{ .name = "LOWER", .value = .{ .int = 0 } }, .{ .name = "BEFORE", .value = .{ .boolean = false } }, .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } } },
        },
        .{
            .name = "sushi_mistral5_gdp_gate",
            .ins = &.{ .{ .name = "result", .dtype = .float32 }, .{ .name = "wo_gate", .dtype = .bfloat16 }, .{ .name = "weight", .dtype = .bfloat16 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "BEFORE", .value = .{ .boolean = false } }, .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_conv_batch",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 }, .{ .name = "meta", .dtype = .uint32 } },
            .outs = &.{ .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step_batch",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "decay", .dtype = .bfloat16 }, .{ .name = "beta", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 }, .{ .name = "meta", .dtype = .uint32 } },
            .outs = &.{ .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step_prefill",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "decay", .dtype = .bfloat16 }, .{ .name = "beta", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = false } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_conv_trace",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 } },
            .outs = &.{ .float32, .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = true } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step_trace",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "decay", .dtype = .bfloat16 }, .{ .name = "beta", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .float32, .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "COLD", .value = .{ .boolean = false } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_conv_trace_batch",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "filter", .dtype = .bfloat16 }, .{ .name = "meta", .dtype = .uint32 }, .{ .name = "hist0", .dtype = .float32 }, .{ .name = "hist1", .dtype = .float32 }, .{ .name = "hist2", .dtype = .float32 }, .{ .name = "hist3", .dtype = .float32 }, .{ .name = "hist4", .dtype = .float32 }, .{ .name = "hist5", .dtype = .float32 }, .{ .name = "hist6", .dtype = .float32 }, .{ .name = "hist7", .dtype = .float32 } },
            .outs = &.{ .float32, .float32, .bfloat16 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_mistral5_gdp_step_trace_batch",
            .ins = &.{ .{ .name = "z", .dtype = .float32 }, .{ .name = "decay", .dtype = .bfloat16 }, .{ .name = "beta", .dtype = .bfloat16 }, .{ .name = "alog", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 }, .{ .name = "meta", .dtype = .uint32 }, .{ .name = "state0", .dtype = .float32 }, .{ .name = "state1", .dtype = .float32 }, .{ .name = "state2", .dtype = .float32 }, .{ .name = "state3", .dtype = .float32 }, .{ .name = "state4", .dtype = .float32 }, .{ .name = "state5", .dtype = .float32 }, .{ .name = "state6", .dtype = .float32 }, .{ .name = "state7", .dtype = .float32 } },
            .outs = &.{ .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32 },
            .targs = &.{ .{ .name = "HEADS", .value = .{ .int = 40 } }, .{ .name = "BOUNDED", .value = .{ .boolean = true } }, .{ .name = "LOWER", .value = .{ .int = @bitCast(@as(f32, -20.0)) } }, .{ .name = "PACKED", .value = .{ .boolean = true } } },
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
            .name = "sushi_m5_sparse_mqa_mma",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 32 } }, .{ .name = "FP8", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_sparse_mqa_split",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{ .float32, .float32 },
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 32 } }, .{ .name = "FP8", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_sparse_mqa_reduce",
            .ins = &.{ .{ .name = "part_out", .dtype = .float32 }, .{ .name = "part_ml", .dtype = .float32 } },
            .outs = &.{.bfloat16},
            .targs = &.{.{ .name = "N_HEADS", .value = .{ .int = 16 } }},
        },
        .{
            .name = "sushi_m5_kv_write_slab",
            .ins = &.{ .{ .name = "k", .dtype = .bfloat16 }, .{ .name = "v", .dtype = .bfloat16 }, .{ .name = "phys_pages", .dtype = .int32 }, .{ .name = "meta", .dtype = .int32 } },
            .outs = &.{.uint8},
            .targs = &.{.{ .name = "FP8", .value = .{ .boolean = true } }},
        },
        .{
            .name = "sushi_m5_sparse_mqa_slab",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "page_lut", .dtype = .int32 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "meta", .dtype = .int32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 32 } }, .{ .name = "FP8", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_sparse_mqa_mma_slab",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "page_lut", .dtype = .int32 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "meta", .dtype = .int32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 32 } }, .{ .name = "FP8", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_sparse_mqa_split_slab",
            .ins = &.{ .{ .name = "q", .dtype = .bfloat16 }, .{ .name = "cache", .dtype = .uint8 }, .{ .name = "page_lut", .dtype = .int32 }, .{ .name = "ids", .dtype = .int32 }, .{ .name = "meta", .dtype = .int32 } },
            .outs = &.{ .float32, .float32 },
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
            .name = "sushi_m5_score_mma",
            .ins = &.{ .{ .name = "q", .dtype = .uint8 }, .{ .name = "keys", .dtype = .uint8 }, .{ .name = "weights", .dtype = .bfloat16 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 8 } }, .{ .name = "WSCALE", .value = .{ .int = @bitCast(@as(f32, 0.03125)) } } },
        },
        .{
            .name = "sushi_m5_score_nax",
            .ins = &.{ .{ .name = "q", .dtype = .uint8 }, .{ .name = "keys", .dtype = .uint8 }, .{ .name = "weights", .dtype = .bfloat16 }, .{ .name = "start", .dtype = .int32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "N_HEADS", .value = .{ .int = 8 } }, .{ .name = "WSCALE", .value = .{ .int = @bitCast(@as(f32, 0.03125)) } } },
        },
        .{
            .name = "sushi_m5_split_qkv",
            .ins = &.{.{ .name = "x", .dtype = .bfloat16 }},
            .outs = &.{ .bfloat16, .bfloat16, .bfloat16 },
            .targs = &.{.{ .name = "Q4", .value = .{ .int = 1024 } }},
        },
        .{
            .name = "sushi_m5_linear_rows",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
            .outs = &.{.bfloat16},
            .targs = &.{.{ .name = "ROWS", .value = .{ .int = 4 } }},
        },
        .{
            .name = "sushi_m5_mxfp8_rows",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 } },
            .outs = &.{.bfloat16},
            .targs = &.{.{ .name = "ROWS", .value = .{ .int = 8 } }},
        },
        .{
            .name = "sushi_m5_linear_rows6",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w0", .dtype = .bfloat16 }, .{ .name = "w1", .dtype = .bfloat16 }, .{ .name = "w2", .dtype = .bfloat16 }, .{ .name = "w3", .dtype = .bfloat16 }, .{ .name = "w4", .dtype = .bfloat16 }, .{ .name = "w5", .dtype = .bfloat16 } },
            .outs = &.{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16 },
            .targs = &.{.{ .name = "ROWS", .value = .{ .int = 3 } }},
        },
        .{
            .name = "sushi_m5_relu2",
            .ins = &.{.{ .name = "x", .dtype = .bfloat16 }},
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "ROTATE", .value = .{ .boolean = true } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } } },
        },
        .{
            .name = "sushi_m5_gate_logits",
            .ins = &.{ .{ .name = "shortcut", .dtype = .bfloat16 }, .{ .name = "gate", .dtype = .bfloat16 } },
            .outs = &.{.float32},
            .targs = &.{},
        },
        .{
            .name = "sushi_m5_gate_logits_mma",
            .ins = &.{ .{ .name = "shortcut", .dtype = .bfloat16 }, .{ .name = "gate", .dtype = .bfloat16 } },
            .outs = &.{.float32},
            .targs = &.{},
        },
        .{
            .name = "sushi_m5_router",
            .ins = &.{ .{ .name = "logits", .dtype = .float32 }, .{ .name = "bias", .dtype = .float32 } },
            .outs = &.{ .uint32, .float32 },
            .targs = &.{ .{ .name = "NUM_EXPERTS", .value = .{ .int = 512 } }, .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "ROUTED_SCALE", .value = .{ .int = @bitCast(@as(f32, 3.16)) } }, .{ .name = "BIAS_ON_LOGITS", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_expert",
            .ins = &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 }, .{ .name = "ids", .dtype = .uint32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "UP", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_expert_mv",
            .ins = &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 }, .{ .name = "ids", .dtype = .uint32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "UP", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_expert_mm",
            .ins = &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 }, .{ .name = "slots", .dtype = .uint32 }, .{ .name = "windows", .dtype = .uint32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "UP", .value = .{ .boolean = false } } },
        },
        .{
            .name = "sushi_m5_expert_mma",
            .ins = &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "w", .dtype = .uint8 }, .{ .name = "scales", .dtype = .uint8 }, .{ .name = "slots", .dtype = .uint32 }, .{ .name = "windows", .dtype = .uint32 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "TOPK", .value = .{ .int = 10 } }, .{ .name = "CLAMP", .value = .{ .int = @bitCast(@as(f32, 16.0)) } }, .{ .name = "UP", .value = .{ .boolean = true } } },
        },
        .{
            .name = "sushi_m5_mix_norm",
            .ins = &.{ .{ .name = "values", .dtype = .float32 }, .{ .name = "weights", .dtype = .float32 }, .{ .name = "norm", .dtype = .bfloat16 }, .{ .name = "eps", .dtype = .float32 } },
            .outs = &.{.bfloat16},
            .targs = &.{ .{ .name = "ROTATE", .value = .{ .boolean = true } }, .{ .name = "D", .value = .{ .int = 1536 } }, .{ .name = "TOPK", .value = .{ .int = 10 } } },
        },
        .{
            .name = "sushi_m5_lm_head",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
            .outs = &.{.float32},
            .targs = &.{ .{ .name = "D", .value = .{ .int = 5632 } }, .{ .name = "V", .value = .{ .int = 262144 } } },
        },
        .{
            .name = "sushi_m5_lm_head_rows",
            .ins = &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
            .outs = &.{.float32},
            .targs = &.{.{ .name = "ROWS", .value = .{ .int = 8 } }},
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
    try std.testing.expectEqual(specs.len, cases.len + pair1.specs.len);
    for (pair1.specs) |spec| {
        var ins: [6]custom.RuntimeInput = undefined;
        var outs: [3]custom.Dtype = undefined;
        var args: [10]custom.RuntimeTarg = undefined;
        for (spec.inputs, 0..) |slot, i| ins[i] = .{ .name = slot.name, .dtype = slot.ty.fixed };
        for (spec.outputs, 0..) |slot, i| outs[i] = slot.ty.fixed;
        for (spec.params, 0..) |param, i| args[i] = .{ .name = param.name, .value = if (param.kind == .fc_bool) .{ .boolean = true } else .{ .int = 16 } };
        var resolved: custom.Resolved = .{};
        try std.testing.expect(custom.resolveSpecs(specs, spec.name, ins[0..spec.inputs.len], outs[0..spec.outputs.len], args[0..spec.params.len], &resolved));
    }
    for (cases) |c| {
        var resolved: custom.Resolved = .{};
        try std.testing.expect(custom.resolveSpecs(specs, c.name, c.ins, c.outs, c.targs, &resolved));
    }
}
