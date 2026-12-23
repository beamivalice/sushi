//! Step-5-Preview precompiled custom kernels catalog (`sushi.metallib`).
//!
//! Pure Zig — imports no MLX, Metal, or Apple framework symbols so `gen-metallib` compiles it directly.
//! Follows function-constant-first (`fc_int` / `fc_bool` over `.ct_*`) across all 33 Step-5 kernels
//! so tiny, STQ-tiny, and release geometries share the exact same precompiled metallib functions.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const msl = @import("msl.zig");
const sparse = @import("../kernels/msl/sparse.zig");

const step5_norm = msl.step5_norm;
const step5_rope = msl.step5_rope;
const step5_route = msl.step5_route;
const step5_index = msl.step5_index;
const step5_kv = msl.step5_kv;
const step5_attn = msl.step5_attn;
const step5_expert_mv = msl.step5_expert_mv;
const step5_vision = msl.step5_vision;

const KernelSpec = custom.KernelSpec;
const Dtype = custom.Dtype;

const f32_bf16: []const Dtype = &.{ .float32, .bfloat16 };
const map_dts: []const Dtype = &.{ .int32, .uint32, .float32, .bfloat16 };

fn findIntTarg(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) {
            return switch (ta.value) {
                .int => |v| v,
                .boolean => |b| @intFromBool(b),
                .dtype => null,
            };
        }
    }
    return null;
}

fn step5RouteFcFilter(targs: []const custom.RuntimeTarg) bool {
    const fast = findIntTarg(targs, "FAST") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    const n = findIntTarg(targs, "N") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    if (e < 1 or e > 1024 or k < 1 or k > 32 or k > e) return false;
    if (n < 32 or n > 1024 or (n & (n - 1)) != 0 or n < e) return false;
    if (fast != 0) return e > 256 and e <= 512 and n == 512 and k <= 16;
    return true;
}

fn step5IdxScoreFcFilter(targs: []const custom.RuntimeTarg) bool {
    const hpg = findIntTarg(targs, "HPG") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    return hpg >= 1 and hpg <= 8 and @rem(32, hpg) == 0 and d >= 4 and d <= 256 and @rem(d, 4) == 0;
}

fn step5AttnFcFilter(targs: []const custom.RuntimeTarg) bool {
    const g = findIntTarg(targs, "G") orelse return false;
    const hpg = findIntTarg(targs, "HPG") orelse return false;
    return g >= 1 and hpg >= 1 and hpg <= 16;
}

fn step5AttnQuantFcFilter(targs: []const custom.RuntimeTarg) bool {
    const g = findIntTarg(targs, "G") orelse return false;
    const hpg = findIntTarg(targs, "HPG") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    return g >= 1 and hpg >= 1 and hpg <= 16 and (bits == 4 or bits == 6 or bits == 8);
}

fn attnSpec(comptime is_nax: bool) KernelSpec {
    return .{
        .name = if (is_nax) "sushi_step5_attn_nax" else "sushi_step5_attn_simd",
        .nax = is_nax,
        .header = if (is_nax) step5_attn.nax_header else step5_attn.simd_header,
        .source = if (is_nax) step5_attn.nax_source else step5_attn.simd_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
            .{ .name = "lse", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 3, 6 } },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_bool },
            .{ .name = "SPLIT", .kind = .fc_bool },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = step5AttnFcFilter,
    };
}

fn attnQuantSpec(comptime is_nax: bool) KernelSpec {
    return .{
        .name = if (is_nax) "sushi_step5_attn_nax_q" else "sushi_step5_attn_simd_q",
        .nax = is_nax,
        .header = if (is_nax) step5_attn.nax_quant_header else step5_attn.simd_quant_header,
        .source = if (is_nax) step5_attn.nax_quant_source else step5_attn.simd_quant_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "k_s", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_b", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "v_s", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_b", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
            .{ .name = "lse", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{6} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 4, 6, 8 } },
            .{ .name = "SPARSE", .kind = .fc_bool },
            .{ .name = "SPLIT", .kind = .fc_bool },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = step5AttnQuantFcFilter,
    };
}

fn attnSymI8Spec(comptime is_nax: bool) KernelSpec {
    return .{
        .name = if (is_nax) "sushi_step5_attn_nax_i8" else "sushi_step5_attn_simd_i8",
        .nax = is_nax,
        .header = if (is_nax) step5_attn.nax_sym_i8_header else step5_attn.simd_sym_i8_header,
        .source = if (is_nax) step5_attn.nax_sym_i8_source else step5_attn.simd_sym_i8_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "k_s", .ty = .{ .fixed = .float16 } },
            .{ .name = "v_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "v_s", .ty = .{ .fixed = .float16 } },
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
            .{ .name = "lse", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{6} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_bool },
            .{ .name = "SPLIT", .kind = .fc_bool },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = step5AttnFcFilter,
    };
}

fn attnSlabSpec(comptime is_nax: bool) KernelSpec {
    return .{
        .name = if (is_nax) "sushi_step5_attn_nax_slab" else "sushi_step5_attn_simd_slab",
        .nax = is_nax,
        .header = if (is_nax) step5_attn.nax_header else step5_attn.simd_header,
        .source = if (is_nax) step5_attn.nax_slab_source else step5_attn.simd_slab_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "slab", .ty = .{ .fixed = .uint8 } },
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
            .{ .name = "lse", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 3, 6 } },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_bool },
            .{ .name = "SPLIT", .kind = .fc_bool },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = step5AttnFcFilter,
    };
}

fn attnQuantSlabSpec(comptime is_nax: bool) KernelSpec {
    return .{
        .name = if (is_nax) "sushi_step5_attn_nax_q_slab" else "sushi_step5_attn_simd_q_slab",
        .nax = is_nax,
        .header = if (is_nax) step5_attn.nax_quant_header else step5_attn.simd_quant_header,
        .source = if (is_nax) step5_attn.nax_quant_slab_source else step5_attn.simd_quant_slab_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "slab", .ty = .{ .fixed = .uint8 } },
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
            .{ .name = "lse", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{6} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 4, 6, 8 } },
            .{ .name = "SPARSE", .kind = .fc_bool },
            .{ .name = "SPLIT", .kind = .fc_bool },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = step5AttnQuantFcFilter,
    };
}

pub const specs: []const KernelSpec = &.{
    // ── step5_norm.zig ───────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_rms",
        .source = step5_norm.rms_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "W_BIAS", .kind = .fc_int },
            .{ .name = "NARROW_IN", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_add_rms",
        .source = step5_norm.add_rms_source,
        .inputs = &.{
            .{ .name = "res", .ty = .{ .fixed = .float32 } },
            .{ .name = "a", .ty = .{ .param = "TA" } },
            .{ .name = "b", .ty = .{ .param = "TB" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .outputs = &.{
            .{ .name = "res_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "norm_out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "TA", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TB", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "W_BIAS", .kind = .fc_int },
            .{ .name = "HAS_B", .kind = .fc_bool },
            .{ .name = "NARROW_IN", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_clamped_swiglu",
        .source = step5_norm.clamped_swiglu_source,
        .inputs = &.{
            .{ .name = "gate", .ty = .{ .param = "T" } },
            .{ .name = "up", .ty = .{ .param = "T" } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "COLS", .kind = .fc_int },
            .{ .name = "LIMIT", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_head_gate",
        .source = step5_norm.head_gate_source,
        .inputs = &.{
            .{ .name = "attn", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "g", .ty = .{ .param = "TG" } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
        },
    },

    // ── step5_rope.zig ───────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_qknorm_rope",
        .source = step5_rope.qknorm_rope_source,
        .inputs = &.{
            .{ .name = "qkv", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "q_w", .ty = .{ .fixed = .float32 } },
            .{ .name = "k_w", .ty = .{ .fixed = .float32 } },
            .{ .name = "inv_freq", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_out", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "HQ", .kind = .fc_int },
            .{ .name = "HKV", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_head_norm_rope",
        .source = step5_rope.head_norm_rope_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "nw", .ty = .{ .fixed = .float32 } },
            .{ .name = "inv_freq", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "NH", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },

    // ── step5_route.zig ──────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_route",
        .header = step5_route.header,
        .source = step5_route.source,
        .inputs = &.{
            .{ .name = "logits", .ty = .{ .fixed = .float32 } },
            .{ .name = "bias", .ty = .{ .param = "TB" } },
            .{ .name = "map", .ty = .{ .param = "TM" } },
        },
        .outputs = &.{
            .{ .name = "picks", .ty = .{ .fixed = .uint32 } },
            .{ .name = "weights", .ty = .{ .fixed = .float32 } },
            .{ .name = "slots", .ty = .{ .fixed = .uint32 } },
        },
        .params = &.{
            .{ .name = "TB", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TM", .kind = .io_dtype, .dtypes = map_dts },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "MAP", .kind = .fc_bool },
            .{ .name = "FAST", .kind = .fc_bool },
            .{ .name = "NORM", .kind = .fc_bool },
            .{ .name = "SCALE", .kind = .fc_int },
        },
        .fc_filter = step5RouteFcFilter,
    },

    // ── step5_index.zig ──────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_idx_norm_rope",
        .source = step5_index.idx_norm_rope_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "b", .ty = .{ .param = "TB" } },
            .{ .name = "inv_freq", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TB", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "NH", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "W_BIAS", .kind = .fc_int },
            .{ .name = "SUBTRACT_MEAN", .kind = .fc_bool },
            .{ .name = "HAS_BIAS", .kind = .fc_bool },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_csa_compress",
        .header = step5_index.E4M3_HEADER,
        .source = step5_index.csa_compress_source,
        .inputs = &.{
            .{ .name = "k", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "z", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .uint8 } },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RSIZE", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_idx_score",
        .header = step5_index.E4M3_HEADER,
        .source = step5_index.idx_score_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "summary", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "scores", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HPG", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RSIZE", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
        .fc_filter = step5IdxScoreFcFilter,
    },
    .{
        .name = "sushi_step5_idx_select",
        .header = sparse.TOPK_HEADER,
        .source = step5_index.idx_select_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "kk", .ty = .{ .fixed = .int32 } },
            .{ .name = "qpos", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_idx_select_chunk",
        .header = sparse.TOPK_HEADER,
        .source = step5_index.idx_select_chunk_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "kk", .ty = .{ .fixed = .int32 } },
            .{ .name = "qpos", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "cand", .ty = .{ .fixed = .int32 } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_idx_select_merge",
        .header = sparse.TOPK_HEADER,
        .source = step5_index.idx_select_merge_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "ids", .ty = .{ .fixed = .int32 } },
            .{ .name = "kk", .ty = .{ .fixed = .int32 } },
            .{ .name = "qpos", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "packed", .ty = .{ .fixed = .int32 } },
            .{ .name = "counts", .ty = .{ .fixed = .int32 } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },

    // ── step5_kv.zig ─────────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_ring_write",
        .source = step5_kv.ring_write_source,
        .inputs = &.{
            .{ .name = "k_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "k_dst", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "COLS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_kv_append_q8",
        .source = step5_kv.kv_append_q8_source,
        .inputs = &.{
            .{ .name = "k_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "kq_dst", .ty = .{ .fixed = .uint32 } },
            .{ .name = "ks_dst", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kb_dst", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "vq_dst", .ty = .{ .fixed = .uint32 } },
            .{ .name = "vs_dst", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "vb_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "GROUPS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_kv_dequant_q8",
        .source = step5_kv.kv_dequant_q8_source,
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "scales", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "biases", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "WORDS", .kind = .fc_int },
            .{ .name = "GROUPS", .kind = .fc_int },
        },
    },

    // ── step5_attn.zig ───────────────────────────────────────────────────────────────────────────
    attnSpec(true),
    attnSpec(false),
    attnQuantSpec(true),
    attnQuantSpec(false),
    attnSymI8Spec(true),
    attnSymI8Spec(false),
    // SSD KV-offload: the RAM sparse kernels re-addressed through slab pages, and the tail pack kernels.
    attnSlabSpec(true),
    attnSlabSpec(false),
    attnQuantSlabSpec(true),
    attnQuantSlabSpec(false),
    .{
        .name = "sushi_step5_slab_append_bf16",
        .source = step5_attn.slab_append_bf16_source,
        .inputs = &.{
            .{ .name = "k_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "tail", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "slab", .ty = .{ .fixed = .uint8 } },
        },
        .params = &.{
            .{ .name = "COLS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_slab_append_q",
        .source = step5_attn.slab_append_q_source,
        .inputs = &.{
            .{ .name = "k_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "k_s", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_b", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_q", .ty = .{ .fixed = .uint32 } },
            .{ .name = "v_s", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_b", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "tail", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "slab", .ty = .{ .fixed = .uint8 } },
        },
        .params = &.{
            .{ .name = "WORDS", .kind = .fc_int },
            .{ .name = "GROUPS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_attn_merge",
        .source = step5_attn.merge_source,
        .inputs = &.{
            .{ .name = "partial_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "partial_lse", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
        },
    },

    // ── step5_expert_mv.zig ──────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_expert_mv",
        .source = step5_expert_mv.mv_source,
        .inputs = &.{
            .{ .name = "bank", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "rows", .ty = .{ .param = "T" } },
            .{ .name = "groups", .ty = .{ .fixed = .uint32 } },
            .{ .name = "picks", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "NV", .kind = .ct_int, .ints = &.{@intCast(step5_expert_mv.vectors)} },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_expert_gate_up_mv",
        .source = step5_expert_mv.gate_up_source,
        .inputs = &.{
            .{ .name = "gate_bank", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "up_bank", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "rows", .ty = .{ .param = "T" } },
            .{ .name = "groups", .ty = .{ .fixed = .uint32 } },
            .{ .name = "picks", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "NV", .kind = .ct_int, .ints = &.{@intCast(step5_expert_mv.vectors)} },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "LIMIT_BITS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_step5_topk_gather",
        .source = step5_expert_mv.gather_source,
        .inputs = &.{
            .{ .name = "slot_out", .ty = .{ .param = "T" } },
            .{ .name = "weights", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "TOP_K", .kind = .fc_int },
        },
    },

    // ── step5_vision.zig ─────────────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_step5_vit_rope2d",
        .source = step5_vision.rope2d_source,
        .inputs = &.{
            .{ .name = "qkv", .ty = .{ .param = "T" } },
            .{ .name = "inv_freq", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = .{ .param = "T" } },
            .{ .name = "k_out", .ty = .{ .param = "T" } },
            .{ .name = "v_out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "HD", .kind = .fc_int },
            .{ .name = "USE_ROPE", .kind = .fc_bool },
            .{ .name = "USE_CLS", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_step5_quick_gelu",
        .source = step5_vision.quick_gelu_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_step5_im2col_3x3_s2_p1",
        .source = step5_vision.im2col_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "C", .kind = .fc_int },
        },
    },
};
