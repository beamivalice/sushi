//! Hy4Flash precompiled custom kernels catalog (`sushi.metallib`).
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const kernel_contracts = @import("kernel_contracts.zig");
const trellis_sources = if (custom.is_codegen) @import("sushi_trellis_sources") else struct {};
const sparse = if (custom.is_codegen) @import("../kernels/msl/sparse.zig") else struct {};
const msl = if (custom.is_codegen) @import("msl.zig") else struct {};

const hy4_attn = if (custom.is_codegen) msl.attn else struct {};
const hy4_hc = if (custom.is_codegen) msl.hc else struct {};
const hy4_row = if (custom.is_codegen) msl.row else struct {};
const hy4_horiz = if (custom.is_codegen) msl.horiz else struct {};
const hy4_norm = if (custom.is_codegen) msl.norm else struct {};
const hy4_rope = if (custom.is_codegen) msl.rope else struct {};
const hy4_absorb = if (custom.is_codegen) msl.absorb else struct {};
const absorb_nax = if (custom.is_codegen) @import("hy4_absorb_nax_msl.zig") else struct {};
const hy4_engram_gate = if (custom.is_codegen) msl.engram_gate else struct {};
const hy4_chain = if (custom.is_codegen) msl.chain else struct {};
const hy4_front = if (custom.is_codegen) msl.front else struct {};
const hy4_index = if (custom.is_codegen) msl.index else struct {};
const hy4_latent = if (custom.is_codegen) msl.latent else struct {};
const hy4_route = if (custom.is_codegen) msl.route else struct {};
const hy4_dfly_msl = @import("hy4_dfly_msl.zig");

const HcForm = if (custom.is_codegen) msl.hc.Form else enum { plain, expand, back, back_inner, expand_norm, expand_parts, expand_rows };

const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const Dtype = custom.Dtype;

const f32_bf16: []const Dtype = &.{ .float32, .bfloat16 };
const bool_f32: []const Dtype = &.{ .bool_, .float32 };
const map_dts: []const Dtype = &.{ .int32, .uint32, .float32, .bfloat16 };

const hcMixFcFilter = kernel_contracts.HcMixNorm.identityMixFcFilterFn(custom.RuntimeTarg);

fn gemvHorizFcFilter(targs: []const custom.RuntimeTarg) bool {
    const rb = findIntTarg(targs, "RB") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    return r >= 1 and r <= rb and r <= 8 and k > 0 and @rem(k, 128) == 0;
}

fn wideHorizFcFilter(targs: []const custom.RuntimeTarg) bool {
    const rb = findIntTarg(targs, "RB") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    return r >= 1 and r <= rb and r <= 4 and k > 0 and @rem(k, 4) == 0;
}

pub const gemv_horiz_spec: KernelSpec = .{
    .name = "sushi_hy4_gemv_horiz",
    .header = if (custom.is_codegen) hy4_horiz.gemv_spec.mslHeader() else "",
    .source = if (custom.is_codegen) hy4_horiz.gemv_source else "",
    .inputs = &.{
        .{ .name = "w_a", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "w_b", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "x", .ty = .{ .param = "XT" } },
        .{ .name = "hgrid_raw", .ty = .{ .fixed = .uint32 } },
    },
    .outputs = &.{
        .{ .name = "out_a", .ty = .{ .param = "OT" } },
        .{ .name = "out_b", .ty = .{ .param = "OT" } },
    },
    .params = &.{
        .{ .name = "RB", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
        .{ .name = "R", .kind = .fc_int },
        .{ .name = "XT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        .{ .name = "K", .kind = .fc_int },
    },
    .fc_filter = gemvHorizFcFilter,
};

pub const wide_horiz_spec: KernelSpec = .{
    .name = "sushi_hy4_row_horiz_wide",
    .header = if (custom.is_codegen) hy4_horiz.wide_spec.mslHeader() else "",
    .source = if (custom.is_codegen) hy4_horiz.wide_source else "",
    .inputs = &.{
        .{ .name = "w_a", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "w_b", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "x", .ty = .{ .fixed = .float32 } },
        .{ .name = "hgrid_raw", .ty = .{ .fixed = .uint32 } },
    },
    .outputs = &.{
        .{ .name = "out_a", .ty = .{ .fixed = .float32 } },
        .{ .name = "out_b", .ty = .{ .fixed = .float32 } },
    },
    .params = &.{
        .{ .name = "RB", .kind = .ct_int, .ints = &.{ 1, 4 } },
        .{ .name = "R", .kind = .fc_int },
        .{ .name = "K", .kind = .fc_int },
    },
    .fc_filter = wideHorizFcFilter,
};

fn idxSlot(n: []const u8) InputSlot {
    return .{ .name = n, .ty = .{ .fixed = .uint32 }, .allow_i32_as_u32 = true };
}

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

fn hy4IndexWideFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ihd = findIntTarg(targs, "IHD") orelse return false;
    return ihd >= 16 and @rem(ihd, 16) == 0;
}

fn hy4IndexWideSgFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ihd = findIntTarg(targs, "IHD") orelse return false;
    return ihd >= 32 and @rem(ihd, 32) == 0;
}

fn hy4RouteFcFilter(targs: []const custom.RuntimeTarg) bool {
    const fast = findIntTarg(targs, "FAST") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    const n = findIntTarg(targs, "N") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    if (e < 1 or e > 1024 or k < 1 or k > 32 or k > e) return false;
    if (n < 32 or n > 1024 or (n & (n - 1)) != 0 or n < e) return false;
    if (fast != 0) return e > 256 and e <= 512 and n == 512 and k <= 16;
    return true;
}

fn hcSpec(comptime f: HcForm, comptime wide: bool) KernelSpec {
    const name = switch (f) {
        .plain => "sushi_hy4_hc_mix_norm",
        .expand => "sushi_hy4_hc_mix_expand_norm",
        .back => "sushi_hy4_hc_back_mix_norm",
        .back_inner => "sushi_hy4_hc_back_inner_mix_norm",
        .expand_norm => "sushi_hy4_hc_expand_norm_mix_norm",
        .expand_parts => "sushi_hy4_hc_expand_parts_mix_norm",
        .expand_rows => "sushi_hy4_hc_expand_rows_mix_norm",
    } ++ (if (wide) "_wide" else "");

    const ins: []const InputSlot = switch (f) {
        .plain => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .expand => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "y", .ty = .{ .param = "TY" } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .back => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "a", .ty = .{ .param = "TA" } },
            .{ .name = "b", .ty = .{ .param = "TB" } },
            .{ .name = "wn", .ty = .{ .param = "TW" } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .back_inner => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "a", .ty = .{ .fixed = .float16 } },
            .{ .name = "asvh", .ty = .{ .fixed = .float16 } },
            .{ .name = "b", .ty = .{ .fixed = .float16 } },
            .{ .name = "bsvh", .ty = .{ .fixed = .float16 } },
            .{ .name = "wn", .ty = .{ .param = "TW" } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .expand_norm => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "a", .ty = .{ .param = "TA" } },
            .{ .name = "wn", .ty = .{ .param = "TW" } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .expand_parts => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "op", .ty = .{ .fixed = .float32 } },
            .{ .name = "osvh", .ty = .{ .fixed = .float16 } },
            .{ .name = "ow", .ty = .{ .param = "TW" } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .expand_rows => &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "oy", .ty = .{ .fixed = .float32 } },
            .{ .name = "ow", .ty = .{ .param = "TW" } },
            .{ .name = "pin", .ty = .{ .fixed = .float32 } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .param = "TBASE" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
    };

    const outs: []const OutputSlot = if (f == .plain) (if (wide) &.{
        .{ .name = "post", .ty = .{ .fixed = .float32 } },
        .{ .name = "h_out", .ty = .{ .fixed = .float32 } },
        .{ .name = "ctr", .ty = .{ .fixed = .uint32 } },
    } else &.{
        .{ .name = "post", .ty = .{ .fixed = .float32 } },
        .{ .name = "h_out", .ty = .{ .fixed = .float32 } },
    }) else (if (wide) &.{
        .{ .name = "post", .ty = .{ .fixed = .float32 } },
        .{ .name = "h_out", .ty = .{ .fixed = .float32 } },
        .{ .name = "m", .ty = .{ .fixed = .float32 } },
        .{ .name = "ctr", .ty = .{ .fixed = .uint32 } },
    } else &.{
        .{ .name = "post", .ty = .{ .fixed = .float32 } },
        .{ .name = "h_out", .ty = .{ .fixed = .float32 } },
        .{ .name = "m", .ty = .{ .fixed = .float32 } },
    });

    const base_params: []const ParamSpec = &.{
        .{ .name = "TG", .kind = .fc_int },
        .{ .name = "HC", .kind = .ct_int, .ints = &.{4} },
        .{ .name = "MIXN", .kind = .ct_int, .ints = &.{8} },
        .{ .name = "D", .kind = .fc_int },
    };
    const dt_params: []const ParamSpec = switch (f) {
        .plain, .back_inner, .expand_parts, .expand_rows => &.{
            .{ .name = "TBASE", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        },
        .expand => &.{
            .{ .name = "TY", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TBASE", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        },
        .expand_norm => &.{
            .{ .name = "TA", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TBASE", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        },
        .back => &.{
            .{ .name = "TA", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TB", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TBASE", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        },
    };
    const ctr_params: []const ParamSpec = if (wide) &.{.{ .name = "CTR", .kind = .fc_int }} else &.{};
    const extra_params: []const ParamSpec = switch (f) {
        .plain, .expand => &.{},
        .back, .back_inner, .expand_norm => &.{.{ .name = "EPS", .kind = .fc_int }},
        .expand_rows => &.{.{ .name = "OEPS", .kind = .fc_int }},
        .expand_parts => &.{ .{ .name = "OSPLIT", .kind = .fc_int }, .{ .name = "OEPS", .kind = .fc_int } },
    };

    const contract_form: kernel_contracts.HcMixNorm.Form = switch (f) {
        .plain => .plain,
        .expand => .expand,
        .back => .back,
        .back_inner => .back_inner,
        .expand_norm => .expand_norm,
        .expand_parts => .expand_parts,
        .expand_rows => .expand_rows,
    };

    return .{
        .name = name,
        .header = if (custom.is_codegen and (f == .expand_parts or f == .back_inner)) trellis_sources.project_rows_source.ROWS_HELPERS else "",
        .source = if (custom.is_codegen) hy4_hc.kernelSource(f, wide) else "",
        .inputs = ins,
        .outputs = outs,
        .params = base_params ++ dt_params ++ ctr_params ++ extra_params,
        .fc_filter = kernel_contracts.HcMixNorm.fcFilterFn(custom.RuntimeTarg, contract_form, wide),
    };
}

fn engramHeadsSource(a: std.mem.Allocator, nh: usize) ![]const u8 {
    if (!custom.is_codegen) unreachable;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "auto hw = ");
    for (0..nh) |i| {
        if (i + 1 < nh) {
            try out.print(a, "(threadgroup_position_in_grid.x % uint(NH)) == {d} ? w{d} : ", .{ i, i });
        } else {
            try out.print(a, "w{d};\n", .{i});
        }
    }
    try out.appendSlice(a, hy4_engram_gate.heads_body);
    return out.toOwnedSlice(a);
}

fn engramDeltaSource(a: std.mem.Allocator, nc: usize) ![]const u8 {
    if (!custom.is_codegen) unreachable;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "#pragma clang fp contract(off)\n");
    inline for (.{ .{ "d", "ds" }, .{ "s", "sc" } }) |pair| {
        try out.print(a, "auto {s} = ", .{pair[1]});
        for (0..nc) |i| {
            if (i + 1 < nc) {
                try out.print(a, "thread_position_in_grid.y == {d} ? {s}{d} : ", .{ i, pair[0], i });
            } else {
                try out.print(a, "{s}{d};\n", .{ pair[0], i });
            }
        }
    }
    try out.appendSlice(a, hy4_engram_gate.delta_body);
    return out.toOwnedSlice(a);
}

fn engramHeadsInputs(comptime nh: usize) []const InputSlot {
    comptime {
        @setEvalBranchQuota(10000);
        var ins: [1 + nh]InputSlot = undefined;
        ins[0] = .{ .name = "x", .ty = .{ .param = "T" } };
        for (0..nh) |i| {
            ins[1 + i] = .{ .name = std.fmt.comptimePrint("w{d}", .{i}), .ty = .{ .param = "TW" } };
        }
        const final = ins;
        return &final;
    }
}

fn engramDeltaInputs(comptime nc: usize) []const InputSlot {
    comptime {
        @setEvalBranchQuota(10000);
        var ins: [5 + 2 * nc]InputSlot = undefined;
        ins[0] = .{ .name = "h", .ty = .{ .param = "TH" } };
        ins[1] = .{ .name = "v", .ty = .{ .fixed = .float32 } };
        ins[2] = .{ .name = "vsum", .ty = .{ .fixed = .float32 } };
        ins[3] = .{ .name = "gamma", .ty = .{ .param = "TG" } };
        ins[4] = .{ .name = "live", .ty = .{ .fixed = .float32 } };
        for (0..nc) |i| {
            ins[5 + i] = .{ .name = std.fmt.comptimePrint("d{d}", .{i}), .ty = .{ .fixed = .float32 } };
            ins[5 + nc + i] = .{ .name = std.fmt.comptimePrint("s{d}", .{i}), .ty = .{ .param = "TS" } };
        }
        const final = ins;
        return &final;
    }
}

// Both implementations have the same buffers and function constants.
fn absorbNax(comptime sg: KernelSpec, comptime name: []const u8, comptime body: []const u8, comptime kind: kernel_contracts.Absorb.FcKind) KernelSpec {
    var spec = sg;
    spec.name = name;
    spec.nax = true;
    spec.fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, kind);
    if (custom.is_codegen) {
        spec.header = if (sg.header.len == 0) absorb_nax.header else absorb_nax.gated_header;
        spec.source = @field(absorb_nax, body);
    }
    return spec;
}

fn absorbNaxBf16Out(comptime sg: KernelSpec, comptime name: []const u8, comptime body: []const u8, comptime kind: kernel_contracts.Absorb.FcKind) KernelSpec {
    var spec = absorbNax(sg, name, body, kind);
    spec.outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }};
    return spec;
}

fn absorbNaxBf16In(comptime sg: KernelSpec, comptime name: []const u8, comptime body: []const u8, comptime kind: kernel_contracts.Absorb.FcKind) KernelSpec {
    var spec = absorbNax(sg, name, body, kind);
    const Holder = struct {
        const ins = blk: {
            var arr = sg.inputs[0..sg.inputs.len].*;
            if (!std.mem.eql(u8, arr[1].name, "u")) @compileError("absorbNaxBf16In expects input[1] to be 'u'");
            arr[1] = .{ .name = "u", .ty = .{ .fixed = .bfloat16 } };
            break :blk arr;
        };
    };
    spec.inputs = &Holder.ins;
    return spec;
}

const absorb_q_sg: KernelSpec = .{
    .name = "sushi_hy4_absorb_q_sg",
    .source = if (custom.is_codegen) hy4_absorb.q_sg_source else "",
    .inputs = &.{
        .{ .name = "kvb", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "q", .ty = .{ .fixed = .float32 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
    .params = &.{
        .{ .name = "ROWS", .kind = .fc_int },
        .{ .name = "NOPE", .kind = .fc_int },
        .{ .name = "LAT", .kind = .fc_int },
    },
    .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .sg_q),
};

const absorb_v_sg: KernelSpec = .{
    .name = "sushi_hy4_absorb_v_sg",
    .source = if (custom.is_codegen) hy4_absorb.v_sg_source else "",
    .inputs = &.{
        .{ .name = "kvb", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "u", .ty = .{ .fixed = .float32 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
    .params = &.{
        .{ .name = "ROWS", .kind = .fc_int },
        .{ .name = "NOPE", .kind = .fc_int },
        .{ .name = "VDIM", .kind = .fc_int },
        .{ .name = "LAT", .kind = .fc_int },
    },
    .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .sg_v),
};

const absorb_gated_sg: KernelSpec = .{
    .name = "sushi_hy4_absorb_v_sg_gated",
    .header = if (custom.is_codegen) hy4_absorb.sigmoid_header else "",
    .source = if (custom.is_codegen) hy4_absorb.v_sg_gated_source else "",
    .inputs = &.{
        .{ .name = "kvb", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "u", .ty = .{ .fixed = .float32 } },
        .{ .name = "gate", .ty = .{ .param = "TG" } },
        .{ .name = "row0", .ty = .{ .fixed = .int32 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
    .params = &.{
        .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
        .{ .name = "TG", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        .{ .name = "HEADS", .kind = .fc_int },
        .{ .name = "ROWS", .kind = .fc_int },
        .{ .name = "NOPE", .kind = .fc_int },
        .{ .name = "VDIM", .kind = .fc_int },
        .{ .name = "LAT", .kind = .fc_int },
    },
    .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .sg_gated),
};

const absorb_prepared_sg: KernelSpec = .{
    .name = "sushi_hy4_absorb_v_sg_prepared_into",
    .header = if (custom.is_codegen) hy4_absorb.sigmoid_header else "",
    .source = if (custom.is_codegen) hy4_absorb.v_sg_prepared_into_source else "",
    .inputs = &.{
        .{ .name = "kvb", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "u", .ty = .{ .fixed = .float32 } },
        .{ .name = "gate", .ty = .{ .param = "TG" } },
        .{ .name = "suh", .ty = .{ .fixed = .float16 } },
        .{ .name = "row0", .ty = .{ .fixed = .int32 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float16 } }},
    .params = &.{
        .{ .name = "TG", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        .{ .name = "HEADS", .kind = .fc_int },
        .{ .name = "ROWS", .kind = .fc_int },
        .{ .name = "NOPE", .kind = .fc_int },
        .{ .name = "VDIM", .kind = .fc_int },
        .{ .name = "LAT", .kind = .fc_int },
    },
    .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .sg_prepared),
};

const joined = @import("hy4_joined_msl.zig");

fn joinedSpec(comptime ring: bool, comptime kv8: bool) KernelSpec {
    @setEvalBranchQuota(20000);
    const names = joined.inputs(ring, kv8);
    var slots: [names.len]InputSlot = undefined;
    for (names, 0..) |n, i| {
        slots[i] = .{ .name = n, .ty = if (std.mem.eql(u8, n, "sinks")) .{ .param = "TS" } else .{ .fixed = switch (n[0]) {
            'q' => .float32,
            'm' => .int32,
            'k' => .bool_,
            'p' => if (std.mem.eql(u8, n, "picks")) .uint32 else .bfloat16,
            'c' => if (kv8) .uint8 else .bfloat16,
            's' => .float16,
            else => unreachable,
        } } };
    }
    const ins = slots;
    return .{
        .name = joined.name(ring, kv8),
        .header = "",
        .source = if (custom.is_codegen) joined.source(ring, kv8) else "",
        .inputs = &ins,
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &[_]ParamSpec{
            .{ .name = "TS", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
        } ++ if (ring) &[_]ParamSpec{.{ .name = "W", .kind = .fc_int }} else &[_]ParamSpec{},
    };
}

const base_specs: []const KernelSpec = &.{
    // ── hy4_attn (NAX) ──────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_attn_range",
        .nax = true,
        .header = if (custom.is_codegen) hy4_attn.header else "",
        .source = if (custom.is_codegen) hy4_attn.range_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "kc", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kp", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "sink", .ty = .{ .param = "TSINK" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 2, 3, 5, 9 } },
            .{ .name = "BQ", .kind = .ct_int, .ints = &.{ 1, 2 } },
            .{ .name = "TSINK", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_attn_range_bf16",
        .nax = true,
        .header = if (custom.is_codegen) hy4_attn.header else "",
        .source = if (custom.is_codegen) hy4_attn.range_bf16_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "kc", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kp", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "sink", .ty = .{ .param = "TSINK" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int, .ints = &.{512} },
            .{ .name = "R", .kind = .fc_int, .ints = &.{64} },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{9} },
            .{ .name = "BQ", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "TSINK", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_attn_picks",
        .nax = true,
        .header = if (custom.is_codegen) hy4_attn.header else "",
        .source = if (custom.is_codegen) hy4_attn.picks_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "kc", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kp", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "rows", .ty = .{ .fixed = .uint32 } },
            .{ .name = "keep", .ty = .{ .fixed = .bool_ } },
            .{ .name = "sink", .ty = .{ .param = "TSINK" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 2, 3, 5, 9 } },
            .{ .name = "SINGLE", .kind = .fc_bool },
            .{ .name = "TSINK", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    // ── hy4_attn (SIMD, non-NAX `simdgroup_float8x8`) ──────────────────────────
    .{
        .name = "sushi_hy4_attn_simd_range",
        .header = if (custom.is_codegen) hy4_attn.simd_header else "",
        .source = if (custom.is_codegen) hy4_attn.simd_range_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "kc", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kp", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "sink", .ty = .{ .param = "TSINK" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 1, 2, 4, 8 } },
            .{ .name = "TSINK", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_attn_simd_picks",
        .header = if (custom.is_codegen) hy4_attn.simd_header else "",
        .source = if (custom.is_codegen) hy4_attn.simd_picks_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "kc", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kp", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "rows", .ty = .{ .fixed = .uint32 } },
            .{ .name = "keep", .ty = .{ .fixed = .bool_ } },
            .{ .name = "sink", .ty = .{ .param = "TSINK" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 1, 2, 4, 8 } },
            .{ .name = "TSINK", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },

    // ── hy4_hc (14 SIMD kernels: 7 forms × narrow/wide) ─────────────────────────
    hcSpec(.plain, false),
    hcSpec(.plain, true),
    hcSpec(.expand, false),
    hcSpec(.expand, true),
    hcSpec(.back, false),
    hcSpec(.back, true),
    hcSpec(.back_inner, false),
    hcSpec(.back_inner, true),
    hcSpec(.expand_norm, false),
    hcSpec(.expand_norm, true),
    hcSpec(.expand_parts, false),
    hcSpec(.expand_parts, true),
    hcSpec(.expand_rows, false),
    hcSpec(.expand_rows, true),

    // ── hy4_row ─────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_row_f32",
        .source = if (custom.is_codegen) hy4_row.source else "",
        .inputs = &.{
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TM", .kind = .ct_int, .ints = &.{ 1, 2 } },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_row_f32_wide",
        .source = if (custom.is_codegen) hy4_row.wide_source else "",
        .inputs = &.{
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
        },
    },

    // ── hy4_row (absorbed hy4_gemv thru) ────────────────────────────────────────
    .{
        .name = "sushi_hy4_gemv_thru",
        .source = if (custom.is_codegen) hy4_row.thru_source else "",
        .inputs = &.{
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "x", .ty = .{ .param = "XT" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "XT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
        },
    },

    // ── hy4_row horizontal fronts (metal_compose.HorizontalSpec + HorizontalGridParams) ──
    gemv_horiz_spec,
    wide_horiz_spec,

    // ── hy4_norm ────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_rms",
        .source = if (custom.is_codegen) hy4_norm.source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "y", .ty = .{ .param = "TY" } },
            .{ .name = "z", .ty = .{ .param = "TZ" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "hs", .ty = .{ .param = "THP" } },
            .{ .name = "post", .ty = .{ .param = "THP" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TY", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TZ", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "THP", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "ADD", .kind = .fc_bool },
            .{ .name = "YROW", .kind = .fc_bool },
            .{ .name = "MUL", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_hy4_rms_expand_inner",
        .source = if (custom.is_codegen) hy4_norm.expand_inner_source else "",
        .inputs = &.{
            .{ .name = "a", .ty = .{ .fixed = .float16 } },
            .{ .name = "asvh", .ty = .{ .fixed = .float16 } },
            .{ .name = "b", .ty = .{ .fixed = .float16 } },
            .{ .name = "bsvh", .ty = .{ .fixed = .float16 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "hs", .ty = .{ .fixed = .float32 } },
            .{ .name = "post", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
        },
    },

    // ── hy4_rope ────────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_rope_tail",
        .source = if (custom.is_codegen) hy4_rope.source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
            .{ .name = "thw", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "NOPE", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "BASE", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "ROW_MAJOR", .kind = .fc_bool },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },

    // ── hy4_absorb ──────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_absorb_q",
        .source = if (custom.is_codegen) hy4_absorb.q_source else "",
        .inputs = &.{
            .{ .name = "kvb", .ty = .{ .param = "TW" } },
            .{ .name = "q", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TW", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RT", .kind = .fc_int },
            .{ .name = "NSG", .kind = .fc_int },
            .{ .name = "HEADS", .kind = .fc_int },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NOPE", .kind = .fc_int },
            .{ .name = "VDIM", .kind = .ignored },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "QS", .kind = .ignored },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "ROW_MAJOR", .kind = .fc_bool },
        },
        .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .gemv_q),
    },
    .{
        .name = "sushi_hy4_absorb_v",
        .source = if (custom.is_codegen) hy4_absorb.v_source else "",
        .inputs = &.{
            .{ .name = "kvb", .ty = .{ .param = "TW" } },
            .{ .name = "u", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TW", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RT", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ignored },
            .{ .name = "HEADS", .kind = .fc_int },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NOPE", .kind = .fc_int },
            .{ .name = "VDIM", .kind = .fc_int },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "QS", .kind = .ignored },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "ROW_MAJOR", .kind = .ignored },
        },
        .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .gemv_v),
    },
    .{
        .name = "sushi_hy4_absorb_v_gated",
        .header = if (custom.is_codegen) hy4_absorb.sigmoid_header else "",
        .source = if (custom.is_codegen) hy4_absorb.v_source_gated else "",
        .inputs = &.{
            .{ .name = "kvb", .ty = .{ .param = "TW" } },
            .{ .name = "u", .ty = .{ .fixed = .float32 } },
            .{ .name = "gate", .ty = .{ .param = "TG" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TW", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RT", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "NSG", .kind = .ignored },
            .{ .name = "HEADS", .kind = .fc_int },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NOPE", .kind = .fc_int },
            .{ .name = "VDIM", .kind = .fc_int },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "QS", .kind = .ignored },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "ROW_MAJOR", .kind = .ignored },
        },
        .fc_filter = kernel_contracts.Absorb.fcFilterFn(custom.RuntimeTarg, .gemv_v),
    },
    absorb_q_sg,
    absorbNax(absorb_q_sg, "sushi_hy4_absorb_q_nax", "q", .nax_q),
    absorbNaxBf16Out(absorb_q_sg, "sushi_hy4_absorb_q_nax_bf16", "q_bf16", .nax_q),
    absorb_v_sg,
    absorbNax(absorb_v_sg, "sushi_hy4_absorb_v_nax", "v", .nax_v),
    absorb_gated_sg,
    absorbNax(absorb_gated_sg, "sushi_hy4_absorb_v_nax_gated", "gated", .nax_gated),
    absorbNaxBf16In(absorb_gated_sg, "sushi_hy4_absorb_v_nax_gated_bf16", "gated_bf16", .nax_gated),
    absorb_prepared_sg,
    absorbNax(absorb_prepared_sg, "sushi_hy4_absorb_v_nax_prepared_into", "prepared", .nax_prepared),
    absorbNaxBf16In(absorb_prepared_sg, "sushi_hy4_absorb_v_nax_prepared_into_bf16", "prepared_bf16", .nax_prepared),

    // ── hy4_engram_gate ─────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_engram_heads",
        .disambig = "nh4",
        .header = if (custom.is_codegen) hy4_engram_gate.header else "",
        .source_fn = if (custom.is_codegen) custom.codegenFn(engramHeadsSource) else null,
        .source_arg = 4,
        .inputs = engramHeadsInputs(4),
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} },
            .{ .name = "TW", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NH", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_engram_heads",
        .disambig = "nh16",
        .header = if (custom.is_codegen) hy4_engram_gate.header else "",
        .source_fn = if (custom.is_codegen) custom.codegenFn(engramHeadsSource) else null,
        .source_arg = 16,
        .inputs = engramHeadsInputs(16),
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} },
            .{ .name = "TW", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NH", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_engram_value",
        .header = if (custom.is_codegen) hy4_engram_gate.header else "",
        .source = if (custom.is_codegen) hy4_engram_gate.value_source else "",
        .inputs = &.{
            .{ .name = "lin", .ty = .{ .fixed = .float32 } },
            .{ .name = "b", .ty = .{ .param = "TB" } },
        },
        .outputs = &.{
            .{ .name = "out_v", .ty = .{ .fixed = .float32 } },
            .{ .name = "out_sq", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "TB", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_engram_delta",
        .disambig = "nc4",
        .header = if (custom.is_codegen) hy4_engram_gate.header else "",
        .source_fn = if (custom.is_codegen) custom.codegenFn(engramDeltaSource) else null,
        .source_arg = 4,
        .inputs = engramDeltaInputs(4),
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TH", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TG", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TS", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NC", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "INV_N", .kind = .fc_int },
            .{ .name = "INV_SQRT_D", .kind = .fc_int },
        },
    },

    // ── hy4_chain (14 SIMD kernels) ─────────────────────────────────────────────
    .{
        .name = "sushi_hy4_swiglu",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.swiglu_source else "",
        .inputs = &.{
            .{ .name = "g", .ty = .{ .param = "TG" } },
            .{ .name = "u", .ty = .{ .param = "TU" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "TG", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TU", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_swiglu_finish_prepare",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.swiglu_finish_prepare_source else "",
        .inputs = &.{
            .{ .name = "g_inner", .ty = .{ .fixed = .float16 } },
            .{ .name = "g_svh", .ty = .{ .fixed = .float16 } },
            .{ .name = "u_inner", .ty = .{ .fixed = .float16 } },
            .{ .name = "u_svh", .ty = .{ .fixed = .float16 } },
            .{ .name = "d_suh", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float16 } }},
        .params = &.{.{ .name = "DIM", .kind = .fc_int }},
    },
    .{
        .name = "sushi_hy4_swiglu_finish_prepare_i8",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.swiglu_finish_prepare_i8_source else "",
        .inputs = &.{
            .{ .name = "g_inner", .ty = .{ .fixed = .float16 } },
            .{ .name = "g_svh", .ty = .{ .fixed = .float16 } },
            .{ .name = "u_inner", .ty = .{ .fixed = .float16 } },
            .{ .name = "u_svh", .ty = .{ .fixed = .float16 } },
            .{ .name = "d_suh", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{ .{ .name = "out", .ty = .{ .fixed = .int8 } }, .{ .name = "out_s", .ty = .{ .fixed = .float32 } } },
        .params = &.{.{ .name = "DIM", .kind = .fc_int }},
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .swiglu_finish_prepare_i8),
    },
    .{
        .name = "sushi_hy4_recall_groups",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.groups_source else "",
        .inputs = &.{
            .{ .name = "order", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
    },
    .{
        .name = "sushi_hy4_recalled_rows",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.rows_source else "",
        .inputs = &.{
            .{ .name = "groups", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "rows", .ty = .{ .fixed = .uint32 } },
            .{ .name = "keep", .ty = .{ .fixed = .bool_ } },
        },
    },
    .{
        .name = "sushi_hy4_gated",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.gate_source else "",
        .inputs = &.{
            .{ .name = "u", .ty = .{ .fixed = .float32 } },
            .{ .name = "gate", .ty = .{ .param = "TG" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TG", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "V", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .gated),
    },
    .{
        .name = "sushi_hy4_gated_into",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.gate_into_source else "",
        .inputs = &.{
            .{ .name = "u", .ty = .{ .fixed = .float32 } },
            .{ .name = "gate", .ty = .{ .param = "TG" } },
            .{ .name = "row0", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "TG", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = f32_bf16 },
            .{ .name = "V", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .gated),
    },
    .{
        .name = "sushi_hy4_gated_prepared_into",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.gate_prepared_into_source else "",
        .inputs = &.{
            .{ .name = "u", .ty = .{ .fixed = .float32 } },
            .{ .name = "gate", .ty = .{ .param = "TG" } },
            .{ .name = "suh", .ty = .{ .fixed = .float16 } },
            .{ .name = "row0", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float16 } }},
        .params = &.{
            .{ .name = "TG", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .gated_prepared_into),
    },
    .{
        .name = "sushi_hy4_sink_softmax_causal",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.sink_softmax_causal_source else "",
        .inputs = &.{
            .{ .name = "a", .ty = .{ .fixed = .float32 } },
            .{ .name = "b", .ty = .{ .fixed = .float32 } },
            .{ .name = "sinks", .ty = .{ .param = "TS" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TS", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "HEADS_FIRST", .kind = .fc_bool },
            .{ .name = "SINGLE", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_hy4_sink_softmax_mask",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.sink_softmax_mask_source else "",
        .inputs = &.{
            .{ .name = "a", .ty = .{ .fixed = .float32 } },
            .{ .name = "b", .ty = .{ .fixed = .float32 } },
            .{ .name = "mask", .ty = .{ .param = "TM" } },
            .{ .name = "sinks", .ty = .{ .param = "TS" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TM", .kind = .io_dtype, .dtypes = bool_f32 },
            .{ .name = "TS", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "HEADS_FIRST", .kind = .fc_bool },
            .{ .name = "SINGLE", .kind = .fc_bool },
            .{ .name = "MASK_BOOL", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_hy4_dfly_block_mask",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.block_mask_source else "",
        .inputs = &.{
            .{ .name = "keep_in", .ty = .{ .fixed = .bool_ } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{},
    },
    .{
        .name = joined.copy_name,
        .source = if (custom.is_codegen) joined.copy_source else "",
        .inputs = &.{
            .{ .name = "cf", .ty = .{ .fixed = .uint8 } },
            .{ .name = "sf", .ty = .{ .fixed = .float16 } },
            .{ .name = "pf", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = blk: {
            var outs: [joined.copy_outputs.len]OutputSlot = undefined;
            for (joined.copy_outputs, 0..) |name, i| {
                outs[i] = .{ .name = name, .ty = .{ .fixed = switch (name[0]) {
                    'c' => .uint8,
                    's' => .float16,
                    'p' => .bfloat16,
                    else => unreachable,
                } } };
            }
            const result = outs;
            break :blk &result;
        },
        .params = &.{.{ .name = "W", .kind = .fc_int }},
    },
    joinedSpec(true, true),
    joinedSpec(true, false),
    joinedSpec(false, true),
    joinedSpec(false, false),
    .{
        .name = "sushi_hy4_steel_scores_direct",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.steel_scores_direct_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "pe", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "cf", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "pef", .ty = .{ .fixed = .bfloat16 } },
            idxSlot("rows"),
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "s", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_direct_scores),
    },
    .{
        .name = "sushi_hy4_steel_scores_direct_kv8",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.steel_scores_direct_kv8_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .uint8 } },
            .{ .name = "cs", .ty = .{ .fixed = .float16 } },
            .{ .name = "pe", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "cf", .ty = .{ .fixed = .uint8 } },
            .{ .name = "cfs", .ty = .{ .fixed = .float16 } },
            .{ .name = "pef", .ty = .{ .fixed = .bfloat16 } },
            idxSlot("rows"),
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "s", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_direct_scores),
    },
    .{
        .name = "sushi_hy4_steel_values_direct",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.steel_values_direct_source else "",
        .inputs = &.{
            .{ .name = "pp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "cf", .ty = .{ .fixed = .bfloat16 } },
            idxSlot("rows"),
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "u", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "W", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "KSG", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_direct_values),
    },
    .{
        .name = "sushi_hy4_steel_values_direct_kv8",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.steel_values_direct_kv8_source else "",
        .inputs = &.{
            .{ .name = "pp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .uint8 } },
            .{ .name = "cs", .ty = .{ .fixed = .float16 } },
            .{ .name = "cf", .ty = .{ .fixed = .uint8 } },
            .{ .name = "cfs", .ty = .{ .fixed = .float16 } },
            idxSlot("rows"),
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "u", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "W", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "KSG", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_direct_values),
    },
    .{
        .name = "sushi_hy4_ring_keys",
        .header = if (custom.is_codegen) hy4_chain.header else "",
        .source = if (custom.is_codegen) hy4_chain.ring_keys_source else "",
        .inputs = &.{
            .{ .name = "c", .ty = .{ .param = "TC" } },
            .{ .name = "k_pe", .ty = .{ .param = "TP" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "pe_out", .ty = .{ .param = "PE_OUT" } },
        },
        .params = &.{
            .{ .name = "TC", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TP", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "PE_OUT", .kind = .ct_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "sushi_hy4_steel_scores",
        .source = if (custom.is_codegen) hy4_chain.steel_scores_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .float32 } },
            .{ .name = "pe", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{
            .{ .name = "s1", .ty = .{ .fixed = .float32 } },
            .{ .name = "s2", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "U", .kind = .ignored },
            .{ .name = "N", .kind = .ignored },
            .{ .name = "QA", .kind = .fc_int },
            .{ .name = "PA", .kind = .fc_int },
            .{ .name = "CA", .kind = .fc_int },
            .{ .name = "EA", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_scores),
    },
    .{
        .name = "sushi_hy4_steel_values",
        .source = if (custom.is_codegen) hy4_chain.steel_values_source else "",
        .inputs = &.{
            .{ .name = "pp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "u", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "U", .kind = .ignored },
            .{ .name = "W", .kind = .fc_int },
            .{ .name = "PA", .kind = .fc_int },
            .{ .name = "CA", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "PK", .kind = .ignored },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_values),
    },
    .{
        .name = "sushi_hy4_steel_scores_groups",
        .source = if (custom.is_codegen) hy4_chain.steel_scores_groups_source else "",
        .inputs = &.{
            .{ .name = "ql", .ty = .{ .fixed = .float32 } },
            .{ .name = "qp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .float32 } },
            .{ .name = "pe", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{
            .{ .name = "s1", .ty = .{ .fixed = .float32 } },
            .{ .name = "s2", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "U", .kind = .ignored },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_scores_groups),
    },
    .{
        .name = "sushi_hy4_steel_values_groups",
        .source = if (custom.is_codegen) hy4_chain.steel_values_groups_source else "",
        .inputs = &.{
            .{ .name = "pp", .ty = .{ .fixed = .float32 } },
            .{ .name = "c", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "u", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "NPART", .kind = .fc_int },
            .{ .name = "U", .kind = .ignored },
            .{ .name = "W", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "PK", .kind = .fc_int },
        },
        .fc_filter = kernel_contracts.Chain.fcFilterFn(custom.RuntimeTarg, .steel_values_groups),
    },

    // ── hy4_front ───────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_front",
        .source = if (custom.is_codegen) hy4_front.source else "",
        .inputs = &.{
            .{ .name = "ckv", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
            .{ .name = "thw", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_out", .ty = .{ .param = "OT" } },
            .{ .name = "k_out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "CKW", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "BASE", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "PER_ROW", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_hy4_front_into",
        .source = if (custom.is_codegen) hy4_front.into_source else "",
        .inputs = &.{
            .{ .name = "ckv", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "thw", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_dst", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "CKW", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "BASE", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_front_into_kv8",
        .source = if (custom.is_codegen) hy4_front.into_kv8_source else "",
        .inputs = &.{
            .{ .name = "ckv", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "thw", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_dst", .ty = .{ .fixed = .uint8 } },
            .{ .name = "s_dst", .ty = .{ .fixed = .float16 } },
            .{ .name = "k_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TW", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "LAT", .kind = .fc_int },
            .{ .name = "CKW", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "BASE", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
        },
    },

    // ── hy4_index ───────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_index_scores",
        .source = if (custom.is_codegen) hy4_index.score_source else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .float32 } },
            .{ .name = "keys", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "wsc", .ty = .{ .fixed = .float32 } },
            .{ .name = "thw", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "scores", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "IH", .kind = .fc_int },
            .{ .name = "IHD", .kind = .fc_int },
            .{ .name = "TW", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "NOPE", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "BASE", .kind = .fc_int },
            .{ .name = "QSCALE", .kind = .fc_int },
            .{ .name = "KSCALE", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_index_pick",
        .header = if (custom.is_codegen) sparse.TOPK_HEADER else "",
        .source = if (custom.is_codegen) hy4_index.pick_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .float32 } },
            .{ .name = "kk", .ty = .{ .fixed = .int32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "groups", .ty = .{ .fixed = .float32 } },
            .{ .name = "rows", .ty = .{ .fixed = .uint32 } },
            .{ .name = "keep", .ty = .{ .fixed = .bool_ } },
        },
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_hy4_index_wide",
        .source = if (custom.is_codegen) hy4_index.wide_score_source else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .float32 } },
            .{ .name = "keys", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "wsc", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "scores", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "IH", .kind = .fc_int, .ints = &.{ 4, 8, 12, 16, 20, 24, 28, 32 } },
            .{ .name = "IHD", .kind = .fc_int },
        },
        .fc_filter = hy4IndexWideFcFilter,
    },
    .{
        .name = "sushi_hy4_index_wide_sg",
        .source = if (custom.is_codegen) hy4_index.wide_score_sg_source else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .float32 } },
            .{ .name = "keys", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "wsc", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "scores", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "IH", .kind = .fc_int, .ints = &.{ 8, 16 } },
            .{ .name = "IHD", .kind = .fc_int },
        },
        .fc_filter = hy4IndexWideSgFcFilter,
    },
    .{
        .name = "sushi_hy4_index_wide_nax",
        .nax = true,
        .header = if (custom.is_codegen) hy4_index.wide_nax_header else "",
        .source = if (custom.is_codegen) hy4_index.wide_score_nax_source else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .float32 } },
            .{ .name = "keys", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "wsc", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "scores", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "IHD", .kind = .fc_int },
        },
    },

    // ── hy4_latent (`sym_i8_gs16`: 2 planes, zero bias) ─────────────────────────
    .{
        .name = "sushi_hy4_pack_sym_i8",
        .source = if (custom.is_codegen) hy4_latent.pack_sym_i8_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
        },
        .outputs = &.{
            .{ .name = "codes", .ty = .{ .fixed = .uint8 } },
            .{ .name = "scales", .ty = .{ .fixed = .float16 } },
        },
        .params = &.{
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &.{ .bfloat16, .float16, .float32 } },
        },
    },
    .{
        .name = "sushi_hy4_latent_read",
        .source = if (custom.is_codegen) hy4_latent.source else "",
        .inputs = &.{
            .{ .name = "codes", .ty = .{ .fixed = .uint8 } },
            .{ .name = "scales", .ty = .{ .fixed = .float16 } },
            .{ .name = "idx", .ty = .{ .fixed = .uint32 }, .allow_i32_as_u32 = true },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "GATHER", .kind = .fc_bool },
            .{ .name = "WORDS", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_latent_read_bf16",
        .source = if (custom.is_codegen) hy4_latent.source_bf16 else "",
        .inputs = &.{
            .{ .name = "codes", .ty = .{ .fixed = .uint8 } },
            .{ .name = "scales", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "GATHER", .kind = .ignored },
            .{ .name = "WORDS", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_latent_append",
        .source = if (custom.is_codegen) hy4_latent.append_source else "",
        .inputs = &.{
            .{ .name = "c", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_pe", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_dst", .ty = .{ .fixed = .uint8 } },
            .{ .name = "s_dst", .ty = .{ .fixed = .float16 } },
            .{ .name = "pe_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "GROUPS", .kind = .fc_int },
            .{ .name = "ROPE", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_latent_copy_ring",
        .source = if (custom.is_codegen) hy4_latent.copy_ring_source else "",
        .inputs = &.{
            .{ .name = "c_src", .ty = .{ .fixed = .uint8 } },
            .{ .name = "s_src", .ty = .{ .fixed = .float16 } },
            .{ .name = "pe_src", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_dst", .ty = .{ .fixed = .uint8 } },
            .{ .name = "s_dst", .ty = .{ .fixed = .float16 } },
            .{ .name = "pe_dst", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "WIDTH", .kind = .fc_int },
            .{ .name = "GROUPS", .kind = .fc_int },
            .{ .name = "ROPE", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hy4_latent_ring_windows",
        .source = if (custom.is_codegen) hy4_latent.ring_windows_source else "",
        .inputs = &.{
            .{ .name = "codes", .ty = .{ .fixed = .uint8 } },
            .{ .name = "scales", .ty = .{ .fixed = .float16 } },
            .{ .name = "k_pe", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "saved_c", .ty = .{ .fixed = .float32 } },
            .{ .name = "saved_pe", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{
            .{ .name = "c_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "pe_out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "WORDS", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "ROPE", .kind = .fc_int },
        },
    },

    // ── hy4_route ───────────────────────────────────────────────────────────────
    .{
        .name = "sushi_hy4_route",
        .header = if (custom.is_codegen) hy4_route.header else "",
        .source = if (custom.is_codegen) hy4_route.source else "",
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
            .{ .name = "FAST", .kind = .fc_bool },
            .{ .name = "TB", .kind = .io_dtype, .dtypes = f32_bf16 },
            .{ .name = "TM", .kind = .io_dtype, .dtypes = map_dts },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "MAP", .kind = .fc_bool },
        },
        .fc_filter = hy4RouteFcFilter,
    },

    // ── hy4_hc identity-comb fallbacks ──────────────────────────────────────────
    .{
        .name = "hc_ident_norm",
        .source = if (custom.is_codegen) hy4_hc.HC_IDENT_NORM_SOURCE else "",
        .inputs = &.{
            .{ .name = "z", .ty = .{ .fixed = .float32 } },
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "WT" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = .{ .fixed = .float32 } },
            .{ .name = "post", .ty = .{ .fixed = .float32 } },
            .{ .name = "h_out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ZW", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "hc_ident_head",
        .source = if (custom.is_codegen) hy4_hc.HC_IDENT_HEAD_SOURCE else "",
        .inputs = &.{
            .{ .name = "z", .ty = .{ .fixed = .float32 } },
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "WT" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = .{ .fixed = .float32 } },
            .{ .name = "h_out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ZW", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "hc_ident_expand",
        .source = if (custom.is_codegen) hy4_hc.HC_IDENT_EXPAND_SOURCE else "",
        .inputs = &.{
            .{ .name = "h", .ty = .{ .fixed = .float32 } },
            .{ .name = "y", .ty = .{ .param = "YDT" } },
            .{ .name = "post", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "YDT", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
    },
    .{
        .name = "hc_ident_mix_expand",
        .header = if (custom.is_codegen) hy4_hc.HC_HEADER else "",
        .source = if (custom.is_codegen) hy4_hc.HC_IDENT_MIX_EXPAND_SOURCE else "",
        .inputs = &.{
            .{ .name = "h", .ty = .{ .fixed = .float32 } },
            .{ .name = "y", .ty = .{ .param = "YDT" } },
            .{ .name = "post", .ty = .{ .fixed = .float32 } },
            .{ .name = "fn", .ty = .{ .fixed = .float32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 } },
            .{ .name = "base", .ty = .{ .fixed = .float32 } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "m", .ty = .{ .fixed = .float32 } },
            .{ .name = "z", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 4, 8, 12 } },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4, 8 } },
            .{ .name = "YDT", .kind = .io_dtype, .dtypes = f32_bf16 },
        },
        .fc_filter = hcMixFcFilter,
    },
};

/// Combined Hy4.1 metallib specs including `DFly2.1` kernels from `hy4_dfly_msl.zig`.
pub const specs: []const KernelSpec = base_specs ++ hy4_dfly_msl.registerSpecs();
