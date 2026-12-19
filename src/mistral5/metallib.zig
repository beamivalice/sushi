//! The same kernel descriptors drive offline compilation and runtime binding.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const KernelSpec = custom.KernelSpec;
const modules = .{
    @import("mistral5_lossless_kernels.zig"),
    @import("mistral5_pair1_moe.zig"),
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

test "mistral5 metallib catalog resolves all 79 Nano and Flash kernel specs" {
    try std.testing.expectEqual(@as(usize, 79), specs.len);
    const Checker = struct {
        count: usize = 0,

        fn check(
            self: *@This(),
            ks: *const KernelSpec,
            vals: []const custom.CtVal,
            in_dtypes: []const custom.Dtype,
            out_dtypes: []const custom.Dtype,
            fname: []const u8,
        ) !void {
            var ins: [custom.max_inputs]custom.RuntimeInput = undefined;
            for (ks.inputs, in_dtypes, 0..) |slot, dt, i| {
                ins[i] = .{ .name = slot.name, .dtype = dt, .scalar = slot.scalar };
            }
            var targs: [64]custom.RuntimeTarg = undefined;
            var n_targs: usize = 0;
            var vi: usize = 0;
            for (ks.params) |p| {
                switch (p.kind) {
                    .ct_int, .ct_bool, .ct_dtype => {
                        targs[n_targs] = .{ .name = p.name, .value = vals[vi] };
                        n_targs += 1;
                        vi += 1;
                    },
                    .io_dtype => vi += 1,
                    .fc_int => {
                        const v: i32 = if (p.ints.len > 0) p.ints[0] else p.default_int orelse 16;
                        targs[n_targs] = .{ .name = p.name, .value = .{ .int = v } };
                        n_targs += 1;
                    },
                    .fc_bool => {
                        targs[n_targs] = .{ .name = p.name, .value = .{ .boolean = true } };
                        n_targs += 1;
                    },
                    .fc_dtype => {
                        const dt: custom.Dtype = if (p.dtypes.len > 0) p.dtypes[0] else .bfloat16;
                        targs[n_targs] = .{ .name = p.name, .value = .{ .dtype = dt } };
                        n_targs += 1;
                    },
                    .fc_io_dtype, .ignored => {},
                }
            }
            var resolved: custom.Resolved = .{};
            try std.testing.expect(custom.resolveSpecs(
                specs,
                ks.name,
                ins[0..ks.inputs.len],
                out_dtypes,
                targs[0..n_targs],
                &resolved,
            ));
            try std.testing.expectEqualStrings(fname, resolved.fnName());
            self.count += 1;
        }
    };
    var total_instantiations: usize = 0;
    for (specs) |*ks| {
        var checker: Checker = .{};
        try custom.visitSpec(ks, &checker, Checker.check);
        try std.testing.expect(checker.count > 0);
        total_instantiations += checker.count;
    }
    try std.testing.expect(total_instantiations >= specs.len);
}
