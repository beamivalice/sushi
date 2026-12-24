//! The same kernel descriptors drive offline compilation and runtime binding.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const msl = @import("msl.zig");
const KernelSpec = custom.KernelSpec;
const pair1 = @import("mistral5_pair1_msl.zig");
const modules = .{
    msl.lossless,
    pair1,
    msl.shortlist,
    msl.wide_res,
    msl.gdp,
    msl.gdp_prefill,
    msl.gdp_trace,
    msl.attn,
    msl.idx,
    msl.mlp,
    msl.moe,
    msl.mxfp4_nax,
};

pub const specs: []const KernelSpec = blk: {
    var out: []const KernelSpec = &.{};
    for (modules) |mod| out = out ++ mod.specs[0..];
    break :blk out ++ &[_]KernelSpec{ head, head_rows, safehighk };
};

/// Preserve FP32 logits without widening the entire BF16 vocabulary table.
pub const head: KernelSpec = .{
    .name = "sushi_m5_lm_head",
    .inputs = &.{ msl.input("x", .bfloat16), msl.input("w", .bfloat16) },
    .outputs = &.{msl.output("logits", .float32)},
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
    .inputs = &.{ msl.input("x", .bfloat16), msl.input("w", .bfloat16) },
    .outputs = &.{msl.output("out", .float32)},
    .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
    .source = msl.mlp.linear_rows_f32_source,
};

/// Opt-in SafeHighK asymmetric draft MoE routing (`SUSHI_M5_SAFEHIGHK`):
/// keeps anchor row 0 bit-for-bit native top-k, bounds new unique experts per draft row `m >= 1`
/// while granting free reuse of experts already in the cumulative union, renormalizes kept weights
/// per draft row to preserve original row weight sum, and fills pruned slots with load-balanced
/// unused row-0 experts at weight `0.0f` (distinct valid IDs in `0..NUM_EXPERTS-1`, zero new experts).
pub const safehighk: KernelSpec = .{
    .name = "sushi_m5_safehighk",
    .inputs = &.{ msl.input("ids", .uint32), msl.input("weights", .float32) },
    .outputs = &.{ msl.output("ids_out", .uint32), msl.output("weights_out", .float32) },
    .params = &.{
        .{ .name = "NUM_EXPERTS", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "B_PACK0", .kind = .fc_int, .default_int = 0 },
        .{ .name = "B_PACK1", .kind = .fc_int, .default_int = 0 },
        .{ .name = "B_PACK2", .kind = .fc_int, .default_int = 0 },
        .{ .name = "B_PACK3", .kind = .fc_int, .default_int = 0 },
    },
    .source =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint T = uint(ids_shape[0]);
    \\const uint topk = uint(TOPK);
    \\const uint n_exp = uint(NUM_EXPERTS);
    \\const uint count = T * topk;
    \\if (T < 2u || T > 16u || topk == 0u || topk > 16u || n_exp == 0u || n_exp > 512u || topk > n_exp) {
    \\    for (uint i = lane; i < count; i += 32u) {
    \\        ids_out[i] = ids[i];
    \\        weights_out[i] = weights[i];
    \\    }
    \\    return;
    \\}
    \\const uint b_pack[4] = { uint(B_PACK0), uint(B_PACK1), uint(B_PACK2), uint(B_PACK3) };
    \\threadgroup uint tg_ids[256];
    \\threadgroup float tg_wts[256];
    \\for (uint i = lane; i < count; i += 32u) {
    \\    tg_ids[i] = ids[i];
    \\    tg_wts[i] = weights[i];
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lane == 0u) {
    \\    uint in_union[16];
    \\    for (uint w = 0u; w < 16u; ++w) in_union[w] = 0u;
    \\    uint row0_ids[16];
    \\    uint row0_use[16];
    \\    for (uint k = 0u; k < topk; ++k) {
    \\        const uint e = tg_ids[k];
    \\        row0_ids[k] = e;
    \\        row0_use[k] = 1u;
    \\        if (e < n_exp) in_union[e >> 5u] |= (1u << (e & 31u));
    \\    }
    \\    for (uint m = 1u; m < T; ++m) {
    \\        const uint base = m * topk;
    \\        const uint idx = m - 1u;
    \\        const uint budget = (b_pack[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xffu;
    \\        uint row_used[16];
    \\        for (uint w = 0u; w < 16u; ++w) row_used[w] = 0u;
    \\        bool keep[16];
    \\        float w_orig = 0.0f;
    \\        float w_kept = 0.0f;
    \\        uint new_added = 0u;
    \\        bool any_pruned = false;
    \\        for (uint k = 0u; k < topk; ++k) {
    \\            const uint e = tg_ids[base + k];
    \\            const float w = tg_wts[base + k];
    \\            w_orig += w;
    \\            const bool valid = (e < n_exp);
    \\            const bool dup = valid && ((row_used[e >> 5u] & (1u << (e & 31u))) != 0u);
    \\            const bool in_u = valid && !dup && ((in_union[e >> 5u] & (1u << (e & 31u))) != 0u);
    \\            if (in_u) {
    \\                keep[k] = true;
    \\                w_kept += w;
    \\                row_used[e >> 5u] |= (1u << (e & 31u));
    \\            } else if (valid && !dup && new_added < budget) {
    \\                keep[k] = true;
    \\                new_added += 1u;
    \\                w_kept += w;
    \\                row_used[e >> 5u] |= (1u << (e & 31u));
    \\            } else {
    \\                keep[k] = false;
    \\                any_pruned = true;
    \\            }
    \\        }
    \\        for (uint k = 0u; k < topk; ++k) {
    \\            if (!keep[k]) continue;
    \\            const uint e = tg_ids[base + k];
    \\            if (e < n_exp) in_union[e >> 5u] |= (1u << (e & 31u));
    \\            for (uint r = 0u; r < topk; ++r) {
    \\                if (row0_ids[r] == e) {
    \\                    row0_use[r] += 1u;
    \\                    break;
    \\                }
    \\            }
    \\        }
    \\        if (any_pruned) {
    \\            const float renorm = (w_kept > 0.0f) ? (w_orig / w_kept) : 0.0f;
    \\            for (uint k = 0u; k < topk; ++k) {
    \\                if (keep[k]) {
    \\                    tg_wts[base + k] = tg_wts[base + k] * renorm;
    \\                } else {
    \\                    uint best_r = topk;
    \\                    uint best_use = 0xffffffffu;
    \\                    for (uint r = 0u; r < topk; ++r) {
    \\                        const uint cand = row0_ids[r];
    \\                        if (cand < n_exp && ((row_used[cand >> 5u] & (1u << (cand & 31u))) == 0u)) {
    \\                            if (row0_use[r] < best_use) {
    \\                                best_use = row0_use[r];
    \\                                best_r = r;
    \\                            }
    \\                        }
    \\                    }
    \\                    if (best_r < topk) {
    \\                        const uint cand = row0_ids[best_r];
    \\                        tg_ids[base + k] = cand;
    \\                        row_used[cand >> 5u] |= (1u << (cand & 31u));
    \\                        row0_use[best_r] += 1u;
    \\                    }
    \\                    tg_wts[base + k] = 0.0f;
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = lane; i < count; i += 32u) {
    \\    ids_out[i] = tg_ids[i];
    \\    weights_out[i] = tg_wts[i];
    \\}
    ,
};

test "mistral5 metallib catalog resolves all 88 Nano and Flash kernel specs" {
    try std.testing.expectEqual(@as(usize, 88), specs.len);
    const Checker = struct {
        alloc: std.mem.Allocator,
        seen: *std.StringHashMapUnmanaged(void),
        count: usize = 0,

        fn fcDtypeFor(ks: *const KernelSpec, ty: custom.TypeRef, fallback: custom.Dtype) custom.Dtype {
            return switch (ty) {
                .fixed => fallback,
                .param => |pname| for (ks.params) |p| {
                    if (std.mem.eql(u8, p.name, pname) and p.kind.isFcDtype()) {
                        break if (p.dtypes.len > 0) p.dtypes[0] else .bfloat16;
                    }
                } else fallback,
            };
        }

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
                ins[i] = .{ .name = slot.name, .dtype = fcDtypeFor(ks, slot.ty, dt), .scalar = slot.scalar };
            }
            var outs: [custom.max_outputs]custom.Dtype = undefined;
            for (ks.outputs, out_dtypes, 0..) |slot, dt, i| {
                outs[i] = fcDtypeFor(ks, slot.ty, dt);
            }
            var targs: [64]custom.RuntimeTarg = undefined;
            var n_targs: usize = 0;
            var vi: usize = 0;
            var exp_fc_ints: usize = 0;
            var exp_fc_bools: usize = 0;
            for (ks.params) |p| {
                switch (p.kind) {
                    .ct_int, .ct_bool, .ct_dtype => {
                        targs[n_targs] = .{ .name = p.name, .value = vals[vi] };
                        n_targs += 1;
                        vi += 1;
                    },
                    .io_dtype => vi += 1,
                    .fc_int => {
                        exp_fc_ints += 1;
                        if (p.default_int == null or ks.fc_filter != null) {
                            const v: i32 = if (p.ints.len > 0) p.ints[0] else p.default_int orelse 16;
                            targs[n_targs] = .{ .name = p.name, .value = .{ .int = v } };
                            n_targs += 1;
                        }
                    },
                    .fc_bool => {
                        exp_fc_bools += 1;
                        targs[n_targs] = .{ .name = p.name, .value = .{ .boolean = true } };
                        n_targs += 1;
                    },
                    .fc_dtype => {
                        exp_fc_ints += 1;
                        const dt: custom.Dtype = if (p.dtypes.len > 0) p.dtypes[0] else .bfloat16;
                        targs[n_targs] = .{ .name = p.name, .value = .{ .dtype = dt } };
                        n_targs += 1;
                    },
                    .fc_io_dtype => exp_fc_ints += 1,
                    .ignored => {},
                }
            }
            var resolved: custom.Resolved = .{};
            try std.testing.expect(custom.resolveSpecs(
                specs,
                ks.name,
                ins[0..ks.inputs.len],
                outs[0..ks.outputs.len],
                targs[0..n_targs],
                &resolved,
            ));
            try std.testing.expectEqualStrings(fname, resolved.fnName());
            const ints = resolved.intSlice();
            const flags = resolved.flagSlice();
            try std.testing.expectEqual(exp_fc_ints, ints.len);
            try std.testing.expectEqual(exp_fc_bools, flags.len);
            if (ints.len > 1) for (1..ints.len) |i| try std.testing.expect(ints[i - 1].index < ints[i].index);
            if (flags.len > 1) for (1..flags.len) |i| try std.testing.expect(flags[i - 1].index < flags[i].index);
            try std.testing.expect(!self.seen.contains(fname));
            const key = try self.alloc.dupe(u8, fname);
            errdefer self.alloc.free(key);
            try self.seen.putNoClobber(self.alloc, key, {});
            self.count += 1;
        }
    };
    const alloc = std.testing.allocator;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| alloc.free(k.*);
        seen.deinit(alloc);
    }
    var total_instantiations: usize = 0;
    for (specs) |*ks| {
        var checker: Checker = .{ .alloc = alloc, .seen = &seen };
        try custom.visitSpec(ks, &checker, Checker.check);
        try std.testing.expect(checker.count > 0);
        total_instantiations += checker.count;
    }
    try std.testing.expect(total_instantiations >= specs.len);
}
