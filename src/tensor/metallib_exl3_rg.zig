//! EXL3 rate-grouped & fused/folded metallib compilation units:
//!   - `exl3_rg_simd`: `rate_groups` mixed-rate decode kernels (unified rate switch + FC tile_major/clamp)
//!   - `exl3_fz_simd`: fused SIMD kernels (`sushi_exl3_fz_*`, `sushi_rg_fold_*`, `sushi_gated_fold_*` affine)
//!   - `exl3_fz_nax`:  NAX fused kernels (`sushi_exl3_fz_{pair,down}*_snax*`, `sushi_rg_fold_*_tr_*`, `sushi_gated_fold_*_tr_*`)
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_exl3_common.zig");
const exl3_mod = @import("sushi_exl3");
const src_f16 = exl3_mod.kernels_source_f16;
const src_fused = exl3_mod.kernels_source_fused;
const rg_kernels = exl3_mod.rate_groups_kernels;
const project_rows = exl3_mod.project_rows;
const shared_trellis = exl3_mod.shared_trellis;
const riders_gated = exl3_mod.riders_gated;
const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;

fn pairLaneOrderHalf4(a: std.mem.Allocator, src: []const u8) ![]u8 {
    // Stage `prepared` in lane order so `sushi_gated_fold_pair` / `sushi_gated_fold_pair_tr`
    // read one 8B `threadgroup half4` per lane and k-tile (matching `pair_split`) instead of 4 scalar halves.
    var s0 = try common.replaceOnceAlloc(a, src, "const uint pw = pj * KSPAN + b * 128u;", "const uint pw = pj * KSPAN + b * 128u + " ++ src_f16.LANE_ORDER_SLOT ++ ";");
    s0 = try common.replaceOnceAlloc(a, s0, "prepared[pw + lane] = half((s0 + s2) * psc);\n      prepared[pw + lane + 32u] = half((s1 + s3) * psc);\n      prepared[pw + lane + 64u] = half((s0 - s2) * psc);\n      prepared[pw + lane + 96u] = half((s1 - s3) * psc);", "prepared[pw] = half((s0 + s2) * psc);\n      prepared[pw + 32u] = half((s1 + s3) * psc);\n      prepared[pw + 64u] = half((s0 - s2) * psc);\n      prepared[pw + 96u] = half((s1 - s3) * psc);");
    s0 = try common.replaceOnceAlloc(a, s0, "const float in0 = float(pp[u * SGS * TILE + row0]);\n        const float in1 = float(pp[u * SGS * TILE + row1]);\n        const float in2 = float(pp[u * SGS * TILE + row2]);\n        const float in3 = float(pp[u * SGS * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + (lane & 3u) * 4u)));\n        const float in0 = in4.x;\n        const float in1 = in4.y;\n        const float in2 = in4.z;\n        const float in3 = in4.w;");
    s0 = try common.replaceOnceAlloc(a, s0, "const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);\n      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);\n      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);\n      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u)));\n      const float in0 = in4.x;\n      const float in1 = in4.y;\n      const float in2 = in4.z;\n      const float in3 = in4.w;");
    return s0;
}

fn alignPairPrepared(a: std.mem.Allocator, base: []const u8) ![]u8 {
    return common.replaceOnceAlloc(
        a,
        base,
        std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{common.tg_caps.pair_prepared}),
        std.fmt.comptimePrint("alignas(16) threadgroup half prepared[{d}];", .{common.tg_caps.pair_prepared}),
    );
}

/// Keep the singleton's two-tile funnel. Wider rungs walk one K tile per step,
/// and triples/quads finish one output tile at a time into disjoint partials
/// before the common barrier. Each weight still feeds all members.
fn snaxFour(comptime base: []const u8) []const u8 {
    @setEvalBranchQuota(2000000);
    const replace = src_f16.metalReplaceFound;
    const start = std.mem.indexOf(u8, base, "float acc[2u]").?;
    const head = replace(base[0..start], "(uint(GROUP) <= 2u) ? 2u : 1u", "2u");
    // members[0] is already first. Exclude that lane so singleton leaders
    // never enter the dynamic member insertion loop. Earlier hits still count for rank.
    const members = replace(head, "uint members[GROUP];", "uint4 members;");
    const seeded = replace(members, "uint m = 0u;", "uint m = 1u;");
    const select = replace(seeded, "const bool hit = ", "const bool hit = i * 32u + lane != first && ");
    const step = replace(base[start..], "2u * SGS", "SGS");
    const single_k = replace(replace(step, "u < 2u", "u < 1u"), "merged[2]", "merged[1]");
    comptime var s: []const u8 = select ++ single_k;
    inline for (.{ "3u", "uint(GROUP)" }) |mc| {
        const lo = std.mem.indexOf(u8, s, "float acc[" ++ mc ++ "]").?;
        const hi = std.mem.indexOfPos(u8, s, lo, "threadgroup_barrier(").?;
        const tile = replace(s[lo..hi], "OTPT_CAP", "1u");
        const loads = replace(tile, " + o * PACKED_W", " + tile * PACKED_W");
        const stores = replace(loads, "j * uint(OTPT) + o", "j * uint(OTPT) + tile");
        s = s[0..lo] ++ "\n#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n" ++ stores ++ "}\n" ++ s[hi..];
    }
    return s;
}

const fc_nsg: ParamSpec = .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 4, 6, 8, 16 }, .default_int = 4 };

fn capPairDevicePreparedNsg(targs: []const custom.RuntimeTarg) bool {
    const idim = common.findIntTarg(targs, "IDIM") orelse return false;
    const nsplit = common.findIntTarg(targs, "NSPLIT") orelse return false;
    const nsg = common.findIntTarg(targs, "NSG") orelse 4;
    if (idim <= 0 or nsplit <= 0 or @rem(idim, nsplit) != 0) return false;
    const kspan = @divExact(@as(i64, idim), @as(i64, nsplit));
    if (@rem(kspan, 128) != 0) return false;
    const k_tiles = @divExact(kspan, 16);
    return nsg == 4 or ((nsg == 6 or nsg == 8 or nsg == 16) and @rem(k_tiles, 2 * @as(i64, nsg)) == 0);
}

fn capDownDevicePreparedNsg(targs: []const custom.RuntimeTarg) bool {
    const idim = common.findIntTarg(targs, "IDIM") orelse return false;
    const nsg = common.findIntTarg(targs, "NSG") orelse 4;
    if (idim <= 0 or @rem(idim, 16) != 0) return false;
    const k_tiles = @divExact(@as(i64, idim), 16);
    return nsg == 4 or ((nsg == 6 or nsg == 8 or nsg == 16) and @rem(k_tiles, 2 * @as(i64, nsg)) == 0);
}

fn buildMixedRateBody(a: std.mem.Allocator, kind: common.RgKind, group: u32, comptime snax: bool, comptime lowreg: bool, comptime nsg: bool) ![]u8 {
    const down = (kind == .down or kind == .down_prepared);
    const split_proj = (kind == .pair_prepared or kind == .pair_split);
    const rates: []const i32 = &common.served_scalar_rates;

    const raw_base: []const u8 = if (group > 0) switch (kind) {
        .pair_prepared => switch (group) {
            2 => comptime blk: {
                const s = if (snax) src_fused.pairPreparedGroupedSnaxSource(2) else if (lowreg) src_fused.pairPreparedGroupedLowRegSource(2) else src_fused.pairPreparedGroupedSource(2);
                break :blk if (nsg) src_fused.withNsg(s) else s;
            },
            4 => comptime if (snax) snaxFour(src_fused.pairPreparedGroupedSnaxSource(4)) else src_fused.pairPreparedGroupedSource(4),
            else => unreachable,
        },
        .down_prepared => switch (group) {
            2 => comptime blk: {
                const s = if (snax) src_fused.downGroupedSnaxSource(2) else src_fused.downGroupedSource(2);
                break :blk if (nsg) src_fused.withNsg(s) else s;
            },
            4 => comptime if (snax) snaxFour(src_fused.downGroupedSnaxSource(4)) else src_fused.downGroupedSource(4),
            else => unreachable,
        },
        else => unreachable,
    } else switch (kind) {
        .pair, .pair_split => src_fused.PAIR_GEMV_SOURCE,
        .down => src_fused.DOWN_FUSED_SOURCE,
        .pair_prepared => comptime if (nsg) src_fused.withNsg(src_fused.PAIR_GEMV_PREPARED_SOURCE) else src_fused.PAIR_GEMV_PREPARED_SOURCE,
        .down_prepared => comptime if (nsg) src_fused.withNsg(src_fused.DOWN_PREPARED_SOURCE) else src_fused.DOWN_PREPARED_SOURCE,
    };

    var pre_clean: []const u8 = raw_base;
    if (kind == .pair_split) {
        // `pair_split` holds one projection's KSPAN halves (half the `2 * KSPAN` budget of `pair`).
        // FC-bucketed into a small 1280-half (320 half4) Flash-Next tier (KSPAN = 2560/2) and a
        // full `tg_caps.pair_prepared / 2`-half (`tg_caps.pair_prepared / 8` half4) tier so Metal
        // specialization DCEs the unused buffer without overflowing `capPairPrepared`.
        const small_kspan_halves: usize = 1280;
        const small_half4s: usize = @divExact(small_kspan_halves, 4);
        const large_half4s: usize = @divExact(common.tg_caps.pair_prepared, 8);
        var s0 = try common.replaceOnceAlloc(
            a,
            raw_base,
            "threadgroup half prepared[2u * KSPAN];",
            std.fmt.comptimePrint(
                "threadgroup half4 prep_s[{d}];\nthreadgroup half4 prep_l[{d}];\nthreadgroup half *prepared = (threadgroup half *)((KSPAN <= {d}u) ? prep_s : prep_l);",
                .{ small_half4s, large_half4s, small_kspan_halves },
            ),
        );
        s0 = try common.replaceOnceAlloc(a, s0, "for (uint pj = 0u; pj < 2u; pj++) {", "{\nconst uint pj = proj;");
        s0 = try common.replaceOnceAlloc(a, s0, "const uint pw = pj * KSPAN + b * 128u;", "const uint pw = b * 128u + " ++ src_f16.LANE_ORDER_SLOT ++ ";");
        s0 = try common.replaceOnceAlloc(a, s0, "prepared[pw + lane] = half((s0 + s2) * psc);\n      prepared[pw + lane + 32u] = half((s1 + s3) * psc);\n      prepared[pw + lane + 64u] = half((s0 - s2) * psc);\n      prepared[pw + lane + 96u] = half((s1 - s3) * psc);", "prepared[pw] = half((s0 + s2) * psc);\n      prepared[pw + 32u] = half((s1 + s3) * psc);\n      prepared[pw + 64u] = half((s0 - s2) * psc);\n      prepared[pw + 96u] = half((s1 - s3) * psc);");
        s0 = try common.replaceOnceAlloc(a, s0, "const uint xb = proj * KSPAN;", "const uint xb = 0u;");
        s0 = try common.replaceOnceAlloc(a, s0, "const float in0 = float(pp[u * SGS * TILE + row0]);\n        const float in1 = float(pp[u * SGS * TILE + row1]);\n        const float in2 = float(pp[u * SGS * TILE + row2]);\n        const float in3 = float(pp[u * SGS * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + (lane & 3u) * 4u)));\n        const float in0 = in4.x;\n        const float in1 = in4.y;\n        const float in2 = in4.z;\n        const float in3 = in4.w;");
        s0 = try common.replaceOnceAlloc(a, s0, "const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);\n      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);\n      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);\n      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u)));\n      const float in0 = in4.x;\n      const float in1 = in4.y;\n      const float in2 = in4.z;\n      const float in3 = in4.w;");
        pre_clean = s0;
    } else if (kind == .pair and group == 0) {
        pre_clean = try pairLaneOrderHalf4(a, raw_base);
    }

    var base = try common.fcCleanSource(a, pre_clean);
    if (nsg) {
        base = try common.replaceOptAlloc(a, base, "constexpr uint SGS = uint(NSG);", "const uint SGS = uint(NSG);");
    }
    if (kind == .pair and group == 0) {
        base = try alignPairPrepared(a, base);
    }
    // Unified scalar/PAIR1 mixed-rate header makes `EXL3_LANE_FIRST` a function constant (`FC_B11`),
    // so route lane reads through `exl3_lane_fc`/`exl3_lane_word_fc` (constant-folded per `constexpr uint N`).
    base = try common.fcLaneRewrites(a, base);
    if (kind == .down) {
        base = try common.addFcClamp(a, base);
    }

    const n_decl = if (group > 0)
        "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_W = N / 2u;\n"
    else
        "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n";
    const pair_loop = "for (uint proj = 0u; proj < 2u; proj++) {\n";

    const d = std.mem.indexOf(u8, base, n_decl) orelse std.debug.panic("metallib_exl3: rg missing N_DECL", .{});
    const split_anchor = if (group > 0) "const uint prow = " else if (down) "float acc[OTPT_CAP][4] = {};" else pair_loop;
    const anchor_pos = std.mem.indexOf(u8, base, split_anchor) orelse std.debug.panic("metallib_exl3: rg missing split anchor", .{});
    const z = if (group > 0 or down) base.len else std.mem.lastIndexOfScalar(u8, base, '}') orelse unreachable;

    const body_slice = if (group > 0 or down) base[anchor_pos..z] else base[anchor_pos + pair_loop.len .. z];
    const old_t = if (group > 0)
        "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N)"
    else if (down)
        "(const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)"
    else
        "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)";
    const new_t = if (down)
        "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])"
    else
        "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";

    var body = try common.replaceAllAlloc(a, body_slice, old_t, new_t);
    if (group > 0 and !down) {
        body = try common.replaceAllAlloc(a, body, pair_loop, "{\n");
    }
    // FC_B13 (EXL3_TILE_MAJOR) retiling in-place (constant-folded at PSO creation).
    body = try common.replaceOptAlloc(a, body, "const size_t kstep_w = (size_t)OT * PACKED_W;", "const size_t kstep_w = (size_t)(FC_B13 ? 2u : OT) * PACKED_W;");
    body = try common.replaceOptAlloc(a, body, "SGS * OT * PACKED_W", "(FC_B13 ? (SGS * 2u * PACKED_W) : (SGS * OT * PACKED_W))");
    if (std.mem.indexOf(u8, body, "((size_t)(tk0 + tk_off) * (size_t)OT + ot) * PACKED_W") != null) {
        body = try common.replaceAllAlloc(
            a,
            body,
            "((size_t)(tk0 + tk_off) * (size_t)OT + ot) * PACKED_W",
            "(FC_B13 ? ((((size_t)(ot >> 1u) * (size_t)IT + (tk0 + tk_off)) << 1u) + (ot & 1u)) : ((size_t)(tk0 + tk_off) * (size_t)OT + ot)) * PACKED_W",
        );
    }
    if (std.mem.indexOf(u8, body, "((size_t)tk_off * (size_t)OT + ot) * PACKED_W") != null) {
        body = try common.replaceAllAlloc(
            a,
            body,
            "((size_t)tk_off * (size_t)OT + ot) * PACKED_W",
            "(FC_B13 ? ((((size_t)(ot >> 1u) * (size_t)IT + tk_off) << 1u) + (ot & 1u)) : ((size_t)tk_off * (size_t)OT + ot)) * PACKED_W",
        );
    }
    if (std.mem.indexOf(u8, body, "((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W") != null) {
        body = try common.replaceAllAlloc(
            a,
            body,
            "((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W",
            "(FC_B13 ? ((((size_t)(ot >> 1u) * (size_t)IT + (tk0 + sg)) << 1u) + (ot & 1u)) : ((size_t)(tk0 + sg) * (size_t)OT + ot)) * PACKED_W",
        );
    }
    if (std.mem.indexOf(u8, body, "((size_t)sg * (size_t)OT + ot) * PACKED_W") != null) {
        body = try common.replaceAllAlloc(
            a,
            body,
            "((size_t)sg * (size_t)OT + ot) * PACKED_W",
            "(FC_B13 ? ((((size_t)(ot >> 1u) * (size_t)IT + sg) << 1u) + (ot & 1u)) : ((size_t)sg * (size_t)OT + ot)) * PACKED_W",
        );
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (split_proj) {
        if (group == 0) {
            const pre = try common.replaceOnceAlloc(a, base[0..d], "uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nuint split = uint(threadgroup_position_in_grid.z) >> 1u;");
            try out.appendSlice(a, pre);
            try out.appendSlice(a, base[d + n_decl.len .. anchor_pos]);
        } else {
            try out.appendSlice(a, base[0..d]);
            const pre = try common.replaceOnceAlloc(a, base[d + n_decl.len .. anchor_pos], "const uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nconst uint split = uint(threadgroup_position_in_grid.z) >> 1u;");
            try out.appendSlice(a, pre);
        }
        try out.appendSlice(a, "switch (meta[eid * 8u + proj]) {\n");
        for (rates, 0..) |r, ri| {
            try out.print(a, "case {d}u: if (((as_type<uint>(FC_I{d}) | as_type<uint>(FC_I{d})) & (1u << {d}u)) != 0u) {{\nconstexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{ r, common.fc_rate_mask_g, common.fc_rate_mask_u, ri, r });
            try out.appendSlice(a, body);
            try out.appendSlice(a, "\n} break;\n");
        }
        try out.appendSlice(a, "default: break;\n}\n");
        if (group == 0) try out.appendSlice(a, base[z + 1 ..]);
        return out.toOwnedSlice(a);
    }
    try out.appendSlice(a, base[0..d]);
    try out.appendSlice(a, base[d + n_decl.len .. anchor_pos]);

    if (down) {
        try out.appendSlice(a, "switch (meta[eid * 8u + 2u]) {\n");
        for (rates, 0..) |r, ri| {
            try out.print(a, "case {d}u: if ((as_type<uint>(FC_I{d}) & (1u << {d}u)) != 0u) {{\nconstexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{ r, common.fc_rate_mask_g, ri, r });
            try out.appendSlice(a, body);
            try out.appendSlice(a, "\n} break;\n");
        }
        try out.appendSlice(a, "default: break;\n}\n");
    } else {
        // Single MSL projection loop with one 30-case rate switch instead of Zig-unrolling 2x copies.
        // The combined FC_I46|FC_I47 guard lets Metal PSO specialization DCE every inactive rate first,
        // after which the backend can freely unroll the 2-iteration loop over the 1..3 surviving cases.
        try out.print(a, "for (uint proj = 0u; proj < 2u; ++proj) {{\nconst uint rmask = (proj == 0u) ? as_type<uint>(FC_I{d}) : as_type<uint>(FC_I{d});\nswitch (meta[eid * 8u + proj]) {{\n", .{ common.fc_rate_mask_g, common.fc_rate_mask_u });
        for (rates, 0..) |r, ri| {
            try out.print(a, "case {d}u: if ((((as_type<uint>(FC_I{d}) | as_type<uint>(FC_I{d})) & (1u << {d}u)) != 0u) && ((rmask & (1u << {d}u)) != 0u)) {{\nconstexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{ r, common.fc_rate_mask_g, common.fc_rate_mask_u, ri, ri, r });
            try out.appendSlice(a, body);
            try out.appendSlice(a, "\n} break;\n");
        }
        try out.appendSlice(a, "default: break;\n}\n}\n");
    }
    if (group == 0 and !down) try out.appendSlice(a, base[z + 1 ..]);
    return out.toOwnedSlice(a);
}

fn buildRidersHeaderFc(a: std.mem.Allocator) ![]u8 {
    // Convert qmv_rows<K, GS, FST, RPS> to qmv_rows<RPS>(K, GS, FST, ...) with fixed local arrays [8].
    return a.dupe(u8,
        \\template <int RPS>
        \\inline void qmv_rows(int K, int GS, int FST, const device uint8_t* w, const device bfloat16_t* sc, const device bfloat16_t* bi, const device bfloat16_t* x, uint lane, thread float* result) {
        \\  const int VPT = FST != 0 ? 8 : 4;
        \\  const int BLOCK = VPT * 32;
        \\  const int GROUPS = K / GS;
        \\  const device uint8_t* ws = w + lane * VPT;
        \\  const device bfloat16_t* sp = sc + lane / (GS / VPT);
        \\  const device bfloat16_t* bp = bi + lane / (GS / VPT);
        \\  const device bfloat16_t* xp = x + lane * VPT;
        \\  int k = 0;
        \\  for (; k < (FST != 0 ? K : K - BLOCK); k += BLOCK) {
        \\    float xt[8];
        \\    float sums = 0.0f;
        \\    for (int i = 0; i < VPT; ++i) { sums += xp[i]; xt[i] = xp[i]; }
        \\    for (int row = 0; row < RPS; ++row) {
        \\      uchar codes[8];
        \\      for (int i = 0; i < VPT; ++i) codes[i] = ws[row * K + i];
        \\      const float scale = sp[row * GROUPS];
        \\      const float bias = bp[row * GROUPS];
        \\      float accum = 0.0f;
        \\      for (int i = 0; i < VPT; ++i) accum += xt[i] * codes[i];
        \\      result[row] += scale * accum + sums * bias;
        \\    }
        \\    ws += BLOCK;
        \\    sp += BLOCK / GS;
        \\    bp += BLOCK / GS;
        \\    xp += BLOCK;
        \\  }
        \\  if (FST == 0) {
        \\    const int remaining = clamp(K - k - int(lane) * VPT, 0, VPT);
        \\    if (remaining > 0) {
        \\      float xt[8];
        \\      float sums = 0.0f;
        \\      for (int i = 0; i < remaining; ++i) { sums += xp[i]; xt[i] = xp[i]; }
        \\      for (int row = 0; row < RPS; ++row) {
        \\        uchar codes[8];
        \\        for (int i = 0; i < remaining; ++i) codes[i] = ws[row * K + i];
        \\        const float scale = sp[row * GROUPS];
        \\        const float bias = bp[row * GROUPS];
        \\        float accum = 0.0f;
        \\        for (int i = 0; i < remaining; ++i) accum += xt[i] * codes[i];
        \\        result[row] += scale * accum + sums * bias;
        \\      }
        \\    }
        \\  }
        \\}
        \\
    );
}

fn buildRidersBodyFc(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var s = try a.dupe(u8, raw);
    s = try common.replaceOptAlloc(a, s, "qmv_rows<K, LGS, 0, 1>(", "qmv_rows<1>(K, LGS, 0, ");
    s = try common.replaceOptAlloc(a, s, "qmv_rows<K, GS, FAST, 4>(", "qmv_rows<4>(K, GS, FAST, ");
    return s;
}

fn srcRg(comptime kind: common.RgKind, comptime group: u32, comptime lowreg: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    const use_nsg = (kind == .pair_prepared and !lowreg and group <= 2) or (kind == .down_prepared and group <= 2);
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const full = try buildMixedRateBody(a, kind, group, false, lowreg, use_nsg);
            defer a.free(full);
            var folded: []const u8 = try rg_kernels.foldResidentBody(a, full, .mixed(@field(rg_kernels.Kind, @tagName(kind)), group, true, true));
            if (kind == .pair and group == 0) {
                for ([_][]const u8{ "", " + 32u", " + 64u", " + 96u" }) |off| {
                    const old = try std.fmt.allocPrint(a, "float(x[xr + lane{s}])", .{off});
                    const new = try std.fmt.allocPrint(a, "sushi_fc_ld(x, xr + lane{s}, X_DT)", .{off});
                    folded = try common.replaceOnceAlloc(a, folded, old, new);
                }
            }
            return folded;
        }
    }.f;
}

fn srcFzPrep(a: std.mem.Allocator, _: usize) ![]const u8 {
    return common.buildFusedSource(
        a,
        src_fused.PAIR_PREP_SOURCE,
        src_fused.LANE_PREP_UNSORTED_SOURCE,
        &.{ "x", "suhg", "suhu", "slots", "yg", "yu" },
        &.{ "IDIM", "TOPK" },
    );
}

fn srcFzPrepSnax(a: std.mem.Allocator, _: usize) ![]const u8 {
    return common.buildFusedSource(
        a,
        src_fused.PAIR_PREP_SOURCE,
        rg_kernels.SHARED_PREPARE_SOURCE,
        &.{ "x", "suhg", "suhu", "slots", "yg", "yu" },
        &.{ "IDIM", "TOPK" },
    );
}

fn srcFzMid(a: std.mem.Allocator, _: usize) ![]const u8 {
    const a_clean = try common.fcCleanSource(a, src_fused.DECODE_MID_SOURCE);
    const a_clamped = try common.addFcClamp(a, a_clean);
    const b_clean = try common.fcCleanSource(a, src_fused.DOWN_LANE_MID_SOURCE);
    return common.buildFusedSource(
        a,
        a_clamped,
        b_clean,
        &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots", "yd" },
        &.{ "ODIM", "CLAMP_LIMIT" },
    );
}

fn srcFzMidSnax(a: std.mem.Allocator, _: usize) ![]const u8 {
    const a_clean = try common.fcCleanSource(a, src_fused.DECODE_MID_SOURCE);
    const a_clamped = try common.addFcClamp(a, a_clean);
    const b_clean = try common.fcCleanSource(a, src_fused.DECODE_MID_LINEAR_SOURCE);
    const b_clamped = try common.addFcClamp(a, b_clean);
    return common.buildFusedSource(
        a,
        a_clamped,
        b_clamped,
        &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots", "prepared" },
        &.{ "IDIM", "NSPLIT" },
    );
}

fn srcFzMidLora(a: std.mem.Allocator, _: usize) ![]const u8 {
    const a_clean = try common.fcCleanSource(a, src_fused.DECODE_MID_SOURCE);
    const a_clamped = try common.addFcClamp(a, a_clean);
    const b_clean = try common.fcCleanSource(a, rg_kernels.SHARED_MID_LORA_SOURCE);
    return common.buildFusedSource(
        a,
        a_clamped,
        b_clean,
        &.{ "ig", "iu", "svhg", "svhu", "suhd", "mid_g", "mid_u", "b_g", "b_u", "scale_g", "scale_u", "flags", "mg_pack", "mu_pack", "r_pack", "prepared", "sact" },
        &.{ "IDIM", "CLAMP_LIMIT" },
    );
}

fn srcFzMidLoraSnax(a: std.mem.Allocator, _: usize) ![]const u8 {
    const a_clean = try common.fcCleanSource(a, src_fused.DECODE_MID_SOURCE);
    const a_clamped = try common.addFcClamp(a, a_clean);
    const b_clean = try common.fcCleanSource(a, rg_kernels.SHARED_MID_LORA_SNAX_SOURCE);
    return common.buildFusedSource(
        a,
        a_clamped,
        b_clean,
        &.{ "ig", "iu", "svhg", "svhu", "suhd", "mid_g", "mid_u", "b_g", "b_u", "scale_g", "scale_u", "flags", "mg_pack", "mu_pack", "r_pack", "prepared", "sact" },
        &.{ "IDIM", "NSPLIT", "CLAMP_LIMIT" },
    );
}

fn hdrFzSnaxStage() ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = true, .secondary = false });
            const bh = try common.buildCodecHeader(a, .{ .mixed_rate = false, .secondary = true, .fc_nhw = true });
            const frags_fc = try common.buildNaxFragsFc(a);
            const frags_and_helpers = try std.mem.concat(a, u8, &.{ frags_fc, "\n", project_rows.ROWS_HELPERS });
            const frags_sx = try common.renamePartB(a, frags_and_helpers, &.{}, &.{}, false);
            return std.mem.concat(a, u8, &.{ src_f16.GEMM_NAX_INCLUDES, ah, "\n", bh, "\n", frags_sx });
        }
    }.f;
}

fn vectorizeSnaxGrouped(a: std.mem.Allocator, body: []const u8, comptime down: bool, comptime group: u32) ![]u8 {
    // Give each SIMD group a plane of GROUP * OTPT_CAP tiles. Adjacent
    // float4 readers then stay contiguous across tile boundaries, with t
    // already equal to (j * OTPT + o) * 16 + e. Sum groups in original order.
    var s = try common.replaceOnceAlloc(a, body, "threadgroup float partial[", "constexpr uint PLANE = 16u * OTPT_CAP * uint(GROUP); alignas(16) threadgroup float partial[");
    inline for (if (group == 4) .{ "o", "tile" } else .{"o"}) |idx| {
        const col = "(j * uint(OTPT) + " ++ idx ++ ")";
        s = try common.replaceAllAlloc(a, s, "partial[(" ++ col ++ " * SGS + sg) * 16u + pcol", "partial[sg * PLANE + " ++ col ++ " * 16u + pcol");
    }
    s = try common.replaceAllAlloc(a, s, "for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {", "for (uint t = lid * 4u; t < 16u * uint(OTPT) * m; t += 512u) {");
    s = try common.replaceAllAlloc(a, s, "float sum = 0.0f;", "float4 sum = float4(0.0f);");
    s = try common.replaceAllAlloc(a, s, "sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];", "sum += *(const threadgroup float4 *)&partial[g * PLANE + t];");
    const row = if (down) "(size_t)mj" else "(size_t)(mj * uint(NSPLIT) + split)";
    const index = row ++ " * (size_t)(ODIM) + (ot + o) * TILE + e";
    const scalar = if (down) "half" else "";
    const vec = if (down) "half4" else "float4";
    return common.replaceAllAlloc(a, s, "y[" ++ index ++ "] = " ++ scalar ++ "(exl3_out(sum));", "*(device " ++ vec ++ " *)&y[" ++ index ++ "] = " ++ vec ++ "(exl3_out(sum.x), exl3_out(sum.y), exl3_out(sum.z), exl3_out(sum.w));");
}

fn srcFzSnaxStage(comptime is_down: bool, comptime group: u32) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    const use_nsg = group <= 2;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const routed = try buildMixedRateBody(a, if (is_down) .down_prepared else .pair_prepared, group, true, false, use_nsg);
            const a_raw = if (group == 4) try vectorizeSnaxGrouped(a, routed, is_down, group) else routed;
            const a_body = if (group > 0) try common.replaceOnceAlloc(a, a_raw, "threadgroups_per_grid.y", "FZ_AY") else a_raw;
            const split_rep = if (!is_down)
                \\const bool upper = (threadgroup_position_in_grid.z & 1u) != 0u;
                \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
                \\const device half *x = upper ? xu : xg;
                \\const device half *svh = x;
                \\const device ushort *trellis = upper ? tu : tg;
                \\device float *y = upper ? yu : yg;
            else
                "const uint split = uint(threadgroup_position_in_grid.z);";
            var s = try common.replaceOnceAlloc(a, project_rows.ROWS_NAX_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", split_rep);
            s = try common.replaceOnceAlloc(a, s, "static_assert(UNR == 1 || UNR == 2, \"unrolled walk is 1 or 2 k-tiles\");", "");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint OT = uint(ODIM) / TILE;", "const uint OT = uint(ODIM) / TILE;");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;", "const uint KT = uint(IDIM) / uint(NSPLIT) / TILE;");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;", "constexpr uint PART_F = 16u * KPARTS * 128u;");
            s = try common.replaceOnceAlloc(a, s, "threadgroup float tgm[(FOLD || KPARTS > 1u) ? PART_F : 1u];", "threadgroup float tgm[1u];");
            s = try common.replaceOnceAlloc(a, s, "rows_wfrag<N, R32, SW>(wp, lane)", "rows_wfrag<N>(wp, lane, uint(R32), uint(SW))");
            s = try common.replaceOnceAlloc(a, s, "rows_wfrag<N, R32, SW>(wp + PACKED_W, lane)", "rows_wfrag<N>(wp + PACKED_W, lane, uint(R32), uint(SW))");
            s = try common.replaceOnceAlloc(a, s, "nfrag wf[UNR][2];", "nfrag wf[2][2];");
            s = try common.replaceAllAlloc(a, s, "#pragma clang loop unroll(full)\n  for (uint u = 0u; u < uint(UNR); u++) {", "#pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) { if (u >= uint(UNR)) break;");
            if (group > 0) {
                // Both shared outputs are float. ODIM is tiled by 16 and nax_origin.x
                // is a multiple of four, so each lane owns an aligned float4 per ct.
                s = try common.replaceOnceAlloc(a, s,
                    \\    for (uint c = 0u; c < 4u; c++) {
                    \\      const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
                    \\      if constexpr (FOLD || KPARTS > 1u) tgm[(row * KPARTS + kslice) * 128u + col] = destination[ct * 8u + 4u * h + c];
                    \\      else exl3_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, exl3_out(float(destination[ct * 8u + 4u * h + c])));
                    \\    }
                ,
                    \\    const uint col = col0 * 32u + ct * 16u + uint(origin.x);
                    \\    float4 out4;
                    \\    for (uint c = 0u; c < 4u; c++) {
                    \\      out4[c] = exl3_out(float(destination[ct * 8u + 4u * h + c]));
                    \\    }
                    \\    *(device float4 *)(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col) = out4;
                );
            } else {
                s = try common.replaceOnceAlloc(a, s, "if constexpr (FOLD || KPARTS > 1u) tgm[", "if constexpr (false) tgm[");
            }
            s = try common.replaceOnceAlloc(a, s, "if constexpr (FOLD) {", "if constexpr (false) {");
            s = try common.replaceOnceAlloc(a, s, "} else if constexpr (KPARTS > 1u) {", "} else if constexpr (false) {");
            s = try common.replaceAllAlloc(a, s, "uint(KPH)", "1u");
            s = try common.replaceOptAlloc(a, s, "KPH", "1");
            const tr_fc = try common.fcSingleRateNhw(a, s);
            const sg_guard = if (use_nsg) "if (uint(simdgroup_index_in_threadgroup) >= 4u) return;\n" else "";
            const b_full = try std.mem.concat(a, u8, &.{ "{\n", sg_guard, "typedef bfloat16_t OutT;\n", tr_fc, "\n}\n" });
            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "trellis", "svh", "y" }
            else
                &.{ "xg", "xu", "tg", "tu", "yg", "yu" };
            const b_ints: []const []const u8 = &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW" };
            return common.buildFusedSource(a, a_body, b_full, b_io, b_ints);
        }
    }.f;
}

fn hdrFzSmatStage() ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = true, .secondary = false });
            const bh = try common.buildCodecHeader(a, .{ .mixed_rate = false, .secondary = true, .fc_nhw = true });
            const frags_and_helpers = try std.mem.concat(a, u8, &.{ common.FC_SMAT_FRAGS, "\n", project_rows.ROWS_HELPERS });
            const frags_sx = try common.renamePartB(a, frags_and_helpers, &.{}, &.{}, false);
            return std.mem.concat(a, u8, &.{ ah, "\n", bh, "\n", frags_sx });
        }
    }.f;
}

fn srcFzSmatStage(comptime is_down: bool, comptime group: u32) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const a_raw = try buildMixedRateBody(a, if (is_down) .down_prepared else .pair_prepared, group, false, false, false);
            const a_body = if (group > 0) try common.replaceOnceAlloc(a, a_raw, "threadgroups_per_grid.y", "FZ_AY") else a_raw;
            const split_rep = if (!is_down)
                \\const bool upper = (threadgroup_position_in_grid.z & 1u) != 0u;
                \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
                \\const device half *x = upper ? xu : xg;
                \\const device ushort *trellis = upper ? tu : tg;
                \\device float *y = upper ? yu : yg;
            else
                "const uint split = uint(threadgroup_position_in_grid.z);";
            var s = try common.replaceOnceAlloc(a, project_rows.ROWS_SMAT_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", split_rep);
            s = try common.replaceOnceAlloc(a, s, "static_assert(UNR == 1 || UNR == 2, \"unrolled walk is 1 or 2 k-tiles\");", "");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint MB = (uint(ROWS) + 7u) / 8u;", "constexpr uint MB = 2u;");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint OT = uint(ODIM) / TILE;", "const uint OT = uint(ODIM) / TILE;");
            s = try common.replaceOnceAlloc(a, s, "constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;", "const uint KT = uint(IDIM) / uint(NSPLIT) / TILE;");
            s = try common.replaceOnceAlloc(a, s, "exl3_lane_bits<N> merged[UNR][2];", "exl3_lane_bits<N> merged[2][2];");
            s = try common.replaceOnceAlloc(a, s, "if constexpr (EXL3_LANE_FIRST == 0u) {", "if (EXL3_LANE_FIRST == 0u) {");
            s = try common.replaceAllAlloc(a, s, "#pragma clang loop unroll(full)\n    for (uint u = 0u; u < uint(UNR); u++) {", "#pragma clang loop unroll(full)\n    for (uint u = 0u; u < 2u; u++) { if (u >= uint(UNR)) break;");
            const tr_fc = try common.fcSingleRateNhw(a, s);
            const b_full = try std.mem.concat(a, u8, &.{ "{\n", tr_fc, "\n}\n" });
            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "trellis", "y" }
            else
                &.{ "xg", "xu", "tg", "tu", "yg", "yu" };
            const b_ints: []const []const u8 = &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "FOLD", "NHW", "UNR" };
            return common.buildFusedSource(a, a_body, b_full, b_io, b_ints);
        }
    }.f;
}

fn hdrFzStage() ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = true, .secondary = false });
            const bh = try common.buildCodecHeader(a, .{ .mixed_rate = false, .secondary = true, .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ ah, "\n", bh });
        }
    }.f;
}

fn buildFzPartBArm(a: std.mem.Allocator, raw_b: []const u8, shared_rows_cap: ?u32) ![]u8 {
    var b = try common.fcCleanSource(a, raw_b);
    if (shared_rows_cap) |cap| {
        b = try common.replaceOnceAlloc(a, b, "constexpr uint row_count = uint(ROWS);", "const uint row_count = uint(ROWS);");
        var rep_buf: [48]u8 = undefined;
        const rep = std.fmt.bufPrint(&rep_buf, "constexpr uint outputs = {d}u;", .{cap}) catch unreachable;
        b = try common.replaceOnceAlloc(a, b, "constexpr uint outputs = uint(SHARED_ROWS);", rep);
    }
    return common.fcSingleRateNhw(a, b);
}

const fc_b_mode_name = std.fmt.comptimePrint("FC_I{d}", .{common.fc_b_mode});
const fc_a_pair1_name = std.fmt.comptimePrint("FC_B{d}", .{common.fc_a_is_pair1_b});

// Narrow FFN shards have few shared groups. Put them in flight before the routed work.
fn narrowShardGrid(comptime shape: []const u8) []const u8 {
    return "uint fz_lin = uint(threadgroup_position_in_grid.x);\n" ++
        "if (" ++ fc_a_pair1_name ++ " && " ++ fc_b_mode_name ++ " == 1 && S_ROWS == 1 && FZ_B_FIRST == 0 && " ++ shape ++ ") {\n" ++
        \\  fz_lin = fz_lin < uint(FZ_NB) ? uint(FZ_NA) + fz_lin : fz_lin - uint(FZ_NB);
        \\}
        \\
        \\
    ;
}

const narrow_down_grid = narrowShardGrid("FZ_AY == 6 && ODIM == 5120 && S_ODIM == ODIM && S_IDIM == IDIM && (IDIM == 1152 || IDIM == 640 || IDIM == 512)");

// The one-row shared gate/up groups walk longer K spans on the TP2 shard (ODIM 1152). Start them throughout the
// first waves. Both remaps preserve the original coordinates within each projection and never apply together.
const pair_grid = narrowShardGrid("TOPK == 6 && IDIM == 5120 && S_IDIM == IDIM && S_ODIM == ODIM && (ODIM == 640 || ODIM == 512)") ++
    "if (" ++ fc_a_pair1_name ++ " && " ++ fc_b_mode_name ++ " == 1 && S_ROWS == 1 && TOPK == 6 && IDIM == 5120 && ODIM == 1152 && FZ_B_FIRST == 0 && FZ_NA >= 2 * FZ_NB) {\n" ++
    \\  const uint shared = uint(FZ_NB);
    \\  if (fz_lin < 3u * shared) {
    \\    const uint group = fz_lin / 3u;
    \\    fz_lin = fz_lin % 3u == 0u ? uint(FZ_NA) + group : fz_lin - group - 1u;
    \\  } else {
    \\    fz_lin -= shared;
    \\  }
    \\}
    \\
;

fn srcFzStage(comptime is_down: bool, comptime group: u32, comptime lowreg: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const a_raw = try buildMixedRateBody(a, if (is_down) .down_prepared else .pair_prepared, group, false, lowreg, false);
            const a_body = if (group > 0) try common.replaceOnceAlloc(a, a_raw, "threadgroups_per_grid.y", "FZ_AY") else a_raw;
            const lane_b = try buildFzPartBArm(a, if (is_down) src_fused.DOWN_LANE_COOP_SOURCE else src_fused.LANE_PAIR_SOURCE, null);
            const one_b = try buildFzPartBArm(a, if (is_down) src_fused.ONE_ROW_COOP_SOURCE else src_fused.ONE_ROW_PAIR_SOURCE, null);
            const sr2_b = try buildFzPartBArm(a, if (is_down) src_fused.SHARED_ROWS_COOP_SOURCE else src_fused.SHARED_ROWS_PAIR_SOURCE, 2);
            const sr3_b = try buildFzPartBArm(a, if (is_down) src_fused.SHARED_ROWS_COOP_SOURCE else src_fused.SHARED_ROWS_PAIR_SOURCE, 3);
            const sr4_b = try buildFzPartBArm(a, if (is_down) src_fused.SHARED_ROWS_COOP_SOURCE else src_fused.SHARED_ROWS_PAIR_SOURCE, 4);
            // Each FC_I34 (`fc_b_mode`) arm keeps its own `partial` (4/8/8/12/4 KiB) and `outputs`
            // register array; PSO specialization dead-code-eliminates the 4 inactive arms.
            const b_body = try std.fmt.allocPrint(a,
                \\if (FC_I{d} == 0) {{
                \\{s}
                \\}} else if (FC_I{d} == 1) {{
                \\{s}
                \\}} else if (FC_I{d} == 2) {{
                \\{s}
                \\}} else if (FC_I{d} == 3) {{
                \\{s}
                \\}} else {{
                \\{s}
                \\}}
            , .{ common.fc_b_mode, lane_b, common.fc_b_mode, one_b, common.fc_b_mode, sr2_b, common.fc_b_mode, sr3_b, sr4_b });
            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "trellis", "slots", "y" }
            else
                &.{ "xg", "xu", "tg", "tu", "slots", "yg", "yu" };
            const b_ints: []const []const u8 = &.{ "IDIM", "ODIM", "NHW", "ROWS", "SHARED_ROWS" };
            const grid = if (group != 0) common.linear_grid else if (is_down) narrow_down_grid else pair_grid;
            return common.buildFusedSourceGrid(a, a_body, b_body, b_io, b_ints, grid);
        }
    }.f;
}

fn hdrFoldAffine(comptime mixed: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = mixed, .secondary = false, .fc_nhw = !mixed });
            const bh = try buildRidersHeaderFc(a);
            return std.mem.concat(a, u8, &.{ ah, "\n", bh });
        }
    }.f;
}

/// Shared FC-tiered `threadgroup uint4` slab prefix for `srcFoldTrellis` / `srcFoldTrellisSimd`.
/// Metal does not alias `threadgroup` arrays declared in mutually-exclusive `if (fz_lin < FZ_NA) / else`
/// branches (summing Part A + Part B to 24,064 B on `pair` and 16,896 B on `down`, capping cores to 1 TG).
/// Hoisting a shared FC-tiered `fz_tg_slab` lets PSO function-constant specialization DCE the unused tier
/// while aliasing Part A (`partial` + `prepared`) and Part B (`tgm`, 8,192 B = 512 `uint4`s) to 8,192 B (4 TGs/core).
fn foldTrellisSlabGrid(comptime kind: common.RgKind) []const u8 {
    return switch (kind) {
        .pair => "threadgroup uint4 fz_tg_slab_s[512];\n" ++
            "threadgroup uint4 fz_tg_slab_l[992];\n" ++
            "threadgroup uint4 *fz_tg_slab = ((uint(IDIM) / uint(NSPLIT)) <= 1920u) ? fz_tg_slab_s : fz_tg_slab_l;\n" ++
            common.linear_grid,
        .down => "threadgroup uint4 fz_tg_slab_s[512];\n" ++
            "threadgroup uint4 fz_tg_slab_l[544];\n" ++
            "threadgroup uint4 *fz_tg_slab = (uint(IDIM) <= 3840u) ? fz_tg_slab_s : fz_tg_slab_l;\n" ++
            common.linear_grid,
        .pair_split, .pair_prepared, .down_prepared => "threadgroup uint4 fz_tg_slab[512];\n" ++
            common.linear_grid,
    };
}

fn aliasFoldTrellisBodies(
    a: std.mem.Allocator,
    comptime kind: common.RgKind,
    a_body_in: []const u8,
    tr_fc_in: []const u8,
) !struct { a_body: []u8, tr_fc: []u8 } {
    var a_out = try common.replaceOnceAlloc(
        a,
        a_body_in,
        "threadgroup float partial[4 * 16 * OTPT_CAP];",
        "threadgroup float *partial = (threadgroup float *)fz_tg_slab;",
    );
    switch (kind) {
        .pair => {
            a_out = try common.replaceOnceAlloc(
                a,
                a_out,
                std.fmt.comptimePrint("alignas(16) threadgroup half prepared[{d}];", .{common.tg_caps.pair_prepared}),
                "threadgroup half *prepared = (threadgroup half *)((threadgroup float *)fz_tg_slab + 4 * 16 * OTPT_CAP);",
            );
        },
        .down => {
            a_out = try common.replaceOnceAlloc(
                a,
                a_out,
                std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{common.tg_caps.down_prepared}),
                "threadgroup half *prepared = (threadgroup half *)((threadgroup float *)fz_tg_slab + 4 * 16 * OTPT_CAP);",
            );
        },
        .pair_split => {
            a_out = try common.replaceOnceAlloc(
                a,
                a_out,
                std.fmt.comptimePrint(
                    "threadgroup half4 prep_s[320];\nthreadgroup half4 prep_l[{d}];\nthreadgroup half *prepared = (threadgroup half *)((KSPAN <= 1280u) ? prep_s : prep_l);",
                    .{@divExact(common.tg_caps.pair_prepared, 8)},
                ),
                "threadgroup half *prepared = (threadgroup half *)((threadgroup float *)fz_tg_slab + 4 * 16 * OTPT_CAP);",
            );
        },
        .pair_prepared, .down_prepared => {},
    }
    const tr_out = try common.replaceOnceAlloc(
        a,
        tr_fc_in,
        "alignas(16) threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];",
        "threadgroup float *tgm = (threadgroup float *)fz_tg_slab;",
    );
    return .{ .a_body = a_out, .tr_fc = tr_out };
}

fn singleRateFoldPartASource(comptime kind: common.RgKind) []const u8 {
    return switch (kind) {
        .pair => src_fused.PAIR_GEMV_SOURCE,
        .down => src_fused.DOWN_FUSED_SOURCE,
        .down_prepared => src_fused.DOWN_PREPARED_SOURCE,
        .pair_prepared, .pair_split => unreachable,
    };
}

fn hdrGatedFoldPair(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const header = try hdrFoldAffine(false).?(a, arg);
    // Expose the four result slots to scalar replacement after FC specialization.
    // Only FST == 0 enters the tail (VPT == 4). Guard each access as before.
    const inlined = try common.replaceOnceAlloc(a, header, "inline void qmv_rows(", "__attribute__((always_inline)) inline void qmv_rows(");
    const rows = try common.replaceAllAlloc(a, inlined, "for (int row = 0; row < RPS;", "#pragma clang loop unroll(full)\n    for (int row = 0; row < RPS;");
    return common.replaceAllAlloc(a, rows, "for (int i = 0; i < remaining; ++i)", "for (int i = 0; i < 4; ++i) if (i < remaining)");
}

fn srcFoldAffine(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    const is_down = (kind == .down or kind == .down_prepared);
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const a_body: []const u8 = if (mixed)
                try buildMixedRateBody(a, kind, 0, false, false, false)
            else blk: {
                const pre: []const u8 = if (kind == .pair)
                    try pairLaneOrderHalf4(a, comptime singleRateFoldPartASource(kind))
                else
                    comptime singleRateFoldPartASource(kind);
                var raw = try common.fcCleanSource(a, pre);
                if (kind == .pair) raw = try alignPairPrepared(a, raw);
                break :blk try common.fcSingleRateNhw(a, raw);
            };
            const raw_b = if (is_down) riders_gated.DOWN else if (with_logit) riders_gated.GATE_UP_LOGIT else riders_gated.GATE_UP;
            const b_body = try buildRidersBodyFc(a, raw_b);
            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "w", "sc", "bi", "y" }
            else if (with_logit)
                &.{ "x", "wg", "sg", "bg", "wu", "su", "bu", "sigmoid", "lw", "ls", "lb", "y", "gl" }
            else
                &.{ "x", "wg", "sg", "bg", "wu", "su", "bu", "sigmoid", "y" };
            const b_ints: []const []const u8 = if (is_down)
                &.{ "K", "N", "GS", "FAST" }
            else
                &.{ "K", "N", "GS", "FAST", "LGS" };
            if (!mixed and kind == .pair and !with_logit) {
                // sushi_gated_fold_pair selects one branch per TG. The rider's 16 floats
                // can reuse the reduction plane. Both KSPAN tiers match the trellis pair
                // (512 B partial + two half projections), selected by existing FCs.
                const reduction = try common.replaceOnceAlloc(a, a_body, "threadgroup float partial[4 * 16 * OTPT_CAP];", "threadgroup float *partial = (threadgroup float *)fz_tg_slab;");
                const pair = try common.replaceOnceAlloc(
                    a,
                    reduction,
                    std.fmt.comptimePrint("alignas(16) threadgroup half prepared[{d}];", .{common.tg_caps.pair_prepared}),
                    "threadgroup half *prepared = (threadgroup half *)(partial + 4 * 16 * OTPT_CAP);",
                );
                const rider = try common.replaceOnceAlloc(a, b_body, "threadgroup float parts[16];", "threadgroup float *parts = (threadgroup float *)fz_tg_slab;");
                return common.buildFusedSourceGrid(a, pair, rider, b_io, b_ints, foldTrellisSlabGrid(.pair));
            }
            return common.buildFusedSource(a, a_body, b_body, b_io, b_ints);
        }
    }.f;
}

fn hdrFoldTrellis(comptime mixed: bool, comptime is_down: bool, comptime with_logit: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = mixed, .secondary = false, .fc_nhw = !mixed });
            const bh_codec = try common.buildCodecHeader(a, .{ .mixed_rate = false, .secondary = true, .fc_nhw = true });
            const frags_fc = try common.buildNaxFragsFc(a);
            const frags_and_helpers = try std.mem.concat(a, u8, &.{ frags_fc, "\n", project_rows.ROWS_HELPERS });
            const frags_sx = try common.renamePartB(a, frags_and_helpers, &.{}, &.{}, false);
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            try out.appendSlice(a, src_f16.GEMM_NAX_INCLUDES);
            try out.appendSlice(a, ah);
            try out.appendSlice(a, "\n");
            try out.appendSlice(a, bh_codec);
            try out.appendSlice(a, "\n");
            try out.appendSlice(a, frags_sx);
            if (is_down) {
                const mid_sx = try common.replaceOptAlloc(a, try common.renamePartB(a, shared_trellis.MID_HEADER, &.{}, &.{}, false), "bfloat16_t operator[](uint i) const {", "bfloat16_t operator[](uint i) const thread {");
                try out.appendSlice(a, "\n");
                try out.appendSlice(a, mid_sx);
            } else if (with_logit) {
                const rh = try buildRidersHeaderFc(a);
                try out.appendSlice(a, "\n");
                try out.appendSlice(a, rh);
            }
            return out.toOwnedSlice(a);
        }
    }.f;
}

fn srcFoldTrellis(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    const is_down = (kind == .down or kind == .down_prepared);
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const a_raw: []const u8 = if (mixed)
                try buildMixedRateBody(a, kind, 0, false, false, false)
            else blk: {
                const pre: []const u8 = if (kind == .pair)
                    try pairLaneOrderHalf4(a, comptime singleRateFoldPartASource(kind))
                else
                    comptime singleRateFoldPartASource(kind);
                var raw = try common.fcCleanSource(a, pre);
                if (kind == .pair) raw = try alignPairPrepared(a, raw);
                break :blk try common.fcSingleRateNhw(a, raw);
            };
            // Part B (`shared_trellis`): always KPH=1, UNR=2, TGRP=4, FOLD=0, GROUPS=1 (`shared_trellis.zig:50`).
            const raw_tr = if (is_down) shared_trellis.DOWN_SOURCE else project_rows.ROWS_NAX_SOURCE;
            var tr_body = try common.transformRowsSource(a, raw_tr, .nax, false);
            tr_body = try common.replaceAllAlloc(a, tr_body, "uint(KPH)", "1u");
            tr_body = try common.replaceOptAlloc(a, tr_body, "KPH", "1");
            tr_body = try common.replaceAllAlloc(a, tr_body, "uint(UNR)", "2u");
            tr_body = try common.replaceAllAlloc(a, tr_body, "UNR", "2");
            tr_body = try common.replaceOnceAlloc(a, tr_body, "uint(ROW_CAP)", "16u");
            const tr_fc_raw = try common.fcSingleRateNhw(a, tr_body);
            const aliased = try aliasFoldTrellisBodies(a, kind, a_raw, tr_fc_raw);

            const b_full: []const u8 = if (!is_down and with_logit) blk: {
                const logit_fc = try buildRidersBodyFc(a, riders_gated.LOGIT_ROW);
                break :blk try std.mem.concat(a, u8, &.{ logit_fc, "{\n", shared_trellis.OUT_TYPE, aliased.tr_fc, "\n}\n" });
            } else try std.mem.concat(a, u8, &.{ "{\n", shared_trellis.OUT_TYPE, aliased.tr_fc, "\n}\n" });

            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "trellis", "suh", "svh", "g1", "g1svh", "sigmoid", "y" }
            else if (with_logit)
                &.{ "x", "trellis", "suh", "svh", "lw", "ls", "lb", "y", "gl" }
            else
                &.{ "x", "trellis", "suh", "svh", "y" };
            const b_ints: []const []const u8 = if (is_down)
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW", "GNSPLIT", "GODIM", "GWIDTH" }
            else if (with_logit)
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW", "K", "LGS", "TILES" }
            else
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW" };
            return common.buildFusedSourceGrid(a, aliased.a_body, b_full, b_io, b_ints, comptime foldTrellisSlabGrid(kind));
        }
    }.f;
}

fn hdrFoldTrellisSimd(comptime mixed: bool, comptime is_down: bool, comptime with_logit: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const ah = try common.buildCodecHeader(a, .{ .mixed_rate = mixed, .secondary = false, .fc_nhw = !mixed });
            const bh_codec = try common.buildCodecHeader(a, .{ .mixed_rate = false, .secondary = true, .fc_nhw = true });
            const frags_and_helpers = try std.mem.concat(a, u8, &.{ common.FC_SMAT_FRAGS, "\n", project_rows.ROWS_HELPERS });
            const frags_sx = try common.renamePartB(a, frags_and_helpers, &.{}, &.{}, false);
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            try out.appendSlice(a, ah);
            try out.appendSlice(a, "\n");
            try out.appendSlice(a, bh_codec);
            try out.appendSlice(a, "\n");
            try out.appendSlice(a, frags_sx);
            if (is_down) {
                const mid_sx = try common.replaceOptAlloc(a, try common.renamePartB(a, shared_trellis.MID_HEADER, &.{}, &.{}, false), "bfloat16_t operator[](uint i) const {", "bfloat16_t operator[](uint i) const thread {");
                try out.appendSlice(a, "\n");
                try out.appendSlice(a, mid_sx);
            } else if (with_logit) {
                const rh = try buildRidersHeaderFc(a);
                try out.appendSlice(a, "\n");
                try out.appendSlice(a, rh);
            }
            return out.toOwnedSlice(a);
        }
    }.f;
}

fn srcFoldTrellisSimd(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    const is_down = (kind == .down or kind == .down_prepared);
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const a_raw: []const u8 = if (mixed)
                try buildMixedRateBody(a, kind, 0, false, false, false)
            else blk: {
                const pre: []const u8 = if (kind == .pair)
                    try pairLaneOrderHalf4(a, comptime singleRateFoldPartASource(kind))
                else
                    comptime singleRateFoldPartASource(kind);
                var raw = try common.fcCleanSource(a, pre);
                if (kind == .pair) raw = try alignPairPrepared(a, raw);
                break :blk try common.fcSingleRateNhw(a, raw);
            };
            // Pure-SIMD Part B (`shared_trellis` `ROWS_SMAT_SOURCE`): always KPH=1, TGRP=4, FOLD=0, GROUPS=1.
            // `ROW_CAP=16` (`MB=2`) with `if (uint(S_ROWS) > 8u)` dead-code eliminated at PSO specialization when `S_ROWS <= 8`.
            const raw_tr = if (is_down) shared_trellis.DOWN_SIMD_SOURCE else project_rows.ROWS_SMAT_SOURCE;
            var tr_body = try common.transformRowsSource(a, raw_tr, .smat, false);
            tr_body = try common.replaceAllAlloc(a, tr_body, "uint(KPH)", "1u");
            tr_body = try common.replaceOptAlloc(a, tr_body, "KPH", "1");
            tr_body = try common.replaceAllAlloc(a, tr_body, "uint(ROW_CAP)", "16u");
            tr_body = try common.replaceAllAlloc(a, tr_body, "if (GROUPS > 1) {", "if constexpr (false) {");
            tr_body = try common.replaceAllAlloc(a, tr_body, "if (FOLD != 0 || KPARTS > 1u)", "if constexpr (false)");
            tr_body = try common.replaceAllAlloc(a, tr_body, "if (FOLD != 0) {", "if constexpr (false) {");
            tr_body = try common.replaceAllAlloc(a, tr_body, "} else if (KPARTS > 1u) {", "} else if constexpr (false) {");
            tr_body = try common.replaceOptAlloc(a, tr_body, "GROUPS", "1");
            tr_body = try common.replaceOptAlloc(a, tr_body, "FOLD", "0");
            const tr_fc_raw = try common.fcSingleRateNhw(a, tr_body);
            const aliased = try aliasFoldTrellisBodies(a, kind, a_raw, tr_fc_raw);

            const b_full: []const u8 = if (!is_down and with_logit) blk: {
                const logit_fc = try buildRidersBodyFc(a, riders_gated.LOGIT_ROW);
                break :blk try std.mem.concat(a, u8, &.{ logit_fc, "{\n", shared_trellis.OUT_TYPE, aliased.tr_fc, "\n}\n" });
            } else try std.mem.concat(a, u8, &.{ "{\n", shared_trellis.OUT_TYPE, aliased.tr_fc, "\n}\n" });

            const b_io: []const []const u8 = if (is_down)
                &.{ "x", "trellis", "suh", "svh", "g1", "g1svh", "sigmoid", "y" }
            else if (with_logit)
                &.{ "x", "trellis", "suh", "svh", "lw", "ls", "lb", "y", "gl" }
            else
                &.{ "x", "trellis", "suh", "svh", "y" };
            const b_ints: []const []const u8 = if (is_down)
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW", "GNSPLIT", "GODIM", "GWIDTH" }
            else if (with_logit)
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW", "K", "LGS", "TILES" }
            else
                &.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "UNR", "R32", "SW" };
            return common.buildFusedSourceGrid(a, aliased.a_body, b_full, b_io, b_ints, comptime foldTrellisSlabGrid(kind));
        }
    }.f;
}

fn rgPairSpec() KernelSpec {
    return .{
        .name = "sushi_exl3_rg_pair",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_rg_codec,
        .source_fn = srcRg(.pair, 0, false),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
        .fc_filter = common.capPairPrepared,
    };
}

fn rgDownSpec() KernelSpec {
    return .{
        .name = "sushi_exl3_rg_down",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_rg_codec,
        .source_fn = srcRg(.down, 0, false),
        .inputs = &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
        .fc_filter = common.capDownPrepared,
    };
}

fn rgPrepPairSpec(comptime group: u32, comptime lowreg: bool) KernelSpec {
    const suffix = (if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group})) ++ (if (lowreg) "_lr" else "");
    const otpts: []const i32 = if (group > 2) &.{1} else &.{ 1, 2 };
    const use_nsg = !lowreg and group <= 2;
    return .{
        .name = "sushi_exl3_rg_pair_prepared" ++ suffix,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_rg_codec,
        .source_fn = srcRg(.pair_prepared, group, lowreg),
        .inputs = &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) },
        .params = if (group == 0)
            &.{ common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), fc_nsg, common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) }
        else if (use_nsg)
            &.{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), fc_nsg, common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) }
        else
            &.{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
        .fc_filter = if (use_nsg) capPairDevicePreparedNsg else null,
    };
}

fn rgPrepDownSpec(comptime group: u32) KernelSpec {
    const suffix = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const otpts: []const i32 = if (group > 2) &.{1} else &.{ 1, 2 };
    const use_nsg = group <= 2;
    return .{
        .name = "sushi_exl3_rg_down_prepared" ++ suffix,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_rg_codec,
        .source_fn = srcRg(.down_prepared, group, false),
        .inputs = &.{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = if (group == 0)
            &.{ common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), fc_nsg, common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) }
        else if (use_nsg)
            &.{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), fc_nsg, common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) }
        else
            &.{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", otpts), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
        .fc_filter = if (use_nsg) capDownDevicePreparedNsg else null,
    };
}

// Live serving dispatches g0, g2 (`2..16` rows), and g4 (`17..32` non-NAX/SIMD fallback, `OTPT = 1`);
// wider g8/g16 buckets remain available on legacy MLX ubench paths without shipping unused AIR bitcode.
pub const rg_simd_specs = [_]KernelSpec{
    rgPairSpec(),
    rgDownSpec(),
    rgPrepPairSpec(0, false),
    rgPrepPairSpec(2, false),
    rgPrepPairSpec(2, true),
    rgPrepPairSpec(4, false),
    rgPrepDownSpec(0),
    rgPrepDownSpec(2),
    rgPrepDownSpec(4),
};

const fz_grid_params = [_]ParamSpec{
    common.fcInt("FZ_AX"), common.fcInt("FZ_AY"), common.fcInt("FZ_BX"), common.fcInt("FZ_BY"), common.fcInt("FZ_NA"), common.fcInt("FZ_NB"), common.fcInt("FZ_B_FIRST"),
};

fn fzPairSpec(comptime group: u32, comptime lowreg: bool) KernelSpec {
    const g_s = (if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group})) ++ (if (lowreg) "_lr" else "");
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = &[_]ParamSpec{ common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_NHW"), common.fcInt("S_ROWS"), common.ign("S_SHARED_ROWS") };
    return .{
        .name = "sushi_exl3_fz_pair" ++ g_s,
        .header_fn = hdrFzStage(),
        .source_fn = srcFzStage(false, group, lowreg),
        .inputs = &.{
            common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)),    common.inSlot("tu", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_xg", common.fix(.float16)), common.inSlot("s_xu", common.fix(.float16)), common.inSlot("s_tg", common.fix(.uint16)), common.inSlot("s_tu", common.fix(.uint16)),  common.inSlot("s_slots", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_yg", common.fix(.float16)), common.outSlot("s_yu", common.fix(.float16)) },
        .params = a_p ++ b_p ++ &fz_grid_params,
        .fc_filter = if (group == 0) common.capPairPrepared else null,
    };
}

fn fzDownSpec(comptime group: u32) KernelSpec {
    const g_s = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = &[_]ParamSpec{ common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_NHW"), common.fcInt("S_ROWS"), common.ign("S_SHARED_ROWS") };
    return .{
        .name = "sushi_exl3_fz_down" ++ g_s,
        .header_fn = hdrFzStage(),
        .source_fn = srcFzStage(true, group, false),
        .inputs = &.{
            common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_x", common.fix(.float16)),    common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_slots", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.float16)) },
        .params = a_p ++ b_p ++ &fz_grid_params,
        .fc_filter = if (group == 0) common.capDownPrepared else null,
    };
}

fn foldAffineSpec(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) KernelSpec {
    const is_down = (kind == .down or kind == .down_prepared);
    const nm = (if (mixed) "sushi_rg_fold_" else "sushi_gated_fold_") ++
        @tagName(kind) ++
        (if (with_logit) "_logit" else "");

    const a_ins_pair_rg = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_prep_rg = [_]InputSlot{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_gt = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_rg = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_rg = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_gt = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_gt = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)) };

    const a_ins = switch (kind) {
        .pair, .pair_split => if (mixed) &a_ins_pair_rg else &a_ins_pair_gt,
        .pair_prepared => &a_ins_pair_prep_rg,
        .down => if (mixed) &a_ins_down_rg else &a_ins_down_gt,
        .down_prepared => if (mixed) &a_ins_down_prep_rg else &a_ins_down_prep_gt,
    };

    const b_ins_gu = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_wg", common.fix(.uint32)), common.inSlot("s_sg", common.fix(.bfloat16)), common.inSlot("s_bg", common.fix(.bfloat16)), common.inSlot("s_wu", common.fix(.uint32)), common.inSlot("s_su", common.fix(.bfloat16)), common.inSlot("s_bu", common.fix(.bfloat16)), common.inSlot("s_sigmoid", common.fix(.bfloat16)) };
    const b_ins_logit = [_]InputSlot{ common.inSlot("s_lw", common.fix(.uint32)), common.inSlot("s_ls", common.fix(.bfloat16)), common.inSlot("s_lb", common.fix(.bfloat16)) };
    const b_ins_dn = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_w", common.fix(.uint32)), common.inSlot("s_sc", common.fix(.bfloat16)), common.inSlot("s_bi", common.fix(.bfloat16)) };

    const a_p = if (is_down)
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("FUNNEL") })
    else
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });
    const b_p = if (is_down)
        &[_]ParamSpec{ common.fcInt("S_K"), common.fcInt("S_N"), common.fcInt("S_GS"), common.fcInt("S_FAST") }
    else
        &[_]ParamSpec{ common.fcInt("S_K"), common.fcInt("S_N"), common.fcInt("S_GS"), common.fcInt("S_FAST"), common.fcInt("S_LGS") };

    return .{
        .name = nm,
        .header_fn = if (!mixed and kind == .pair and !with_logit) custom.codegenFn(hdrGatedFoldPair) else hdrFoldAffine(mixed),
        .source_fn = srcFoldAffine(mixed, kind, with_logit),
        .inputs = if (is_down)
            a_ins ++ &b_ins_dn
        else if (with_logit)
            a_ins ++ &b_ins_gu ++ &b_ins_logit
        else
            a_ins ++ &b_ins_gu,
        .outputs = if (is_down)
            &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.bfloat16)) }
        else if (with_logit)
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.bfloat16)), common.outSlot("s_gl", common.fix(.bfloat16)) }
        else
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.bfloat16)) },
        .params = a_p ++ b_p ++ &fz_grid_params,
        .fc_filter = switch (kind) {
            .pair, .pair_split, .pair_prepared => common.capPairPrepared,
            .down => common.capDownPrepared,
            .down_prepared => common.capDownDevicePrepared,
        },
    };
}

const fz_simd_specs_base = blk: {
    @setEvalBranchQuota(100000);
    break :blk [_]KernelSpec{
        // 1. DSv41 fused prep & mid
        .{
            .name = "sushi_exl3_fz_prep",
            .source_fn = custom.codegenFn(srcFzPrep),
            .inputs = &.{
                common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)),
            },
            .outputs = &.{ common.outSlot("prep", common.fix(.float16)), common.outSlot("s_yg", common.fix(.float16)), common.outSlot("s_yu", common.fix(.float16)) },
            .params = &[_]ParamSpec{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") } ++ &fz_grid_params,
        },
        .{
            .name = "sushi_exl3_fz_prep_snax",
            .source_fn = custom.codegenFn(srcFzPrepSnax),
            .inputs = &.{
                common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)),
            },
            .outputs = &.{ common.outSlot("prep", common.fix(.float16)), common.outSlot("s_yg", common.fix(.float16)), common.outSlot("s_yu", common.fix(.float16)) },
            .params = &[_]ParamSpec{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") } ++ &fz_grid_params,
        },
        .{
            .name = "sushi_exl3_fz_mid",
            .source_fn = custom.codegenFn(srcFzMid),
            .inputs = &.{
                common.inSlot("ig", common.fix(.float32)),   common.inSlot("iu", common.fix(.float32)),   common.inSlot("svhg", common.fix(.float16)),   common.inSlot("svhu", common.fix(.float16)),   common.inSlot("suhd", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_ig", common.fix(.float16)), common.inSlot("s_iu", common.fix(.float16)), common.inSlot("s_svhg", common.fix(.float16)), common.inSlot("s_svhu", common.fix(.float16)), common.inSlot("s_suhd", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)),
            },
            .outputs = &.{ common.outSlot("prepared", common.fix(.float16)), common.outSlot("s_yd", common.fix(.float16)) },
            .params = &[_]ParamSpec{ common.fcInt("IDIM"), common.fcInt("NSPLIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") } ++ &fz_grid_params,
        },
        .{
            .name = "sushi_exl3_fz_mid_snax",
            .source_fn = custom.codegenFn(srcFzMidSnax),
            .inputs = &.{
                common.inSlot("ig", common.fix(.float32)),   common.inSlot("iu", common.fix(.float32)),   common.inSlot("svhg", common.fix(.float16)),   common.inSlot("svhu", common.fix(.float16)),   common.inSlot("suhd", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_ig", common.fix(.float32)), common.inSlot("s_iu", common.fix(.float32)), common.inSlot("s_svhg", common.fix(.float16)), common.inSlot("s_svhu", common.fix(.float16)), common.inSlot("s_suhd", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)),
            },
            .outputs = &.{ common.outSlot("prepared", common.fix(.float16)), common.outSlot("s_prepared", common.fix(.float16)) },
            .params = &[_]ParamSpec{ common.fcInt("IDIM"), common.fcInt("NSPLIT"), common.fcInt("S_IDIM"), common.fcInt("S_NSPLIT") } ++ &fz_grid_params,
        },
        .{
            .name = "sushi_exl3_fz_mid_lora",
            .source_fn = custom.codegenFn(srcFzMidLora),
            .inputs = &.{
                common.inSlot("ig", common.fix(.float32)),                          common.inSlot("iu", common.fix(.float32)),                          common.inSlot("svhg", common.fix(.float16)),                       common.inSlot("svhu", common.fix(.float16)),                          common.inSlot("suhd", common.fix(.float16)),                          common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_ig", common.fix(.float16)),                        common.inSlot("s_iu", common.fix(.float16)),                        common.inSlot("s_svhg", common.fix(.float16)),                     common.inSlot("s_svhu", common.fix(.float16)),                        common.inSlot("s_suhd", common.fix(.float16)),                        common.inSlot("s_mid_g", common.fix(.float32)),
                common.inSlot("s_mid_u", common.fix(.float32)),                     common.inSlot("s_b_g", common.par("WT")),                           common.inSlot("s_b_u", common.par("WT")),                          .{ .name = "s_scale_g", .ty = common.fix(.float32), .scalar = true }, .{ .name = "s_scale_u", .ty = common.fix(.float32), .scalar = true }, .{ .name = "s_flags", .ty = common.fix(.int32), .scalar = true },
                .{ .name = "s_mg_pack", .ty = common.fix(.int32), .scalar = true }, .{ .name = "s_mu_pack", .ty = common.fix(.int32), .scalar = true }, .{ .name = "s_r_pack", .ty = common.fix(.int32), .scalar = true },
            },
            .outputs = &.{ common.outSlot("prepared", common.fix(.float16)), common.outSlot("s_prepared", common.fix(.float16)), common.outSlot("s_sact", common.fix(.bfloat16)) },
            .params = &[_]ParamSpec{ .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("IDIM"), common.fcInt("NSPLIT"), common.fcInt("S_IDIM"), common.fcInt("S_CLAMP_LIMIT") } ++ &fz_grid_params,
        },
        .{
            .name = "sushi_exl3_fz_mid_lora_snax",
            .source_fn = custom.codegenFn(srcFzMidLoraSnax),
            .inputs = &.{
                common.inSlot("ig", common.fix(.float32)),                          common.inSlot("iu", common.fix(.float32)),                          common.inSlot("svhg", common.fix(.float16)),                       common.inSlot("svhu", common.fix(.float16)),                          common.inSlot("suhd", common.fix(.float16)),                          common.inSlot("slots", common.fix(.uint32)),
                common.inSlot("s_ig", common.fix(.float32)),                        common.inSlot("s_iu", common.fix(.float32)),                        common.inSlot("s_svhg", common.fix(.float16)),                     common.inSlot("s_svhu", common.fix(.float16)),                        common.inSlot("s_suhd", common.fix(.float16)),                        common.inSlot("s_mid_g", common.fix(.float32)),
                common.inSlot("s_mid_u", common.fix(.float32)),                     common.inSlot("s_b_g", common.par("WT")),                           common.inSlot("s_b_u", common.par("WT")),                          .{ .name = "s_scale_g", .ty = common.fix(.float32), .scalar = true }, .{ .name = "s_scale_u", .ty = common.fix(.float32), .scalar = true }, .{ .name = "s_flags", .ty = common.fix(.int32), .scalar = true },
                .{ .name = "s_mg_pack", .ty = common.fix(.int32), .scalar = true }, .{ .name = "s_mu_pack", .ty = common.fix(.int32), .scalar = true }, .{ .name = "s_r_pack", .ty = common.fix(.int32), .scalar = true },
            },
            .outputs = &.{ common.outSlot("prepared", common.fix(.float16)), common.outSlot("s_prepared", common.fix(.float16)), common.outSlot("s_sact", common.fix(.bfloat16)) },
            .params = &[_]ParamSpec{ .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("IDIM"), common.fcInt("NSPLIT"), common.fcInt("S_IDIM"), common.fcInt("S_NSPLIT"), common.fcInt("S_CLAMP_LIMIT") } ++ &fz_grid_params,
        },
        // 2. DSv41 fused pair & down (group 0 & 2; Part A via FC_B11, Part B mode & scalar/pair1 via FCs)
        fzPairSpec(0, false),
        fzPairSpec(2, false),
        fzPairSpec(2, true),
        fzDownSpec(0),
        fzDownSpec(2),
        fzPairSmatSpec(0),
        fzPairSmatSpec(2),
        fzDownSmatSpec(0),
        fzDownSmatSpec(2),
        // 3. Qwen4 affine folded (rg_fold & gated_fold; Part A via FC_B11)
        foldAffineSpec(true, .pair, false),
        foldAffineSpec(true, .pair, true),
        foldAffineSpec(true, .pair_prepared, false),
        foldAffineSpec(true, .pair_prepared, true),
        foldAffineSpec(true, .pair_split, false),
        foldAffineSpec(true, .pair_split, true),
        foldAffineSpec(true, .down, false),
        foldAffineSpec(true, .down_prepared, false),
        foldAffineSpec(false, .pair, false),
        foldAffineSpec(false, .pair, true),
        foldAffineSpec(false, .down, false),
        foldAffineSpec(false, .down_prepared, false),
        // 4. Qwen4 pure-SIMD trellis folded (rg_fold & gated_fold, Part B = ROWS_SMAT 128t TG)
        foldTrellisSimdSpec(true, .pair, false),
        foldTrellisSimdSpec(true, .pair, true),
        foldTrellisSimdSpec(true, .pair_prepared, false),
        foldTrellisSimdSpec(true, .pair_prepared, true),
        foldTrellisSimdSpec(true, .pair_split, false),
        foldTrellisSimdSpec(true, .pair_split, true),
        foldTrellisSimdSpec(true, .down, false),
        foldTrellisSimdSpec(true, .down_prepared, false),
        foldTrellisSimdSpec(false, .pair, false),
        foldTrellisSimdSpec(false, .pair, true),
        foldTrellisSimdSpec(false, .down, false),
        foldTrellisSimdSpec(false, .down_prepared, false),
    };
};

fn foldTrellisSimdSpec(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) KernelSpec {
    const is_down = (kind == .down or kind == .down_prepared);
    const nm = (if (mixed) "sushi_rg_fold_" else "sushi_gated_fold_") ++
        @tagName(kind) ++
        (if (with_logit) "_logit" else "") ++
        "_tr_simd";

    const a_ins_pair_rg = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_prep_rg = [_]InputSlot{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_gt = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_rg = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_rg = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_gt = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_gt = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)) };

    const a_ins = switch (kind) {
        .pair, .pair_split => if (mixed) &a_ins_pair_rg else &a_ins_pair_gt,
        .pair_prepared => &a_ins_pair_prep_rg,
        .down => if (mixed) &a_ins_down_rg else &a_ins_down_gt,
        .down_prepared => if (mixed) &a_ins_down_prep_rg else &a_ins_down_prep_gt,
    };

    const b_ins_gu = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_suh", common.fix(.float16)), common.inSlot("s_svh", common.fix(.float16)) };
    const b_ins_logit = [_]InputSlot{ common.inSlot("s_lw", common.fix(.uint32)), common.inSlot("s_ls", common.fix(.bfloat16)), common.inSlot("s_lb", common.fix(.bfloat16)) };
    const b_ins_dn = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_suh", common.fix(.float16)), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("s_g1", common.fix(.float32)), common.inSlot("s_g1svh", common.fix(.float16)), common.inSlot("s_sigmoid", common.fix(.bfloat16)) };

    const a_p = if (is_down)
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("FUNNEL") })
    else
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });

    const b_base = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.ign("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.fcInt("S_CHUNK"), common.ign("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_SB1"), common.fcInt("S_SB2"), common.fcInt("S_SB3"), common.ign("S_UNR"), common.ign("S_R32"), common.ign("S_SW"),
    };
    const b_extra = if (is_down)
        &[_]ParamSpec{ common.fcInt("S_GNSPLIT"), common.fcInt("S_GODIM"), common.fcInt("S_GWIDTH") }
    else if (with_logit)
        &[_]ParamSpec{ common.fcInt("S_K"), common.fcInt("S_LGS"), common.fcInt("S_TILES") }
    else
        &[_]ParamSpec{};

    return .{
        .name = nm,
        .nax = false,
        .header_fn = hdrFoldTrellisSimd(mixed, is_down, with_logit),
        .source_fn = srcFoldTrellisSimd(mixed, kind, with_logit),
        .inputs = if (is_down)
            a_ins ++ &b_ins_dn
        else if (with_logit)
            a_ins ++ &b_ins_gu ++ &b_ins_logit
        else
            a_ins ++ &b_ins_gu,
        .outputs = if (is_down)
            &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.float32)) }
        else if (with_logit)
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.float32)), common.outSlot("s_gl", common.fix(.bfloat16)) }
        else
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.float32)) },
        .params = a_p ++ &b_base ++ b_extra ++ &fz_grid_params,
        .fc_filter = switch (kind) {
            .pair, .pair_split, .pair_prepared => common.capPairPrepared,
            .down => common.capDownPrepared,
            .down_prepared => common.capDownDevicePrepared,
        },
    };
}

fn foldTrellisSpec(comptime mixed: bool, comptime kind: common.RgKind, comptime with_logit: bool) KernelSpec {
    const is_down = (kind == .down or kind == .down_prepared);
    const nm = (if (mixed) "sushi_rg_fold_" else "sushi_gated_fold_") ++
        @tagName(kind) ++
        (if (with_logit) "_logit" else "") ++
        "_tr";

    const a_ins_pair_rg = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_prep_rg = [_]InputSlot{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_pair_gt = [_]InputSlot{ common.inSlot("x", common.fix(.bfloat16)), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_rg = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_rg = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) };
    const a_ins_down_prep_gt = [_]InputSlot{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) };
    const a_ins_down_gt = [_]InputSlot{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)) };

    const a_ins = switch (kind) {
        .pair, .pair_split => if (mixed) &a_ins_pair_rg else &a_ins_pair_gt,
        .pair_prepared => &a_ins_pair_prep_rg,
        .down => if (mixed) &a_ins_down_rg else &a_ins_down_gt,
        .down_prepared => if (mixed) &a_ins_down_prep_rg else &a_ins_down_prep_gt,
    };

    const b_ins_gu = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_suh", common.fix(.float16)), common.inSlot("s_svh", common.fix(.float16)) };
    const b_ins_logit = [_]InputSlot{ common.inSlot("s_lw", common.fix(.uint32)), common.inSlot("s_ls", common.fix(.bfloat16)), common.inSlot("s_lb", common.fix(.bfloat16)) };
    const b_ins_dn = [_]InputSlot{ common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_suh", common.fix(.float16)), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("s_g1", common.fix(.float32)), common.inSlot("s_g1svh", common.fix(.float16)), common.inSlot("s_sigmoid", common.fix(.bfloat16)) };

    const a_p = if (is_down)
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("FUNNEL") })
    else
        (if (mixed) &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") } else &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("NHW"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });

    const b_base = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.fcInt("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.fcInt("S_CHUNK"), common.fcInt("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_SB1"), common.fcInt("S_SB2"), common.fcInt("S_SB3"), common.ign("S_UNR"), common.fcInt("S_R32"), common.fcInt("S_SW"),
    };
    const b_extra = if (is_down)
        &[_]ParamSpec{ common.fcInt("S_GNSPLIT"), common.fcInt("S_GODIM"), common.fcInt("S_GWIDTH") }
    else if (with_logit)
        &[_]ParamSpec{ common.fcInt("S_K"), common.fcInt("S_LGS"), common.fcInt("S_TILES") }
    else
        &[_]ParamSpec{};

    return .{
        .name = nm,
        .nax = true,
        .header_fn = hdrFoldTrellis(mixed, is_down, with_logit),
        .source_fn = srcFoldTrellis(mixed, kind, with_logit),
        .inputs = if (is_down)
            a_ins ++ &b_ins_dn
        else if (with_logit)
            a_ins ++ &b_ins_gu ++ &b_ins_logit
        else
            a_ins ++ &b_ins_gu,
        .outputs = if (is_down)
            &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.float32)) }
        else if (with_logit)
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.float32)), common.outSlot("s_gl", common.fix(.bfloat16)) }
        else
            &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_y", common.fix(.float32)) },
        .params = a_p ++ &b_base ++ b_extra ++ &fz_grid_params,
        .fc_filter = switch (kind) {
            .pair, .pair_split, .pair_prepared => common.capPairPrepared,
            .down => common.capDownPrepared,
            .down_prepared => common.capDownDevicePrepared,
        },
    };
}

fn fzPairSmatSpec(comptime group: u32) KernelSpec {
    const g_s = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.ign("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.ign("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_UNR"),
    };
    return .{
        .name = "sushi_exl3_fz_pair" ++ g_s ++ "_smat",
        .header_fn = hdrFzSmatStage(),
        .source_fn = srcFzSmatStage(false, group),
        .inputs = &.{
            common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)),    common.inSlot("tu", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_xg", common.fix(.float16)), common.inSlot("s_xu", common.fix(.float16)), common.inSlot("s_tg", common.fix(.uint16)), common.inSlot("s_tu", common.fix(.uint16)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_yg", common.fix(.float32)), common.outSlot("s_yu", common.fix(.float32)) },
        .params = a_p ++ &b_p ++ &fz_grid_params,
        .fc_filter = if (group == 0) common.capPairPrepared else null,
    };
}

fn fzDownSmatSpec(comptime group: u32) KernelSpec {
    const g_s = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.ign("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.ign("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_UNR"),
    };
    return .{
        .name = "sushi_exl3_fz_down" ++ g_s ++ "_smat",
        .header_fn = hdrFzSmatStage(),
        .source_fn = srcFzSmatStage(true, group),
        .inputs = &.{
            common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_x", common.fix(.float16)),    common.inSlot("s_trellis", common.fix(.uint16)),
        },
        .outputs = &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.float32)) },
        .params = a_p ++ &b_p ++ &fz_grid_params,
        .fc_filter = if (group == 0) common.capDownPrepared else null,
    };
}

fn fzPairSnaxSpec(comptime group: u32) KernelSpec {
    const g_s = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const use_nsg = group <= 2;
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), fc_nsg }
    else if (use_nsg)
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), fc_nsg }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.ign("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.ign("S_CHUNK"), common.fcInt("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_SB1"), common.fcInt("S_SB2"), common.fcInt("S_SB3"), common.fcInt("S_UNR"), common.fcInt("S_R32"), common.fcInt("S_SW"),
    };
    return .{
        .name = "sushi_exl3_fz_pair" ++ g_s ++ "_snax",
        .nax = true,
        .header_fn = hdrFzSnaxStage(),
        .source_fn = srcFzSnaxStage(false, group),
        .inputs = &.{
            common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)),    common.inSlot("tu", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_xg", common.fix(.float16)), common.inSlot("s_xu", common.fix(.float16)), common.inSlot("s_tg", common.fix(.uint16)), common.inSlot("s_tu", common.fix(.uint16)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)), common.outSlot("s_yg", common.fix(.float32)), common.outSlot("s_yu", common.fix(.float32)) },
        .params = a_p ++ &b_p ++ &fz_grid_params,
        .fc_filter = if (use_nsg) capPairDevicePreparedNsg else null,
    };
}

fn fzDownSnaxSpec(comptime group: u32) KernelSpec {
    const g_s = if (group == 0) "" else std.fmt.comptimePrint("_g{d}", .{group});
    const use_nsg = group <= 2;
    const a_p = if (group == 0)
        &[_]ParamSpec{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), fc_nsg }
    else if (use_nsg)
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS"), fc_nsg }
    else
        &[_]ParamSpec{ .{ .name = "GROUP", .kind = .ct_int, .ints = &.{@as(i32, @intCast(group))} }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("NSPLIT"), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL"), common.ign("NSLOTS") };
    const b_p = [_]ParamSpec{
        common.fcInt("S_IDIM"), common.fcInt("S_ODIM"), common.fcInt("S_ROWS"), common.ign("S_GROUPS"), common.ign("S_TGRP"), common.ign("S_KPH"), common.fcInt("S_NSPLIT"), common.ign("S_CHUNK"), common.ign("S_FOLD"), common.fcInt("S_NHW"), common.fcInt("S_SB1"), common.fcInt("S_SB2"), common.fcInt("S_SB3"), common.fcInt("S_UNR"), common.fcInt("S_R32"), common.fcInt("S_SW"),
    };
    return .{
        .name = "sushi_exl3_fz_down" ++ g_s ++ "_snax",
        .nax = true,
        .header_fn = hdrFzSnaxStage(),
        .source_fn = srcFzSnaxStage(true, group),
        .inputs = &.{
            common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)),   common.inSlot("slots", common.fix(.uint32)),  common.inSlot("meta", common.fix(.uint32)),
            common.inSlot("s_x", common.fix(.float16)),    common.inSlot("s_trellis", common.fix(.uint16)), common.inSlot("s_svh", common.fix(.float16)),
        },
        .outputs = &.{ common.outSlot("y", common.fix(.float16)), common.outSlot("s_y", common.fix(.float32)) },
        .params = a_p ++ &b_p ++ &fz_grid_params,
        .fc_filter = if (use_nsg) capDownDevicePreparedNsg else null,
    };
}

const fz_nax_specs_base = blk: {
    @setEvalBranchQuota(100000);
    break :blk [_]KernelSpec{
        // DSv41 fused pair & down with multi-row NAX shared expert (groups 0, 2 & 4; Part A via FC_B11, Part B via FC_B15)
        fzPairSnaxSpec(0),
        fzPairSnaxSpec(2),
        fzPairSnaxSpec(4),
        fzDownSnaxSpec(0),
        fzDownSnaxSpec(2),
        fzDownSnaxSpec(4),
        // rg_fold with trellis shared expert (Part A via FC_B11, Part B via FC_B15)
        foldTrellisSpec(true, .pair, false),
        foldTrellisSpec(true, .pair, true),
        foldTrellisSpec(true, .pair_prepared, false),
        foldTrellisSpec(true, .pair_prepared, true),
        foldTrellisSpec(true, .pair_split, false),
        foldTrellisSpec(true, .pair_split, true),
        foldTrellisSpec(true, .down, false),
        foldTrellisSpec(true, .down_prepared, false),
        // gated_fold with trellis shared expert (Part A via FC_B11, Part B via FC_B15)
        foldTrellisSpec(false, .pair, false),
        foldTrellisSpec(false, .pair, true),
        foldTrellisSpec(false, .down, false),
        foldTrellisSpec(false, .down_prepared, false),
    };
};

pub const fz_simd_specs = common.foldResidentFusedSpecs(&fz_simd_specs_base, false);

pub const fz_nax_specs = common.foldResidentFusedSpecs(&fz_nax_specs_base, false);
