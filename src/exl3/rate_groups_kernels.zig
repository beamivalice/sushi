//! Pure Metal source templates, mixed-rate codegen builders, and stage/slot layout constants for
//! EXL3 rate-grouped layers. Imports only `std` and the EXL3 Metal source leaves (`kernels_source_*`).
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");
const src_i8 = @import("kernels_source_i8.zig");
const src_fused = @import("kernels_source_fused.zig");

/// Maximum rate groups per layer (comptime-checked against `layout.max_groups`).
pub const max_groups: usize = 32;

/// Groups read directly by `MID_PLANES_*` and `PREFILL_REDUCE_PLANES_SOURCE` (comptime-checked against `rate_groups.DIRECT_PLANES`).
pub const DIRECT_PLANES: usize = 6;

const N_DECL = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n";

const PAIR_LOOP = "for (uint proj = 0u; proj < 2u; proj++) {\n";

/// The decode kernels: pair and fused-mid down that prepare their own inputs, pair_split (proj split across grid.z),
/// and the pair and down that read the inputs `pairPrepare` and `midMixed` made once per slot.
pub const Kind = enum {
    pair,
    down,
    pair_prepared,
    down_prepared,
    pair_split,

    pub fn isDown(self: Kind) bool {
        return self == .down or self == .down_prepared;
    }
};

/// One rate class of a layer: gate and up n of the pair kernel, or down n (`up` 0).
pub const RateClass = struct { gate: u32, up: u32 = 0 };

fn caseHead(out: *std.ArrayList(u8), alloc: std.mem.Allocator, n: u32) !void {
    try out.print(alloc, "constexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{n});
}

/// A funnel decode source reading `layout.tileMajor` tiles: the first tile of a threadgroup's K range and the strides of
/// an iteration's k-tiles, in place of the pack order's. The non-funnel arms keep the pack order and never run.
fn retile(alloc: std.mem.Allocator, src: []const u8) ![]u8 {
    const stride = try replaceEvery(alloc, src, "SGS * OT * PACKED_W", "SGS * 2u * PACKED_W");
    defer alloc.free(stride);
    const head = "((((size_t)(ot >> 1u) * (size_t)IT + ";
    const tail = ") << 1u) + (ot & 1u)) * PACKED_W";
    return replaceEvery(alloc, stride, "((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W", head ++ "(tk0 + sg)" ++ tail) catch
        try replaceEvery(alloc, stride, "((size_t)sg * (size_t)OT + ot) * PACKED_W", head ++ "sg" ++ tail);
}

/// The served pair GEMV and fused-mid down with N a constant per case of ONE switch over the layer's
/// rate classes, read per threadgroup from `meta` (a threadgroup is one slot, so the switch never
/// diverges), and the trellis at the expert's ragged offset. The pair kernel's case holds both
/// projections unrolled: a switch inside its projection loop kept the loop rolled, +40% at 21 cases.
pub fn mixedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, tile_major: bool) ![:0]u8 {
    const down = kind.isDown();
    const clamped = if (kind == .down and limit > 0) try clampSwiglu(alloc, src_fused.DOWN_FUSED_SOURCE, limit) else null;
    defer if (clamped) |c| alloc.free(c);
    const base: []const u8 = clamped orelse switch (kind) {
        .pair, .pair_split => src_fused.PAIR_GEMV_SOURCE,
        .down => src_fused.DOWN_FUSED_SOURCE,
        .pair_prepared => src_fused.PAIR_GEMV_PREPARED_SOURCE,
        .down_prepared => src_fused.DOWN_PREPARED_SOURCE,
    };
    const d = std.mem.indexOf(u8, base, N_DECL) orelse return error.RateGroupSourceAnchor;
    const a = if (down) std.mem.indexOf(u8, base, "float acc[OTPT_CAP][4] = {};") orelse return error.RateGroupSourceAnchor else std.mem.indexOf(u8, base, PAIR_LOOP) orelse return error.RateGroupSourceAnchor;
    // The pair body ends with its projection loop; the down body runs to the end.
    const z = if (down) base.len else std.mem.lastIndexOfScalar(u8, base, '}') orelse return error.RateGroupSourceAnchor;
    if (!(d < a and a < z)) return error.RateGroupSourceAnchor;
    const old_t = if (down)
        "(const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)"
    else
        "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const located_raw = try replaceOnce(alloc, base[if (down) a else a + PAIR_LOOP.len .. z], old_t, new_t);
    defer alloc.free(located_raw);
    const located = if (kind == .pair_split) blk: {
        const l0 = try replaceOnce(alloc, located_raw, "const uint xb = proj * KSPAN;", "const uint xb = 0u;");
        defer alloc.free(l0);
        const l1 = try replaceOnce(alloc, l0, "const float in0 = float(pp[u * SGS * TILE + row0]);\n        const float in1 = float(pp[u * SGS * TILE + row1]);\n        const float in2 = float(pp[u * SGS * TILE + row2]);\n        const float in3 = float(pp[u * SGS * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + (lane & 3u) * 4u)));\n        const float in0 = in4.x;\n        const float in1 = in4.y;\n        const float in2 = in4.z;\n        const float in3 = in4.w;");
        defer alloc.free(l1);
        break :blk try replaceOnce(alloc, l1, "const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);\n      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);\n      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);\n      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u)));\n      const float in0 = in4.x;\n      const float in1 = in4.y;\n      const float in2 = in4.z;\n      const float in3 = in4.w;");
    } else located_raw;
    defer if (kind == .pair_split) alloc.free(located);
    const body = if (tile_major) try retile(alloc, located) else located;
    defer if (tile_major) alloc.free(body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    if (kind == .pair_prepared or kind == .pair_split) {
        const pre = try replaceOnce(alloc, base[0..d], "uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nuint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(pre);
        try out.appendSlice(alloc, pre);
        if (kind == .pair_split) {
            const m0 = try replaceOnce(alloc, base[d + N_DECL.len .. a], "threadgroup half prepared[2u * KSPAN];", "threadgroup half4 prepared_v[KSPAN / 4u];\nthreadgroup half *prepared = (threadgroup half *)prepared_v;");
            defer alloc.free(m0);
            const m1 = try replaceOnce(alloc, m0, "for (uint pj = 0u; pj < 2u; pj++) {", "{\nconst uint pj = proj;");
            defer alloc.free(m1);
            const m2 = try replaceOnce(alloc, m1, "const uint pw = pj * KSPAN + b * 128u;", "const uint pw = b * 128u + " ++ src_f16.LANE_ORDER_SLOT ++ ";");
            defer alloc.free(m2);
            const m3 = try replaceOnce(alloc, m2, "prepared[pw + lane] = half((s0 + s2) * psc);\n      prepared[pw + lane + 32u] = half((s1 + s3) * psc);\n      prepared[pw + lane + 64u] = half((s0 - s2) * psc);\n      prepared[pw + lane + 96u] = half((s1 - s3) * psc);", "prepared[pw] = half((s0 + s2) * psc);\n      prepared[pw + 32u] = half((s1 + s3) * psc);\n      prepared[pw + 64u] = half((s0 - s2) * psc);\n      prepared[pw + 96u] = half((s1 - s3) * psc);");
            defer alloc.free(m3);
            try out.appendSlice(alloc, m3);
        } else {
            try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
        }
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, body);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        try out.appendSlice(alloc, base[z + 1 ..]);
        return out.toOwnedSliceSentinel(alloc, 0);
    }
    try out.appendSlice(alloc, base[0..d]);
    try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
    try out.appendSlice(alloc, if (down) "switch (meta[eid * 8u + 2u]) {\n" else "switch (meta[eid * 8u] | (meta[eid * 8u + 1u] << 8u)) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        if (down) {
            try caseHead(&out, alloc, c.gate);
            try out.appendSlice(alloc, body);
        } else for ([_]u32{ c.gate, c.up }, 0..) |n, proj| {
            try out.print(alloc, "{{\nconstexpr uint proj = {d}u;\n", .{proj});
            try caseHead(&out, alloc, n);
            try out.appendSlice(alloc, body);
            try out.appendSlice(alloc, "\n}\n");
        }
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    if (!down) try out.appendSlice(alloc, base[z + 1 ..]);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// The fused mid with the gate capped at `limit` and the up branch clipped to +-limit, after their output scales.
pub fn clampSwiglu(alloc: std.mem.Allocator, src: []const u8, limit: c_int) ![]u8 {
    var out = try alloc.dupe(u8, src);
    for ([_]u8{ 'g', 'u' }) |which| for (0..4) |k| {
        var head_buf: [32]u8 = undefined;
        const head = try std.fmt.bufPrint(&head_buf, "const float {c}{d} = ", .{ which, k });
        const at = std.mem.indexOf(u8, out, head) orelse return error.RateGroupSourceAnchor;
        const end = std.mem.indexOfScalarPos(u8, out, at, ';') orelse return error.RateGroupSourceAnchor;
        const rhs = out[at + head.len .. end];
        const wrapped = if (which == 'g')
            try std.fmt.allocPrint(alloc, "{s}min({s}, {d}.0f)", .{ head, rhs, limit })
        else
            try std.fmt.allocPrint(alloc, "{s}clamp({s}, -{d}.0f, {d}.0f)", .{ head, rhs, limit, limit });
        defer alloc.free(wrapped);
        const next = try replaceOnce(alloc, out, out[at..end], wrapped);
        alloc.free(out);
        out = next;
    };
    return out;
}

fn replaceOnce(alloc: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, src, old) orelse return error.RateGroupSourceAnchor;
    if (std.mem.indexOfPos(u8, src, at + old.len, old) != null) return error.RateGroupSourceAnchor;
    return std.mem.concat(alloc, u8, &.{ src[0..at], new, src[at + old.len ..] });
}

/// `base` with every `old` replaced by `new`.
fn replaceEvery(alloc: std.mem.Allocator, base: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, base, old) == null) return error.RateGroupSourceAnchor;
    const out = try alloc.alloc(u8, std.mem.replacementSize(u8, base, old, new));
    _ = std.mem.replace(u8, base, old, new, out);
    return out;
}

/// The expert-grouped prepared pair or down kernel with N a constant per case, as `mixedSource` makes the one-slot
/// kernels'. An expert's members share its rate, so the switch sits after the member selection, which reads no N.
pub fn mixedGroupedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, group: c_int, tile_major: bool) ![:0]u8 {
    const down = kind == .down_prepared;
    const base = if (down) try src_fused.downPreparedGroupedText(group) else try src_fused.pairPreparedGroupedText(group);
    const n_decl = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_W = N / 2u;\n";
    const d = std.mem.indexOf(u8, base, n_decl) orelse return error.RateGroupSourceAnchor;
    const t = std.mem.indexOf(u8, base, "const uint prow = ") orelse return error.RateGroupSourceAnchor;
    if (d >= t) return error.RateGroupSourceAnchor;
    const old_t = "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const retrellis = try replaceEvery(alloc, base[t..], old_t, new_t);
    defer alloc.free(retrellis);
    const looped = if (down) retrellis else try replaceEvery(alloc, retrellis, PAIR_LOOP, "{\n");
    defer if (!down) alloc.free(looped);
    const tail = if (tile_major) try retile(alloc, looped) else looped;
    defer if (tile_major) alloc.free(tail);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, base[0..d]);
    if (!down) {
        const mid_head = try replaceOnce(alloc, base[d + n_decl.len .. t], "const uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nconst uint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(mid_head);
        try out.appendSlice(alloc, mid_head);
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, tail);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        return out.toOwnedSliceSentinel(alloc, 0);
    }
    try out.appendSlice(alloc, base[d + n_decl.len .. t]);
    try out.appendSlice(alloc, "switch (meta[eid * 8u + 2u]) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        try caseHead(&out, alloc, c.gate);
        try out.appendSlice(alloc, tail);
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

pub fn mixedText(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, group: c_int, tile_major: bool) ![:0]u8 {
    return if (group > 0) mixedGroupedSource(alloc, kind, classes, group, tile_major) else mixedSource(alloc, kind, classes, limit, tile_major);
}

/// Mixed-rate NAX grouped routed MoE kernel (`GROUP = 16`, `matmul2d(16, 32, 16)`, 4 SGs x 32 cols).
/// Deduplicates up to 16 slots sharing an expert via `simd_ballot` so each expert weight tile is read once.
pub fn mixedRoutedNaxSource(alloc: std.mem.Allocator, down: bool, classes: []const RateClass, tile_major: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\constexpr uint TILE = 16u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint KT = IT / uint(NSPLIT);
        \\const uint ot0 = uint(threadgroup_position_in_grid.x) * 8u;
        \\const uint first = uint(threadgroup_position_in_grid.y);
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\
    );
    if (down) {
        try out.appendSlice(alloc, "const uint tk0 = 0u;\n");
    } else {
        try out.appendSlice(alloc,
            \\const uint proj = uint(threadgroup_position_in_grid.z) & 1u;
            \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
            \\const uint tk0 = split * KT;
            \\
        );
    }
    try out.appendSlice(alloc,
        \\const uint eid = uint(slots[first]);
        \\constexpr uint NW = (uint(NSLOTS) + 31u) / 32u;
        \\const short2 origin = nax_origin(lane);
        \\const uint want0 = uint(origin.y);
        \\const uint want1 = want0 + 8u;
        \\uint m0 = first;
        \\uint m1 = first;
        \\uint rank = 0u;
        \\uint m = 0u;
        \\for (uint i = 0u; i < NW; i++) {
        \\  const bool hit = i * 32u + lane < uint(NSLOTS) && uint(slots[i * 32u + lane]) == eid;
        \\  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
        \\  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);
        \\  rank += popcount(word & below);
        \\  uint rem = word & ~below;
        \\  while (rem != 0u && m < 16u) {
        \\    const uint at = i * 32u + ctz(rem);
        \\    if (m == want0) m0 = at;
        \\    if (m == want1) m1 = at;
        \\    m++;
        \\    rem &= rem - 1u;
        \\  }
        \\}
        \\if ((rank & 15u) != 0u) return;
        \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc, execution_simdgroup> op;
        \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
        \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
        \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        \\nax_zero(destination);
        \\const uint obase = ot0 * TILE + sg * 32u;
        \\
    );
    if (down) {
        try out.appendSlice(alloc,
            \\const device half *xl0 = middle + (size_t)m0 * uint(IDIM) + uint(origin.x);
            \\const device half *xl1 = middle + (size_t)m1 * uint(IDIM) + uint(origin.x);
            \\switch (meta[eid * 8u + 2u]) {
            \\
        );
    } else {
        try out.appendSlice(alloc,
            \\const device ushort *trellis = (proj == 0u) ? tg : tu;
            \\device float *y = (proj == 0u) ? yg : yu;
            \\const device half *xl0 = prep + ((size_t)m0 * 2u + proj) * uint(IDIM) + tk0 * TILE + uint(origin.x);
            \\const device half *xl1 = prep + ((size_t)m1 * 2u + proj) * uint(IDIM) + tk0 * TILE + uint(origin.x);
            \\switch (meta[eid * 8u + proj]) {
            \\
        );
    }
    var seen: [max_groups * 2]u32 = undefined;
    var n_seen: usize = 0;
    for (classes) |c| {
        const rates = if (down) [_]u32{ c.gate, c.gate } else [_]u32{ c.gate, c.up };
        for (rates) |n| {
            if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
            seen[n_seen] = n;
            n_seen += 1;
            try out.print(alloc, "case {d}u: {{\nconstexpr uint N = {d}u;\nconstexpr uint PACKED_W = N / 2u;\n", .{ n, n });
            if (down) {
                try out.appendSlice(alloc, "const device uint *trellis_e = (const device uint *)trellis + (size_t)meta[eid * 8u + 6u];\n");
            } else {
                try out.appendSlice(alloc, "const device uint *trellis_e = (const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj];\n");
            }
            if (tile_major) {
                try out.appendSlice(alloc,
                    \\const device uint *wp = trellis_e + ((size_t)(obase / (2u * TILE)) * (size_t)IT + tk0) * 2u * PACKED_W;
                    \\constexpr size_t WSTRIDE = (size_t)2u * PACKED_W;
                    \\
                );
            } else {
                try out.appendSlice(alloc,
                    \\const device uint *wp = trellis_e + ((size_t)tk0 * (size_t)OT + (size_t)(obase / TILE)) * PACKED_W;
                    \\constexpr size_t WSTRIDE = (size_t)OT * PACKED_W;
                    \\
                );
            }
            try out.appendSlice(alloc,
                \\if (m > 8u) {
                \\  uint k = 0u;
                \\  for (; k + 1u < KT; k += 2u) {
                \\    const half4 a00 = *(const device half4 *)(xl0 + k * TILE);
                \\    const half4 a01 = *(const device half4 *)(xl1 + k * TILE);
                \\    const half4 a10 = *(const device half4 *)(xl0 + (k + 1u) * TILE);
                \\    const half4 a11 = *(const device half4 *)(xl1 + (k + 1u) * TILE);
                \\    const nfrag w00 = nax_wfrag_k<N>(wp, lane);
                \\    const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
                \\    const nfrag w10 = nax_wfrag_k<N>(wp + WSTRIDE, lane);
                \\    const nfrag w11 = nax_wfrag_k<N>(wp + WSTRIDE + PACKED_W, lane);
                \\    wp += 2u * WSTRIDE;
                \\    for (short s = 0; s < 8; s++) { right[s] = w00[s]; right[8 + s] = w01[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a00[c]; left[4 + c] = a01[c]; }
                \\    op.run(left, right, destination);
                \\    for (short s = 0; s < 8; s++) { right[s] = w10[s]; right[8 + s] = w11[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a10[c]; left[4 + c] = a11[c]; }
                \\    op.run(left, right, destination);
                \\  }
                \\  if (k < KT) {
                \\    const half4 a00 = *(const device half4 *)(xl0 + k * TILE);
                \\    const half4 a01 = *(const device half4 *)(xl1 + k * TILE);
                \\    const nfrag w00 = nax_wfrag_k<N>(wp, lane);
                \\    const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
                \\    for (short s = 0; s < 8; s++) { right[s] = w00[s]; right[8 + s] = w01[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a00[c]; left[4 + c] = a01[c]; }
                \\    op.run(left, right, destination);
                \\  }
                \\} else {
                \\  uint k = 0u;
                \\  for (; k + 1u < KT; k += 2u) {
                \\    const half4 a00 = *(const device half4 *)(xl0 + k * TILE);
                \\    const half4 a10 = *(const device half4 *)(xl0 + (k + 1u) * TILE);
                \\    const nfrag w00 = nax_wfrag_k<N>(wp, lane);
                \\    const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
                \\    const nfrag w10 = nax_wfrag_k<N>(wp + WSTRIDE, lane);
                \\    const nfrag w11 = nax_wfrag_k<N>(wp + WSTRIDE + PACKED_W, lane);
                \\    wp += 2u * WSTRIDE;
                \\    for (short s = 0; s < 8; s++) { right[s] = w00[s]; right[8 + s] = w01[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a00[c]; left[4 + c] = half(0.0h); }
                \\    op.run(left, right, destination);
                \\    for (short s = 0; s < 8; s++) { right[s] = w10[s]; right[8 + s] = w11[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a10[c]; left[4 + c] = half(0.0h); }
                \\    op.run(left, right, destination);
                \\  }
                \\  if (k < KT) {
                \\    const half4 a00 = *(const device half4 *)(xl0 + k * TILE);
                \\    const nfrag w00 = nax_wfrag_k<N>(wp, lane);
                \\    const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
                \\    for (short s = 0; s < 8; s++) { right[s] = w00[s]; right[8 + s] = w01[s]; }
                \\    for (uint c = 0u; c < 4u; c++) { left[c] = a00[c]; left[4 + c] = half(0.0h); }
                \\    op.run(left, right, destination);
                \\  }
                \\}
                \\} break;
                \\
            );
        }
    }
    try out.appendSlice(alloc,
        \\default: break;
        \\}
        \\const bool l0 = uint(origin.y) < m;
        \\const bool l1 = (uint(origin.y) + 8u) < m;
        \\
    );
    if (down) {
        try out.appendSlice(alloc,
            \\const size_t o0 = (size_t)m0 * uint(ODIM);
            \\const size_t o1 = (size_t)m1 * uint(ODIM);
            \\for (uint ct = 0u; ct < 2u; ct++) {
            \\  const uint col0 = obase + ct * 16u + uint(origin.x);
            \\  if (l0) *(device half4 *)(y + o0 + col0) = half4(half(exl3_out(float(destination[ct * 8u]))), half(exl3_out(float(destination[ct * 8u + 1u]))), half(exl3_out(float(destination[ct * 8u + 2u]))), half(exl3_out(float(destination[ct * 8u + 3u]))));
            \\  if (l1) *(device half4 *)(y + o1 + col0) = half4(half(exl3_out(float(destination[ct * 8u + 4u]))), half(exl3_out(float(destination[ct * 8u + 5u]))), half(exl3_out(float(destination[ct * 8u + 6u]))), half(exl3_out(float(destination[ct * 8u + 7u]))));
            \\}
            \\
        );
    } else {
        try out.appendSlice(alloc,
            \\const size_t o0 = ((size_t)m0 * uint(NSPLIT) + split) * uint(ODIM);
            \\const size_t o1 = ((size_t)m1 * uint(NSPLIT) + split) * uint(ODIM);
            \\for (uint ct = 0u; ct < 2u; ct++) {
            \\  const uint col0 = obase + ct * 16u + uint(origin.x);
            \\  if (l0) *(device float4 *)(y + o0 + col0) = float4(exl3_out(float(destination[ct * 8u])), exl3_out(float(destination[ct * 8u + 1u])), exl3_out(float(destination[ct * 8u + 2u])), exl3_out(float(destination[ct * 8u + 3u])));
            \\  if (l1) *(device float4 *)(y + o1 + col0) = float4(exl3_out(float(destination[ct * 8u + 4u])), exl3_out(float(destination[ct * 8u + 5u])), exl3_out(float(destination[ct * 8u + 6u])), exl3_out(float(destination[ct * 8u + 7u])));
            \\}
            \\
        );
    }
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// `REDUCE_FUSED_SOURCE` without `S_DOWN_NSPLIT`, used by `PREFILL_REDUCE_SOURCE` where both down planes are f16.
pub const REDUCE_FUSED_PREFILL_BASE: [:0]const u8 = REDUCE_FUSED_HEAD ++
    \\const device half *rows_in = own ? s_inner : inner;
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\float4 v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\
++ REDUCE_FUSED_TAIL;

/// The finish reduce with the shared expert's down finish in one more simdgroup per threadgroup: its H128 and `svh`
/// scale, rounded to the shared chain's dtype `ST`, then the routed sum's own `T` add, in the statements of the two
/// reduces it replaces. Sums `S_DOWN_NSPLIT` k-split partials when the shared down ran on NAX.
pub const REDUCE_FUSED_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_PLAIN ++ REDUCE_FUSED_TAIL;

/// The same reduce reading the planes of the picks `part` holds (`redo[slot]` is a row of `part`, -1 where the kept plane
/// of `inner` stands): a settle that recomputed some picks sums over the kept planes and theirs, in the same order.
pub const REDUCE_FUSED_REDO_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_REDO ++ REDUCE_FUSED_TAIL;

pub const REDUCE_FUSED_HEAD =
    \\threadgroup float vals[(uint(TOPK) + 1u) * 128u];
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint row = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const bool own = sg >= uint(TOPK);
    \\const uint slot = own ? row : row * uint(TOPK) + sg;
    \\const device half *scale = own ? s_svh : svh;
    \\const size_t sb = own ? (size_t)base : (size_t)uint(slots[slot]) * (size_t)(ODIM) + base;
    \\
;

const REDUCE_LOAD_PLAIN =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\}
    \\
;

const REDUCE_LOAD_REDO =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const int at = redo[slot];
    \\  const device half *rows_in = at >= 0 ? part : inner;
    \\  const size_t xb = (size_t)(at >= 0 ? uint(at) : slot) * (size_t)(ODIM) + base;
    \\  v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\}
    \\
;

pub const REDUCE_FUSED_TAIL =
    \\const float scv = 0.08838834764831845f;
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(scale[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(scale[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(scale[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(scale[sb + lane + 96u]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float a0 = 0.0f;
    \\  float a1 = 0.0f;
    \\  float a2 = 0.0f;
    \\  float a3 = 0.0f;
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
    \\  const float w1 = float(unit[0]);
    \\  float b0 = 0.0f;
    \\  float b1 = 0.0f;
    \\  float b2 = 0.0f;
    \\  float b3 = 0.0f;
    \\  b0 += vals[uint(TOPK) * 128u + lane] * w1;
    \\  b1 += vals[uint(TOPK) * 128u + lane + 32u] * w1;
    \\  b2 += vals[uint(TOPK) * 128u + lane + 64u] * w1;
    \\  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;
    \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
    \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
    \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
    \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
    \\}
;

/// The stream operands the expand reads, loaded by the simdgroup that stores it before the other simdgroups finish.
const REDUCE_EXPAND_PREFETCH: [:0]const u8 =
    \\float pxv[4][4];
    \\float pcb[16];
    \\float ppost[4];
    \\if (sg == 0u) {
    \\  const size_t pxo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\  for (uint u = 0u; u < 4u; u++) {
    \\    for (uint j = 0u; j < 4u; j++) pxv[u][j] = as_type<float>(as_type<uint>(float(x1[pxo + j * uint(ODIM) + lane + 32u * u])) & 0xFFFFE000u);
    \\  }
    \\  for (uint i = 0u; i < 16u; i++) pcb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
    \\  for (uint k = 0u; k < 4u; k++) ppost[k] = post[row * 4u + k];
    \\}
    \\
;

/// The four-copy stream the reduce's sums feed (`[rows, 4, ODIM]`, element type XT): out copy k of a column is
/// `post[k] * y + ((c0 * x0 + c1 * x1) + (c2 * x2 + c3 * x3))` with `c = comb[j, k]`, the products of mantissa-truncated
/// (10 bits) operands, which is the f32 matmul of the op chain on a NAX GPU; `y` is rounded to XT first, as the chain's input.
const REDUCE_EXPAND_STORE: [:0]const u8 =
    \\{
    \\#pragma clang fp contract(off)
    \\    const float yv[4] = {float(XT(T(float(T(a0)) + float(ST(b0))))), float(XT(T(float(T(a1)) + float(ST(b1))))), float(XT(T(float(T(a2)) + float(ST(b2))))), float(XT(T(float(T(a3)) + float(ST(b3)))))};
    \\    const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\    for (uint u = 0u; u < 4u; u++) {
    \\      for (uint k = 0u; k < 4u; k++) {
    \\        float p[4];
    \\        for (uint j = 0u; j < 4u; j++) p[j] = pcb[j * 4u + k] * pxv[u][j];
    \\        y[xo + k * uint(ODIM) + lane + 32u * u] = XT(ppost[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));
    \\      }
    \\    }
    \\}
;

pub const REDUCE_EXPAND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(REDUCE_FUSED_SOURCE, "const float scv = 0.08838834764831845f;", REDUCE_EXPAND_PREFETCH ++ "const float scv = 0.08838834764831845f;"), "y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));", REDUCE_EXPAND_STORE), "y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));", ""), "y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));", ""), "y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));", "");

/// One threadgroup (a thread per expert) builds the window table with one segment per group, group g
/// at `g * C + base_g` with room for `C + E_g` windows (C windows of all rows, plus one partial window
/// per expert), the inverse sort order, and each sorted row's expert index inside its group.
pub const GROUP_WINDOW_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint tg = uint(threadgroup_position_in_grid.x);
    \\const uint n = uint(count[0]), groups = uint(count[1]), experts = uint(threads_per_threadgroup.x);
    \\const uint idx = tg * experts + tid;
    \\if (idx < n) {
    \\  inverse[uint(order[idx])] = idx;
    \\  const uint eid = uint(eids[idx]);
    \\  local[idx] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
    \\if (tg != 0u) return;
    \\const uint C = (n + uint(WIN) - 1u) / uint(WIN);
    \\const uint capacity = groups * C + experts;
    \\threadgroup uint counts[MAX_EXPERTS];
    \\for (uint i = tid; i < capacity; i += experts) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint lo = 0u, hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) < tid) lo = m + 1u; else hi = m; }
    \\const uint first = lo;
    \\hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) <= tid) lo = m + 1u; else hi = m; }
    \\const uint length = lo - first;
    \\counts[tid] = (length + uint(WIN) - 1u) / uint(WIN);
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\const uint group_first = tid - meta[tid * 8u + 7u];
    \\uint offset = meta[tid * 8u + 3u] * C + group_first;
    \\for (uint e = group_first; e < tid; e++) offset += counts[e];
    \\for (uint i = 0u; i < counts[tid]; i++) {
    \\  starts[offset + i] = first + i * uint(WIN);
    \\  nlives[offset + i] = min(uint(WIN), length - i * uint(WIN));
    \\}
;

/// Pass 1 of the GPU counting sort for `experts <= PREFILL_MAX_EXPERTS`: each block of slots accumulates a
/// per-expert histogram in threadgroup memory (`experts` bucket collects any out-of-range sentinel).
pub const SORT_HIST_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint h[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&h[i], 0u, memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  atomic_fetch_add_explicit(&h[key], 1u, memory_order_relaxed);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = tid; i < stride; i += 256u) {
    \\  hist[b * stride + i] = atomic_load_explicit(&h[i], memory_order_relaxed);
    \\}
;

/// Pass 2: scans per-block histograms into per-block scatter offsets and builds the per-group `(starts, nlives)`
/// window table in one 512-thread threadgroup using two-level simdgroup prefix sums.
pub const SORT_SCAN_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint nblocks = params[2];
    \\const uint groups = params[3];
    \\const uint win = params[4];
    \\const uint stride = experts + 1u;
    \\const uint C = (n + win - 1u) / win;
    \\const uint capacity = groups * C + experts;
    \\for (uint i = tid; i < capacity; i += 512u) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint tot = 0u;
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + tid];
    \\    offsets[b * stride + tid] = tot;
    \\    tot += c;
    \\  }
    \\}
    \\const uint my_len = (tid < experts) ? tot : 0u;
    \\const uint my_wc = (tid < experts) ? ((my_len + win - 1u) / win) : 0u;
    \\const uint ex_len = simd_prefix_exclusive_sum(my_len);
    \\const uint ex_wc = simd_prefix_exclusive_sum(my_wc);
    \\threadgroup uint sg_len[16];
    \\threadgroup uint sg_wc[16];
    \\threadgroup uint wprefix[512];
    \\threadgroup uint total_valid[1];
    \\if (lane == 31u) {
    \\  sg_len[sg] = ex_len + my_len;
    \\  sg_wc[sg] = ex_wc + my_wc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const uint vl = (lane < 16u) ? sg_len[lane] : 0u;
    \\  const uint sl = simd_prefix_exclusive_sum(vl);
    \\  if (lane < 16u) sg_len[lane] = sl;
    \\  if (lane == 15u) total_valid[0] = sl + vl;
    \\  const uint vw = (lane < 16u) ? sg_wc[lane] : 0u;
    \\  const uint sw = simd_prefix_exclusive_sum(vw);
    \\  if (lane < 16u) sg_wc[lane] = sw;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint first = sg_len[sg] + ex_len;
    \\wprefix[tid] = sg_wc[sg] + ex_wc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) offsets[b * stride + tid] += first;
    \\  const uint group_first = tid - meta[tid * 8u + 7u];
    \\  const uint woff = meta[tid * 8u + 3u] * C + group_first + (wprefix[tid] - wprefix[group_first]);
    \\  for (uint i = 0u; i < my_wc; i++) {
    \\    starts[woff + i] = first + i * win;
    \\    nlives[woff + i] = min(win, my_len - i * win);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  uint acc = total_valid[0];
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + experts];
    \\    offsets[b * stride + experts] = acc;
    \\    acc += c;
    \\  }
    \\}
;

/// Pass 3: scatters `(sorted, order, inverse, local)` in parallel across blocks using per-block offsets.
pub const SORT_SCATTER_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint off[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&off[i], offsets[b * stride + i], memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  const uint pos = atomic_fetch_add_explicit(&off[key], 1u, memory_order_relaxed);
    \\  sorted[pos] = eid;
    \\  order[pos] = int(i);
    \\  inverse[i] = pos;
    \\  local[pos] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
;

/// Planes a combine dispatch reads at most: Metal binds 31 buffers.
pub const COMBINE_PLANES: usize = 24;

/// Each sorted row of `planes` (group `first + i`'s GEMM output, valid on its own rows only), or of
/// `prev` for a row of a group before `first`.
pub fn combineSource(alloc: std.mem.Allocator, planes: usize, chained: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\const uint i = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\if (i >= uint(DIM) / 4u) return;
        \\const uint eid = uint(eids[row]);
        \\if (eid >= uint(meta_shape[0]) / 8u) return;
        \\const uint g = meta[eid * 8u + 3u];
        \\const size_t at = (size_t)row * (uint(DIM) / 4u) + i;
        \\
    );
    if (chained) try out.appendSlice(alloc, "if (g < uint(FIRST)) { ((device half4 *)y)[at] = ((const device half4 *)prev)[at]; return; }\n");
    try out.appendSlice(alloc, "switch (g - uint(FIRST)) {\n");
    for (0..planes) |p| try out.print(alloc, "case {d}u: ((device half4 *)y)[at] = ((const device half4 *)p{d})[at]; break;\n", .{ p, p });
    try out.appendSlice(alloc, "default: break;\n}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// Assigns `ptr` the plane `name{pg}`: the first plane, then one override per further group.
fn planePick(comptime ptr: []const u8, comptime name: []const u8) []const u8 {
    comptime var out: []const u8 = ptr ++ " = " ++ name ++ "0;\n";
    inline for (1..DIRECT_PLANES) |i| {
        const k = std.fmt.comptimePrint("{d}", .{i});
        out = out ++ "if (pg == " ++ k ++ "u) " ++ ptr ++ " = " ++ name ++ k ++ ";\n";
    }
    return out;
}

fn planeNames(comptime name: []const u8) [DIRECT_PLANES][*:0]const u8 {
    comptime var out: [DIRECT_PLANES][*:0]const u8 = undefined;
    inline for (&out, 0..) |*o, i| o.* = std.fmt.comptimePrint("{s}{d}", .{ name, i });
    return out;
}

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `TOKEN_PAIR_PREPARE_SOURCE` caching `suhg`/`suhu` across
/// consecutive sorted slots of the same expert; bit-exact with the 1-row body.
pub const PREFILL_PAIR_PREP_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    shg = float4(float(suhg[sb + lane]), float(suhg[sb + lane + 32u]), float(suhg[sb + lane + 64u]), float(suhg[sb + lane + 96u]));
    \\    shu = float4(float(suhu[sb + lane]), float(suhu[sb + lane + 32u]), float(suhu[sb + lane + 64u]), float(suhu[sb + lane + 96u]));
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\  const float x0 = float(x[xb + lane]);
    \\  const float x1 = float(x[xb + lane + 32u]);
    \\  const float x2 = float(x[xb + lane + 64u]);
    \\  const float x3 = float(x[xb + lane + 96u]);
    \\  float4 v = float4(x0 * shg.x, x1 * shg.y, x2 * shg.z, x3 * shg.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  yg[yb + lane] = half((s0 + s2) * sc);
    \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\  v = float4(x0 * shu.x, x1 * shu.y, x2 * shu.z, x3 * shu.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

pub const SHARED_PREFILL_PREP_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(PREFILL_PAIR_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

pub const PREFILL_PAIR_PREP_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(
            PREFILL_PAIR_PREP_SOURCE,
            \\  const float x0 = float(x[xb + lane]);
            \\  const float x1 = float(x[xb + lane + 32u]);
            \\  const float x2 = float(x[xb + lane + 64u]);
            \\  const float x3 = float(x[xb + lane + 96u]);
            ,
            src_i8.i8Load4Block("x_pre"),
        ),
        \\  yg[yb + lane] = half((s0 + s2) * sc);
        \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
        \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
        \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
        ,
        src_i8.i8QuantBlock("yg", "yg_s", "g", "IDIM", "yb", "x_pre"),
    ),
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    ,
    src_i8.i8QuantBlock("yu", "yu_s", "u", "IDIM", "yb", "x_pre"),
);

pub const SHARED_PREFILL_PREP_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(PREFILL_PAIR_PREP_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `MID_PLANES_SOURCE` caching `svhg`/`svhu`/`suhd` and
/// plane pointers across consecutive sorted slots of the same expert; bit-exact with `MID_PLANES_SOURCE`.
pub const MID_PLANES_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\float4 shd = 0.0f;
    \\const device half *ig = ig0;
    \\const device half *iu = iu0;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(svhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const uint pg = meta[eid * 8u + 3u];
    \\
++ planePick("ig", "ig") ++ planePick("iu", "iu") ++
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    shg = float4(float(svhg[sb + lane]), float(svhg[sb + lane + 32u]), float(svhg[sb + lane + 64u]), float(svhg[sb + lane + 96u]));
    \\    shu = float4(float(svhu[sb + lane]), float(svhu[sb + lane + 32u]), float(svhu[sb + lane + 64u]), float(svhu[sb + lane + 96u]));
    \\    shd = float4(float(suhd[sb + lane]), float(suhd[sb + lane + 32u]), float(suhd[sb + lane + 64u]), float(suhd[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = (s0 + s2) * sc * shg.x;
    \\  float g1 = (s1 + s3) * sc * shg.y;
    \\  float g2 = (s0 - s2) * sc * shg.z;
    \\  float g3 = (s1 - s3) * sc * shg.w;
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = (s0 + s2) * sc * shu.x;
    \\  float u1 = (s1 + s3) * sc * shu.y;
    \\  float u2 = (s0 - s2) * sc * shu.z;
    \\  float u3 = (s1 - s3) * sc * shu.w;
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `SHARED_MID_SOURCE` loading `svhg`/`svhu`/`suhd` once per SG.
pub const SHARED_MID_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(ig_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\const float4 shg = float4(float(svhg[base + lane]), float(svhg[base + lane + 32u]), float(svhg[base + lane + 64u]), float(svhg[base + lane + 96u]));
    \\const float4 shu = float4(float(svhu[base + lane]), float(svhu[base + lane + 32u]), float(svhu[base + lane + 64u]), float(svhu[base + lane + 96u]));
    \\const float4 shd = float4(float(suhd[base + lane]), float(suhd[base + lane + 32u]), float(suhd[base + lane + 64u]), float(suhd[base + lane + 96u]));
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = float(bfloat16_t((s0 + s2) * sc * shg.x));
    \\  float g1 = float(bfloat16_t((s1 + s3) * sc * shg.y));
    \\  float g2 = float(bfloat16_t((s0 - s2) * sc * shg.z));
    \\  float g3 = float(bfloat16_t((s1 - s3) * sc * shg.w));
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = float(bfloat16_t((s0 + s2) * sc * shu.x));
    \\  float u1 = float(bfloat16_t((s1 + s3) * sc * shu.y));
    \\  float u2 = float(bfloat16_t((s0 - s2) * sc * shu.z));
    \\  float u3 = float(bfloat16_t((s1 - s3) * sc * shu.w));
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = float(bfloat16_t(silu0 * u0));
    \\  const float h1 = float(bfloat16_t(silu1 * u1));
    \\  const float h2 = float(bfloat16_t(silu2 * u2));
    \\  const float h3 = float(bfloat16_t(silu3 * u3));
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

const yd_f16_store =
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
;

pub const MID_PLANES_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(MID_PLANES_MULTI_SOURCE, yd_f16_store, src_i8.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"));

pub const SHARED_MID_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(SHARED_MID_MULTI_SOURCE, yd_f16_store, src_i8.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"));

/// `MID_SOURCE` reading the gate and up rows from the plane of the row's rate group (`ig0..`, `iu0..`) instead of a
/// combined one.
pub const MID_PLANES_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.MID_SOURCE,
    "if (eid >= uint(svhg_shape[0])) return;",
    "if (eid >= uint(svhg_shape[0])) return;\nconst uint pg = meta[eid * 8u + 3u];\nconst device half *ig;\nconst device half *iu;\n" ++ planePick("ig", "ig") ++ planePick("iu", "iu"),
);

/// The shared expert's SwiGLU as the forward builds it from the shared linears' bf16 outputs: f32 ops, rounded to bf16
/// once more before the down projection.
pub const SHARED_MID_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(
    src_f16.MID_SOURCE,
    "const uint eid = uint(slots[slot]);",
    "",
), "if (eid >= uint(svhg_shape[0])) return;", ""), "const size_t sb = (size_t)eid * (size_t)(ODIM) + base;", "const size_t sb = base;"), "v = float4(float(iu[xb + lane]),", "g0 = float(bfloat16_t(g0)); g1 = float(bfloat16_t(g1)); g2 = float(bfloat16_t(g2)); g3 = float(bfloat16_t(g3));\nv = float4(float(iu[xb + lane]),"), "if constexpr (CLAMP_LIMIT > 0) {", "u0 = float(bfloat16_t(u0)); u1 = float(bfloat16_t(u1)); u2 = float(bfloat16_t(u2)); u3 = float(bfloat16_t(u3));\nif constexpr (CLAMP_LIMIT > 0) {"), "const float h0 = silu0 * u0;", "const float h0 = float(bfloat16_t(silu0 * u0));"), "const float h1 = silu1 * u1;", "const float h1 = float(bfloat16_t(silu1 * u1));"), "const float h2 = silu2 * u2;", "const float h2 = float(bfloat16_t(silu2 * u2));"), "const float h3 = silu3 * u3;", "const float h3 = float(bfloat16_t(silu3 * u3));");

pub const SHARED_PREPARE_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(src_f16.TOKEN_PAIR_PREPARE_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"),
    "if (eid >= uint(suhg_shape[0])) return;",
    "",
);

/// `REDUCE_FUSED_SOURCE` over a sorted down plane: the routed slot's row is `inverse[slot]`, and the sum is the f32 add
/// of the routed bf16 sum and the shared bf16 result, stored f32 (the add the forward makes after both).
const PREFILL_REDUCE_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(REDUCE_FUSED_PREFILL_BASE, "const size_t xb = (size_t)slot * (size_t)(ODIM) + base;", "const size_t xb = (own ? (size_t)slot : (size_t)inverse[slot]) * (size_t)(ODIM) + base;"), "y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));", "y[yb + lane] = float(T(a0)) + float(ST(b0));"), "y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));", "y[yb + lane + 32u] = float(T(a1)) + float(ST(b1));"), "y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));", "y[yb + lane + 64u] = float(T(a2)) + float(ST(b2));"), "y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));", "y[yb + lane + 96u] = float(T(a3)) + float(ST(b3));");

/// `PREFILL_REDUCE_SOURCE` reading a routed row from the plane of its rate group (`inner0..`),
/// zeroing sentinel slots (`eid >= svh_shape[0]`) so masked picks never read OOB or fold NaN.
pub const PREFILL_REDUCE_PLANES_SOURCE: [:0]const u8 = blk: {
    const with_planes = src_f16.metalReplaceFound(
        PREFILL_REDUCE_SOURCE,
        "const device half *rows_in = own ? s_inner : inner;",
        "const uint pg = own ? 0u : meta[uint(slots[slot]) * 8u + 3u];\nconst device half *inner;\n" ++ planePick("inner", "inner") ++ "const device half *rows_in = own ? s_inner : inner;",
    );
    const guard_open = src_f16.metalReplaceFound(
        with_planes,
        "const device half *scale = own ? s_svh : svh;",
        "if (own || uint(slots[slot]) < uint(svh_shape[0])) {\nconst device half *scale = own ? s_svh : svh;",
    );
    break :blk src_f16.metalReplaceFound(
        guard_open,
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        \\} else {
        \\  vals[sg * 128u + lane] = 0.0f;
        \\  vals[sg * 128u + lane + 32u] = 0.0f;
        \\  vals[sg * 128u + lane + 64u] = 0.0f;
        \\  vals[sg * 128u + lane + 96u] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        ,
    );
};

pub const MID_PLANES_INS = planeNames("ig") ++ planeNames("iu") ++ [_][*:0]const u8{ "svhg", "svhu", "suhd", "slots", "meta" };

pub const REDUCE_PLANES_INS = planeNames("inner") ++ [_][*:0]const u8{ "svh", "slots", "sc", "s_inner", "s_svh", "unit", "inverse", "meta" };
